//! On-the-fly scanline & exact-coverage vector-to-raster label burner (`burn_zones_to_grid`).
//!
//! Burns [`ZoneFeature`] geometries onto any `(Affine2D, width, height)` target raster grid
//! ([`BurnGrid`]). Features are assumed to already be in the grid's coordinate system; use the
//! `*_with` variants to supply a source-to-grid transform closure.

use std::collections::HashMap;

use crate::affine::Affine2D;
use crate::coverage::{
    COV_EPS, GridProjector, MAX_COVERAGE_WINDOW_CELLS, PixelBoundsAcc, RasterWindow, ToGrid,
    TouchedPolicy, TouchedRasterizer, collect_shifted_polygon_rings,
    for_each_polygon_coverage_tile,
};
use crate::error::Error;
use crate::zone::{ZoneFeature, ZoneGeometry, ZoneValue};

/// Default memory cap (512 MiB) for burned label tensors.
pub const DEFAULT_MAX_BURN_BYTES: usize = 512 * 1024 * 1024;

const MAX_GEOM_COLLECTION_DEPTH: usize = 8;
const MAX_GEOM_COLLECTION_LEAVES: usize = 64;

/// Overlap resolution rule when multiple features cover the same pixel in discrete burn modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BurnMerge {
    /// The last feature in input order wins.
    #[default]
    Last,
    /// The first feature in input order wins; later features never overwrite a burned pixel.
    First,
    /// The largest burned label wins.
    MaxClassId,
    /// The smallest burned label wins.
    MinClassId,
}

impl BurnMerge {
    /// Canonical lowercase name (`"last"`, `"first"`, `"max_class_id"`, `"min_class_id"`),
    /// accepted back by [`str::parse`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::First => "first",
            Self::MaxClassId => "max_class_id",
            Self::MinClassId => "min_class_id",
        }
    }
}

impl std::fmt::Display for BurnMerge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`BurnMerge`] from a string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseBurnMergeError(pub String);

impl std::fmt::Display for ParseBurnMergeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseBurnMergeError {}

impl std::str::FromStr for BurnMerge {
    type Err = ParseBurnMergeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "last" => Ok(Self::Last),
            "first" => Ok(Self::First),
            "max_class_id" | "max" => Ok(Self::MaxClassId),
            "min_class_id" | "min" => Ok(Self::MinClassId),
            _ => Err(ParseBurnMergeError(format!(
                "unknown burn merge mode '{s}' (expected one of: last, first, max_class_id, min_class_id)"
            ))),
        }
    }
}

/// Vector-to-raster label burning mode.
#[derive(Debug, Clone)]
pub enum BurnMode<'a> {
    /// Burn constant value `fill_value` into pixels covered by any feature (binary mask).
    Constant {
        /// Value burned into covered pixels.
        fill_value: i32,
        /// Value of pixels no feature covers.
        background: i32,
        /// GDAL `ALL_TOUCHED=TRUE`: burn every pixel a geometry touches, not just those whose
        /// centre it contains.
        all_touched: bool,
    },
    /// Burn integer class ID read from feature property `attribute` (with optional string->ID map).
    ClassId {
        /// Feature property holding the class.
        attribute: &'a str,
        /// Optional map from string property values to class IDs; numeric values are used as-is.
        class_map: Option<&'a HashMap<String, i32>>,
        /// Value of pixels no feature covers.
        background: i32,
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection (see [`BurnMode::Constant`]).
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn 1-based sequential instance IDs (`1..=N`, `0` = background) for instance/panoptic masks.
    InstanceId {
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection (see [`BurnMode::Constant`]).
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn exact sub-pixel fractional area weights `[0.0 ..= 1.0]` per class into a `(K, H, W)` f32 tensor.
    ExactFractional {
        /// `None` => `K = 1` single foreground coverage plane.
        attribute: Option<&'a str>,
        /// Must be `>= 1` when `attribute` is `Some`; ignored (forced to `1`) when `None`.
        num_classes: usize,
        /// Optional map from string property values to class indices `0..num_classes`.
        class_map: Option<&'a HashMap<String, usize>>,
        /// Defaults to [`DEFAULT_MAX_BURN_BYTES`].
        max_bytes: Option<usize>,
    },
}

impl BurnMode<'_> {
    /// Canonical lowercase mode name (`"constant"`, `"class_id"`, `"instance_id"`,
    /// `"exact_fractional"`).
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "constant",
            Self::ClassId { .. } => "class_id",
            Self::InstanceId { .. } => "instance_id",
            Self::ExactFractional { .. } => "exact_fractional",
        }
    }
}

impl std::fmt::Display for BurnMode<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output tensor produced by [`burn_zones_to_grid`] and [`burn_zone_iter_to_grid`].
#[derive(Debug, Clone, PartialEq)]
pub enum BurnedLabels {
    /// Row-major `(H, W)` `i32` labels from [`BurnMode::Constant`] / [`BurnMode::ClassId`].
    I32 {
        /// Row-major labels, `width * height` long.
        data: Vec<i32>,
        /// Grid width in pixels.
        width: u32,
        /// Grid height in pixels.
        height: u32,
    },
    /// Row-major `(H, W)` `u32` instance IDs from [`BurnMode::InstanceId`].
    U32 {
        /// Row-major instance IDs, `width * height` long.
        data: Vec<u32>,
        /// Grid width in pixels.
        width: u32,
        /// Grid height in pixels.
        height: u32,
    },
    /// `(K, H, W)` plane-major `f32` fractional coverage tensor with values in `[0.0, 1.0]`.
    FractionalF32 {
        /// Plane-major coverage, `classes * height * width` long.
        data: Vec<f32>,
        /// Number of class planes `K`.
        classes: usize,
        /// Grid width in pixels.
        width: u32,
        /// Grid height in pixels.
        height: u32,
    },
}

/// Target raster grid for burning: pixel-to-coordinate transform and dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnGrid {
    /// Pixel `(col, row)` to grid-coordinate transform.
    pub affine: Affine2D,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `true` when grid `x` is longitude in degrees, so geometry crossing the antimeridian is
    /// replicated at `±360°` shifts.
    pub geographic: bool,
}

/// Burn a slice of [`ZoneFeature`] geometries (already in the grid's coordinate system) onto
/// `grid`.
///
/// ```
/// use exactcover::{Affine2D, BurnGrid, BurnMode, BurnedLabels, ZoneFeature, ZoneGeometry, burn_zones_to_grid};
/// let grid = BurnGrid {
///     affine: Affine2D::from_gdal([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]),
///     width: 2,
///     height: 2,
///     geographic: false,
/// };
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]);
/// let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
/// let burned = burn_zones_to_grid(&grid, &[ZoneFeature::new(square)], mode).unwrap();
/// assert_eq!(burned, BurnedLabels::I32 { data: vec![1, 1, 1, 1], width: 2, height: 2 });
/// ```
pub fn burn_zones_to_grid(
    grid: &BurnGrid,
    features: &[ZoneFeature],
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, Error> {
    burn_feature_refs(grid, None, features.iter().map(Ok), mode)
}

/// [`burn_zones_to_grid`] with a source-to-grid coordinate transform. Straight source edges are
/// adaptively densified so their curved images are honoured; vertices for which `to_grid`
/// returns `None` are dropped.
pub fn burn_zones_to_grid_with(
    grid: &BurnGrid,
    features: &[ZoneFeature],
    mode: BurnMode<'_>,
    to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Result<BurnedLabels, Error> {
    burn_feature_refs(grid, Some(&to_grid), features.iter().map(Ok), mode)
}

/// Streaming variant accepting a feature iterator without materializing `&[ZoneFeature]`.
pub fn burn_zone_iter_to_grid(
    grid: &BurnGrid,
    features: impl IntoIterator<Item = Result<ZoneFeature, Error>>,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, Error> {
    burn_iter(grid, None, features, mode)
}

/// [`burn_zone_iter_to_grid`] with a source-to-grid coordinate transform.
pub fn burn_zone_iter_to_grid_with(
    grid: &BurnGrid,
    features: impl IntoIterator<Item = Result<ZoneFeature, Error>>,
    mode: BurnMode<'_>,
    to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Result<BurnedLabels, Error> {
    burn_iter(grid, Some(&to_grid), features, mode)
}

fn burn_iter(
    grid: &BurnGrid,
    to_grid: ToGrid<'_>,
    features: impl IntoIterator<Item = Result<ZoneFeature, Error>>,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, Error> {
    let mut ctx = BurnContext::new(grid, to_grid, mode)?;
    for feat_res in features {
        let feat = feat_res?;
        ctx.burn_feature(&feat)?;
    }
    Ok(ctx.finish())
}

fn burn_feature_refs<'f>(
    grid: &BurnGrid,
    to_grid: ToGrid<'_>,
    features: impl IntoIterator<Item = Result<&'f ZoneFeature, Error>>,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, Error> {
    let mut ctx = BurnContext::new(grid, to_grid, mode)?;
    for feat_res in features {
        let feat = feat_res?;
        ctx.burn_feature(feat)?;
    }
    Ok(ctx.finish())
}

/// Compact 1-bit-per-pixel occupied bitset so `BurnMerge::First` (and `MaxClassId`/`MinClassId`)
/// distinguish "burned with value == background" from "never burned".
struct OccupiedBits {
    words: Vec<u64>,
}

impl OccupiedBits {
    fn new(pixels: usize) -> Self {
        Self {
            words: vec![0u64; pixels.div_ceil(64)],
        }
    }

    #[inline]
    fn mark_first(&mut self, idx: usize) -> bool {
        let word = &mut self.words[idx >> 6];
        let mask = 1u64 << (idx & 63);
        let first = *word & mask == 0;
        *word |= mask;
        first
    }
}

enum MergeState {
    Last,
    First(OccupiedBits),
    Min(OccupiedBits),
    Max(OccupiedBits),
}

impl MergeState {
    fn new(merge: BurnMerge, pixels: usize) -> Self {
        match merge {
            BurnMerge::Last => Self::Last,
            BurnMerge::First => Self::First(OccupiedBits::new(pixels)),
            BurnMerge::MinClassId => Self::Min(OccupiedBits::new(pixels)),
            BurnMerge::MaxClassId => Self::Max(OccupiedBits::new(pixels)),
        }
    }

    fn write<T: Ord>(&mut self, data: &mut [T], idx: usize, val: T) {
        let replace = match self {
            Self::Last => true,
            Self::First(bits) => bits.mark_first(idx),
            Self::Min(bits) => bits.mark_first(idx) || val < data[idx],
            Self::Max(bits) => bits.mark_first(idx) || val > data[idx],
        };
        if replace {
            data[idx] = val;
        }
    }
}

enum BurnTarget {
    I32 {
        data: Vec<i32>,
        merge: MergeState,
        all_touched: bool,
    },
    U32 {
        data: Vec<u32>,
        merge: MergeState,
        all_touched: bool,
        next_instance_id: u32,
    },
    FractionalF32 {
        data: Vec<f32>,
        classes: usize,
    },
}

struct BurnContext<'a> {
    projector: GridProjector<'a>,
    mode: BurnMode<'a>,
    target: BurnTarget,
}

impl<'a> BurnContext<'a> {
    fn new(grid: &BurnGrid, to_grid: ToGrid<'a>, mode: BurnMode<'a>) -> Result<Self, Error> {
        let BurnGrid {
            affine,
            width,
            height,
            geographic,
        } = *grid;
        if width == 0 || height == 0 {
            return Err(Error::BadRequest(format!(
                "burn grid dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let w = width as usize;
        let h = height as usize;
        let projector = GridProjector::from_affine(affine, w, h, geographic, to_grid)?;
        let pixels = w.checked_mul(h).ok_or(Error::AllocationLimitExceeded {
            requested_bytes: usize::MAX,
            max_bytes: DEFAULT_MAX_BURN_BYTES,
        })?;

        let check_u32_alloc = || -> Result<(), Error> {
            let req = pixels.saturating_mul(std::mem::size_of::<u32>());
            if req > DEFAULT_MAX_BURN_BYTES {
                return Err(Error::AllocationLimitExceeded {
                    requested_bytes: req,
                    max_bytes: DEFAULT_MAX_BURN_BYTES,
                });
            }
            Ok(())
        };
        let target = match &mode {
            BurnMode::Constant {
                background,
                all_touched,
                ..
            } => {
                check_u32_alloc()?;
                BurnTarget::I32 {
                    data: vec![*background; pixels],
                    merge: MergeState::Last,
                    all_touched: *all_touched,
                }
            }
            BurnMode::ClassId {
                background,
                all_touched,
                merge,
                ..
            } => {
                check_u32_alloc()?;
                BurnTarget::I32 {
                    data: vec![*background; pixels],
                    merge: MergeState::new(*merge, pixels),
                    all_touched: *all_touched,
                }
            }
            BurnMode::InstanceId { all_touched, merge } => {
                check_u32_alloc()?;
                BurnTarget::U32 {
                    data: vec![0u32; pixels],
                    merge: MergeState::new(*merge, pixels),
                    all_touched: *all_touched,
                    next_instance_id: 0,
                }
            }
            BurnMode::ExactFractional {
                attribute,
                num_classes,
                max_bytes,
                ..
            } => {
                let classes = if attribute.is_some() {
                    if *num_classes == 0 {
                        return Err(Error::BadRequest(
                            "ExactFractional with attribute requires num_classes >= 1".into(),
                        ));
                    }
                    *num_classes
                } else {
                    1
                };
                let cap = max_bytes
                    .unwrap_or(DEFAULT_MAX_BURN_BYTES)
                    .min(isize::MAX as usize);
                let overflow = || Error::AllocationLimitExceeded {
                    requested_bytes: usize::MAX,
                    max_bytes: cap,
                };
                let total_elems = classes.checked_mul(pixels).ok_or_else(overflow)?;
                let req = total_elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(overflow)?;
                if req > cap {
                    return Err(Error::AllocationLimitExceeded {
                        requested_bytes: req,
                        max_bytes: cap,
                    });
                }
                BurnTarget::FractionalF32 {
                    data: vec![0.0f32; total_elems],
                    classes,
                }
            }
        };

        Ok(Self {
            projector,
            mode,
            target,
        })
    }

    fn finish(self) -> BurnedLabels {
        let width = self.projector.width as u32;
        let height = self.projector.height as u32;
        match self.target {
            BurnTarget::I32 { data, .. } => BurnedLabels::I32 {
                data,
                width,
                height,
            },
            BurnTarget::U32 { data, .. } => BurnedLabels::U32 {
                data,
                width,
                height,
            },
            BurnTarget::FractionalF32 { data, classes } => BurnedLabels::FractionalF32 {
                data,
                classes,
                width,
                height,
            },
        }
    }

    fn burn_feature(&mut self, feat: &ZoneFeature) -> Result<(), Error> {
        if matches!(feat.geometry, ZoneGeometry::Null) {
            return Ok(());
        }

        // Resolve feature label / class before geometry work so missing/null attributes skip cleanly
        // (and do not increment the instance counter).
        enum FeatureLabel {
            I32(i32),
            Instance,
            ClassIdx(usize),
        }

        let label = match &self.mode {
            BurnMode::Constant { fill_value, .. } => FeatureLabel::I32(*fill_value),
            BurnMode::ClassId {
                attribute,
                class_map,
                ..
            } => match parse_class_id_i32(feat.properties.get(*attribute), *class_map)? {
                Some(v) => FeatureLabel::I32(v),
                None => return Ok(()),
            },
            BurnMode::InstanceId { .. } => FeatureLabel::Instance,
            BurnMode::ExactFractional {
                attribute,
                num_classes,
                class_map,
                ..
            } => {
                if let Some(attr) = attribute {
                    match parse_class_id_usize(
                        feat.properties.get(*attr),
                        *num_classes,
                        *class_map,
                    )? {
                        Some(idx) => FeatureLabel::ClassIdx(idx),
                        None => return Ok(()),
                    }
                } else {
                    FeatureLabel::ClassIdx(0)
                }
            }
        };

        // Flatten GeometryCollection iteratively with bounded depth and leaf count.
        let leaves = flatten_zone_geometry(&feat.geometry)?;
        if leaves.is_empty() {
            return Ok(());
        }

        // Validate all input coordinates are finite before projection/rasterization.
        validate_finite_leaves(&leaves)?;

        // Check ExactFractional unsupported geometry (pure non-polygon features).
        if matches!(self.target, BurnTarget::FractionalF32 { .. }) {
            let has_poly = leaves
                .iter()
                .any(|g| matches!(g, ZoneGeometry::Polygon(_) | ZoneGeometry::MultiPolygon(_)));
            if !has_poly {
                let kind = geometry_kind_name(leaves[0]);
                return Err(Error::UnsupportedGeometry {
                    kind,
                    mode: "ExactFractional",
                });
            }
        }

        // Project all parts of this feature to pixel coordinates.
        let projected = self.project_leaves(&leaves);

        // Assign instance ID once per non-empty feature (shared across all MultiPolygon / GC parts).
        let instance_id = if matches!(label, FeatureLabel::Instance) {
            if let BurnTarget::U32 {
                ref mut next_instance_id,
                ..
            } = self.target
            {
                *next_instance_id = next_instance_id.checked_add(1).ok_or_else(|| {
                    Error::BadRequest("instance id overflow (exceeds u32::MAX)".into())
                })?;
                *next_instance_id
            } else {
                0
            }
        } else {
            0
        };

        // Fast bbox reject against [0..width, 0..height).
        let (width, height) = (self.projector.width, self.projector.height);
        let Some((c0, c1, r0, r1)) = projected.clamped_window(width, height) else {
            return Ok(());
        };
        let win_w = c1 - c0;
        let win_h = r1 - r0;

        let window = RasterWindow {
            c0,
            r0,
            win_w,
            win_h,
            width,
            height,
        };
        match (&mut self.target, label) {
            (BurnTarget::FractionalF32 { data, .. }, FeatureLabel::ClassIdx(class_idx)) => {
                if projected.polys_px.is_empty() {
                    return Ok(());
                }
                let plane_offset = class_idx * (width * height);
                for_each_polygon_coverage_tile(
                    &projected.polys_px,
                    (c0, r0, win_w, win_h),
                    MAX_COVERAGE_WINDOW_CELLS,
                    |tc0, tr0, tw, _th, cov| {
                        for (lr, cov_row) in cov.chunks_exact(tw).enumerate() {
                            let dst_row = plane_offset + (tr0 + lr) * width + tc0;
                            for (lc, &c) in cov_row.iter().enumerate() {
                                if c > COV_EPS {
                                    let dst = &mut data[dst_row + lc];
                                    *dst = (*dst + c as f32).min(1.0);
                                }
                            }
                        }
                    },
                )?;
            }
            (
                BurnTarget::I32 {
                    data,
                    merge,
                    all_touched,
                },
                FeatureLabel::I32(val),
            ) => {
                rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                    merge.write(data, row * width + col, val)
                });
            }
            (
                BurnTarget::U32 {
                    data,
                    merge,
                    all_touched,
                    ..
                },
                FeatureLabel::Instance,
            ) => {
                rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                    merge.write(data, row * width + col, instance_id)
                });
            }
            _ => unreachable!(),
        }

        Ok(())
    }

    fn project_leaves(&self, leaves: &[&ZoneGeometry]) -> ProjectedFeature {
        let mut out = ProjectedFeature::default();
        for g in leaves {
            match g {
                ZoneGeometry::Polygon(rings) => self.project_polygon(rings, &mut out),
                ZoneGeometry::MultiPolygon(polys) => {
                    for rings in polys {
                        self.project_polygon(rings, &mut out);
                    }
                }
                ZoneGeometry::LineString(pts) => self.project_line(pts, &mut out),
                ZoneGeometry::MultiLineString(lines) => {
                    for pts in lines {
                        self.project_line(pts, &mut out);
                    }
                }
                ZoneGeometry::Point(pt) => self.project_point(*pt, &mut out),
                ZoneGeometry::MultiPoint(pts) => {
                    for &pt in pts {
                        self.project_point(pt, &mut out);
                    }
                }
                ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            }
        }
        out
    }

    fn project_polygon(&self, rings: &[Vec<[f64; 2]>], out: &mut ProjectedFeature) {
        let mut targets: Vec<Vec<(f64, f64)>> = Vec::with_capacity(rings.len());
        for (ring_idx, ring) in rings.iter().enumerate() {
            let coords: Vec<(f64, f64)> = ring.iter().map(|&[x, y]| (x, y)).collect();
            let t = self.projector.densify_target(&coords, true);
            if t.len() < 3 {
                if ring_idx == 0 {
                    return;
                }
                continue;
            }
            targets.push(t);
        }
        if targets.is_empty() {
            return;
        }
        let snap = self.projector.has_transform();
        let shifts = self.projector.lon_shifts(&targets[0]);
        collect_shifted_polygon_rings(
            &shifts,
            targets.len(),
            true,
            &mut out.polys_px,
            |rpx| {
                for &(px, py) in rpx {
                    out.bounds.include_pt(px, py);
                }
            },
            |ring_idx, shift| {
                self.projector
                    .project_to_pixels(&targets[ring_idx], shift, snap)
                    .into_iter()
                    .filter(|&(px, py)| px.is_finite() && py.is_finite())
                    .collect()
            },
        );
    }

    fn project_line(&self, pts: &[[f64; 2]], out: &mut ProjectedFeature) {
        if pts.len() < 2 {
            return;
        }
        let coords: Vec<(f64, f64)> = pts.iter().map(|&[x, y]| (x, y)).collect();
        let t = self.projector.densify_target(&coords, false);
        if t.len() < 2 {
            return;
        }
        let snap = self.projector.has_transform();
        for shift in self.projector.lon_shifts(&t) {
            let line: Vec<(f64, f64)> = self
                .projector
                .project_to_pixels(&t, shift, snap)
                .into_iter()
                .filter(|&(px, py)| px.is_finite() && py.is_finite())
                .collect();
            if line.len() >= 2 {
                for &(px, py) in &line {
                    out.include_cell_pt(px, py);
                }
                out.lines_px.push(line);
            }
        }
    }

    fn project_point(&self, [x, y]: [f64; 2], out: &mut ProjectedFeature) {
        if let Some((px, py)) = self.projector.point_to_pixel(x, y)
            && px.is_finite()
            && py.is_finite()
        {
            out.include_cell_pt(px, py);
            out.pts_px.push((px, py));
        }
    }
}

#[derive(Default)]
struct ProjectedFeature {
    polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    lines_px: Vec<Vec<(f64, f64)>>,
    pts_px: Vec<(f64, f64)>,
    bounds: PixelBoundsAcc,
}

impl ProjectedFeature {
    #[inline]
    fn include_cell_pt(&mut self, px: f64, py: f64) {
        self.bounds.include_cell_pt(px, py);
    }

    fn clamped_window(&self, width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
        self.bounds.clamped_window(width, height)
    }
}

/// Rasterize projected polygons, lines, and points in discrete (`Constant`/`ClassId`/`InstanceId`) mode.
fn rasterize_discrete(
    projected: &ProjectedFeature,
    window: RasterWindow,
    all_touched: bool,
    emit: &mut impl FnMut(usize, usize),
) {
    if !projected.polys_px.is_empty() && !all_touched {
        // Center-point even-odd scanline fill per polygon across [outer, hole1, ...].
        let RasterWindow {
            c0,
            r0,
            win_w,
            win_h,
            ..
        } = window;
        let mut xs = Vec::new();
        for poly in &projected.polys_px {
            let mut p_min_r = f64::INFINITY;
            let mut p_max_r = f64::NEG_INFINITY;
            if let Some(outer) = poly.first() {
                for &(_, py) in outer {
                    p_min_r = p_min_r.min(py);
                    p_max_r = p_max_r.max(py);
                }
            }
            if !p_min_r.is_finite() {
                continue;
            }
            let row_start = (p_min_r.floor() as isize).max(r0 as isize) as usize;
            let row_end = ((p_max_r.ceil() as isize).min((r0 + win_h) as isize)).max(0) as usize;
            for row in row_start..row_end {
                let y = row as f64 + 0.5;
                xs.clear();
                for ring in poly {
                    let n = ring.len();
                    if n < 3 {
                        continue;
                    }
                    for i in 0..n {
                        let (x0, y0) = ring[i];
                        let (x1, y1) = ring[(i + 1) % n];
                        if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                            let t = (y - y0) / (y1 - y0);
                            xs.push(x0 + t * (x1 - x0));
                        }
                    }
                }
                if xs.len() < 2 {
                    continue;
                }
                xs.sort_unstable_by(f64::total_cmp);
                #[allow(clippy::chunks_exact_to_as_chunks)]
                for pair in xs.chunks_exact(2) {
                    let x_lo = pair[0];
                    let x_hi = pair[1];
                    // Pixel center c + 0.5 in [x_lo, x_hi) => c >= ceil(x_lo - 0.5), c < ceil(x_hi - 0.5).
                    let cs = ((x_lo - 0.5).ceil() as isize).max(c0 as isize) as usize;
                    let ce =
                        (((x_hi - 0.5).ceil() as isize).min((c0 + win_w) as isize)).max(0) as usize;
                    for col in cs..ce {
                        emit(col, row);
                    }
                }
            }
        }
    }

    let mut rast = TouchedRasterizer::new(window, TouchedPolicy::Burn, emit);
    if all_touched {
        rast.polygons(&projected.polys_px);
    }
    for line in &projected.lines_px {
        rast.line(line);
    }
    for &pt in &projected.pts_px {
        rast.point(pt);
    }
}

fn flatten_zone_geometry(geom: &ZoneGeometry) -> Result<Vec<&ZoneGeometry>, Error> {
    let mut flat = Vec::new();
    let mut stack = vec![(geom, 0usize)];
    while let Some((g, depth)) = stack.pop() {
        match g {
            ZoneGeometry::Null => {}
            ZoneGeometry::GeometryCollection(children) => {
                if depth >= MAX_GEOM_COLLECTION_DEPTH {
                    return Err(Error::InvalidGeometry(format!(
                        "GeometryCollection exceeds max nesting depth {MAX_GEOM_COLLECTION_DEPTH}"
                    )));
                }
                if children
                    .len()
                    .saturating_add(stack.len())
                    .saturating_add(flat.len())
                    > MAX_GEOM_COLLECTION_LEAVES
                {
                    return Err(Error::InvalidGeometry(format!(
                        "GeometryCollection exceeds max {MAX_GEOM_COLLECTION_LEAVES} leaf geometries"
                    )));
                }
                for child in children.iter().rev() {
                    stack.push((child, depth + 1));
                }
            }
            other => {
                flat.push(other);
                if flat.len() > MAX_GEOM_COLLECTION_LEAVES {
                    return Err(Error::InvalidGeometry(format!(
                        "GeometryCollection exceeds max {MAX_GEOM_COLLECTION_LEAVES} leaf geometries"
                    )));
                }
            }
        }
    }
    Ok(flat)
}

fn validate_finite_leaves(leaves: &[&ZoneGeometry]) -> Result<(), Error> {
    let check = |[x, y]: [f64; 2]| -> Result<(), Error> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::InvalidGeometry(format!(
                "non-finite input coordinate [{x}, {y}]"
            )));
        }
        Ok(())
    };
    for g in leaves {
        match g {
            ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            ZoneGeometry::Point(pt) => check(*pt)?,
            ZoneGeometry::MultiPoint(pts) | ZoneGeometry::LineString(pts) => {
                for &pt in pts {
                    check(pt)?;
                }
            }
            ZoneGeometry::MultiLineString(lines) | ZoneGeometry::Polygon(lines) => {
                for ring in lines {
                    for &pt in ring {
                        check(pt)?;
                    }
                }
            }
            ZoneGeometry::MultiPolygon(polys) => {
                for poly in polys {
                    for ring in poly {
                        for &pt in ring {
                            check(pt)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn geometry_kind_name(g: &ZoneGeometry) -> &'static str {
    match g {
        ZoneGeometry::Null => "Null",
        ZoneGeometry::Point(_) => "Point",
        ZoneGeometry::MultiPoint(_) => "MultiPoint",
        ZoneGeometry::LineString(_) => "LineString",
        ZoneGeometry::MultiLineString(_) => "MultiLineString",
        ZoneGeometry::Polygon(_) => "Polygon",
        ZoneGeometry::MultiPolygon(_) => "MultiPolygon",
        ZoneGeometry::GeometryCollection(_) => "GeometryCollection",
    }
}

fn parse_class_id_i32(
    val: Option<&ZoneValue>,
    class_map: Option<&HashMap<String, i32>>,
) -> Result<Option<i32>, Error> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        ZoneValue::Null => Ok(None),
        ZoneValue::Bool(b) => Ok(Some(i32::from(*b))),
        ZoneValue::Int(i) => i32::try_from(*i)
            .map(Some)
            .map_err(|_| Error::InvalidClassId {
                value: i.to_string(),
                num_classes: 0,
            }),
        ZoneValue::UInt(u) => i32::try_from(*u)
            .map(Some)
            .map_err(|_| Error::InvalidClassId {
                value: u.to_string(),
                num_classes: 0,
            }),
        ZoneValue::Float(f) => {
            if !f.is_finite() {
                return Ok(None);
            }
            if f.fract() != 0.0 || *f < i32::MIN as f64 || *f > i32::MAX as f64 {
                return Err(Error::InvalidClassId {
                    value: f.to_string(),
                    num_classes: 0,
                });
            }
            Ok(Some(*f as i32))
        }
        ZoneValue::String(s) | ZoneValue::Json(s) => {
            if let Some(map) = class_map {
                map.get(s)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| Error::InvalidClassId {
                        value: s.clone(),
                        num_classes: map.len(),
                    })
            } else {
                s.trim()
                    .parse::<i32>()
                    .map(Some)
                    .map_err(|_| Error::InvalidClassId {
                        value: s.clone(),
                        num_classes: 0,
                    })
            }
        }
    }
}

fn parse_class_id_usize(
    val: Option<&ZoneValue>,
    num_classes: usize,
    class_map: Option<&HashMap<String, usize>>,
) -> Result<Option<usize>, Error> {
    let Some(v) = val else {
        return Ok(None);
    };
    let check_bounds = |idx: usize, raw: String| -> Result<Option<usize>, Error> {
        if idx < num_classes {
            Ok(Some(idx))
        } else {
            Err(Error::InvalidClassId {
                value: raw,
                num_classes,
            })
        }
    };
    match v {
        ZoneValue::Null => Ok(None),
        ZoneValue::Bool(b) => check_bounds(usize::from(*b), b.to_string()),
        ZoneValue::Int(i) => {
            if *i < 0 {
                return Err(Error::InvalidClassId {
                    value: i.to_string(),
                    num_classes,
                });
            }
            check_bounds(*i as usize, i.to_string())
        }
        ZoneValue::UInt(u) => check_bounds(*u as usize, u.to_string()),
        ZoneValue::Float(f) => {
            if !f.is_finite() || f.fract() != 0.0 || *f < 0.0 || *f >= num_classes as f64 {
                return Err(Error::InvalidClassId {
                    value: f.to_string(),
                    num_classes,
                });
            }
            Ok(Some(*f as usize))
        }
        ZoneValue::String(s) | ZoneValue::Json(s) => {
            let idx = if let Some(map) = class_map {
                map.get(s).copied().ok_or_else(|| Error::InvalidClassId {
                    value: s.clone(),
                    num_classes,
                })?
            } else {
                s.trim()
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidClassId {
                        value: s.clone(),
                        num_classes,
                    })?
            };
            check_bounds(idx, s.clone())
        }
    }
}

#[cfg(test)]
mod tests;
