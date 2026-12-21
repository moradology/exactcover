//! Exact-coverage and scanline vector-to-raster label burning ([`Burner`]).
//!
//! Burns [`ZoneFeature`] geometries onto a [`Grid`]. Features are assumed to already be in the
//! grid's coordinate system; use [`Burner::reproject`] to supply a source-to-grid transform.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;

use crate::coverage::{
    GridProjector, IdentityGridFn, MAX_COVERAGE_WINDOW_CELLS, PixelBoundsAcc, RasterWindow,
    TouchedPolicy, TouchedRasterizer, collect_shifted_polygon_rings,
    for_each_polygon_coverage_tile,
};
use crate::error::{Error, Result};
use crate::grid::Grid;
use crate::polygon::{Polygon, Ring, flatten_geometry};
use crate::zone::{ZoneFeature, ZoneGeometry, ZoneValue};

/// Overlap resolution rule when multiple features cover the same pixel in discrete burn modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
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
    #[inline]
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
pub struct ParseBurnMergeError {
    input: String,
}

impl ParseBurnMergeError {
    /// The rejected input.
    pub fn input(&self) -> &str {
        &self.input
    }
}

impl std::fmt::Display for ParseBurnMergeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unknown burn merge mode '{}' (expected one of: last, first, max_class_id, min_class_id)",
            self.input
        )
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
            _ => Err(ParseBurnMergeError { input: s.into() }),
        }
    }
}

/// Vector-to-raster label burning mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BurnMode<'a> {
    /// Burn `fill_value` into pixels covered by any feature (binary mask), as `i32` labels.
    Constant {
        /// Value burned into covered pixels.
        fill_value: i32,
        /// Value of pixels no feature covers.
        background: i32,
        /// With `true`, burn cells covered by the polygon or crossed through their interior
        /// by a ring edge. Contact only along a grid line or at a corner does not count.
        /// With `false`, test cell centres. Lines and points use the same rules for both settings.
        all_touched: bool,
    },
    /// Burn the integer class read from feature property `attribute`, as `i32` labels. Features
    /// whose attribute is missing or null are skipped.
    ClassId {
        /// Feature property holding the class.
        attribute: &'a str,
        /// Optional map from string property values to class ids; numeric values are used as-is.
        class_map: Option<&'a HashMap<String, i32>>,
        /// Value of pixels no feature covers.
        background: i32,
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection (see [`BurnMode::Constant`]).
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn 1-based sequential instance ids (`1..=N`, `0` = background) as `u32` labels.
    InstanceId {
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection (see [`BurnMode::Constant`]).
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn exact sub-pixel polygon coverage `[0, 1]` of all features into one `f32` plane
    /// (overlaps add, capped at `1`).
    FractionalForeground,
    /// Burn exact sub-pixel polygon coverage per class into a `(K, H, W)` `f32` tensor; the class
    /// index `0..num_classes` comes from feature property `attribute`.
    FractionalClasses {
        /// Feature property holding the class index.
        attribute: &'a str,
        /// Number of class planes `K`.
        num_classes: NonZeroUsize,
        /// Optional map from string property values to class indices.
        class_map: Option<&'a HashMap<String, usize>>,
    },
}

impl BurnMode<'_> {
    /// Canonical lowercase mode name (`"constant"`, `"class_id"`, `"instance_id"`,
    /// `"fractional_foreground"`, `"fractional_classes"`).
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "constant",
            Self::ClassId { .. } => "class_id",
            Self::InstanceId { .. } => "instance_id",
            Self::FractionalForeground => "fractional_foreground",
            Self::FractionalClasses { .. } => "fractional_classes",
        }
    }
}

impl std::fmt::Display for BurnMode<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Burned label raster produced by [`Burner::finish`].
#[derive(Debug, Clone, PartialEq)]
pub struct Labels {
    /// Label values.
    pub data: LabelData,
    /// Grid width in pixels.
    pub width: u32,
    /// Grid height in pixels.
    pub height: u32,
}

/// Label values of a [`Labels`] raster.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LabelData {
    /// Row-major `(H, W)` labels from [`BurnMode::Constant`] / [`BurnMode::ClassId`].
    I32(Vec<i32>),
    /// Row-major `(H, W)` instance ids from [`BurnMode::InstanceId`].
    U32(Vec<u32>),
    /// Plane-major `(K, H, W)` coverage in `[0, 1]` from the fractional modes.
    Fractions {
        /// `classes * height * width` values.
        data: Vec<f32>,
        /// Number of class planes `K`.
        classes: usize,
    },
}

impl LabelData {
    /// Take the `i32` labels, or give `self` back for another variant.
    pub fn into_i32(self) -> std::result::Result<Vec<i32>, Self> {
        match self {
            Self::I32(v) => Ok(v),
            other => Err(other),
        }
    }

    /// Take the `u32` instance ids, or give `self` back for another variant.
    pub fn into_u32(self) -> std::result::Result<Vec<u32>, Self> {
        match self {
            Self::U32(v) => Ok(v),
            other => Err(other),
        }
    }

    /// Take the plane-major fractions and class count `(data, classes)`, or give `self` back
    /// for another variant.
    pub fn into_fractions(self) -> std::result::Result<(Vec<f32>, usize), Self> {
        match self {
            Self::Fractions { data, classes } => Ok((data, classes)),
            other => Err(other),
        }
    }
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

/// Where a fractional burn reads each feature's class plane.
enum FractionClass<'a> {
    Foreground,
    Classes {
        attribute: &'a str,
        num_classes: usize,
        class_map: Option<&'a HashMap<String, usize>>,
    },
}

/// Mode configuration fused with its label buffer. Buffers are allocated on the first
/// [`Burner::push`] / [`Burner::finish`] so [`Burner::max_bytes`] can still raise the cap; a
/// grid always has at least one pixel, so an allocated buffer is never empty.
enum BurnState<'a> {
    Discrete {
        label: DiscreteLabel<'a>,
        background: i32,
        all_touched: bool,
        merge: BurnMerge,
        data: Vec<i32>,
        bits: Option<MergeState>,
    },
    Instance {
        all_touched: bool,
        merge: BurnMerge,
        next_id: u32,
        data: Vec<u32>,
        bits: Option<MergeState>,
    },
    Fractional {
        class: FractionClass<'a>,
        data: Vec<f32>,
    },
}

/// The `i32` label of a discrete burn.
enum DiscreteLabel<'a> {
    Constant(i32),
    Attribute {
        attribute: &'a str,
        class_map: Option<&'a HashMap<String, i32>>,
    },
}

/// Streaming label burner: configure with [`Self::max_bytes`] / [`Self::reproject`], then
/// [`Self::push`] features and [`Self::finish`].
///
/// ```
/// use exactcover::{Affine2D, BurnMode, Burner, Grid, GridKind, LabelData, ZoneFeature, ZoneGeometry};
/// let grid = Grid::new(Affine2D::from_gdal([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]), 2, 2, GridKind::Planar)
///     .unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
/// let mut burner = Burner::new(&grid, mode).unwrap();
/// burner.push(&ZoneFeature::new(square)).unwrap();
/// let labels = burner.finish().unwrap();
/// assert_eq!(labels.data, LabelData::I32(vec![1, 1, 1, 1]));
/// ```
pub struct Burner<'a, F = IdentityGridFn> {
    grid: &'a Grid,
    projector: GridProjector<F>,
    mode_name: &'static str,
    state: BurnState<'a>,
    max_bytes: usize,
}

impl<F> std::fmt::Debug for Burner<'_, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Burner")
            .field("grid", self.grid)
            .field("mode", &self.mode_name)
            .field("max_bytes", &self.max_bytes)
            .finish_non_exhaustive()
    }
}

impl<'a> Burner<'a> {
    /// Default cap (512 MiB) on the label buffer.
    pub const DEFAULT_MAX_BYTES: usize = 512 * 1024 * 1024;

    /// Burner for `mode` onto `grid`. Fails when the label buffer size overflows `usize`.
    pub fn new(grid: &'a Grid, mode: BurnMode<'a>) -> Result<Self> {
        let mode_name = mode.as_str();
        let state = match mode {
            BurnMode::Constant {
                fill_value,
                background,
                all_touched,
            } => BurnState::Discrete {
                label: DiscreteLabel::Constant(fill_value),
                background,
                all_touched,
                merge: BurnMerge::Last,
                data: Vec::new(),
                bits: None,
            },
            BurnMode::ClassId {
                attribute,
                class_map,
                background,
                all_touched,
                merge,
            } => BurnState::Discrete {
                label: DiscreteLabel::Attribute {
                    attribute,
                    class_map,
                },
                background,
                all_touched,
                merge,
                data: Vec::new(),
                bits: None,
            },
            BurnMode::InstanceId { all_touched, merge } => BurnState::Instance {
                all_touched,
                merge,
                next_id: 0,
                data: Vec::new(),
                bits: None,
            },
            BurnMode::FractionalForeground => BurnState::Fractional {
                class: FractionClass::Foreground,
                data: Vec::new(),
            },
            BurnMode::FractionalClasses {
                attribute,
                num_classes,
                class_map,
            } => BurnState::Fractional {
                class: FractionClass::Classes {
                    attribute,
                    num_classes: num_classes.get(),
                    class_map,
                },
                data: Vec::new(),
            },
        };
        let burner = Self {
            grid,
            projector: GridProjector::identity(grid),
            mode_name,
            state,
            max_bytes: Self::DEFAULT_MAX_BYTES,
        };
        burner.required_bytes()?;
        Ok(burner)
    }
}

impl<'a, F> Burner<'a, F>
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    /// Builder: cap the label buffer at `n` bytes (default [`Burner::DEFAULT_MAX_BYTES`]). The cap
    /// is checked when the buffer is allocated, on the first [`Self::push`] or [`Self::finish`].
    #[must_use]
    pub fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n;
        self
    }

    /// Builder: features are in a source system and `to_grid` maps each `(x, y)` to grid
    /// coordinates. Straight source edges are adaptively densified so their curved images are
    /// honoured; vertices for which `to_grid` returns `None` are dropped.
    #[must_use]
    pub fn reproject<G>(self, to_grid: G) -> Burner<'a, G>
    where
        G: Fn(f64, f64) -> Option<(f64, f64)>,
    {
        Burner {
            grid: self.grid,
            // Keep the documented cumulative count across a transform swap.
            projector: GridProjector::with_transform(self.grid, to_grid)
                .with_dropped(self.projector.dropped_vertices()),
            mode_name: self.mode_name,
            state: self.state,
            max_bytes: self.max_bytes,
        }
    }

    /// Number of source vertices and points dropped so far because the [`Self::reproject`]
    /// transform returned `None` or a non-finite coordinate for them (always `0` without a
    /// transform). Burning never fails on an unmappable vertex; a non-zero count means some
    /// burned features may be distorted. See [`crate::ProjectedMask::dropped_vertices`].
    #[inline]
    pub fn dropped_vertices(&self) -> usize {
        self.projector.dropped_vertices()
    }

    fn pixels(&self) -> Result<usize> {
        let (w, h) = self.grid.dims();
        w.checked_mul(h).ok_or(Error::AllocationLimitExceeded {
            requested_bytes: usize::MAX,
            max_bytes: self.max_bytes,
        })
    }

    /// Label buffer size in bytes (all label types are 4 bytes wide).
    fn required_bytes(&self) -> Result<usize> {
        let planes = match &self.state {
            BurnState::Fractional {
                class: FractionClass::Classes { num_classes, .. },
                ..
            } => *num_classes,
            _ => 1,
        };
        self.pixels()?
            .checked_mul(planes)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::AllocationLimitExceeded {
                requested_bytes: usize::MAX,
                max_bytes: self.max_bytes,
            })
    }

    fn ensure_allocated(&mut self) -> Result<()> {
        let empty = match &self.state {
            BurnState::Discrete { data, .. } => data.is_empty(),
            BurnState::Instance { data, .. } => data.is_empty(),
            BurnState::Fractional { data, .. } => data.is_empty(),
        };
        if !empty {
            return Ok(());
        }
        let bytes = self.required_bytes()?;
        let cap = self.max_bytes.min(isize::MAX as usize);
        if bytes > cap {
            return Err(Error::AllocationLimitExceeded {
                requested_bytes: bytes,
                max_bytes: cap,
            });
        }
        let pixels = self.pixels()?;
        match &mut self.state {
            BurnState::Discrete {
                background,
                merge,
                data,
                bits,
                ..
            } => {
                *data = vec![*background; pixels];
                *bits = Some(MergeState::new(*merge, pixels));
            }
            BurnState::Instance {
                merge, data, bits, ..
            } => {
                *data = vec![0; pixels];
                *bits = Some(MergeState::new(*merge, pixels));
            }
            BurnState::Fractional { data, .. } => *data = vec![0.0; bytes / 4],
        }
        Ok(())
    }

    /// Burn one feature. Null geometries and features whose label attribute is missing or null
    /// are skipped.
    pub fn push(&mut self, feature: &ZoneFeature) -> Result<()> {
        self.push_geometry(&feature.geometry, &feature.properties)
    }

    /// Burn one geometry with borrowed properties, avoiding constructing or cloning a
    /// [`ZoneFeature`].
    pub fn push_geometry(
        &mut self,
        geometry: &ZoneGeometry,
        props: &BTreeMap<String, ZoneValue>,
    ) -> Result<()> {
        self.ensure_allocated()?;
        if matches!(geometry, ZoneGeometry::Null) {
            return Ok(());
        }
        let (width, height) = (self.projector.width, self.projector.height);
        let proj = &self.projector;
        match &mut self.state {
            BurnState::Discrete {
                label,
                all_touched,
                data,
                bits: Some(merge),
                ..
            } => {
                // Resolve the label before geometry work so missing attributes skip cleanly.
                let val = match label {
                    DiscreteLabel::Constant(v) => *v,
                    DiscreteLabel::Attribute {
                        attribute,
                        class_map,
                    } => match parse_class_id_i32(props.get(*attribute), *class_map)? {
                        Some(v) => v,
                        None => return Ok(()),
                    },
                };
                let Some(projected) = prepare(proj, geometry, None, !*all_touched)? else {
                    return Ok(());
                };
                if let Some(window) = projected.window(width, height) {
                    rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                        merge.write(data, row * width + col, val)
                    });
                }
            }
            BurnState::Instance {
                all_touched,
                next_id,
                data,
                bits: Some(merge),
                ..
            } => {
                let Some(projected) = prepare(proj, geometry, None, !*all_touched)? else {
                    return Ok(());
                };
                // One id per non-empty feature, shared across its parts.
                *next_id = next_id
                    .checked_add(1)
                    .ok_or_else(|| Error::invalid("instance id overflow (exceeds u32::MAX)"))?;
                let id = *next_id;
                if let Some(window) = projected.window(width, height) {
                    rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                        merge.write(data, row * width + col, id)
                    });
                }
            }
            BurnState::Fractional { class, data } => {
                let class_idx = match class {
                    FractionClass::Foreground => 0,
                    FractionClass::Classes {
                        attribute,
                        num_classes,
                        class_map,
                    } => {
                        match parse_class_id_usize(props.get(*attribute), *num_classes, *class_map)?
                        {
                            Some(idx) => idx,
                            None => return Ok(()),
                        }
                    }
                };
                let Some(projected) = prepare(proj, geometry, Some(self.mode_name), false)? else {
                    return Ok(());
                };
                let Some(window) = projected.window(width, height) else {
                    return Ok(());
                };
                if projected.polys_px.is_empty() {
                    return Ok(());
                }
                let plane_offset = class_idx * (width * height);
                let polygons =
                    crate::even_odd::polygons_known(&projected.polys_px, &projected.known_simple);
                for_each_polygon_coverage_tile(
                    &polygons,
                    (window.c0, window.r0, window.win_w, window.win_h),
                    MAX_COVERAGE_WINDOW_CELLS,
                    |tc0, tr0, tw, _th, cov| {
                        for (lr, cov_row) in cov.chunks_exact(tw).enumerate() {
                            let dst_row = plane_offset + (tr0 + lr) * width + tc0;
                            for (lc, &c) in cov_row.iter().enumerate() {
                                if c > 0.0 {
                                    let dst = &mut data[dst_row + lc];
                                    *dst = (*dst + c as f32).min(1.0);
                                }
                            }
                        }
                    },
                )?;
            }
            BurnState::Discrete { bits: None, .. } | BurnState::Instance { bits: None, .. } => {
                unreachable!("label buffers are allocated before burning")
            }
        }
        Ok(())
    }

    /// Finish burning and return the labels.
    pub fn finish(mut self) -> Result<Labels> {
        self.ensure_allocated()?;
        let data = match self.state {
            BurnState::Discrete { data, .. } => LabelData::I32(data),
            BurnState::Instance { data, .. } => LabelData::U32(data),
            BurnState::Fractional { class, data } => LabelData::Fractions {
                data,
                classes: match class {
                    FractionClass::Foreground => 1,
                    FractionClass::Classes { num_classes, .. } => num_classes,
                },
            },
        };
        Ok(Labels {
            data,
            width: self.grid.width(),
            height: self.grid.height(),
        })
    }
}

/// Convenience one-shot helper: burn `features` onto `grid` with `mode`.
pub fn burn_features<'a>(
    grid: &Grid,
    features: impl IntoIterator<Item = &'a ZoneFeature>,
    mode: BurnMode<'_>,
) -> Result<Labels> {
    let mut burner = Burner::new(grid, mode)?;
    for feature in features {
        burner.push(feature)?;
    }
    burner.finish()
}

/// Flatten, validate and project one feature geometry; `None` when it has no parts.
/// `polygons_only` names a mode that rejects features without polygons.
fn prepare<F>(
    proj: &GridProjector<F>,
    geometry: &ZoneGeometry,
    polygons_only: Option<&'static str>,
    center_fill: bool,
) -> Result<Option<ProjectedFeature>>
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    let leaves = flatten_geometry(geometry)?;
    if leaves.is_empty() {
        return Ok(None);
    }
    validate_finite_leaves(&leaves)?;
    if let Some(mode) = polygons_only
        && !leaves
            .iter()
            .any(|g| matches!(g, ZoneGeometry::Polygon(_) | ZoneGeometry::MultiPolygon(_)))
    {
        return Err(Error::UnsupportedGeometry {
            kind: geometry_kind_name(leaves[0]),
            mode,
        });
    }
    let projected = project_leaves(proj, &leaves, center_fill);
    if projected.is_empty() {
        return Ok(None);
    }
    Ok(Some(projected))
}

fn project_leaves<F>(
    proj: &GridProjector<F>,
    leaves: &[&ZoneGeometry],
    center_fill: bool,
) -> ProjectedFeature
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    let mut out = ProjectedFeature::default();
    for g in leaves {
        match g {
            ZoneGeometry::Polygon(rings) => project_polygon(proj, rings, center_fill, &mut out),
            ZoneGeometry::MultiPolygon(polys) => {
                for rings in polys {
                    project_polygon(proj, rings, center_fill, &mut out);
                }
            }
            ZoneGeometry::LineString(pts) => project_line(proj, pts, &mut out),
            ZoneGeometry::MultiLineString(lines) => {
                for pts in lines {
                    project_line(proj, pts, &mut out);
                }
            }
            ZoneGeometry::Point(pt) => project_point(proj, *pt, &mut out),
            ZoneGeometry::MultiPoint(pts) => {
                for &pt in pts {
                    project_point(proj, pt, &mut out);
                }
            }
            ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
        }
    }
    out
}

fn project_polygon<F>(
    proj: &GridProjector<F>,
    rings: &[Vec<[f64; 2]>],
    center_fill: bool,
    out: &mut ProjectedFeature,
) where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    let mut targets: Vec<Ring> = Vec::with_capacity(rings.len());
    let mut known_simple = true;
    for (ring_idx, ring) in rings.iter().enumerate() {
        // Only the even-odd passes need rings apart from themselves.
        let (mut t, simple) = proj.densify_near_grid(ring, true, !center_fill);
        known_simple &= simple;
        if t.len() < 3 {
            if ring_idx == 0 {
                return;
            }
            continue;
        }
        // GDALCollectRingsFromGeometry normalizes every ring (including holes)
        // clockwise in source coordinates. North-up grids reverse that winding.
        if center_fill && crate::coverage::ring_signed_area(ring) > 0.0 {
            t.reverse();
        }
        targets.push(t);
    }
    if targets.is_empty() {
        return;
    }
    let snap = proj.has_transform();
    let shifts = proj.lon_shifts(&targets[0]);
    collect_shifted_polygon_rings(
        &shifts,
        targets.len(),
        true,
        &mut out.polys_px,
        |rpx| {
            for &[px, py] in rpx {
                out.bounds.include_pt(px, py);
            }
        },
        |ring_idx, shift| {
            proj.project_to_pixels(&targets[ring_idx], shift, snap, true)
                .into_iter()
                .filter(|&[px, py]| px.is_finite() && py.is_finite())
                .collect()
        },
    );
    out.known_simple.resize(out.polys_px.len(), known_simple);
}

fn project_line<F>(proj: &GridProjector<F>, pts: &[[f64; 2]], out: &mut ProjectedFeature)
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    if pts.len() < 2 {
        return;
    }
    let (t, _) = proj.densify_near_grid(pts, false, false);
    if t.len() < 2 {
        return;
    }
    let snap = proj.has_transform();
    for shift in proj.lon_shifts(&t) {
        let line: Ring = proj
            .project_to_pixels(&t, shift, snap, false)
            .into_iter()
            .filter(|&[px, py]| px.is_finite() && py.is_finite())
            .collect();
        if line.len() >= 2 {
            for &[px, py] in &line {
                out.include_cell_pt(px, py);
            }
            out.lines_px.push(line);
        }
    }
}

fn project_point<F>(proj: &GridProjector<F>, [x, y]: [f64; 2], out: &mut ProjectedFeature)
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    if let Some([px, py]) = proj.point_to_pixel(x, y)
        && px.is_finite()
        && py.is_finite()
    {
        out.include_cell_pt(px, py);
        out.pts_px.push([px, py]);
    }
}

#[derive(Default)]
struct ProjectedFeature {
    polys_px: Vec<Polygon>,
    /// For each of them, as for [`crate::even_odd::polygons_known`].
    known_simple: Vec<bool>,
    lines_px: Vec<Ring>,
    pts_px: Vec<[f64; 2]>,
    bounds: PixelBoundsAcc,
}

impl ProjectedFeature {
    #[inline]
    fn is_empty(&self) -> bool {
        self.polys_px.is_empty() && self.lines_px.is_empty() && self.pts_px.is_empty()
    }

    #[inline]
    fn include_cell_pt(&mut self, px: f64, py: f64) {
        self.bounds.include_cell_pt(px, py);
    }

    /// The clamped pixel window the feature touches, if any.
    fn window(&self, width: usize, height: usize) -> Option<RasterWindow> {
        let (c0, c1, r0, r1) = self.bounds.clamped_window(width, height)?;
        Some(RasterWindow {
            c0,
            r0,
            win_w: c1 - c0,
            win_h: r1 - r0,
            width,
            height,
        })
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
        let mut scratch = CenterFillScratch::default();
        for poly in &projected.polys_px {
            fill_polygon_center(poly, window, &mut scratch, emit);
        }
    }

    let mut rast = TouchedRasterizer::new(window, TouchedPolicy::Burn, emit);
    if all_touched {
        rast.polygons(&projected.polys_px, &projected.known_simple);
    }
    for line in &projected.lines_px {
        rast.line(line);
    }
    for &pt in &projected.pts_px {
        rast.point(pt);
    }
}

/// Reusable buffers for [`fill_polygon_center`].
#[derive(Default)]
struct CenterFillScratch {
    /// Non-horizontal edges as `(y_lo, y_hi, [x0, y0, x1, y1])`,
    /// sorted by `y_lo`; an edge is crossed by scanline `y` iff `y_lo <= y < y_hi`.
    edges: Vec<(f64, f64, [f64; 4])>,
    /// Indices into `edges` of edges intersecting the current scanline.
    active: Vec<usize>,
    xs: Vec<f64>,
}

/// Center-point even-odd scanline fill of one polygon (`[outer, hole1, ...]`) using an
/// active-edge sweep: edges are sorted by lower y once, then inserted/retired as rows advance,
/// so cost is `O(edges log edges + rows * active)` instead of `O(rows * edges)`.
///
/// The per-row crossing set is identical to the brute-force "test every edge" rule
/// (`y_lo <= y < y_hi`, exact comparisons) and crossings are sorted with `total_cmp`, so output
/// is bit-for-bit the same as the all-edges scan.
fn fill_polygon_center(
    poly: &[Vec<[f64; 2]>],
    window: RasterWindow,
    scratch: &mut CenterFillScratch,
    emit: &mut impl FnMut(usize, usize),
) {
    let RasterWindow {
        c0,
        r0,
        win_w,
        win_h,
        ..
    } = window;
    let mut p_min_r = f64::INFINITY;
    let mut p_max_r = f64::NEG_INFINITY;
    if let Some(outer) = poly.first() {
        for &[_, py] in outer {
            p_min_r = p_min_r.min(py);
            p_max_r = p_max_r.max(py);
        }
    }
    if !p_min_r.is_finite() {
        return;
    }
    let row_start = (p_min_r.floor() as isize).max(r0 as isize) as usize;
    let row_end = ((p_max_r.ceil() as isize).min((r0 + win_h) as isize)).max(0) as usize;
    if row_start >= row_end {
        return;
    }

    // GDALdllImageFilledPolygon rounds both ends with floor(x + 0.5)
    // and excludes the end column, so centers belong to (x_lo, x_hi].
    let mut span = |row, x_lo: f64, x_hi: f64| {
        let start = ((x_lo + 0.5).floor() as usize).max(c0);
        let end = ((x_hi + 0.5).floor() as usize).min(c0 + win_w);
        for col in start..end {
            emit(col, row);
        }
    };

    let CenterFillScratch { edges, active, xs } = scratch;
    edges.clear();
    active.clear();
    for ring in poly {
        let n = ring.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let [x0, y0] = ring[i];
            let [x1, y1] = ring[(i + 1) % n];
            // Right-to-left horizontal edges contribute independently of
            // crossing parity, even on the last row with no active edges.
            if y0 == y1 {
                let row = y0 as usize;
                if x0 > x1 && (row_start..row_end).contains(&row) && y0 == row as f64 + 0.5 {
                    span(row, x1, x0);
                }
                continue;
            }
            let (lo, hi) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
            if lo < hi {
                edges.push((lo, hi, [x0, y0, x1, y1]));
            }
        }
    }
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut next = 0;
    for row in row_start..row_end {
        let y = row as f64 + 0.5;
        while next < edges.len() && edges[next].0 <= y {
            active.push(next);
            next += 1;
        }
        active.retain(|&k| edges[k].1 > y);
        if active.len() < 2 {
            continue;
        }
        xs.clear();
        xs.extend(active.iter().map(|&k| {
            let [x0, y0, x1, y1] = edges[k].2;
            edge_x_at_y(x0, y0, x1, y1, y)
        }));
        xs.sort_unstable_by(f64::total_cmp);
        for &[x_lo, x_hi] in xs.as_chunks::<2>().0 {
            span(row, x_lo, x_hi);
        }
    }
}

/// Scale-invariant, orientation-invariant, cancellation-free scanline intersection `x(y)` for a
/// non-horizontal polygon edge `[x0, y0] -> [x1, y1]` crossing `y`.
///
/// Canonicalizes endpoint ordering (`y0 <= y1`) so reversing an edge executes the exact same
/// arithmetic, then evaluates the scanline-relative barycentric numerator
/// `x0 * (y1 - y) + x1 * (y - y0)` over power-of-two scaled coordinates using error-free
/// transformations (`two_diff`, `two_prod`, `two_sum`). This avoids both `x1 - x0` bit loss on
/// asymmetric long edges and `y1 - y0` overflow at extreme scales.
#[inline]
fn edge_x_at_y(x0: f64, y0: f64, x1: f64, y1: f64, y: f64) -> f64 {
    if x0 == x1 {
        return x0;
    }
    let (x0, y0, x1, y1) = if y0 <= y1 {
        (x0, y0, x1, y1)
    } else {
        (x1, y1, x0, y0)
    };
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(x0, x1);
    let sy = axis_scale(y0, y1);
    let x0s = x0 / sx;
    let x1s = x1 / sx;
    let y0s = y0 / sy;
    let y1s = y1 / sy;
    let ys = y / sy;

    let (dy1_hi, dy1_lo) = two_diff(y1s, ys);
    let (dy0_hi, dy0_lo) = two_diff(ys, y0s);
    let (p0_hi, p0_lo) = two_prod(x0s, dy1_hi);
    let (p1_hi, p1_lo) = two_prod(x1s, dy0_hi);
    let (s_hi, s_lo) = two_sum(p0_hi, p1_hi);
    let err_prod = p0_lo + p1_lo;
    let err_dy = x0s.mul_add(dy1_lo, x1s * dy0_lo);
    let num = s_hi + (s_lo + (err_prod + err_dy));
    let dys = y1s - y0s;
    let (x_lo, x_hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    (sx * (num / dys)).clamp(x_lo, x_hi)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    (s, err)
}

#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let v = s - a;
    let err = (a - (s - v)) - (b + v);
    (s, err)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

fn validate_finite_leaves(leaves: &[&ZoneGeometry]) -> Result<()> {
    let check = |[x, y]: [f64; 2]| -> Result<()> {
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
) -> Result<Option<i32>> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        ZoneValue::Null => Ok(None),
        ZoneValue::Bool(b) => Ok(Some(i32::from(*b))),
        ZoneValue::Int(i) => i32::try_from(*i)
            .map(Some)
            .map_err(|_| Error::invalid(format!("class id {i} is outside i32 range"))),
        ZoneValue::UInt(u) => i32::try_from(*u)
            .map(Some)
            .map_err(|_| Error::invalid(format!("class id {u} is outside i32 range"))),
        ZoneValue::Float(f) => {
            if !f.is_finite() {
                return Ok(None);
            }
            if f.fract() != 0.0 || *f < i32::MIN as f64 || *f > i32::MAX as f64 {
                return Err(Error::invalid(format!(
                    "class id {f} is not a representable i32 integer"
                )));
            }
            Ok(Some(*f as i32))
        }
        ZoneValue::String(s) | ZoneValue::Json(s) => {
            if let Some(map) = class_map {
                map.get(s).copied().map(Some).ok_or_else(|| {
                    Error::invalid(format!("unknown class label '{s}' (not in class_map)"))
                })
            } else {
                s.trim()
                    .parse::<i32>()
                    .map(Some)
                    .map_err(|_| Error::invalid(format!("class id '{s}' cannot be parsed as i32")))
            }
        }
    }
}

fn parse_class_id_usize(
    val: Option<&ZoneValue>,
    num_classes: usize,
    class_map: Option<&HashMap<String, usize>>,
) -> Result<Option<usize>> {
    let Some(v) = val else {
        return Ok(None);
    };
    let check_bounds = |idx: usize, raw: String| -> Result<Option<usize>> {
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
            let idx = usize::try_from(*i).map_err(|_| Error::InvalidClassId {
                value: i.to_string(),
                num_classes,
            })?;
            check_bounds(idx, i.to_string())
        }
        ZoneValue::UInt(u) => {
            let idx = usize::try_from(*u).map_err(|_| Error::InvalidClassId {
                value: u.to_string(),
                num_classes,
            })?;
            check_bounds(idx, u.to_string())
        }
        ZoneValue::Float(f) => {
            if !f.is_finite() {
                return Ok(None);
            }
            if f.fract() != 0.0 || *f < 0.0 || *f >= num_classes as f64 {
                return Err(Error::InvalidClassId {
                    value: f.to_string(),
                    num_classes,
                });
            }
            check_bounds(*f as usize, f.to_string())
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
