//! Coverage- and area-weighted zonal statistics ([`weighted_stats`], [`zonal_stats`]) and the
//! streaming accumulator ([`StreamingZonalAcc`]).

use crate::band_data::{BandData, complex_mag_f32, complex_mag_f64};
use crate::band_stats::sealed::Sealed;
use crate::band_stats::{
    BandStats, CategoryStat, GeomMeasure, Histogram, Sample, StatCount, StatScalar, StatsOptions,
    Weighting, weighted_mean_std,
};
use crate::coverage::{
    AreaModel, COV_EPS, CellAreas, Coverage, CoveredAreas, PIXEL_SET_EPS, snap_near_int,
};
use crate::error::{Error, Result};
use crate::exact_sum::{Mass, ProductSum};
use crate::grid::{Grid, Window};
use crate::histogram::{HistDtype, sorted_bin_ranges};
use crate::polygon::{GeomKind, PolygonMask};

/// Ground areas of a polygon zone's cells.
#[derive(Debug, Clone, Copy)]
pub enum AreaWeights<'a> {
    /// Full-cell areas; a cell's covered area is `coverage * area`.
    Cells(&'a CellAreas),
    /// Covered areas already integrated over each cell (see
    /// [`crate::ProjectedMask::integrate_area`]).
    Covered(&'a CoveredAreas),
}

/// Geometry kind of a zone and the physical measures its weighting needs.
#[derive(Debug, Clone, Copy)]
pub enum ZonalWeights<'a> {
    /// Areal zone weighted by coverage or covered ground area.
    Polygon {
        /// Ground areas over the coverage window.
        areas: AreaWeights<'a>,
        /// Polygon area in squared pixels including any part outside the raster (see
        /// [`crate::ProjectedMask::area_px`]), used for `masked_pixels` and `valid_percent`;
        /// `None` when unknown.
        total_area_px: Option<f64>,
    },
    /// Linear zone weighted by physical clipped length.
    Line {
        /// Per-cell physical line lengths in metres over the coverage window.
        length_m: &'a [f64],
    },
    /// Point zone weighted by point count.
    Point,
}

/// Resolved per-cell area lookup.
#[derive(Clone, Copy)]
enum AreaLookup<'a> {
    Cells(&'a AreaModel),
    Covered(&'a [f64], usize),
}

impl AreaLookup<'_> {
    #[inline]
    fn is_constant(&self) -> bool {
        matches!(self, Self::Cells(m) if m.is_constant())
    }

    #[inline]
    fn constant(&self) -> Option<f64> {
        self.is_constant().then(|| match self {
            Self::Cells(m) => m.area_at(0, 0),
            Self::Covered(..) => 0.0,
        })
    }

    /// Covered ground area of cell `(dx, dy)` with coverage `c`.
    #[inline(always)]
    fn covered(&self, dx: usize, dy: usize, c: f64) -> f64 {
        match self {
            Self::Cells(m) => c * m.area_at(dx, dy),
            Self::Covered(v, w) => v[dy * w + dx],
        }
    }
}

/// Validated [`ZonalWeights`].
#[derive(Clone, Copy)]
enum Geom<'a> {
    Polygon {
        areas: AreaLookup<'a>,
        total_area_px: Option<f64>,
    },
    Line {
        line_len_m: &'a [f64],
    },
    Point,
}

impl Geom<'_> {
    #[inline]
    fn kind(&self) -> GeomKind {
        match self {
            Self::Polygon { .. } => GeomKind::Polygon,
            Self::Line { .. } => GeomKind::Line,
            Self::Point => GeomKind::Point,
        }
    }

    #[inline]
    fn total_poly_area_px(&self) -> Option<f64> {
        match self {
            Self::Polygon { total_area_px, .. } => *total_area_px,
            Self::Line { .. } | Self::Point => None,
        }
    }
}

fn measure(kind: GeomKind, area_m2: f64, length_m: f64) -> GeomMeasure {
    match kind {
        GeomKind::Polygon => GeomMeasure::Polygon {
            area_m2: Some(area_m2),
        },
        GeomKind::Line => GeomMeasure::Line { length_m },
        GeomKind::Point => GeomMeasure::Point,
    }
}

/// Monomorphized zero-copy pixel source for [`weighted_stats_inner`].
trait PixelReader {
    type Sample: Sealed;
    // Integer readers can use f32 storage without rounding requested category labels.
    const FLOAT32_CATEGORIES: bool = false;
    fn get(&self, idx: usize) -> Self::Sample;
}

impl<T: Sample> PixelReader for &[T] {
    type Sample = T;
    const FLOAT32_CATEGORIES: bool = !T::IS_F64;
    #[inline(always)]
    fn get(&self, idx: usize) -> T {
        self[idx]
    }
}

/// Maps dense sub-window indices (`row * win_width + col`) into a full-grid [`PixelReader`].
struct WindowReader<P> {
    inner: P,
    grid_width: usize,
    col0: usize,
    row0: usize,
    win_width: usize,
}

impl<P: PixelReader> PixelReader for WindowReader<P> {
    type Sample = P::Sample;
    const FLOAT32_CATEGORIES: bool = P::FLOAT32_CATEGORIES;

    #[inline(always)]
    fn get(&self, idx: usize) -> Self::Sample {
        let row = idx / self.win_width;
        let col = idx - row * self.win_width;
        self.inner
            .get((self.row0 + row) * self.grid_width + (self.col0 + col))
    }
}

fn weighted_stats_in_window<P: PixelReader>(
    pixels: P,
    grid_width: usize,
    win: Window,
    cov: &[f64],
    geom: Geom<'_>,
    opts: &StatsOptions,
) -> BandStats {
    if win.width == 0
        || win.height == 0
        || (win.col0 == 0 && win.row0 == 0 && win.width == grid_width)
    {
        weighted_stats_inner(pixels, cov, (win.width, win.height), geom, opts)
    } else {
        weighted_stats_inner(
            WindowReader {
                inner: pixels,
                grid_width,
                col0: win.col0,
                row0: win.row0,
                win_width: win.width,
            },
            cov,
            (win.width, win.height),
            geom,
            opts,
        )
    }
}

struct ComplexF32PlanarReader<'a> {
    re: &'a [f32],
    im: &'a [f32],
}
impl PixelReader for ComplexF32PlanarReader<'_> {
    type Sample = f32;
    const FLOAT32_CATEGORIES: bool = true;
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        complex_mag_f32(self.re[idx], self.im[idx])
    }
}

struct ComplexF32InterleavedReader<'a>(&'a [f32]);
impl PixelReader for ComplexF32InterleavedReader<'_> {
    type Sample = f32;
    const FLOAT32_CATEGORIES: bool = true;
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        let base = idx * 2;
        complex_mag_f32(self.0[base], self.0[base + 1])
    }
}

struct ComplexF64PlanarReader<'a> {
    re: &'a [f64],
    im: &'a [f64],
}
impl PixelReader for ComplexF64PlanarReader<'_> {
    type Sample = f64;
    #[inline(always)]
    fn get(&self, idx: usize) -> f64 {
        complex_mag_f64(self.re[idx], self.im[idx])
    }
}

struct ComplexF64InterleavedReader<'a>(&'a [f64]);
impl PixelReader for ComplexF64InterleavedReader<'_> {
    type Sample = f64;
    #[inline(always)]
    fn get(&self, idx: usize) -> f64 {
        let base = idx * 2;
        complex_mag_f64(self.0[base], self.0[base + 1])
    }
}

struct U8Reader<'a> {
    data: &'a [u8],
    nodata: Option<u8>,
}
impl PixelReader for U8Reader<'_> {
    type Sample = f32;
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        let v = self.data[idx];
        if self.nodata == Some(v) {
            f32::NAN
        } else {
            f32::from(v)
        }
    }
}

struct U16Reader<'a> {
    data: &'a [u16],
    nodata: Option<u16>,
}
impl PixelReader for U16Reader<'_> {
    type Sample = f32;
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        let v = self.data[idx];
        if self.nodata == Some(v) {
            f32::NAN
        } else {
            f32::from(v)
        }
    }
}

struct RgbU8Reader<'a> {
    rgb: &'a [u8],
    ch: usize,
    nodata: Option<u8>,
}
impl PixelReader for RgbU8Reader<'_> {
    type Sample = f32;
    #[inline(always)]
    fn get(&self, idx: usize) -> f32 {
        let v = self.rgb[idx * 3 + self.ch];
        if self.nodata == Some(v) {
            f32::NAN
        } else {
            f32::from(v)
        }
    }
}

struct IntegerReader<'a, T> {
    data: &'a [T],
    nodata: Option<T>,
    valid: Option<&'a [u8]>,
}
impl<T: Copy + Eq> PixelReader for IntegerReader<'_, T>
where
    Option<T>: Sealed,
{
    type Sample = Option<T>;
    #[inline(always)]
    fn get(&self, idx: usize) -> Option<T> {
        let v = self.data[idx];
        (self.valid.is_none_or(|m| m[idx] != 0) && self.nodata != Some(v)).then_some(v)
    }
}

fn resolve_geom<'a>(weights: ZonalWeights<'a>, cov: &Coverage) -> Result<Geom<'a>> {
    let w = cov.window();
    let n = cov.as_slice().len();
    Ok(match weights {
        ZonalWeights::Polygon {
            areas,
            total_area_px,
        } => {
            let areas = match areas {
                AreaWeights::Cells(cells) => {
                    cells.check_window(w)?;
                    AreaLookup::Cells(cells.model())
                }
                AreaWeights::Covered(covered) => {
                    if covered.window() != w {
                        return Err(Error::WindowMismatch {
                            what: "covered areas",
                            expected: w,
                            actual: covered.window(),
                        });
                    }
                    AreaLookup::Covered(covered.as_slice(), w.width)
                }
            };
            Geom::Polygon {
                areas,
                total_area_px,
            }
        }
        ZonalWeights::Line { length_m } => {
            if length_m.len() != n {
                return Err(Error::LengthMismatch {
                    what: "line lengths",
                    expected: n,
                    actual: length_m.len(),
                });
            }
            for &len in length_m {
                if !(len.is_finite() && len >= 0.0) {
                    return Err(Error::InvalidMeasure {
                        what: "length",
                        value: len,
                    });
                }
            }
            Geom::Line {
                line_len_m: length_m,
            }
        }
        ZonalWeights::Point => Geom::Point,
    })
}

fn weighted_stats_typed_inner(
    data: &BandData<'_>,
    cov: &[f64],
    dims: (usize, usize),
    geom: Geom<'_>,
    opts: &StatsOptions,
) -> BandStats {
    let win = Window {
        col0: 0,
        row0: 0,
        width: dims.0,
        height: dims.1,
    };
    weighted_stats_typed_in_window(data, dims.0, win, cov, geom, opts)
}

fn weighted_stats_typed_in_window(
    data: &BandData<'_>,
    grid_width: usize,
    win: Window,
    cov: &[f64],
    geom: Geom<'_>,
    opts: &StatsOptions,
) -> BandStats {
    match data {
        BandData::F32(s) => weighted_stats_in_window(&s[..], grid_width, win, cov, geom, opts),
        BandData::F64(s) => weighted_stats_in_window(&s[..], grid_width, win, cov, geom, opts),
        BandData::U8 { data, nodata } => weighted_stats_in_window(
            U8Reader {
                data,
                nodata: *nodata,
            },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::U16 { data, nodata } => weighted_stats_in_window(
            U16Reader {
                data,
                nodata: *nodata,
            },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => weighted_stats_in_window(
            RgbU8Reader {
                rgb,
                ch: usize::from(*channel),
                nodata: *nodata,
            },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::I64 {
            data,
            nodata,
            valid,
        } => weighted_stats_in_window(
            IntegerReader {
                data,
                nodata: *nodata,
                valid: valid.as_deref(),
            },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::U64 {
            data,
            nodata,
            valid,
        } => weighted_stats_in_window(
            IntegerReader {
                data,
                nodata: *nodata,
                valid: valid.as_deref(),
            },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::ComplexF32Planar { re, im } => weighted_stats_in_window(
            ComplexF32PlanarReader { re, im },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::ComplexF32Interleaved(s) => weighted_stats_in_window(
            ComplexF32InterleavedReader(s),
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::ComplexF64Planar { re, im } => weighted_stats_in_window(
            ComplexF64PlanarReader { re, im },
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
        BandData::ComplexF64Interleaved(s) => weighted_stats_in_window(
            ComplexF64InterleavedReader(s),
            grid_width,
            win,
            cov,
            geom,
            opts,
        ),
    }
}

/// Exact weighted zonal statistics of `pixels` (row-major over `cov`'s window).
///
/// * `count`: sum of cell coverage; `sum`: coverage-weighted sum of valid values.
/// * `mean`, `std`, `median`, percentiles: weighted by covered ground area (polygons) or
///   physical length (lines) under [`Weighting::Area`], otherwise by coverage. Equal values share
///   one midpoint in the weighted quantile CDF.
/// * `histogram` and `categories`: coverage sums. Categorical bins (both requested and
///   unrestricted) include every cell contributing to `count`, even below [`PIXEL_SET_EPS`].
/// * `min`, `max`, `unique`, `majority`, `minority`, `valid_pixels`, `masked_pixels`,
///   `valid_percent`: over cells with coverage above `1e-6` (see
///   [`BandStats::residual_pixel_set`]).
///
/// Fails when `pixels`, line lengths, or area windows do not match the coverage window, or the
/// histogram request is invalid.
pub fn weighted_stats<T: Sample>(
    pixels: &[T],
    cov: &Coverage,
    weights: ZonalWeights<'_>,
    opts: &StatsOptions,
) -> Result<BandStats> {
    opts.validate()?;
    let w = cov.window();
    let n = cov.as_slice().len();
    if pixels.len() != n {
        return Err(Error::LengthMismatch {
            what: "pixels",
            expected: n,
            actual: pixels.len(),
        });
    }
    let geom = resolve_geom(weights, cov)?;
    Ok(weighted_stats_inner(
        pixels,
        cov.as_slice(),
        (w.width, w.height),
        geom,
        opts,
    ))
}

/// Exact weighted zonal statistics of a typed [`BandData`] buffer (row-major over `cov`'s window)
/// without intermediate copying or pre-materialising complex magnitudes.
///
/// Only covered cells (`coverage > 0`) are decoded or evaluated, so sparse polygons over complex
/// SAR tiles avoid both intermediate magnitude allocations and per-pixel `hypot` work on uncovered
/// cells.
///
/// Fails when `data`, line lengths, or area windows do not match the coverage window, `data`'s
/// layout is malformed, or the histogram request is invalid.
pub fn weighted_stats_typed(
    data: &BandData<'_>,
    cov: &Coverage,
    weights: ZonalWeights<'_>,
    opts: &StatsOptions,
) -> Result<BandStats> {
    opts.validate()?;
    let w = cov.window();
    let n = cov.as_slice().len();
    data.validate_exact_len("pixels", n)?;
    let geom = resolve_geom(weights, cov)?;
    Ok(weighted_stats_typed_inner(
        data,
        cov.as_slice(),
        (w.width, w.height),
        geom,
        opts,
    ))
}

fn weighted_stats_inner<P: PixelReader>(
    pixels: P,
    cov: &[f64],
    (win_w, win_h): (usize, usize),
    geom: Geom<'_>,
    opts: &StatsOptions,
) -> BandStats {
    type T<P> = <P as PixelReader>::Sample;
    let area_weighted = opts.weighting == Weighting::Area;
    let total = win_w * win_h;
    let geom_kind = geom.kind();
    let total_geom_area_px = geom.total_poly_area_px();
    let use_area_w =
        matches!(geom, Geom::Polygon { areas, .. } if area_weighted && !areas.is_constant());
    let const_poly_area = match geom {
        Geom::Polygon { areas, .. } => areas.constant(),
        _ => None,
    };
    let w_eq_c = !(use_area_w || (geom_kind == GeomKind::Line && area_weighted));
    let opts = &opts.with_category_precision(P::FLOAT32_CATEGORIES);
    let is_categorical = opts.is_categorical();

    let empty_zone = |masked: f64| {
        let masked_out = total_geom_area_px
            .filter(|&a| a > COV_EPS)
            .unwrap_or(masked);
        let dtype = opts.hist_dtype().unwrap_or(HistDtype::Float64);
        let mut stats = BandStats::empty(StatCount::Float(masked_out), opts, dtype);
        stats.measure = measure(geom_kind, 0.0, 0.0);
        if geom_kind == GeomKind::Polygon
            && let Some(cats) = &mut stats.categories
        {
            for cat in cats {
                cat.area_m2 = Some(0.0);
            }
        }
        stats
    };

    // Single pass over `cov`: count covered cells and detect whether every covered cell has
    // unit coverage (`c == 1.0`). Knowing `all_unit` up front avoids allocating `unit_keys` and
    // then reallocating + copying into `cov_vals` on the first fractional boundary pixel.
    let mut est_cap = 0usize;
    let mut all_unit = w_eq_c;
    for &c in cov {
        if c > COV_EPS {
            est_cap += 1;
            all_unit &= c == 1.0;
        }
    }

    if est_cap == 0 {
        return empty_zone(0.0);
    }

    let mut valid_pixels = 0usize;
    let mut masked_pixels = 0usize;
    let mut valid_pixels_all = 0usize;
    let mut masked_pixels_all = 0usize;
    let mut count_cov = 0.0_f64;
    let mut sum_cov = ProductSum::default();
    let mut area_valid_m2 = 0.0_f64;
    let mut length_valid_m = 0.0_f64;
    let mut max_w = 0.0_f64;
    let (mut weight_min, mut weight_max) = (f64::INFINITY, f64::NEG_INFINITY);

    let mut min_v_all = f64::INFINITY;
    let mut max_v_all = f64::NEG_INFINITY;

    let mut unit_keys: Vec<<T<P> as crate::band_stats::sealed::Sealed>::SortKey> = if all_unit {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };
    let mut cov_vals: Vec<(<T<P> as crate::band_stats::sealed::Sealed>::SortKey, f64)> =
        if w_eq_c && !all_unit {
            Vec::with_capacity(est_cap)
        } else {
            Vec::new()
        };
    let mut weighted_vals: Vec<(
        <T<P> as crate::band_stats::sealed::Sealed>::SortKey,
        f64,
        f64,
    )> = if !w_eq_c {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };

    // Exact sample key -> `(coverage_sum, area_m2_sum)` for categorical stats (T2 + T4)
    let mut cat_map: std::collections::BTreeMap<StatScalar, (f64, f64)> =
        std::collections::BTreeMap::new();

    let mut record_valid = |vs: T<P>, vf: f64, c: f64, in_pixel_set: bool, cell_area_m2: f64| {
        valid_pixels_all += 1;
        count_cov += c;
        sum_cov.add(c, vf);
        min_v_all = min_v_all.min(vf);
        max_v_all = max_v_all.max(vf);
        if in_pixel_set {
            valid_pixels += 1;
        }
        // Categories partition the same coverage as count_cov, including subpixel slivers.
        if is_categorical {
            let entry = cat_map
                .entry(P::Sample::label(vs.to_sort_key()))
                .or_default();
            entry.0 += c;
            entry.1 += cell_area_m2;
        }
    };

    if w_eq_c {
        let non_const_poly_areas = match geom {
            Geom::Polygon { areas, .. } if const_poly_area.is_none() => Some(areas),
            _ => None,
        };
        let line_len_m = match geom {
            Geom::Line { line_len_m } => Some(line_len_m),
            _ => None,
        };
        if let Some(areas) = non_const_poly_areas {
            for dy in 0..win_h {
                let row_off = dy * win_w;
                for dx in 0..win_w {
                    let i = row_off + dx;
                    let c = cov[i];
                    if c <= COV_EPS {
                        continue;
                    }
                    let in_pixel_set = c > PIXEL_SET_EPS;
                    let vs = pixels.get(i);
                    let vf = vs.to_f64();
                    if !vf.is_finite() {
                        masked_pixels_all += 1;
                        masked_pixels += usize::from(in_pixel_set);
                        continue;
                    }
                    let covered_area = areas.covered(dx, dy, c);
                    area_valid_m2 += covered_area;
                    record_valid(vs, vf, c, in_pixel_set, covered_area);
                    max_w = max_w.max(c);
                    if all_unit {
                        unit_keys.push(vs.to_sort_key());
                    } else {
                        cov_vals.push((vs.to_sort_key(), c));
                    }
                }
            }
        } else if all_unit {
            for i in 0..total {
                let c = cov[i];
                if c <= COV_EPS {
                    continue;
                }
                let vs = pixels.get(i);
                let vf = vs.to_f64();
                if !vf.is_finite() {
                    masked_pixels_all += 1;
                    masked_pixels += 1;
                    continue;
                }
                let cell_area_m2 = if let Some(lm) = line_len_m {
                    length_valid_m += lm[i];
                    0.0
                } else {
                    const_poly_area.unwrap_or(0.0)
                };
                record_valid(vs, vf, 1.0, true, cell_area_m2);
                max_w = 1.0;
                unit_keys.push(vs.to_sort_key());
            }
        } else {
            for i in 0..total {
                let c = cov[i];
                if c <= COV_EPS {
                    continue;
                }
                let in_pixel_set = c > PIXEL_SET_EPS;
                let vs = pixels.get(i);
                let vf = vs.to_f64();
                if !vf.is_finite() {
                    masked_pixels_all += 1;
                    masked_pixels += usize::from(in_pixel_set);
                    continue;
                }
                let cell_area_m2 = if let Some(lm) = line_len_m {
                    length_valid_m += lm[i];
                    0.0
                } else {
                    const_poly_area.map_or(0.0, |area| c * area)
                };
                record_valid(vs, vf, c, in_pixel_set, cell_area_m2);
                max_w = max_w.max(c);
                cov_vals.push((vs.to_sort_key(), c));
            }
        }
        (weight_min, weight_max) = (min_v_all, max_v_all);
        if let Some(a_px) = const_poly_area {
            area_valid_m2 = count_cov * a_px;
        }
    } else {
        for dy in 0..win_h {
            let row_off = dy * win_w;
            for dx in 0..win_w {
                let i = row_off + dx;
                let c = cov[i];
                if c <= COV_EPS {
                    continue;
                }
                let in_pixel_set = c > PIXEL_SET_EPS;
                let vs = pixels.get(i);
                let vf = vs.to_f64();
                if !vf.is_finite() {
                    masked_pixels_all += 1;
                    masked_pixels += usize::from(in_pixel_set);
                    continue;
                }
                let mut cell_area_m2 = 0.0_f64;
                let w = match geom {
                    Geom::Polygon { areas, .. } => {
                        cell_area_m2 = areas.covered(dx, dy, c);
                        area_valid_m2 += cell_area_m2;
                        if use_area_w { cell_area_m2 } else { c }
                    }
                    Geom::Line { line_len_m } => {
                        let lm = line_len_m[i];
                        length_valid_m += lm;
                        if area_weighted { lm } else { c }
                    }
                    Geom::Point => c,
                };
                if w > 0.0 {
                    max_w = max_w.max(w);
                    weight_min = weight_min.min(vf);
                    weight_max = weight_max.max(vf);
                }
                record_valid(vs, vf, c, in_pixel_set, cell_area_m2);
                weighted_vals.push((vs.to_sort_key(), w, c));
            }
        }
    }

    // If a microscopic sub-pixel polygon had all pixels with `COV_EPS < c <= PIXEL_SET_EPS`,
    // fall back to the `COV_EPS` pixel set so valid_pixels/min/max are still populated.
    let use_set_eps = valid_pixels > 0;
    if !use_set_eps {
        valid_pixels = valid_pixels_all;
        masked_pixels = masked_pixels_all;
    }

    if valid_pixels == 0 {
        return empty_zone(masked_pixels as f64);
    }

    let has_pos_weight = max_w > 0.0;
    let (mean, std) = if !has_pos_weight {
        (0.0, 0.0)
    } else if all_unit {
        weighted_mean_std(
            unit_keys
                .iter()
                .map(|&k| (P::Sample::sort_key_to_f64(k), 1.0)),
            weight_min,
            weight_max,
            max_w,
        )
    } else if w_eq_c {
        weighted_mean_std(
            cov_vals
                .iter()
                .map(|&(k, c)| (P::Sample::sort_key_to_f64(k), c)),
            weight_min,
            weight_max,
            max_w,
        )
    } else {
        weighted_mean_std(
            weighted_vals
                .iter()
                .map(|&(k, w, _)| (P::Sample::sort_key_to_f64(k), w)),
            weight_min,
            weight_max,
            max_w,
        )
    };

    let (valid_percent, masked_pixels_out) = weighted_valid_percent_and_masked(
        count_cov,
        valid_pixels,
        masked_pixels,
        total_geom_area_px,
    );

    // Sort once for weighted quantiles, unique count, majority/minority, and histogram.
    if all_unit {
        P::Sample::sort_keys(&mut unit_keys);
    } else if w_eq_c {
        P::Sample::sort_cov_vals(&mut cov_vals);
    } else {
        P::Sample::sort_weighted_vals(&mut weighted_vals);
    }

    // Answer all weighted empirical-CDF queries on the same pass that counts distinct values.
    // Keep the full binary weight range for exact percentile boundary comparisons.
    let mut w_total_exact = Mass::default();
    if has_pos_weight {
        if all_unit {
            w_total_exact.add(unit_keys.len() as f64);
        } else if w_eq_c {
            for &(_, c) in &cov_vals {
                if c > 0.0 {
                    w_total_exact.add(c);
                }
            }
        } else {
            for &(_, w, _) in &weighted_vals {
                if w > 0.0 {
                    w_total_exact.add(w);
                }
            }
        }
    }
    let pcts = opts.percentiles.as_slice();
    let mut quantiles = vec![StatScalar::F64(0.); pcts.len() + 1];
    let mut pct_queries: Vec<(f64, usize)> = Vec::with_capacity(pcts.len() + 1);
    let mut min_queries: Vec<usize> = Vec::new();
    let mut max_queries: Vec<usize> = Vec::new();
    for (i, &p) in std::iter::once(&50.0).chain(pcts).enumerate() {
        let p_clamped = p.clamp(0.0, 100.0);
        if p_clamped <= 0.0 {
            min_queries.push(i);
        } else if p_clamped >= 100.0 {
            max_queries.push(i);
        } else {
            pct_queries.push((p_clamped, i));
        }
    }
    pct_queries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    if !has_pos_weight {
        pct_queries.clear();
    }
    let mut queries = pct_queries.into_iter().peekable();
    let mut cum_exact = Mass::default();
    let (mut first_v, mut prev_v) = (None, StatScalar::F64(0.));
    let set_thresh = if use_set_eps { PIXEL_SET_EPS } else { COV_EPS };
    let mut unique_count = 0usize;
    // Sorted groups give exact extrema for the pixel set, excluding slivers.
    let (mut min_v, mut max_v) = (None, None);
    let (mut maj_val, mut maj_w) = (StatScalar::F64(0.), -1.0);
    let (mut min_val_freq, mut min_w) = (StatScalar::F64(0.), f64::INFINITY);
    let mut record_group =
        |k, set_cov: f64, group_has_mass: bool, add_mass: &mut dyn FnMut(&mut Mass)| {
            let v = P::Sample::label(k);
            if set_cov > 0.0 {
                min_v.get_or_insert(v);
                max_v = Some(v);
                unique_count += 1;
                if set_cov > maj_w {
                    (maj_val, maj_w) = (v, set_cov);
                }
                if set_cov < min_w {
                    (min_val_freq, min_w) = (v, set_cov);
                }
            }
            if group_has_mass {
                first_v.get_or_insert(v);
                let cum_is_zero = cum_exact.is_zero();
                if !cum_is_zero {
                    while let Some((_, i)) = queries.next_if(|&(p, _)| {
                        w_total_exact.cmp_percentile(p, &cum_exact) != std::cmp::Ordering::Greater
                    }) {
                        quantiles[i] = StatScalar::F64(prev_v.as_f64().midpoint(v.as_f64()));
                    }
                }
                add_mass(&mut cum_exact);

                while let Some((_, i)) = queries.next_if(|&(p, _)| {
                    w_total_exact.cmp_percentile(p, &cum_exact) == std::cmp::Ordering::Less
                }) {
                    quantiles[i] = v;
                }
                prev_v = v;
            }
        };
    if all_unit {
        for group in unit_keys.chunk_by(|a, b| a == b) {
            let n = group.len() as f64;
            record_group(group[0], n, true, &mut |cum| cum.add(n));
        }
    } else if w_eq_c {
        for group in cov_vals.chunk_by(|a, b| a.0 == b.0) {
            let set_cov = group.iter().map(|e| e.1).filter(|&c| c > set_thresh).sum();
            let group_has_mass = group.iter().any(|e| e.1 > 0.0);
            record_group(group[0].0, set_cov, group_has_mass, &mut |cum| {
                for &(_, c) in group {
                    if c > 0.0 {
                        cum.add(c);
                    }
                }
            });
        }
    } else {
        for group in weighted_vals.chunk_by(|a, b| a.0 == b.0) {
            let set_cov = group.iter().map(|e| e.2).filter(|&c| c > set_thresh).sum();
            let group_has_mass = group.iter().any(|e| e.1 > 0.0);
            record_group(group[0].0, set_cov, group_has_mass, &mut |cum| {
                for &(_, w, _) in group {
                    if w > 0.0 {
                        cum.add(w);
                    }
                }
            });
        }
    }
    for (_, i) in queries {
        quantiles[i] = prev_v;
    }
    if let Some(first_v) = first_v {
        for i in min_queries {
            quantiles[i] = first_v;
        }
        for i in max_queries {
            quantiles[i] = prev_v;
        }
    }

    let (histogram, categories) = if is_categorical {
        // T2 + T4: unrestricted bins sum to `count` and their polygon areas sum to `area`.
        // Snapping bins or the total independently to integers can erase real coverage.
        let mut cats: Vec<CategoryStat> = Vec::new();
        let mut push_cat = |val: StatScalar, cov_c: f64, area_c: f64| {
            cats.push(CategoryStat {
                value: val,
                count: cov_c,
                area_m2: (geom_kind == GeomKind::Polygon).then_some(area_c),
            });
        };
        if let Some(requested) = opts.categories() {
            for &c_val in requested {
                let key = c_val.for_band(maj_val);
                let (cov_c, area_c) = cat_map.get(&key).copied().unwrap_or((0.0, 0.0));
                push_cat(key, cov_c, area_c);
            }
        } else {
            for (key, (cov_c, area_c)) in cat_map {
                push_cat(key, cov_c, area_c);
            }
        }
        let pairs = cats.iter().map(|c| (c.value, c.count)).collect();
        (Some(Histogram::Categorical(pairs)), Some(cats))
    } else {
        // T4: numeric histogram always reports coverage counts summing to `count`, in numpy's
        // bins (the values are sorted, so each bin is a run of them).
        let dtype = opts
            .hist_dtype()
            .or(P::Sample::HIST_DTYPE)
            .unwrap_or_else(|| {
                // The dtype only shapes histogram edges: skip inference without one.
                if opts.histogram.is_none() {
                    HistDtype::Float64
                } else if all_unit {
                    HistDtype::infer(
                        unit_keys
                            .iter()
                            .map(|&k| P::Sample::sort_key_to_f64(k) as f32),
                    )
                } else if w_eq_c {
                    HistDtype::infer(
                        cov_vals
                            .iter()
                            .map(|&(k, _)| P::Sample::sort_key_to_f64(k) as f32),
                    )
                } else {
                    HistDtype::infer(
                        weighted_vals
                            .iter()
                            .map(|&(k, _, _)| P::Sample::sort_key_to_f64(k) as f32),
                    )
                }
            });
        let edges = opts.hist_edges(
            min_v.zip(max_v).map(|(lo, hi)| (lo.as_f64(), hi.as_f64())),
            dtype,
        );
        let histogram = edges.map(|edges| {
            let value = |k: <P::Sample as crate::band_stats::sealed::Sealed>::SortKey| {
                P::Sample::sort_key_to_f64(k)
            };
            let hist_w: Vec<f64> = if all_unit {
                sorted_bin_ranges(&unit_keys, &edges, |&k| value(k))
                    .into_iter()
                    .map(|r| r.len() as f64)
                    .collect()
            } else if w_eq_c {
                sorted_bin_ranges(&cov_vals, &edges, |&(k, _)| value(k))
                    .into_iter()
                    .map(|r| cov_vals[r].iter().fold(0.0, |acc, &(_, c)| acc + c))
                    .collect()
            } else {
                sorted_bin_ranges(&weighted_vals, &edges, |&(k, _, _)| value(k))
                    .into_iter()
                    .map(|r| weighted_vals[r].iter().fold(0.0, |acc, &(_, _, c)| acc + c))
                    .collect()
            };
            Histogram::Numeric {
                counts: hist_w,
                edges,
            }
        });
        (histogram, None)
    };
    BandStats {
        min: min_v,
        max: max_v,
        mean: has_pos_weight.then_some(mean),
        count: StatCount::Float(count_cov),
        sum: sum_cov.value(),
        std: has_pos_weight.then_some(std),
        median: has_pos_weight.then_some(quantiles[0]),
        majority: Some(maj_val),
        minority: Some(min_val_freq),
        unique: Some(StatCount::Float(unique_count as f64)),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels_out),
        valid_pixels: StatCount::Float(valid_pixels as f64),
        percentiles: pcts
            .iter()
            .zip(&quantiles[1..])
            .map(|(&p, &v)| (p, has_pos_weight.then_some(v)))
            .collect(),
        histogram,
        categories,
        measure: measure(geom_kind, area_valid_m2, length_valid_m),
        residual_pixel_set: !use_set_eps,
    }
}

/// Snap near-integer coverage totals while preserving positive subpixel counts.
///
/// This utility is exposed through `exactcover::support`. Reducers skip snapping for
/// [`BandStats::count`] and categorical counts to preserve exact coverage sums,
/// matching `exactextract`.
#[inline]
pub fn snap_count(c: f64) -> f64 {
    if c < 0.5 { c } else { snap_near_int(c) }
}

/// Polygon-relative `(valid_percent, masked_pixels)`. Snaps floating-point coverage sum drift
/// (`<= 1e-6 * poly_area`) to `(100.0, 0.0)` when no pixels were masked.
pub fn weighted_valid_percent_and_masked(
    count_cov: f64,
    valid_pixels: usize,
    masked_pixels: usize,
    total_geom_area_px: Option<f64>,
) -> (f64, f64) {
    if let Some(poly_area) = total_geom_area_px
        && poly_area > COV_EPS
    {
        let diff = (poly_area - count_cov).max(0.0);
        if masked_pixels == 0 && diff <= 1e-6 * poly_area {
            (100.0, 0.0)
        } else {
            (((count_cov / poly_area) * 100.0).clamp(0.0, 100.0), diff)
        }
    } else {
        let total_touched = valid_pixels + masked_pixels;
        let vp = if masked_pixels == 0 && valid_pixels > 0 {
            // `n / n` is exactly 1: the general formula gives 100 too, without the division.
            100.0
        } else if total_touched > 0 {
            ((count_f64(valid_pixels) / count_f64(total_touched)) * 100.0).min(100.0)
        } else {
            0.0
        };
        (vp, count_f64(masked_pixels))
    }
}

/// `n as f64`, through a signed conversion whenever `n` fits one: the same rounding of the
/// same integer, in one instruction on x86-64, where an unsigned 64-bit conversion takes
/// several.
#[inline(always)]
fn count_f64(n: usize) -> f64 {
    match i64::try_from(n) {
        Ok(n) => n as f64,
        Err(_) => n as f64,
    }
}

/// Per-cell weights pushed into a [`StreamingZonalAcc`]. Every field must be finite and
/// non-negative.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CellWeight {
    /// Coverage of the cell (summed into `count`; weights `sum`).
    pub cov: f64,
    /// Statistic weight for `mean` and `std` (zero excludes the value from both).
    pub weight: f64,
    /// Covered ground area (m²), summed into the polygon measure.
    pub area_m2: f64,
    /// Physical line length (m), summed into the line measure.
    pub length_m: f64,
}

impl CellWeight {
    /// Coverage and statistic weight, with no area or length.
    #[inline]
    pub const fn new(cov: f64, weight: f64) -> Self {
        Self {
            cov,
            weight,
            area_m2: 0.0,
            length_m: 0.0,
        }
    }

    /// Builder: set the covered ground area.
    #[inline]
    #[must_use]
    pub const fn with_area_m2(mut self, area_m2: f64) -> Self {
        self.area_m2 = area_m2;
        self
    }

    /// Builder: set the physical line length.
    #[inline]
    #[must_use]
    pub const fn with_length_m(mut self, length_m: f64) -> Self {
        self.length_m = length_m;
        self
    }

    fn validate(&self) -> Result<()> {
        for (what, value) in [
            ("coverage", self.cov),
            ("weight", self.weight),
            ("area", self.area_m2),
            ("length", self.length_m),
        ] {
            if !(0.0..=f64::MAX).contains(&value) {
                return Err(Error::InvalidMeasure { what, value });
            }
        }
        Ok(())
    }
}

/// A [`CellWeight`] already validated to have finite, non-negative fields, for zero-check inner
/// loops in [`StreamingZonalAcc::push_valid`] and [`StreamingZonalAcc::push_slice`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ValidCellWeight(CellWeight);

impl ValidCellWeight {
    /// Validate `weight` once so repeated pushes can skip per-pixel validation branches.
    #[inline]
    pub fn new(weight: CellWeight) -> Result<Self> {
        weight.validate()?;
        Ok(Self(weight))
    }

    /// The underlying validated [`CellWeight`].
    #[inline]
    pub const fn get(self) -> CellWeight {
        self.0
    }

    /// Whether this cell's coverage exceeds [`crate::PIXEL_SET_EPS`].
    #[inline]
    pub fn in_pixel_set(self) -> bool {
        self.0.cov > PIXEL_SET_EPS
    }
}

impl TryFrom<CellWeight> for ValidCellWeight {
    type Error = Error;

    #[inline]
    fn try_from(value: CellWeight) -> Result<Self> {
        Self::new(value)
    }
}

impl From<ValidCellWeight> for CellWeight {
    #[inline]
    fn from(value: ValidCellWeight) -> Self {
        value.0
    }
}

/// Smallest normal power of two `2^k` (`k in -1022..=1023`) that is `>= x.abs()`, capped at
/// `2^1023` (the largest finite power of two in `f64`).
///
/// Dividing any finite value `|y| <= |x|` by this power of two is an exact exponent shift that
/// keeps magnitudes bounded in `[0, 2)` without overflow or underflow.
#[inline(always)]
fn normal_pow2_scale(x: f64) -> f64 {
    // Round the bit pattern up to a whole exponent (zero fraction), then clamp: subnormals and
    // zero rise to 2^-1022, and 2^1024 and above (including infinity) fall to 2^1023.
    const FRACTION: u64 = (1 << 52) - 1;
    let bits = (x.abs().to_bits() + FRACTION) & !FRACTION;
    f64::from_bits(bits.clamp(1 << 52, 0x7fe << 52))
}

/// `scale.mul_add(x, y)` for a power-of-two `scale`. The product is exact while it stays
/// normal (or is zero), and then one rounded add is the fused result; only the rest calls
/// `mul_add`, which is a library routine where the target has no fused multiply-add.
#[inline(always)]
fn pow2_mul_add(scale: f64, x: f64, y: f64) -> f64 {
    let p = scale * x;
    if (f64::MIN_POSITIVE..=f64::MAX).contains(&p.abs()) || x == 0.0 {
        p + y
    } else {
        scale.mul_add(x, y)
    }
}

/// `1 / scale` for a scale from [`normal_pow2_scale`], exactly (2^-1023, for 2^1023, is
/// subnormal but exact), without a division: the exponent is negated. Multiplying by it rounds
/// exactly as dividing by `scale` does, since both round the same real number once.
#[inline(always)]
fn pow2_inverse(scale: f64) -> f64 {
    f64::from_bits(((2046 << 52) - scale.to_bits()).max(1 << 51))
}

/// `m.min(v)` for a non-NaN `v`. On x86-64 that is `minsd`, which keeps `m` only when it is
/// smaller (on a tie, `0.0` against `-0.0` included, it gives `v`), so it is written out to
/// skip the NaN handling `f64::min` spends instructions on. Elsewhere (aarch64, wasm32)
/// `f64::min` itself, whose choice between `0.0` and `-0.0` is the target's: the same call in
/// the same order as 0.3.1, so the extrema match it bit for bit there too.
#[inline(always)]
fn finite_min(m: f64, v: f64) -> f64 {
    if cfg!(target_arch = "x86_64") {
        if m < v { m } else { v }
    } else {
        m.min(v)
    }
}

/// `m.max(v)` for a non-NaN `v`, as [`finite_min`] does `min`.
#[inline(always)]
fn finite_max(m: f64, v: f64) -> f64 {
    if cfg!(target_arch = "x86_64") {
        if m > v { m } else { v }
    } else {
        m.max(v)
    }
}

/// Valid and masked cell counts and extrema over the pushed values (always finite), for every
/// cell and for the pixel set.
#[derive(Debug, Clone)]
struct Cells {
    /// Valid cells in the pixel set, and outside it.
    inside: usize,
    outside: usize,
    /// Masked cells, all of them and those in the pixel set.
    masked: usize,
    masked_inside: usize,
    /// Extrema over every valid cell: `+inf` / `-inf` until the first, so updates need no
    /// branch.
    min: f64,
    max: f64,
    /// The pixel set's extrema, kept apart only once `outside > 0`: until then they are `min`
    /// and `max`, which saw the same values in the same order, so a zone inside its pixel set
    /// updates one pair per cell.
    inside_min: f64,
    inside_max: f64,
}

impl Default for Cells {
    fn default() -> Self {
        Self {
            inside: 0,
            outside: 0,
            masked: 0,
            masked_inside: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            inside_min: f64::INFINITY,
            inside_max: f64::NEG_INFINITY,
        }
    }
}

impl Cells {
    #[inline(always)]
    fn push(&mut self, v: f64, in_pixel_set: bool) {
        if in_pixel_set {
            self.inside += 1;
            if self.outside != 0 {
                self.inside_min = finite_min(self.inside_min, v);
                self.inside_max = finite_max(self.inside_max, v);
            }
        } else {
            if self.outside == 0 {
                (self.inside_min, self.inside_max) = (self.min, self.max);
            }
            self.outside += 1;
        }
        self.min = finite_min(self.min, v);
        self.max = finite_max(self.max, v);
    }

    fn inside_extrema(&self) -> (f64, f64) {
        if self.outside == 0 {
            (self.min, self.max)
        } else {
            (self.inside_min, self.inside_max)
        }
    }

    fn merge(&mut self, other: &Self) {
        let (min, max) = self.inside_extrema();
        let (other_min, other_max) = other.inside_extrema();
        (self.inside_min, self.inside_max) = (min.min(other_min), max.max(other_max));
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.inside += other.inside;
        self.outside += other.outside;
        self.masked += other.masked;
        self.masked_inside += other.masked_inside;
    }

    /// The cells the statistics describe: the pixel set, or every cell when the set has no
    /// valid cell (`residual`). Returns `(valid, masked, min, max, residual)`.
    #[inline(always)]
    fn set(&self) -> (usize, usize, f64, f64, bool) {
        if self.inside == 0 {
            let valid = self.outside;
            (valid, self.masked, self.min, self.max, true)
        } else {
            let (min, max) = self.inside_extrema();
            (self.inside, self.masked_inside, min, max, false)
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CoverageTotals {
    count_cov: f64,
    /// Exact `Σ cov·v`, so streaming, merged and batch ([`zonal_stats_band`]) sums agree
    /// bit-for-bit regardless of push or merge order.
    sum_cov: ProductSum,
    area_m2: f64,
    length_m: f64,
    /// Power-of-two weight normalization scale (`0.0` until the first positive-weight sample).
    w_scale: f64,
    /// `1 / w_scale` once set, exact: per-cell normalization multiplies by it, which rounds
    /// exactly as dividing by `w_scale` would (both round `x · 2^-k` once).
    w_inv: f64,
    /// Normalized sum of `w_i / w_scale` over positive-weight samples.
    w_total: f64,
    /// First positive-weight sample (re-centering anchor); meaningful once `w_scale > 0`.
    w_anchor: f64,
    /// Power-of-two value normalization scale (`0.0` while all positive-weight samples equal
    /// `w_anchor`).
    v_scale: f64,
    /// `1 / v_scale` once set, exact like `w_inv`.
    v_inv: f64,
    /// Weighted mean of `(v_i - anchor) / v_scale`.
    w_mean: f64,
    /// Weighted sum of `(w_i / w_scale) * ((v_i - anchor) / v_scale - w_mean)^2`.
    w_m2: f64,
}

impl CoverageTotals {
    // Always inlined, like the public per-cell pushes: a call per cell would keep the whole
    // accumulator in memory, and the moment updates below are a latency chain.
    #[inline(always)]
    fn push(&mut self, v: f64, w: CellWeight) {
        self.sum_cov.add(w.cov, v);
        self.push_rest(v, w);
    }

    // Everything [`Self::push`] does but the exact sum.
    #[inline(always)]
    fn push_rest(&mut self, v: f64, w: CellWeight) {
        self.count_cov += w.cov;
        self.area_m2 += w.area_m2;
        self.length_m += w.length_m;
        if w.weight > 0.0 {
            self.push_weighted_moment(v, w.weight);
        }
    }

    fn merge(&mut self, other: &Self) {
        self.count_cov += other.count_cov;
        self.sum_cov.merge(&other.sum_cov);
        self.area_m2 += other.area_m2;
        self.length_m += other.length_m;

        if other.w_scale == 0.0 {
            return;
        }
        if self.w_scale == 0.0 {
            self.w_anchor = other.w_anchor;
        }
        let (left, right) = (self.w_anchor, other.w_anchor);
        // Express both groups relative to the left anchor in common power-of-two
        // units before combining their within-group and between-group variance.
        let diff = right - left;
        let scale = self.v_scale.max(other.v_scale).max(normal_pow2_scale(diff));
        let offset = if diff.is_finite() {
            diff / scale
        } else {
            right / scale - left / scale
        };
        let weight_scale = self.w_scale.max(other.w_scale);
        let normalize = |group: &Self| {
            let w = group.w_scale / weight_scale;
            let v = group.v_scale / scale;
            (group.w_total * w, group.w_mean * v, group.w_m2 * w * v * v)
        };
        let (a, mean_a, m2_a) = normalize(self);
        let (b, mean_b, m2_b) = normalize(other);
        let delta = offset + (mean_b - mean_a);
        self.w_scale = weight_scale;
        self.w_inv = pow2_inverse(weight_scale);
        self.w_total = a + b;
        // At least 2^-1022 (`normal_pow2_scale`), so the reciprocal is finite and exact.
        self.v_scale = scale;
        self.v_inv = pow2_inverse(scale);
        self.w_mean = mean_a + delta * (b / self.w_total);
        let cross = a.min(b) * (a.max(b) / self.w_total);
        self.w_m2 = m2_a + m2_b + cross * delta * delta;
    }

    #[inline(always)]
    fn push_weighted_moment(&mut self, v: f64, weight: f64) {
        // `weight > 0`, so the first sample (`w_scale == 0`) takes this branch and sets the
        // scale to `normal_pow2_scale(weight)`. Later the new scale is at least twice the old
        // one, or equal at the 2^1023 cap, where setting it again changes nothing.
        if weight > self.w_scale || self.w_total > 1e100 {
            let new_scale = normal_pow2_scale(weight.max(self.w_scale * 2.0));
            let new_inv = pow2_inverse(new_scale);
            if self.w_scale == 0.0 {
                self.w_anchor = v;
            } else if new_scale > self.w_scale {
                let r = self.w_scale * new_inv;
                self.w_total *= r;
                self.w_m2 *= r;
            }
            self.w_scale = new_scale;
            self.w_inv = new_inv;
        }
        let wn = weight * self.w_inv;

        let anchor = self.w_anchor;
        if v == anchor && self.v_scale == 0.0 {
            self.w_total += wn;
            return;
        }

        // `v - anchor` may overflow to infinity (never NaN), which always rescales: its scale is
        // 2^1023, as `f64::MAX`'s is.
        let raw_diff = v - anchor;
        let u = if raw_diff.abs() > self.v_scale {
            let new_scale = normal_pow2_scale(raw_diff);
            let new_inv = pow2_inverse(new_scale);
            if self.v_scale > 0.0 && new_scale > self.v_scale {
                let r = self.v_scale * new_inv;
                self.w_mean *= r;
                // Multiply sequentially so `r * r` cannot underflow prematurely when `r < 1e-154`.
                self.w_m2 = (self.w_m2 * r) * r;
            }
            self.v_scale = new_scale;
            self.v_inv = new_inv;
            if raw_diff.is_finite() {
                raw_diff * self.v_inv
            } else {
                (v * self.v_inv) - (anchor * self.v_inv)
            }
        } else {
            raw_diff * self.v_inv
        };

        let new_w = self.w_total + wn;
        let delta = u - self.w_mean;
        // West's (1979) form `W * wn / (W + wn) * delta^2` avoids catastrophic cancellation in
        // `u - new_mean` when `self.w_total << wn` (where `new_mean` rounds to `u`).
        let weight_factor = if self.w_total <= wn {
            self.w_total * (wn / new_w)
        } else {
            wn * (self.w_total / new_w)
        };
        self.w_mean += (wn / new_w) * delta;
        self.w_m2 += weight_factor * (delta * delta);
        self.w_total = new_w;
    }
}

/// Single-pass streaming zonal statistics over precomputed per-cell weights, e.g. one timestep
/// of a datacube, without per-slice allocation or re-rasterization.
///
/// Coverage above `1e-12` contributes to totals, measures and weighted moments.
/// Extrema and pixel counts use only cells marked `in_pixel_set` unless none are valid,
/// in which case [`BandStats::residual_pixel_set`] reports the fallback to all valid cells.
/// As in batch statistics, a sliver can move the mean outside the pixel-set extrema.
///
///
/// ```
/// use exactcover::{CellWeight, GeomKind, StreamingZonalAcc};
/// let mut acc = StreamingZonalAcc::new(GeomKind::Point);
/// acc.push(1.0, CellWeight::new(1.0, 1.0), true).unwrap();
/// acc.push(3.0, CellWeight::new(1.0, 1.0), true).unwrap();
/// assert!(acc.push(2.0, CellWeight::new(1.0, f64::INFINITY), true).is_err());
/// assert_eq!(acc.finish(None).mean, Some(2.0));
/// ```
#[derive(Debug, Clone)]
pub struct StreamingZonalAcc {
    kind: GeomKind,
    cells: Cells,
    totals: CoverageTotals,
}

impl StreamingZonalAcc {
    /// Empty accumulator for a zone of `kind`.
    #[inline]
    pub fn new(kind: GeomKind) -> Self {
        Self {
            kind,
            cells: Cells::default(),
            totals: CoverageTotals::default(),
        }
    }

    /// The zone's geometry kind.
    #[inline]
    pub fn kind(&self) -> GeomKind {
        self.kind
    }

    /// Clear all accumulated state, keeping the geometry kind.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new(self.kind);
    }

    /// Combine disjoint parts of the same zone. Different geometry kinds
    /// return [`Error::InvalidGeometry`] without changing either accumulator.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.kind != other.kind {
            return Err(Error::InvalidGeometry(
                "cannot merge different geometry kinds".into(),
            ));
        }
        self.cells.merge(&other.cells);
        self.totals.merge(&other.totals);
        Ok(())
    }

    /// Record masked (nodata / non-finite) cells: `all` over the whole window, `in_set` of them
    /// in the pixel set.
    #[inline]
    pub fn push_masked(&mut self, all: usize, in_set: usize) {
        self.cells.masked += all;
        self.cells.masked_inside += in_set;
    }

    /// Push one cell value with its weights. A non-finite `v` counts as masked. Fails (without
    /// recording anything) when a weight is negative or non-finite.
    #[inline(always)]
    pub fn push(&mut self, v: f64, w: CellWeight, in_pixel_set: bool) -> Result<()> {
        let valid = ValidCellWeight::new(w)?;
        self.push_valid(v, valid, in_pixel_set);
        Ok(())
    }

    /// Like [`Self::push`], automatically deriving `in_pixel_set` from `w.cov > PIXEL_SET_EPS`.
    #[inline]
    pub fn push_coverage(&mut self, v: f64, w: CellWeight) -> Result<()> {
        let valid = ValidCellWeight::new(w)?;
        self.push_valid_coverage(v, valid);
        Ok(())
    }

    /// Infallible fast path for [`Self::push`] using a pre-validated [`ValidCellWeight`], avoiding
    /// per-pixel finiteness/sign checks in tight loops.
    #[inline(always)]
    pub fn push_valid(&mut self, v: f64, w: ValidCellWeight, in_pixel_set: bool) {
        if w.0.cov <= COV_EPS {
            return;
        }
        if !v.is_finite() {
            self.push_masked(1, usize::from(in_pixel_set));
            return;
        }
        if !self.totals.sum_cov.add_inline(w.0.cov, v) {
            // The whole accumulator goes through the call and comes back, so no value is live
            // across it and the per-cell state stays in registers (see `add_inline`).
            let acc = std::mem::replace(self, Self::new(self.kind));
            let CellWeight {
                cov,
                weight,
                area_m2,
                length_m,
            } = w.0;
            *self = acc.pushed_outside(v, cov, weight, area_m2, length_m, in_pixel_set);
            return;
        }
        self.totals.push_rest(v, w.0);
        self.cells.push(v, in_pixel_set);
    }

    // `push_valid` for a finite value whose product the exact sum's registers do not hold.
    // The weight comes as plain numbers, which travel in registers.
    #[cold]
    #[inline(never)]
    fn pushed_outside(
        mut self,
        v: f64,
        cov: f64,
        weight: f64,
        area_m2: f64,
        length_m: f64,
        in_pixel_set: bool,
    ) -> Self {
        let w = CellWeight {
            cov,
            weight,
            area_m2,
            length_m,
        };
        self.totals.push(v, w);
        self.cells.push(v, in_pixel_set);
        self
    }

    /// Infallible fast path for [`Self::push_coverage`] using a pre-validated [`ValidCellWeight`].
    #[inline]
    pub fn push_valid_coverage(&mut self, v: f64, w: ValidCellWeight) {
        self.push_valid(v, w, w.in_pixel_set());
    }

    /// Push a slice of cell values paired with pre-validated weights (`in_pixel_set` derived from
    /// `w.cov > PIXEL_SET_EPS`; cells with `w.cov <= COV_EPS` are skipped).
    ///
    /// Fails with [`Error::LengthMismatch`] when `values.len() != weights.len()`.
    pub fn push_slice<T: Sample>(
        &mut self,
        values: &[T],
        weights: &[ValidCellWeight],
    ) -> Result<()> {
        if values.len() != weights.len() {
            return Err(Error::LengthMismatch {
                what: "weights",
                expected: values.len(),
                actual: weights.len(),
            });
        }
        for (&val, &w) in values.iter().zip(weights) {
            self.push_valid_coverage(val.to_f64(), w);
        }
        Ok(())
    }

    /// The statistics so far. `total_geom_area_px` is the zone's full polygon area in squared
    /// pixels, for `masked_pixels` / `valid_percent` (exact unrounded `f64`). Histogram, quantiles
    /// and distinct-value statistics are not tracked and stay empty.
    // Always inlined (as 0.3.0's was by default), so a per-zone caller keeps the accumulator
    // in registers and drops the statistics it never reads.
    #[inline(always)]
    pub fn finish(&self, total_geom_area_px: Option<f64>) -> BandStats {
        let (valid, masked, min, max, residual) = self.cells.set();
        let totals = &self.totals;
        // Round the exact sum before `stats` exists: no call that might unwind (and so need
        // to drop `stats`) runs while it is being filled, which keeps it out of memory when
        // `finish` is inlined and only some fields are used.
        let sum = if valid == 0 {
            0.0
        } else {
            totals.sum_cov.value()
        };
        let mut stats = BandStats {
            min: None,
            max: None,
            mean: None,
            count: StatCount::Int(0),
            sum: 0.0,
            std: None,
            median: None,
            majority: None,
            minority: None,
            unique: None,
            valid_percent: 0.0,
            masked_pixels: StatCount::Float(0.0),
            valid_pixels: StatCount::Int(0),
            percentiles: Vec::new(),
            histogram: None,
            categories: None,
            measure: measure(self.kind, 0.0, 0.0),
            residual_pixel_set: residual && valid > 0,
        };
        if valid == 0 {
            stats.masked_pixels = StatCount::Float(
                total_geom_area_px
                    .filter(|&a| a > COV_EPS)
                    .unwrap_or(count_f64(masked)),
            );
            return stats;
        }
        let (valid_percent, masked_out) =
            weighted_valid_percent_and_masked(totals.count_cov, valid, masked, total_geom_area_px);
        // `valid > 0` here, so the extrema are set.
        stats.min = Some(StatScalar::F64(min));
        stats.max = Some(StatScalar::F64(max));
        if totals.w_total > 0.0 {
            let anchor = totals.w_anchor;
            let mean = if totals.v_scale == 0.0 {
                anchor
            } else {
                pow2_mul_add(totals.v_scale, totals.w_mean, anchor)
            };
            let std = totals.v_scale * (totals.w_m2 / totals.w_total).max(0.0).sqrt();
            stats.mean = Some(mean);
            stats.std = Some(std);
        }
        stats.count = StatCount::Float(totals.count_cov);
        stats.sum = sum;
        stats.valid_percent = valid_percent;
        stats.masked_pixels = StatCount::Float(masked_out);
        stats.valid_pixels = StatCount::Float(count_f64(valid));
        stats.measure = measure(self.kind, totals.area_m2, totals.length_m);
        stats
    }
}

/// Coordinate mappings between a zone mask's WGS84 `(lon, lat)` and a projected grid.
#[derive(Clone, Copy)]
pub struct CrsMapping<'a> {
    /// Mask `(lon, lat)` to grid coordinates; `None` marks an unmappable vertex (dropped).
    pub lonlat_to_grid: &'a dyn Fn(f64, f64) -> Option<(f64, f64)>,
    /// Grid coordinates to `(lon, lat)` degrees, for ground area and geodesic length (`NaN` marks
    /// an unmappable point).
    pub grid_to_lonlat: &'a dyn Fn(f64, f64) -> (f64, f64),
}

impl std::fmt::Debug for CrsMapping<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrsMapping").finish_non_exhaustive()
    }
}

/// Shared zonal driver: project `mask`, rasterize coverage over its footprint window only (the
/// projected bounds clamped to `grid`, capped at `max_cells`), then hand `reduce` the
/// window-local coverage, the window and the weights. A mask that misses the grid reduces over
/// an empty window without rasterizing anything.
fn zonal_reduce_with(
    grid: &Grid,
    mask: &PolygonMask,
    crs: Option<CrsMapping<'_>>,
    max_cells: usize,
    reduce: impl FnOnce(&[f64], Window, Geom<'_>) -> Vec<BandStats>,
) -> Result<Vec<BandStats>> {
    let projected = match crs {
        Some(m) => mask.project_with(grid, m.lonlat_to_grid),
        None => mask.project(grid),
    };
    let dropped = projected.dropped_vertices();
    if dropped > 0 {
        return Err(Error::InvalidGeometry(format!(
            "CrsMapping::lonlat_to_grid could not map {dropped} mask vertex/point(s); \
             statistics over the distorted zone would be wrong"
        )));
    }
    let Some(win) = projected.window() else {
        let empty_area = AreaModel::Constant(0.0);
        let weights = match projected.kind() {
            Some(GeomKind::Polygon) => Geom::Polygon {
                areas: AreaLookup::Cells(&empty_area),
                total_area_px: Some(projected.union_area_px(None)),
            },
            Some(GeomKind::Line) => Geom::Line { line_len_m: &[] },
            Some(GeomKind::Point) | None => Geom::Point,
        };
        return Ok(reduce(&[], Window::default(), weights));
    };
    let mut cov = projected.polygon_coverage_in(win, max_cells)?;
    let t = grid.affine();
    let to_lonlat = crs.map(|m| m.grid_to_lonlat);
    let covered;
    let cells;
    let line_len_m;
    let weights = match projected.kind() {
        Some(GeomKind::Polygon) => {
            let planar = to_lonlat.is_none() && !grid.is_geographic();
            cells = match to_lonlat {
                Some(f) => CellAreas::from_mapping(grid, win, f),
                None if planar => CellAreas::equal_area(grid, 1.0)?,
                None => CellAreas::geographic(grid, win),
            };
            let px_to_lonlat = |x: f64, y: f64| {
                let (gx, gy) = t.forward(x, y);
                to_lonlat.map_or((gx, gy), |f| f(gx, gy))
            };
            let (covered_vals, _) =
                projected.covered_values(&cells, &cov, false, !planar, px_to_lonlat)?;
            covered = covered_vals;
            let total_area_px = Some(projected.union_area_px(Some(&cov)));
            let areas = match &covered {
                Some(values) => AreaLookup::Covered(values, win.width),
                None => AreaLookup::Cells(cells.model()),
            };
            Geom::Polygon {
                areas,
                total_area_px,
            }
        }
        Some(GeomKind::Line) => {
            line_len_m = projected.line_lengths_in(win, to_lonlat, max_cells)?;
            Geom::Line {
                line_len_m: &line_len_m,
            }
        }
        Some(GeomKind::Point) | None => Geom::Point,
    };
    projected.add_lines_and_points(&mut cov);
    Ok(reduce(cov.as_slice(), win, weights))
}

/// Exact zonal statistics of a single band (`width * height` row-major samples covering `grid`)
/// inside `mask`.
///
/// Shorthand for [`zonal_stats`] with one band.
///
/// ```
/// use exactcover::{Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats_band};
/// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mask = PolygonMask::from_geometry(&square).unwrap();
/// let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
/// let stats = zonal_stats_band(&grid, &mask, &band, &StatsOptions::default()).unwrap();
/// assert_eq!(stats.count.as_f64(), 4.0);
/// ```
pub fn zonal_stats_band<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    pixels: &[T],
    opts: &StatsOptions,
) -> Result<BandStats> {
    zonal_stats_band_with(grid, mask, pixels, opts, None)
}

/// Like [`zonal_stats_band`], optionally projecting the mask and measuring on WGS84 via [`CrsMapping`].
pub fn zonal_stats_band_with<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    pixels: &[T],
    opts: &StatsOptions,
    crs: Option<CrsMapping<'_>>,
) -> Result<BandStats> {
    let mut results = zonal_stats_with(grid, mask, &[pixels], opts, crs)?;
    Ok(results.remove(0))
}

/// Exact zonal statistics of `bands` (each a row-major `width * height` slice covering `grid`)
/// inside `mask`, returned in band order.
///
/// Without a [`CrsMapping`] the mask is taken to be in the grid's coordinates: on a geographic
/// grid, ground areas are exact WGS84 authalic cell areas and line lengths geodesic; on a planar
/// grid, grid units are treated as metres of an equal-area plane. With a mapping via [`zonal_stats_with`], the mask is
/// projected through `lonlat_to_grid` (densifying curved edges) and areas and lengths are
/// measured on the ellipsoid through `grid_to_lonlat`. A mapping that cannot place a mask vertex
/// (returns `None` or a non-finite coordinate) fails with [`Error::InvalidGeometry`] rather than
/// silently reducing over a distorted zone; use [`PolygonMask::project_with`] and
/// [`ProjectedMask::dropped_vertices`](crate::ProjectedMask::dropped_vertices) to inspect such
/// projections.
///
/// Coverage is rasterized only over the mask's footprint (its pixel bounds clamped to the grid),
/// so a small zone on a huge grid allocates footprint-sized planes, and a zone that misses the
/// grid allocates nothing. The footprint is capped at [`StatsOptions::max_cells`] (default
/// [`Coverage::DEFAULT_MAX_CELLS`]); larger footprints fail with [`Error::WindowTooLarge`].
///
/// For a single band, [`zonal_stats_band`] avoids slice wrapping and indexing.
///
/// ```
/// use exactcover::{Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats};
/// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mask = PolygonMask::from_geometry(&square).unwrap();
/// let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
/// let stats = zonal_stats(&grid, &mask, &[&band], &StatsOptions::default()).unwrap();
/// assert_eq!(stats[0].count.as_f64(), 4.0);
/// ```
pub fn zonal_stats<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    bands: &[&[T]],
    opts: &StatsOptions,
) -> Result<Vec<BandStats>> {
    zonal_stats_with(grid, mask, bands, opts, None)
}

/// Like [`zonal_stats`], optionally projecting the mask and measuring on WGS84 via [`CrsMapping`].
pub fn zonal_stats_with<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    bands: &[&[T]],
    opts: &StatsOptions,
    crs: Option<CrsMapping<'_>>,
) -> Result<Vec<BandStats>> {
    opts.validate()?;
    let full = grid.window();
    let n = full.cells().ok_or(Error::WindowTooLarge {
        width: full.width,
        height: full.height,
        max_cells: usize::MAX,
    })?;
    for band in bands {
        if band.len() != n {
            return Err(Error::LengthMismatch {
                what: "band",
                expected: n,
                actual: band.len(),
            });
        }
    }
    zonal_reduce_with(grid, mask, crs, opts.max_cells, |cov, win, weights| {
        bands
            .iter()
            .map(|&band| weighted_stats_in_window(band, full.width, win, cov, weights, opts))
            .collect()
    })
}

/// Exact zonal statistics of typed [`BandData`] bands (each covering the whole `grid`) inside
/// `mask`, without intermediate copying or pre-materialising complex magnitudes.
///
/// Supports heterogeneous band types (including borrowed complex planar/interleaved SAR rasters)
/// in a single call, computing polygon coverage and cell areas once across all bands.
///
/// ```
/// use exactcover::{BandData, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats_typed};
/// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mask = PolygonMask::from_geometry(&square).unwrap();
/// let re = [3.0_f32; 16];
/// let im = [4.0_f32; 16];
/// let band = BandData::complex_f32_planar(&re[..], &im[..]);
/// let stats = zonal_stats_typed(&grid, &mask, &[band], &StatsOptions::default()).unwrap();
/// assert_eq!(stats[0].mean, Some(5.0));
/// ```
pub fn zonal_stats_typed(
    grid: &Grid,
    mask: &PolygonMask,
    bands: &[BandData<'_>],
    opts: &StatsOptions,
) -> Result<Vec<BandStats>> {
    zonal_stats_typed_with(grid, mask, bands, opts, None)
}

/// Like [`zonal_stats_typed`], optionally projecting the mask and measuring on WGS84 via [`CrsMapping`].
pub fn zonal_stats_typed_with(
    grid: &Grid,
    mask: &PolygonMask,
    bands: &[BandData<'_>],
    opts: &StatsOptions,
    crs: Option<CrsMapping<'_>>,
) -> Result<Vec<BandStats>> {
    opts.validate()?;
    let full = grid.window();
    let n = full.cells().ok_or(Error::WindowTooLarge {
        width: full.width,
        height: full.height,
        max_cells: usize::MAX,
    })?;
    for band in bands {
        band.validate_exact_len("band", n)?;
    }
    zonal_reduce_with(grid, mask, crs, opts.max_cells, |cov, win, weights| {
        bands
            .iter()
            .map(|band| weighted_stats_typed_in_window(band, full.width, win, cov, weights, opts))
            .collect()
    })
}

#[cfg(test)]
mod tests;
