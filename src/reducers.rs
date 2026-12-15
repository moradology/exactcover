//! Coverage- and area-weighted zonal statistics ([`weighted_stats`], [`zonal_stats`]) and the
//! streaming accumulator ([`StreamingZonalAcc`]).

use crate::band_data::{BandData, complex_mag_f32, complex_mag_f64};
use crate::band_stats::sealed::Sealed;
use crate::band_stats::{
    BandStats, CategoryStat, GeomMeasure, Histogram, Sample, StatCount, StatScalar, StatsOptions,
    Weighting, weighted_mean_std,
};
use crate::coverage::{
    AreaModel, COV_EPS, CellAreas, Coverage, CoveredAreas, PIXEL_SET_EPS, f64_ilogb_pos, ldexp_f64,
    snap_near_int,
};
use crate::error::{Error, Result};
use crate::grid::{Grid, Window};
use crate::histogram::{HistDtype, sorted_bin_ranges};
use crate::polygon::{GeomKind, PolygonMask};

/// Error-free transformation: `a + b == s + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// Error-free transformation: `a * b == p + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Exact sum of finite `f64` values as a Shewchuk non-overlapping expansion (ascending magnitude).
#[derive(Clone, Default)]
struct ExactSum(Vec<f64>);

impl ExactSum {
    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn add(&mut self, mut b: f64) {
        if b == 0.0 {
            return;
        }
        let mut write = 0;
        for i in 0..self.0.len() {
            let a = self.0[i];
            let (q, h) = two_sum(b, a);
            b = q;
            if h != 0.0 {
                self.0[write] = h;
                write += 1;
            }
        }
        self.0.truncate(write);
        if b != 0.0 {
            self.0.push(b);
        }
        if self.0.len() > 8 {
            self.compress();
        }
    }

    fn compress(&mut self) {
        let m = self.0.len();
        if m <= 1 {
            return;
        }
        let mut q = self.0[m - 1];
        let mut bottom = m - 1;
        for i in (0..m - 1).rev() {
            let (hi, lo) = two_sum(q, self.0[i]);
            if lo != 0.0 {
                self.0[bottom] = hi;
                bottom -= 1;
                q = lo;
            } else {
                q = hi;
            }
        }
        self.0[bottom] = q;
        let mut top = 0;
        for i in bottom + 1..m {
            let (hi, lo) = two_sum(self.0[i], q);
            if lo != 0.0 {
                self.0[top] = lo;
                top += 1;
            }
            q = hi;
        }
        if q != 0.0 {
            self.0[top] = q;
            top += 1;
        }
        self.0.truncate(top);
    }

    fn scale(&self, factor: f64) -> Self {
        let mut out = Self(Vec::with_capacity(self.0.len() + 2));
        for &c in &self.0 {
            let (hi, lo) = two_prod(c, factor);
            out.add(lo);
            out.add(hi);
        }
        out.compress();
        out
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        self.0.iter().copied().sum()
    }

    fn cmp_exact(&self, other: &Self) -> std::cmp::Ordering {
        let mut diff = self.clone();
        for &x in &other.0 {
            diff.add(-x);
        }
        diff.compress();
        match diff.0.last().copied() {
            None => std::cmp::Ordering::Equal,
            Some(v) if v < 0.0 => std::cmp::Ordering::Less,
            Some(v) if v > 0.0 => std::cmp::Ordering::Greater,
            Some(_) => std::cmp::Ordering::Equal,
        }
    }
}

/// Compare `target` (`= p * w_total`) against `100.0 * cum` with an `f64` fast path and exact
/// Shewchuk fallback near boundaries.
#[inline]
fn cmp_target_vs_cum(
    target: &ExactSum,
    target_approx: f64,
    cum: &ExactSum,
    cum_approx: f64,
) -> std::cmp::Ordering {
    let cum100_approx = 100.0 * cum_approx;
    if target_approx < cum100_approx * (1.0 - 1e-12) {
        return std::cmp::Ordering::Less;
    }
    if target_approx > cum100_approx * (1.0 + 1e-12) {
        return std::cmp::Ordering::Greater;
    }
    let cum100 = cum.scale(100.0);
    target.cmp_exact(&cum100)
}

/// Ordered finite `f64` wrapper for exact categorical keying (normalizing `-0.0` to `+0.0`).
#[derive(Debug, Clone, Copy)]
struct OrderedF64(f64);

impl OrderedF64 {
    #[inline]
    fn new(v: f64) -> Self {
        Self(if v == 0.0 { 0.0 } else { v })
    }
}

impl PartialEq for OrderedF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrderedF64 {}
impl PartialOrd for OrderedF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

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
    type Sample: Sample;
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

struct I64Reader<'a> {
    data: &'a [i64],
    nodata: Option<i64>,
    valid: Option<&'a [u8]>,
}
impl PixelReader for I64Reader<'_> {
    type Sample = f64;
    #[inline(always)]
    fn get(&self, idx: usize) -> f64 {
        if self.valid.is_some_and(|m| m[idx] == 0) {
            return f64::NAN;
        }
        let v = self.data[idx];
        if self.nodata == Some(v) {
            f64::NAN
        } else {
            v as f64
        }
    }
}

struct U64Reader<'a> {
    data: &'a [u64],
    nodata: Option<u64>,
    valid: Option<&'a [u8]>,
}
impl PixelReader for U64Reader<'_> {
    type Sample = f64;
    #[inline(always)]
    fn get(&self, idx: usize) -> f64 {
        if self.valid.is_some_and(|m| m[idx] == 0) {
            return f64::NAN;
        }
        let v = self.data[idx];
        if self.nodata == Some(v) {
            f64::NAN
        } else {
            v as f64
        }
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

fn weighted_band_stats_inner(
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
    weighted_band_stats_in_window(data, dims.0, win, cov, geom, opts)
}

fn weighted_band_stats_in_window(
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
            I64Reader {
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
            U64Reader {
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
/// * `histogram` and `categories`: coverage sums.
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
pub fn weighted_band_stats(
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
    Ok(weighted_band_stats_inner(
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
        let masked_out = total_geom_area_px.filter(|&a| a > COV_EPS).unwrap_or(0.0);
        let dtype = opts.hist_dtype().unwrap_or(HistDtype::Float64);
        let mut bs = BandStats::empty(StatCount::Float(masked_out), opts, dtype);
        bs.measure = measure(geom_kind, 0.0, 0.0);
        return bs;
    }

    let mut valid_pixels = 0usize;
    let mut masked_pixels = 0usize;
    let mut valid_pixels_all = 0usize;
    let mut masked_pixels_all = 0usize;
    let mut count_cov = 0.0_f64;
    let mut sum_cov = 0.0_f64;
    let mut area_valid_m2 = 0.0_f64;
    let mut length_valid_m = 0.0_f64;
    let mut max_w = 0.0_f64;
    let (mut weight_min, mut weight_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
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

    // Exact f64 key -> `(coverage_sum, area_m2_sum)` for categorical stats (T2 + T4)
    let mut cat_map: std::collections::BTreeMap<OrderedF64, (f64, f64)> =
        std::collections::BTreeMap::new();

    let mut record_valid = |vf: f64, c: f64, in_pixel_set: bool, cell_area_m2: f64| {
        valid_pixels_all += 1;
        count_cov += c;
        sum_cov += c * vf;
        min_v_all = min_v_all.min(vf);
        max_v_all = max_v_all.max(vf);
        if in_pixel_set {
            valid_pixels += 1;
            min_v = min_v.min(vf);
            max_v = max_v.max(vf);
        }
        if is_categorical && (in_pixel_set || valid_pixels == 0) {
            if in_pixel_set && valid_pixels == 1 {
                cat_map.clear();
            }
            let entry = cat_map.entry(OrderedF64::new(vf)).or_default();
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
                    record_valid(vf, c, in_pixel_set, covered_area);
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
                record_valid(vf, 1.0, true, cell_area_m2);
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
                record_valid(vf, c, in_pixel_set, cell_area_m2);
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
                record_valid(vf, c, in_pixel_set, cell_area_m2);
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
        min_v = min_v_all;
        max_v = max_v_all;
    }

    if valid_pixels == 0 {
        let masked_out = total_geom_area_px
            .filter(|&a| a > COV_EPS)
            .unwrap_or(masked_pixels as f64);
        let dtype = opts.hist_dtype().unwrap_or(HistDtype::Float64);
        let mut bs = BandStats::empty(StatCount::Float(masked_out), opts, dtype);
        bs.measure = measure(geom_kind, 0.0, 0.0);
        return bs;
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
    // Weights are normalized by an exact power of two (`2^-w_exp`) so arbitrarily large or small
    // finite weights never overflow or underflow, and accumulated in an exact Shewchuk expansion
    // (`ExactSum`) comparing `p * w_total` against `100 * cum` so fractional coverages (e.g. 0.1,
    // 0.2) and extreme integer-weight ratios never misclassify exact quantile midpoints.
    // Endpoint queries (`p <= 0` and `p >= 100`) are pinned directly to the first/last
    // positive-weight values.
    let w_exp = if has_pos_weight {
        f64_ilogb_pos(max_w)
    } else {
        0
    };
    let mut w_total_exact = ExactSum::default();
    if has_pos_weight {
        if all_unit {
            w_total_exact.add(unit_keys.len() as f64);
        } else if w_eq_c {
            for &(_, c) in &cov_vals {
                if c > 0.0 {
                    w_total_exact.add(ldexp_f64(c, -w_exp));
                }
            }
        } else {
            for &(_, w, _) in &weighted_vals {
                if w > 0.0 {
                    w_total_exact.add(ldexp_f64(w, -w_exp));
                }
            }
        }
        w_total_exact.compress();
    }
    let pcts = opts.percentiles.as_slice();
    let mut quantiles = vec![0.0; pcts.len() + 1];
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
    let targets: Vec<(ExactSum, f64, usize)> = if has_pos_weight {
        pct_queries
            .into_iter()
            .map(|(p, i)| {
                let t = w_total_exact.scale(p);
                let approx = t.to_f64();
                (t, approx, i)
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut queries = targets.into_iter().peekable();
    let mut cum_exact = ExactSum::default();
    let (mut first_v, mut prev_v) = (None, 0.0_f64);
    let set_thresh = if use_set_eps { PIXEL_SET_EPS } else { COV_EPS };
    let mut unique_count = 0usize;
    let (mut maj_val, mut maj_w) = (min_v, -1.0);
    let (mut min_val_freq, mut min_w) = (min_v, f64::INFINITY);
    let mut record_group =
        |k, set_cov: f64, group_has_mass: bool, add_mass: &mut dyn FnMut(&mut ExactSum)| {
            let v = P::Sample::sort_key_to_f64(k);
            if set_cov > 0.0 {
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
                    let cum_approx_before = cum_exact.to_f64();
                    while let Some((_, _, i)) = queries.next_if(|(target, target_approx, _)| {
                        cmp_target_vs_cum(target, *target_approx, &cum_exact, cum_approx_before)
                            != std::cmp::Ordering::Greater
                    }) {
                        quantiles[i] = prev_v.midpoint(v);
                    }
                }
                add_mass(&mut cum_exact);
                let cum_approx_after = cum_exact.to_f64();
                while let Some((_, _, i)) = queries.next_if(|(target, target_approx, _)| {
                    cmp_target_vs_cum(target, *target_approx, &cum_exact, cum_approx_after)
                        == std::cmp::Ordering::Less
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
                        cum.add(ldexp_f64(c, -w_exp));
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
                        cum.add(ldexp_f64(w, -w_exp));
                    }
                }
            });
        }
    }
    for (_, _, i) in queries {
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

    let count_out = snap_count(count_cov);
    let (histogram, categories) = if is_categorical {
        // T2 + T4: categorical histogram and `categories` always report exact coverage counts
        // summing to `count` (preserving float keys on float rasters), and `category_areas`
        // reports per-class ground area in m² (summing to `area`) for polygons.
        let mut cats: Vec<CategoryStat> = Vec::new();
        let mut push_cat = |val: f64, cov_c: f64, area_c: f64| {
            cats.push(CategoryStat {
                value: val,
                count: snap_count(cov_c),
                area_m2: (geom_kind == GeomKind::Polygon).then_some(area_c),
            });
        };
        if let Some(requested) = opts.categories() {
            for &c_val in requested {
                let key = OrderedF64::new(c_val);
                let (cov_c, area_c) = cat_map.get(&key).copied().unwrap_or((0.0, 0.0));
                push_cat(key.0, cov_c, area_c);
            }
        } else {
            for (key, (cov_c, area_c)) in cat_map {
                push_cat(key.0, cov_c, area_c);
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
        let edges = opts.hist_edges(Some((min_v, max_v)), dtype);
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
        min: Some(StatScalar::F64(min_v)),
        max: Some(StatScalar::F64(max_v)),
        mean: has_pos_weight.then_some(mean),
        count: StatCount::Float(count_out),
        sum: sum_cov,
        std: has_pos_weight.then_some(std),
        median: has_pos_weight.then_some(StatScalar::F64(quantiles[0])),
        majority: Some(StatScalar::F64(maj_val)),
        minority: Some(StatScalar::F64(min_val_freq)),
        unique: Some(StatCount::Float(unique_count as f64)),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels_out),
        valid_pixels: StatCount::Float(valid_pixels as f64),
        percentiles: pcts
            .iter()
            .zip(&quantiles[1..])
            .map(|(&p, &v)| (p, has_pos_weight.then_some(StatScalar::F64(v))))
            .collect(),
        histogram,
        categories,
        measure: measure(geom_kind, area_valid_m2, length_valid_m),
        residual_pixel_set: !use_set_eps,
    }
}

/// Snap near-integer coverage totals while preserving positive subpixel counts.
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
        let vp = if total_touched > 0 {
            ((valid_pixels as f64 / total_touched as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        (vp, masked_pixels as f64)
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
            if !(value.is_finite() && value >= 0.0) {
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
    let bits = x.abs().to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        f64::MIN_POSITIVE
    } else if exp >= 0x7fe {
        f64::from_bits(0x7fe0_0000_0000_0000)
    } else {
        let ceil_exp = exp + i32::from((bits & 0x000f_ffff_ffff_ffff) != 0);
        f64::from_bits((ceil_exp as u64) << 52)
    }
}

/// Every statistic of one membership set: a cell either contributes to all of them or to none.
#[derive(Debug, Clone, Default)]
struct SetAcc {
    valid: usize,
    masked: usize,
    count_cov: f64,
    sum_cov: f64,
    area_m2: f64,
    length_m: f64,
    /// Power-of-two weight normalization scale (`0.0` until the first positive-weight sample).
    w_scale: f64,
    /// Normalized sum of `w_i / w_scale` over positive-weight samples.
    w_total: f64,
    /// First positive-weight sample (re-centering anchor).
    w_anchor: Option<f64>,
    /// Power-of-two value normalization scale (`0.0` while all positive-weight samples equal
    /// `w_anchor`).
    v_scale: f64,
    /// Weighted mean of `(v_i - anchor) / v_scale`.
    w_mean: f64,
    /// Weighted sum of `(w_i / w_scale) * ((v_i - anchor) / v_scale - w_mean)^2`.
    w_m2: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl SetAcc {
    #[inline(always)]
    fn push(&mut self, v: f64, w: CellWeight) {
        self.valid += 1;
        self.count_cov += w.cov;
        self.sum_cov += w.cov * v;
        self.area_m2 += w.area_m2;
        self.length_m += w.length_m;
        self.min = Some(self.min.map_or(v, |m| m.min(v)));
        self.max = Some(self.max.map_or(v, |m| m.max(v)));
        if w.weight > 0.0 {
            self.push_weighted_moment(v, w.weight);
        }
    }

    #[inline(always)]
    fn push_weighted_moment(&mut self, v: f64, weight: f64) {
        if self.w_scale == 0.0 {
            self.w_scale = normal_pow2_scale(weight);
        } else if weight > self.w_scale || self.w_total > 1e100 {
            let new_scale = normal_pow2_scale(weight.max(self.w_scale * 2.0));
            if new_scale > self.w_scale {
                let r = self.w_scale / new_scale;
                self.w_total *= r;
                self.w_m2 *= r;
                self.w_scale = new_scale;
            }
        }
        let wn = weight / self.w_scale;

        let anchor = *self.w_anchor.get_or_insert(v);
        if v == anchor && self.v_scale == 0.0 {
            self.w_total += wn;
            return;
        }

        let raw_diff = v - anchor;
        let mag = if raw_diff.is_finite() {
            raw_diff.abs()
        } else {
            f64::MAX
        };
        if mag > self.v_scale {
            let new_scale = normal_pow2_scale(mag);
            if self.v_scale > 0.0 && new_scale > self.v_scale {
                let r = self.v_scale / new_scale;
                self.w_mean *= r;
                // Multiply sequentially so `r * r` cannot underflow prematurely when `r < 1e-154`.
                self.w_m2 = (self.w_m2 * r) * r;
            }
            self.v_scale = new_scale;
        }

        let u = if raw_diff.is_finite() {
            raw_diff / self.v_scale
        } else {
            (v / self.v_scale) - (anchor / self.v_scale)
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
/// Cells pushed with `in_pixel_set` (coverage above the pixel-set threshold) form the result;
/// when there are none, the result falls back to all pushed cells and says so in
/// [`BandStats::residual_pixel_set`]. Within the chosen set, `min`, `max`, `count`, `sum`, the
/// weighted moments and the measures all cover the same cells, so `mean` always lies in
/// `[min, max]`.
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
    strict: SetAcc,
    all: SetAcc,
}

impl StreamingZonalAcc {
    /// Empty accumulator for a zone of `kind`.
    #[inline]
    pub fn new(kind: GeomKind) -> Self {
        Self {
            kind,
            strict: SetAcc::default(),
            all: SetAcc::default(),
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
        self.strict = SetAcc::default();
        self.all = SetAcc::default();
    }

    /// Record masked (nodata / non-finite) cells: `all` over the whole window, `in_set` of them
    /// in the pixel set.
    #[inline]
    pub fn push_masked(&mut self, all: usize, in_set: usize) {
        self.all.masked += all;
        self.strict.masked += in_set;
    }

    /// Push one cell value with its weights. A non-finite `v` counts as masked. Fails (without
    /// recording anything) when a weight is negative or non-finite.
    #[inline]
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
    #[inline]
    pub fn push_valid(&mut self, v: f64, w: ValidCellWeight, in_pixel_set: bool) {
        if !v.is_finite() {
            self.push_masked(1, usize::from(in_pixel_set));
            return;
        }
        self.all.push(v, w.0);
        if in_pixel_set {
            self.strict.push(v, w.0);
        }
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
            if w.0.cov <= COV_EPS {
                continue;
            }
            self.push_valid_coverage(val.to_f64(), w);
        }
        Ok(())
    }

    /// The statistics so far. `total_geom_area_px` is the zone's full polygon area in squared
    /// pixels, for `masked_pixels` / `valid_percent` (exact unrounded `f64`). Histogram, quantiles
    /// and distinct-value statistics are not tracked and stay empty.
    pub fn finish(&self, total_geom_area_px: Option<f64>) -> BandStats {
        let residual = self.strict.valid == 0;
        let set = if residual { &self.all } else { &self.strict };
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
            residual_pixel_set: residual && set.valid > 0,
        };
        if set.valid == 0 {
            stats.masked_pixels = StatCount::Float(
                total_geom_area_px
                    .filter(|&a| a > COV_EPS)
                    .unwrap_or(set.masked as f64),
            );
            return stats;
        }
        let (valid_percent, masked_out) = weighted_valid_percent_and_masked(
            set.count_cov,
            set.valid,
            set.masked,
            total_geom_area_px,
        );
        stats.min = set.min.map(StatScalar::F64);
        stats.max = set.max.map(StatScalar::F64);
        if set.w_total > 0.0 {
            let anchor = set.w_anchor.unwrap_or(0.0);
            let mean = if set.v_scale == 0.0 {
                anchor
            } else {
                set.v_scale.mul_add(set.w_mean, anchor)
            };
            let std = set.v_scale * (set.w_m2 / set.w_total).max(0.0).sqrt();
            stats.mean = Some(mean);
            stats.std = Some(std);
        }
        stats.count = StatCount::Float(snap_count(set.count_cov));
        stats.sum = set.sum_cov;
        stats.valid_percent = valid_percent;
        stats.masked_pixels = StatCount::Float(masked_out);
        stats.valid_pixels = StatCount::Float(set.valid as f64);
        stats.measure = measure(self.kind, set.area_m2, set.length_m);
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
/// let stats = zonal_stats_band(&grid, &mask, &band, &StatsOptions::default(), None).unwrap();
/// assert_eq!(stats.count.as_f64(), 4.0);
/// ```
pub fn zonal_stats_band<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    pixels: &[T],
    opts: &StatsOptions,
    crs: Option<CrsMapping<'_>>,
) -> Result<BandStats> {
    let mut results = zonal_stats(grid, mask, &[pixels], opts, crs)?;
    Ok(results.remove(0))
}

/// Exact zonal statistics of `bands` (each a row-major `width * height` slice covering `grid`)
/// inside `mask`, returned in band order.
///
/// Without a [`CrsMapping`] the mask is taken to be in the grid's coordinates: on a geographic
/// grid, ground areas are exact WGS84 authalic cell areas and line lengths geodesic; on a planar
/// grid, grid units are treated as metres of an equal-area plane. With a mapping, the mask is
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
/// let stats = zonal_stats(&grid, &mask, &[&band], &StatsOptions::default(), None).unwrap();
/// assert_eq!(stats[0].count.as_f64(), 4.0);
/// ```
pub fn zonal_stats<T: Sample>(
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
/// use exactcover::{BandData, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_band_stats};
/// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mask = PolygonMask::from_geometry(&square).unwrap();
/// let re = [3.0_f32; 16];
/// let im = [4.0_f32; 16];
/// let band = BandData::complex_f32_planar(&re[..], &im[..]);
/// let stats = zonal_band_stats(&grid, &mask, &[band], &StatsOptions::default(), None).unwrap();
/// assert_eq!(stats[0].mean, Some(5.0));
/// ```
pub fn zonal_band_stats(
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
            .map(|band| weighted_band_stats_in_window(band, full.width, win, cov, weights, opts))
            .collect()
    })
}

#[cfg(test)]
mod tests;
