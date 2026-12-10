//! Coverage- and area-weighted zonal statistics ([`weighted_stats`], [`zonal_stats`]) and the
//! streaming accumulator ([`StreamingZonalAcc`]).

use crate::band_stats::{
    BandStats, CategoryStat, GeomMeasure, Histogram, Sample, StatCount, StatScalar, StatsOptions,
    Weighting,
};
use crate::coverage::{
    AreaModel, COV_EPS, CellAreas, Coverage, CoveredAreas, PIXEL_SET_EPS, snap_near_int,
};
use crate::error::{Error, Result};
use crate::grid::Grid;
use crate::histogram::{HistDtype, sorted_bin_ranges};
use crate::polygon::{GeomKind, PolygonMask};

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
    opts.histogram.validate()?;
    let w = cov.window();
    let n = cov.as_slice().len();
    if pixels.len() != n {
        return Err(Error::LengthMismatch {
            what: "pixels",
            expected: n,
            actual: pixels.len(),
        });
    }
    let geom = match weights {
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
            Geom::Line {
                line_len_m: length_m,
            }
        }
        ZonalWeights::Point => Geom::Point,
    };
    Ok(weighted_stats_inner(
        pixels,
        cov.as_slice(),
        (w.width, w.height),
        geom,
        opts,
    ))
}

fn weighted_stats_inner<T: Sample>(
    pixels: &[T],
    cov: &[f64],
    (win_w, win_h): (usize, usize),
    geom: Geom<'_>,
    opts: &StatsOptions,
) -> BandStats {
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
    let is_categorical = opts.histogram.is_categorical();

    let mut valid_pixels = 0usize;
    let mut masked_pixels = 0usize;
    let mut valid_pixels_all = 0usize;
    let mut masked_pixels_all = 0usize;
    let mut count_cov = 0.0_f64;
    let mut sum_cov = 0.0_f64;
    let mut area_valid_m2 = 0.0_f64;
    let mut length_valid_m = 0.0_f64;
    let mut w_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let (mut weight_min, mut weight_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v_all = f64::INFINITY;
    let mut max_v_all = f64::NEG_INFINITY;

    // Compact value storage sized to the exact number of covered pixels (`cov > COV_EPS`),
    // avoiding huge transient over-allocation on sparse lines/points spanning large windows.
    let est_cap = cov.iter().filter(|&&c| c > COV_EPS).count();
    let mut unit_keys: Vec<T::SortKey> = if w_eq_c {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };
    let mut cov_vals: Vec<(T::SortKey, f64)> = Vec::new();
    let mut weighted_vals: Vec<(T::SortKey, f64, f64)> = if !w_eq_c {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };
    let mut all_unit = w_eq_c;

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
        for i in 0..total {
            let c = cov[i];
            if c <= COV_EPS {
                continue;
            }
            let in_pixel_set = c > PIXEL_SET_EPS;
            let vs = pixels[i];
            let vf = vs.to_f64();
            if !vf.is_finite() {
                masked_pixels_all += 1;
                masked_pixels += usize::from(in_pixel_set);
                continue;
            }
            let key_k = vs.to_sort_key();
            let cell_area_m2 = match geom {
                Geom::Polygon { areas, .. } if const_poly_area.is_none() => {
                    let dy = i / win_w;
                    let dx = i - dy * win_w;
                    let covered_area = areas.covered(dx, dy, c);
                    area_valid_m2 += covered_area;
                    covered_area
                }
                Geom::Line { line_len_m } => {
                    length_valid_m += line_len_m[i];
                    0.0
                }
                _ => const_poly_area.map_or(0.0, |area| c * area),
            };
            record_valid(vf, c, in_pixel_set, cell_area_m2);
            if all_unit {
                if c == 1.0 {
                    unit_keys.push(key_k);
                } else {
                    all_unit = false;
                    cov_vals.reserve(est_cap.max(unit_keys.len() + 1));
                    for &uk in &unit_keys {
                        cov_vals.push((uk, 1.0));
                    }
                    unit_keys.clear();
                    unit_keys.shrink_to_fit();
                    cov_vals.push((key_k, c));
                }
            } else {
                cov_vals.push((key_k, c));
            }
        }
        w_total = count_cov;
        w_sum = sum_cov;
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
                let vs = pixels[i];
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
                w_total += w;
                w_sum += w * vf;
                if w > 0.0 {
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
        let dtype = opts.histogram.dtype().unwrap_or(HistDtype::Float64);
        let mut bs = BandStats::empty(StatCount::Float(masked_out), opts, dtype);
        bs.measure = measure(geom_kind, 0.0, 0.0);
        return bs;
    }

    // Center before scaling so even offsets smaller than an ulp of the output
    // mean retain their variance. Zero keeps opposite extremes in range.
    let approx_mean = w_sum / w_total;
    let mut origin = if approx_mean.is_finite() {
        approx_mean
    } else {
        weight_min.midpoint(weight_max)
    };
    if !(weight_min - origin).is_finite() || !(weight_max - origin).is_finite() {
        origin = 0.0;
    }
    let scale = (weight_max - origin).abs().max((weight_min - origin).abs());
    fn moments(
        samples: impl Iterator<Item = (f64, f64)> + Clone,
        origin: f64,
        scale: f64,
        weight: f64,
    ) -> (f64, f64) {
        if scale == 0.0 || weight == 0.0 {
            return (origin, 0.0);
        }
        let offsets = samples
            .filter(|&(_, w)| w > 0.0)
            .map(|(v, w)| ((v - origin) / scale, w));
        let center = offsets.clone().map(|(d, w)| w * d).sum::<f64>() / weight;
        let var = offsets
            .map(|(d, w)| (w / weight) * (d - center).powi(2))
            .sum::<f64>();
        (scale.mul_add(center, origin), scale * var.sqrt())
    }
    let (mean, std) = if all_unit {
        moments(
            unit_keys.iter().map(|&k| (T::sort_key_to_f64(k), 1.0)),
            origin,
            scale,
            w_total,
        )
    } else if w_eq_c {
        moments(
            cov_vals.iter().map(|&(k, c)| (T::sort_key_to_f64(k), c)),
            origin,
            scale,
            w_total,
        )
    } else {
        moments(
            weighted_vals
                .iter()
                .map(|&(k, w, _)| (T::sort_key_to_f64(k), w)),
            origin,
            scale,
            w_total,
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
        T::sort_keys(&mut unit_keys);
    } else if w_eq_c {
        T::sort_cov_vals(&mut cov_vals);
    } else {
        T::sort_weighted_vals(&mut weighted_vals);
    }

    // Answer all weighted empirical-CDF queries on the same pass that counts distinct values.
    // A run of equal values keeps a flat plateau (exact jump boundaries take the midpoint),
    // invariant to splitting a weight across identical samples.
    let pcts = if opts.percentiles.is_empty() {
        &[2.0, 98.0]
    } else {
        opts.percentiles.as_slice()
    };
    let mut targets: Vec<_> = std::iter::once(&50.0)
        .chain(pcts)
        .enumerate()
        .map(|(i, &p)| ((p / 100.0).clamp(0.0, 1.0) * w_total, i))
        .collect();
    targets.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut quantiles = vec![0.0; targets.len()];
    let mut queries = targets.into_iter().peekable();
    let (mut cum, mut prev_v) = (0.0_f64, 0.0_f64);
    let set_thresh = if use_set_eps { PIXEL_SET_EPS } else { COV_EPS };
    let mut unique_count = 0usize;
    let (mut maj_val, mut maj_w) = (min_v, -1.0);
    let (mut min_val_freq, mut min_w) = (min_v, f64::INFINITY);
    let mut record_group = |k, mass: f64, set_cov: f64| {
        let v = T::sort_key_to_f64(k);
        if set_cov > 0.0 {
            unique_count += 1;
            if set_cov > maj_w {
                (maj_val, maj_w) = (v, set_cov);
            }
            if set_cov < min_w {
                (min_val_freq, min_w) = (v, set_cov);
            }
        }
        if mass > 0.0 {
            while let Some((_, i)) = queries.next_if(|&(target, _)| target <= cum) {
                quantiles[i] = if cum == 0.0 { v } else { prev_v.midpoint(v) };
            }
            cum += mass;
            while let Some((_, i)) = queries.next_if(|&(target, _)| target < cum) {
                quantiles[i] = v;
            }
            prev_v = v;
        }
    };
    if all_unit {
        for group in unit_keys.chunk_by(|a, b| a == b) {
            record_group(group[0], group.len() as f64, group.len() as f64);
        }
    } else if w_eq_c {
        for group in cov_vals.chunk_by(|a, b| a.0 == b.0) {
            let mass = group.iter().map(|e| e.1).sum();
            let set_cov = group.iter().map(|e| e.1).filter(|&c| c > set_thresh).sum();
            record_group(group[0].0, mass, set_cov);
        }
    } else {
        for group in weighted_vals.chunk_by(|a, b| a.0 == b.0) {
            let mass = group.iter().map(|e| e.1).sum();
            let set_cov = group.iter().map(|e| e.2).filter(|&c| c > set_thresh).sum();
            record_group(group[0].0, mass, set_cov);
        }
    }
    for (_, i) in queries {
        quantiles[i] = prev_v;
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
        if let Some(requested) = opts.histogram.categories() {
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
        let dtype = opts.histogram.dtype().or(T::HIST_DTYPE).unwrap_or_else(|| {
            if all_unit {
                HistDtype::infer(unit_keys.iter().map(|&k| T::sort_key_to_f64(k) as f32))
            } else if w_eq_c {
                HistDtype::infer(cov_vals.iter().map(|&(k, _)| T::sort_key_to_f64(k) as f32))
            } else {
                HistDtype::infer(
                    weighted_vals
                        .iter()
                        .map(|&(k, _, _)| T::sort_key_to_f64(k) as f32),
                )
            }
        });
        let edges = opts.histogram.edges(Some((min_v, max_v)), dtype);
        let histogram = edges.map(|edges| {
            let value = |k: T::SortKey| T::sort_key_to_f64(k);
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
        mean: (w_total > 0.0).then_some(mean),
        count: StatCount::Float(count_out),
        sum: sum_cov,
        std: (w_total > 0.0).then_some(std),
        median: (w_total > 0.0).then_some(StatScalar::F64(quantiles[0])),
        majority: Some(StatScalar::F64(maj_val)),
        minority: Some(StatScalar::F64(min_val_freq)),
        unique: Some(StatCount::Float(unique_count as f64)),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels_out),
        valid_pixels: StatCount::Float(valid_pixels as f64),
        percentiles: pcts
            .iter()
            .zip(&quantiles[1..])
            .map(|(&p, &v)| (p, (w_total > 0.0).then_some(StatScalar::F64(v))))
            .collect(),
        histogram,
        categories,
        measure: measure(geom_kind, area_valid_m2, length_valid_m),
        residual_pixel_set: !use_set_eps,
    }
}

/// Snap near-integer coverage totals while preserving positive subpixel counts.
#[inline]
pub(crate) fn snap_count(c: f64) -> f64 {
    if c < 0.5 { c } else { snap_near_int(c) }
}

/// Polygon-relative `(valid_percent, masked_pixels)`. Snaps floating-point coverage sum drift
/// (`<= 1e-6 * poly_area`) to `(100.0, 0.0)` when no pixels were masked.
pub(crate) fn weighted_valid_percent_and_masked(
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
    pub const fn new(cov: f64, weight: f64) -> Self {
        Self {
            cov,
            weight,
            area_m2: 0.0,
            length_m: 0.0,
        }
    }

    /// Builder: set the covered ground area.
    #[must_use]
    pub const fn with_area_m2(mut self, area_m2: f64) -> Self {
        self.area_m2 = area_m2;
        self
    }

    /// Builder: set the physical line length.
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

/// Every statistic of one membership set: a cell either contributes to all of them or to none.
#[derive(Debug, Clone, Default)]
struct SetAcc {
    valid: usize,
    masked: usize,
    count_cov: f64,
    sum_cov: f64,
    area_m2: f64,
    length_m: f64,
    w_total: f64,
    w_anchor: Option<f64>,
    w_mean: f64,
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
            let anchor = *self.w_anchor.get_or_insert(v);
            let u = v - anchor;
            let new_w = self.w_total + w.weight;
            let delta = u - self.w_mean;
            self.w_mean += (w.weight / new_w) * delta;
            self.w_m2 += w.weight * delta * (u - self.w_mean);
            self.w_total = new_w;
        }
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
        w.validate()?;
        if !v.is_finite() {
            self.push_masked(1, usize::from(in_pixel_set));
            return Ok(());
        }
        self.all.push(v, w);
        if in_pixel_set {
            self.strict.push(v, w);
        }
        Ok(())
    }

    /// The statistics so far. `total_geom_area_px` is the zone's full polygon area in squared
    /// pixels, for `masked_pixels` / `valid_percent`. Histogram, quantiles and distinct-value
    /// statistics are not tracked and stay empty.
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
        if set.valid == 0 || set.w_total <= 0.0 {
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
        stats.mean = Some(set.w_anchor.unwrap_or(0.0) + set.w_mean);
        stats.count = StatCount::Float(snap_count(set.count_cov));
        stats.sum = set.sum_cov;
        stats.std = Some((set.w_m2 / set.w_total).max(0.0).sqrt());
        stats.valid_percent = valid_percent;
        stats.masked_pixels = StatCount::Float(masked_out);
        stats.valid_pixels = StatCount::Float(set.valid as f64);
        stats.measure = measure(self.kind, set.area_m2, set.length_m);
        stats
    }
}

/// One band of a [`zonal_stats`] request: a row-major plane covering the whole grid.
#[derive(Debug, Clone, Copy)]
pub struct Band<'a, T> {
    /// Caller's name for the band (for bookkeeping; results come back in band order).
    pub name: &'a str,
    /// Row-major samples, `width * height` of the grid; non-finite values are masked.
    pub data: &'a [T],
}

/// Coordinate mappings between a zone mask's WGS84 `(lon, lat)` and a projected grid.
#[derive(Clone, Copy)]
pub struct CrsMapping<'a> {
    /// Mask `(lon, lat)` to grid coordinates; `None` marks an unmappable vertex.
    pub lonlat_to_grid: &'a dyn Fn(f64, f64) -> Option<(f64, f64)>,
    /// Grid coordinates to `(lon, lat)` degrees, for ground area and geodesic length.
    pub grid_to_lonlat: &'a dyn Fn(f64, f64) -> (f64, f64),
}

impl std::fmt::Debug for CrsMapping<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrsMapping").finish_non_exhaustive()
    }
}

/// Exact zonal statistics of `bands` (each covering the whole `grid`) inside `mask`.
///
/// Without a [`CrsMapping`] the mask is taken to be in the grid's coordinates: on a geographic
/// grid, ground areas are exact WGS84 authalic cell areas and line lengths geodesic; on a planar
/// grid, grid units are treated as metres of an equal-area plane. With a mapping, the mask is
/// projected through `lonlat_to_grid` (densifying curved edges) and areas and lengths are
/// measured on the ellipsoid through `grid_to_lonlat`.
///
/// ```
/// use exactcover::{Band, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats};
/// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
/// let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
/// let mask = PolygonMask::from_geometry(&square).unwrap();
/// let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
/// let stats = zonal_stats(
///     &grid, &mask, &[Band { name: "b1", data: &band }], &StatsOptions::default(), None,
/// ).unwrap();
/// assert_eq!(stats[0].count.as_f64(), 4.0);
/// ```
pub fn zonal_stats<T: Sample>(
    grid: &Grid,
    mask: &PolygonMask,
    bands: &[Band<'_, T>],
    opts: &StatsOptions,
    crs: Option<CrsMapping<'_>>,
) -> Result<Vec<BandStats>> {
    opts.histogram.validate()?;
    let full = grid.window();
    let n = full.cells().ok_or(Error::WindowTooLarge {
        width: full.width,
        height: full.height,
        max_cells: usize::MAX,
    })?;
    for band in bands {
        if band.data.len() != n {
            return Err(Error::LengthMismatch {
                what: "band",
                expected: n,
                actual: band.data.len(),
            });
        }
    }
    let projected = match crs {
        Some(m) => mask.project_with(grid, m.lonlat_to_grid)?,
        None => mask.project(grid)?,
    };
    let mut cov = projected.polygon_coverage_in(full, Coverage::DEFAULT_MAX_CELLS)?;
    let t = grid.affine();
    let to_lonlat = crs.map(|m| m.grid_to_lonlat);
    let covered;
    let cells;
    let line_len_m;
    let weights = match projected.kind() {
        Some(GeomKind::Polygon) => {
            let planar = to_lonlat.is_none() && !grid.is_geographic();
            cells = match to_lonlat {
                Some(f) => CellAreas::from_mapping(grid, full, f),
                None if planar => CellAreas::equal_area(grid, 1.0)?,
                None => CellAreas::geographic(grid, full),
            };
            let px_to_lonlat = |x: f64, y: f64| {
                let (gx, gy) = t.forward(x, y);
                to_lonlat.map_or((gx, gy), |f| f(gx, gy))
            };
            covered = projected.covered_values(&cells, &cov, false, !planar, &px_to_lonlat)?;
            let total_area_px = Some(projected.union_area_px(Some(&cov)));
            let areas = match &covered {
                Some(values) => AreaLookup::Covered(values, full.width),
                None => AreaLookup::Cells(cells.model()),
            };
            Geom::Polygon {
                areas,
                total_area_px,
            }
        }
        Some(GeomKind::Line) => {
            line_len_m = projected.line_lengths_in(full, to_lonlat)?;
            Geom::Line {
                line_len_m: &line_len_m,
            }
        }
        Some(GeomKind::Point) | None => Geom::Point,
    };
    projected.add_lines_and_points(&mut cov);
    Ok(bands
        .iter()
        .map(|band| {
            weighted_stats_inner(
                band.data,
                cov.as_slice(),
                (full.width, full.height),
                weights,
                opts,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests;
