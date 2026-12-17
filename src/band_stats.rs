//! Per-band statistics: typed results ([`BandStats`]), request options ([`StatsOptions`]), the
//! dense / tile accumulator ([`BandStatsAcc`]) and the sealed sample trait ([`Sample`]).

use std::num::NonZeroUsize;

use crate::band_data::{
    BandData, SampleType, complex_mag_f32, complex_mag_f32_as_f64, complex_mag_f64,
};
use crate::coverage::ldexp_f64;
use crate::error::{Error, Result};
use crate::histogram::{AscendingBins, HistDtype, bin_of, sorted_bin_ranges};

// ---------------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------------

/// What zonal statistics weight each cell's value by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Weighting {
    /// Weight by the cell's coverage fraction (or clipped pixel length / point count).
    Coverage,
    /// Weight by covered ground area (polygons) or physical length (lines).
    #[default]
    Area,
}

/// Which histogram to build.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum HistogramSpec {
    /// `count` equal-width bins (clamped to `1..=1000`) between `range`, or the data's own
    /// minimum and maximum, with edges worked in `dtype` (see [`crate::histogram::bin_edges`]);
    /// `None` takes the type from the band's sample type.
    Bins {
        /// Number of bins.
        count: usize,
        /// Lower and upper limits; defaults to the observed range.
        range: Option<(f64, f64)>,
        /// Precision numpy would build the edges in.
        dtype: Option<HistDtype>,
    },
    /// Explicit bin edges: at least two finite, non-decreasing values.
    Edges(Vec<f64>),
    /// Count each distinct value. `categories` restricts the output to these values, in this
    /// order; `None` (or an empty list) reports every observed value in ascending order.
    Categorical {
        /// Values to report, including repeats and zero-count bins. For Float32 bands and
        /// scaled values stored in the Float32 accumulator,
        /// finite in-range labels are rounded to Float32 before matching and reporting.
        /// Out-of-range labels and NaN never match. Use `StatScalar::I64` or
        /// `StatScalar::U64` for exact integer filters. Floating labels match
        /// integer bands only when equal to the stored integer.
        categories: Option<Vec<StatScalar>>,
    },
}

impl Default for HistogramSpec {
    fn default() -> Self {
        Self::Bins {
            count: 10,
            range: None,
            dtype: None,
        }
    }
}

impl HistogramSpec {
    /// `count` equal-width bins over the observed range.
    pub fn bins(count: usize) -> Self {
        Self::Bins {
            count,
            range: None,
            dtype: None,
        }
    }

    pub(crate) fn is_categorical(&self) -> bool {
        matches!(self, Self::Categorical { .. })
    }

    /// The requested categories, when a non-empty filter was given.
    pub(crate) fn categories(&self) -> Option<&[StatScalar]> {
        match self {
            Self::Categorical {
                categories: Some(c),
            } if !c.is_empty() => Some(c),
            _ => None,
        }
    }

    pub(crate) fn dtype(&self) -> Option<HistDtype> {
        match self {
            Self::Bins { dtype, .. } => *dtype,
            _ => None,
        }
    }

    /// Validate the request without data: explicit edges and ranges must be usable.
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::Edges(e)
                if e.len() < 2
                    || !e.iter().all(|v| v.is_finite())
                    || e.windows(2).any(|w| w[0] > w[1]) =>
            {
                return Err(Error::invalid(
                    "histogram edges need at least two finite, non-decreasing values",
                ));
            }
            Self::Bins {
                range: Some((lo, hi)),
                ..
            } if !(lo.is_finite() && hi.is_finite() && lo <= hi) => {
                return Err(Error::invalid(format!(
                    "histogram range ({lo}, {hi}) must be finite with lower <= upper"
                )));
            }
            _ => {}
        }
        Ok(())
    }

    /// numpy's bin edges for data spanning `min_max`; `None` when the requested equal-width bins
    /// cannot be represented at `dtype` (or the spec is categorical).
    pub(crate) fn edges(&self, min_max: Option<(f64, f64)>, dtype: HistDtype) -> Option<Vec<f64>> {
        match self {
            Self::Edges(e) => Some(e.clone()),
            Self::Bins { count, range, .. } => {
                crate::histogram::bin_edges((*count).clamp(1, 1000), None, *range, min_max, dtype)
                    .ok()
            }
            Self::Categorical { .. } => None,
        }
    }
}

/// Statistics request options.
///
/// [`StatsOptions::default`] is minimal: area weighting, no percentiles and no histogram, so
/// every call computes the core moments (`min`, `max`, `mean`, `std`, `sum`, `count`, `median`,
/// `majority`, `minority`, `unique`) and nothing else. Opt into extras with the `with_*`
/// builders, or start from [`StatsOptions::rio_tiler`] for rio-tiler's
/// `get_array_statistics` defaults (percentiles 2 and 98, ten equal-width bins).
///
/// ```
/// use exactcover::{HistogramSpec, StatsOptions};
/// let minimal = StatsOptions::default();
/// assert!(minimal.percentiles.is_empty() && minimal.histogram.is_none());
///
/// let full = StatsOptions::default()
///     .with_percentiles([5.0, 95.0])
///     .with_histogram(HistogramSpec::bins(20));
/// assert_eq!(full.histogram, Some(HistogramSpec::bins(20)));
/// assert_eq!(StatsOptions::rio_tiler().percentiles, vec![2.0, 98.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StatsOptions {
    /// Requested percentiles on the `0.0..=100.0` scale (default: none).
    pub percentiles: Vec<f64>,
    /// Histogram to build (default: `None`, no histogram).
    pub histogram: Option<HistogramSpec>,
    /// Zonal weighting (ignored by unweighted dense statistics).
    pub weighting: Weighting,
    /// Zonal statistics only: cap, in cells, on the coverage window rasterized for the mask
    /// (its footprint clamped to the grid, never the whole grid). Larger footprints fail with
    /// [`Error::WindowTooLarge`]. Default [`crate::Coverage::DEFAULT_MAX_CELLS`].
    pub max_cells: usize,
}

impl Default for StatsOptions {
    fn default() -> Self {
        Self {
            percentiles: Vec::new(),
            histogram: None,
            weighting: Weighting::Area,
            max_cells: crate::Coverage::DEFAULT_MAX_CELLS,
        }
    }
}

impl StatsOptions {
    /// Same as [`StatsOptions::default`]: no percentiles, no histogram, area weighting.
    pub fn new() -> Self {
        Self::default()
    }

    /// rio-tiler's `get_array_statistics` defaults: percentiles 2 and 98 and ten equal-width
    /// histogram bins over the observed range (area weighting for zonal statistics).
    pub fn rio_tiler() -> Self {
        Self::default()
            .with_percentiles([2.0, 98.0])
            .with_histogram(HistogramSpec::default())
    }

    /// Builder: set the requested percentiles.
    #[must_use]
    pub fn with_percentiles(mut self, percentiles: impl Into<Vec<f64>>) -> Self {
        self.percentiles = percentiles.into();
        self
    }

    /// Builder: request a histogram.
    #[must_use]
    pub fn with_histogram(mut self, histogram: HistogramSpec) -> Self {
        self.histogram = Some(histogram);
        self
    }

    /// Builder: set the zonal weighting.
    #[must_use]
    pub fn with_weighting(mut self, weighting: Weighting) -> Self {
        self.weighting = weighting;
        self
    }

    /// Builder: set the zonal coverage-window cap ([`Self::max_cells`]).
    #[must_use]
    pub fn with_max_cells(mut self, max_cells: usize) -> Self {
        self.max_cells = max_cells;
        self
    }

    /// Validate the histogram request (if any) without data.
    pub(crate) fn validate(&self) -> Result<()> {
        self.histogram
            .as_ref()
            .map_or(Ok(()), HistogramSpec::validate)
    }

    /// Whether a categorical histogram was requested.
    pub(crate) fn is_categorical(&self) -> bool {
        self.histogram
            .as_ref()
            .is_some_and(HistogramSpec::is_categorical)
    }

    /// The requested categorical filter, if any.
    pub(crate) fn categories(&self) -> Option<&[StatScalar]> {
        self.histogram.as_ref().and_then(HistogramSpec::categories)
    }

    /// Match and report keys at sample precision, independently of numeric bin edge inference.
    pub(crate) fn with_category_precision(&self, float32: bool) -> std::borrow::Cow<'_, Self> {
        let mut opts = std::borrow::Cow::Borrowed(self);
        if float32
            && self.categories().is_some()
            && let Some(HistogramSpec::Categorical {
                categories: Some(keys),
            }) = &mut opts.to_mut().histogram
        {
            for key in keys {
                // Leave out-of-range labels unmatched even if a cast would round to f32::MAX.
                if let StatScalar::F64(label) = *key
                    && let Some(v) = finite_f32(label)
                {
                    *key = f64::from(v).into();
                }
            }
        }
        opts
    }

    /// The requested histogram edge precision, if any.
    pub(crate) fn hist_dtype(&self) -> Option<HistDtype> {
        self.histogram.as_ref().and_then(HistogramSpec::dtype)
    }

    /// Numeric histogram edges for data spanning `min_max`; `None` when no numeric histogram
    /// was requested (or it cannot be represented at `dtype`).
    pub(crate) fn hist_edges(
        &self,
        min_max: Option<(f64, f64)>,
        dtype: HistDtype,
    ) -> Option<Vec<f64>> {
        self.histogram.as_ref()?.edges(min_max, dtype)
    }
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// A statistic or category label. Unscaled 64-bit integer labels remain exact.
/// Keys order by variant, then value. Floating keys equate signed zeros and
/// otherwise use total order (including NaN payloads).
#[derive(Debug, Clone, Copy)]
pub enum StatScalar {
    /// Single-precision sample.
    F32(f32),
    /// Double-precision sample.
    F64(f64),
    /// Exact signed integer.
    I64(i64),
    /// Exact unsigned integer.
    U64(u64),
}

impl From<i64> for StatScalar {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}
impl From<u64> for StatScalar {
    fn from(v: u64) -> Self {
        Self::U64(v)
    }
}

impl PartialEq for StatScalar {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for StatScalar {}
impl PartialOrd for StatScalar {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for StatScalar {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}
impl std::hash::Hash for StatScalar {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state)
    }
}

impl StatScalar {
    fn key(self) -> (u8, u64) {
        match self {
            Self::F32(v) => (0, f32_to_sortable_u32(v).into()),
            Self::F64(v) => (1, f64_to_sortable_u64(v)),
            Self::I64(v) => (2, v.cast_unsigned() ^ (1 << 63)),
            Self::U64(v) => (3, v),
        }
    }
    pub(crate) fn category(self) -> Self {
        match self {
            Self::F32(v) => Self::F64(f64::from(v) + 0.0),
            Self::F64(v) => Self::F64(v + 0.0),
            _ => self,
        }
    }

    // Convert a requested label only if it is representable in the observed domain.
    pub(crate) fn for_band(self, sample: Self) -> Self {
        let label = self.category();
        let integer = match label {
            Self::I64(v) => i128::from(v),
            Self::U64(v) => i128::from(v),
            Self::F64(v) if matches!(sample, Self::I64(_) | Self::U64(_)) && v.fract() == 0.0 => {
                v as i128
            }
            _ => return label,
        };
        match sample {
            Self::I64(_) => i64::try_from(integer).map_or(label, Self::I64),
            Self::U64(_) => u64::try_from(integer).map_or(label, Self::U64),
            _ if (integer as f64) as i128 == integer => Self::F64(integer as f64),
            _ => label,
        }
    }

    /// The value as `f64`. Large integers can lose precision.
    #[inline]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::F32(v) => f64::from(v),
            Self::F64(v) => v,
            Self::I64(v) => v as f64,
            Self::U64(v) => v as f64,
        }
    }
}

impl PartialEq<f64> for StatScalar {
    #[inline]
    fn eq(&self, other: &f64) -> bool {
        match *self {
            Self::I64(_) | Self::U64(_) => Self::F64(*other).for_band(*self) == *self,
            _ => self.as_f64() == *other,
        }
    }
}

impl From<f32> for StatScalar {
    #[inline]
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl From<f64> for StatScalar {
    #[inline]
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

impl std::fmt::Display for StatScalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::F32(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::I64(v) => v.fmt(f),
            Self::U64(v) => v.fmt(f),
        }
    }
}

/// Count: an exact integer for unweighted statistics, a coverage sum for zonal statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StatCount {
    /// Exact count of pixels or distinct values.
    Int(usize),
    /// Fractional count for coverage-weighted statistics.
    Float(f64),
}

impl StatCount {
    /// The count as `f64`.
    #[inline]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Int(v) => v as f64,
            Self::Float(v) => v,
        }
    }
}

impl PartialEq<f64> for StatCount {
    #[inline]
    fn eq(&self, other: &f64) -> bool {
        self.as_f64() == *other
    }
}

impl std::fmt::Display for StatCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
        }
    }
}

/// Histogram of a band's valid values. Counts are exact integers when [`BandStats::count`] is
/// [`StatCount::Int`] and coverage sums otherwise.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Histogram {
    /// Counts per bin and the `counts.len() + 1` bin edges.
    Numeric {
        /// Count per bin.
        counts: Vec<f64>,
        /// Bin edges.
        edges: Vec<f64>,
    },
    /// `(value, count)` per category.
    Categorical(Vec<(StatScalar, f64)>),
}

/// One category of a categorical request.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CategoryStat {
    /// Category value.
    pub value: StatScalar,
    /// Count (pixels, or coverage sum for zonal statistics).
    pub count: f64,
    /// Covered ground area (m²) for polygon zones.
    pub area_m2: Option<f64>,
}

/// Physical measure of the zone that produced a [`BandStats`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum GeomMeasure {
    /// Not a zonal statistic.
    #[default]
    None,
    /// Polygon zone: covered ground area of the valid cells (m²).
    Polygon {
        /// Area in m², when known.
        area_m2: Option<f64>,
    },
    /// Line zone: physical length of the line over valid cells (m).
    Line {
        /// Length in metres.
        length_m: f64,
    },
    /// Point zone.
    Point,
}

/// Statistics of one band.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BandStats {
    /// Smallest valid value.
    pub min: Option<StatScalar>,
    /// Largest valid value.
    pub max: Option<StatScalar>,
    /// Mean of valid values (weighted for zonal statistics).
    pub mean: Option<f64>,
    /// Valid sample count or summed coverage.
    pub count: StatCount,
    /// Sum of valid values, coverage-weighted for zonal statistics.
    pub sum: f64,
    /// Population standard deviation.
    pub std: Option<f64>,
    /// Median valid value.
    pub median: Option<StatScalar>,
    /// Most frequent valid value.
    pub majority: Option<StatScalar>,
    /// Least frequent valid value.
    pub minority: Option<StatScalar>,
    /// Number of distinct valid values (`None` when the reducer does not track them).
    pub unique: Option<StatCount>,
    /// Percentage of valid pixels on the `0.0..=100.0` scale.
    ///
    /// Note: unweighted and step reducers ([`BandStatsAcc`], [`dense_stats`],
    /// [`weighted_step_stats`]) round this value to 2 decimal places for rio-tiler parity, whereas
    /// exact zonal reducers ([`crate::weighted_stats`], [`crate::zonal_stats`],
    /// [`crate::StreamingZonalAcc`]) preserve full `f64` precision.
    pub valid_percent: f64,
    /// Masked pixel count or equivalent coverage.
    pub masked_pixels: StatCount,
    /// Valid pixel count or equivalent coverage.
    pub valid_pixels: StatCount,
    /// Requested percentages paired with their values.
    pub percentiles: Vec<(f64, Option<StatScalar>)>,
    /// Histogram. `None` when the reducer does not build one, or the requested equal-width
    /// bins cannot be represented at the edge precision.
    pub histogram: Option<Histogram>,
    /// Per-category results for categorical requests.
    pub categories: Option<Vec<CategoryStat>>,
    /// Physical measure of the zone.
    pub measure: GeomMeasure,
    /// `true` when no cell's coverage exceeded the pixel-set threshold (`1e-6`), so pixel-set
    /// statistics (`min`, `max`, `valid_pixels`, ...) were taken over residual sub-threshold
    /// coverage instead.
    pub residual_pixel_set: bool,
}

impl BandStats {
    /// Value of the requested percentile `p` (on the `0.0..=100.0` scale), or `None` when `p`
    /// was not requested or has no value (e.g. no valid cells).
    ///
    /// ```
    /// use exactcover::{Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats_band};
    /// let grid = Grid::from_bbox([0.0, 0.0, 2.0, 2.0], 2, 2, GridKind::Planar).unwrap();
    /// let sq = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
    /// let mask = PolygonMask::from_geometry(&sq).unwrap();
    /// let opts = StatsOptions::default().with_percentiles(vec![50.0]);
    /// let st = zonal_stats_band(&grid, &mask, &[1.0_f64, 2.0, 3.0, 4.0], &opts).unwrap();
    /// assert!(st.percentile(50.0).is_some());
    /// assert_eq!(st.percentile(2.0), None);
    /// ```
    pub fn percentile(&self, p: f64) -> Option<f64> {
        self.percentiles
            .iter()
            .find(|(q, _)| (q - p).abs() <= 1e-9)
            .and_then(|(_, v)| v.map(StatScalar::as_f64))
    }

    /// Fraction of valid pixels normalized to `[0.0, 1.0]`.
    #[inline]
    pub fn valid_fraction(&self) -> f64 {
        (self.valid_percent / 100.0).clamp(0.0, 1.0)
    }

    /// Statistics of a band with no valid values.
    pub(crate) fn empty(masked_pixels: StatCount, opts: &StatsOptions, dtype: HistDtype) -> Self {
        let histogram = if opts.is_categorical() {
            Some(Histogram::Categorical(categorical_pairs::<f64>(
                &[],
                opts.categories(),
            )))
        } else {
            opts.hist_edges(None, dtype)
                .map(|edges| Histogram::Numeric {
                    counts: vec![0.0; edges.len().saturating_sub(1)],
                    edges,
                })
        };
        Self {
            min: None,
            max: None,
            mean: None,
            count: StatCount::Int(0),
            sum: 0.0,
            std: None,
            median: None,
            majority: None,
            minority: None,
            unique: Some(StatCount::Int(0)),
            valid_percent: 0.0,
            masked_pixels,
            valid_pixels: StatCount::Int(0),
            percentiles: opts.percentiles.iter().map(|&p| (p, None)).collect(),
            categories: histogram_categories(&histogram),
            histogram,
            measure: GeomMeasure::None,
            residual_pixel_set: false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Value transform and tile regions
// ---------------------------------------------------------------------------------------------

/// Stored-value transform bound to a [`BandStatsAcc`]: an optional nodata value excluded from the
/// statistics (compared against stored values) and an optional `value * scale + offset`
/// applied to the remaining values.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ValueTransform {
    scale_offset: Option<(f64, f64)>,
    nodata: Option<f64>,
}

impl ValueTransform {
    /// No scaling, no nodata.
    pub const IDENTITY: Self = Self {
        scale_offset: None,
        nodata: None,
    };

    /// Builder: apply `value * scale + offset`. Fails unless both are finite.
    /// On 64-bit integer bands, (1, 0) preserves native keys. Any other
    /// transform groups by the resulting `f64`, which can merge distinct integers.
    pub fn with_scale_offset(mut self, scale: f64, offset: f64) -> Result<Self> {
        if !(scale.is_finite() && offset.is_finite()) {
            return Err(Error::invalid(format!(
                "scale {scale} and offset {offset} must be finite"
            )));
        }
        self.scale_offset = Some((scale, offset));
        Ok(self)
    }

    /// Builder: exclude stored values equal to `nodata` (a `NaN` nodata is ignored, as
    /// non-finite values are always excluded). Float32 samples compare against the
    /// override rounded to Float32 before scaling. Overrides outside the finite
    /// Float32 range cannot match those samples.
    #[must_use]
    pub fn with_nodata(mut self, nodata: f64) -> Self {
        self.nodata = (!nodata.is_nan()).then_some(nodata);
        self
    }

    fn nodata_f32(self) -> Option<f32> {
        self.nodata.and_then(finite_f32)
    }

    /// The `(scale, offset)` pair, when set.
    #[inline]
    pub fn scale_offset(&self) -> Option<(f64, f64)> {
        self.scale_offset
    }

    /// The nodata value, when set.
    #[inline]
    pub fn nodata(&self) -> Option<f64> {
        self.nodata
    }

    #[inline]
    fn identity_scale(&self) -> bool {
        matches!(self.scale_offset, None | Some((1.0, 0.0)))
    }

    #[inline]
    fn unscale(&self) -> bool {
        self.scale_offset.is_some()
    }

    #[inline]
    fn scale(&self) -> f64 {
        self.scale_offset.map_or(1.0, |s| s.0)
    }

    #[inline]
    fn offset(&self) -> f64 {
        self.scale_offset.map_or(0.0, |s| s.1)
    }
}

/// The pixels of a decoded tile to accumulate: the rectangle `[x0, width) × [y0, height)` of a
/// row-major buffer with `row_stride` samples per row, sampled every `step` pixels on both axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRegion {
    row_stride: usize,
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    step: usize,
}

impl TileRegion {
    /// Contiguous tile of `width × height` pixels (`row_stride == width`).
    ///
    /// Prefer this over [`Self::new`] for dense buffers; chain [`Self::with_row_stride`] when the
    /// buffer rows are padded.
    #[inline]
    pub const fn dense(width: usize, height: usize) -> Self {
        Self {
            row_stride: width,
            width,
            height,
            x0: 0,
            y0: 0,
            step: 1,
        }
    }

    /// Every pixel of `[0, width) × [0, height)` in a buffer of `row_stride` samples per row.
    ///
    /// Note the parameter order: `(row_stride, width, height)`. For contiguous tiles, prefer
    /// [`Self::dense`]`(width, height)` (optionally chained with [`Self::with_row_stride`]).
    #[inline]
    pub const fn new(row_stride: usize, width: usize, height: usize) -> Self {
        Self {
            row_stride,
            width,
            height,
            x0: 0,
            y0: 0,
            step: 1,
        }
    }

    /// Builder: override the number of samples per buffer row (default: `width` from
    /// [`Self::dense`]).
    #[inline]
    #[must_use]
    pub const fn with_row_stride(mut self, row_stride: usize) -> Self {
        self.row_stride = row_stride;
        self
    }

    /// Builder: sample only `x0, x0 + step, ...` × `y0, y0 + step, ...` (e.g. to preview a large
    /// tile without overviews). Masks for a strided region are compact: one byte per sample.
    #[inline]
    #[must_use]
    pub const fn strided(mut self, x0: usize, y0: usize, step: NonZeroUsize) -> Self {
        self.x0 = x0;
        self.y0 = y0;
        self.step = step.get();
        self
    }

    /// Samples per buffer row.
    #[inline]
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Exclusive column bound.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Exclusive row bound.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    fn is_dense(&self) -> bool {
        self.step == 1 && self.x0 == 0 && self.y0 == 0
    }

    /// Number of sampled columns and rows.
    fn sampled_dims(&self) -> (usize, usize) {
        let n = |lo: usize, hi: usize| hi.saturating_sub(lo).div_ceil(self.step);
        (n(self.x0, self.width), n(self.y0, self.height))
    }

    fn stride_window(&self) -> StrideWindow {
        StrideWindow {
            tile_width: self.row_stride,
            x_max: self.width,
            y_max: self.height,
            lx0: self.x0,
            ly0: self.y0,
            step: self.step,
        }
    }
}

/// Strided sub-window of a decoded tile.
#[derive(Debug, Clone, Copy)]
struct StrideWindow {
    tile_width: usize,
    x_max: usize,
    y_max: usize,
    lx0: usize,
    ly0: usize,
    step: usize,
}

trait PixelIndices {
    fn for_each_idx(self, f: impl FnMut(usize));
}

struct UnmaskedRect {
    tw: usize,
    x_max: usize,
    y_max: usize,
}

impl PixelIndices for UnmaskedRect {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for ly in 0..self.y_max {
            let base = ly * self.tw;
            for lx in 0..self.x_max {
                f(base + lx);
            }
        }
    }
}

struct MaskedRect<'a> {
    tw: usize,
    x_max: usize,
    y_max: usize,
    mask_bits: &'a [u8],
}

impl PixelIndices for MaskedRect<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for ly in 0..self.y_max {
            let mrow = &self.mask_bits[ly * self.x_max..(ly + 1) * self.x_max];
            let base = ly * self.tw;
            for (lx, &m) in mrow.iter().enumerate() {
                if m != 0 {
                    f(base + lx);
                }
            }
        }
    }
}

struct StridedGrid<'a> {
    win: StrideWindow,
    mask_bits: Option<&'a [u8]>,
}

impl PixelIndices for StridedGrid<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        let mut mi = 0usize;
        let mut ly = self.win.ly0;
        while ly < self.win.y_max {
            let base = ly * self.win.tile_width;
            let mut lx = self.win.lx0;
            while lx < self.win.x_max {
                let keep = match self.mask_bits {
                    Some(bits) => {
                        let k = bits.get(mi).copied().unwrap_or(0) != 0;
                        mi += 1;
                        k
                    }
                    None => true,
                };
                if keep {
                    f(base + lx);
                }
                lx += self.win.step;
            }
            ly += self.win.step;
        }
    }
}

struct CoordGrid<'a> {
    tw: usize,
    xs: &'a [usize],
    ys: &'a [usize],
}

impl PixelIndices for CoordGrid<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for &ly in self.ys {
            let base = ly * self.tw;
            for &lx in self.xs {
                f(base + lx);
            }
        }
    }
}

#[inline(always)]
fn push_hist_unmasked_slice<T: Copy + PartialEq + Into<usize>>(
    hist: &mut [u64],
    slice: &[T],
    nodata: Option<T>,
    tw: usize,
    x_max: usize,
    y_max: usize,
) {
    if let Some(nd) = nodata {
        for ly in 0..y_max {
            for &v in &slice[ly * tw..ly * tw + x_max] {
                if v != nd {
                    hist[v.into()] += 1;
                }
            }
        }
    } else {
        for ly in 0..y_max {
            for &v in &slice[ly * tw..ly * tw + x_max] {
                hist[v.into()] += 1;
            }
        }
    }
}

#[inline(always)]
fn push_hist_masked_slice<T: Copy + PartialEq + Into<usize>>(
    hist: &mut [u64],
    slice: &[T],
    nodata: Option<T>,
    tw: usize,
    x_max: usize,
    y_max: usize,
    mask_bits: &[u8],
) {
    for ly in 0..y_max {
        let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
        let row = &slice[ly * tw..ly * tw + x_max];
        for lx in 0..x_max {
            if mrow[lx] != 0 {
                let v = row[lx];
                if nodata != Some(v) {
                    hist[v.into()] += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn push_hist_f32(hist: &mut [u64], max_val: f32, v: f32, nd_ov: Option<f32>) {
    if v.is_finite() && nd_ov != Some(v) {
        hist[v.clamp(0.0, max_val) as usize] += 1;
    }
}

/// Validate once up front that `data` has at least `required` readable pixels (and valid RGB channel).
fn validate_band_len(data: &BandData<'_>, required: usize) -> Result<()> {
    if required == 0 {
        return Ok(());
    }
    let ok = match data {
        BandData::F32(slab) => required <= slab.len(),
        BandData::F64(slice) => required <= slice.len(),
        BandData::I64 {
            data: slice, valid, ..
        } => {
            required
                <= valid
                    .as_ref()
                    .map_or(slice.len(), |v| slice.len().min(v.len()))
        }
        BandData::U64 {
            data: slice, valid, ..
        } => {
            required
                <= valid
                    .as_ref()
                    .map_or(slice.len(), |v| slice.len().min(v.len()))
        }
        BandData::U16 { data: slice, .. } => required <= slice.len(),
        BandData::U8 { data: slice, .. } => required <= slice.len(),
        BandData::RgbU8Channel { rgb, channel, .. } => {
            (*channel as usize) < 3 && required.checked_mul(3).is_some_and(|n| n <= rgb.len())
        }
        BandData::ComplexF32Planar { re, im } => required <= re.len().min(im.len()),
        BandData::ComplexF32Interleaved(slice) => {
            required.checked_mul(2).is_some_and(|n| n <= slice.len())
        }
        BandData::ComplexF64Planar { re, im } => required <= re.len().min(im.len()),
        BandData::ComplexF64Interleaved(slice) => {
            required.checked_mul(2).is_some_and(|n| n <= slice.len())
        }
    };
    if ok {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "tile band buffer too short for required {required} pixels (len={})",
            data.len()
        )))
    }
}

/// Validate once up front that the rectangle `[0..x_max) x [0..y_max)` with row stride `tw`
/// fits within `data` without overflow.
fn validate_tile_rect(data: &BandData<'_>, tw: usize, x_max: usize, y_max: usize) -> Result<()> {
    if x_max == 0 || y_max == 0 {
        return Ok(());
    }
    let required = (y_max - 1)
        .checked_mul(tw)
        .and_then(|r| r.checked_add(x_max))
        .ok_or_else(|| {
            Error::invalid(format!(
                "tile dimensions overflow: tw={tw}, x_max={x_max}, y_max={y_max}"
            ))
        })?;
    validate_band_len(data, required)
}

/// Accumulator storage: exact counting histograms for 8/16-bit unsigned bands, collected
/// values otherwise.
enum Acc {
    HistU8(Box<[u64; 256]>),
    HistU16(Box<[u64; 65_536]>),
    Floats(Vec<f32>),
    Floats64(Vec<f64>),
    Signed(Vec<i64>),
    Unsigned(Vec<u64>),
}

fn zeroed_hist<const N: usize>() -> Box<[u64; N]> {
    match vec![0u64; N].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("boxed slice has length N"),
    }
}

/// Hoist `BandData` variant (and optional `valid`/`nodata` checks) outside `indices` iteration,
/// yielding each pixel as `f32`.
#[inline(always)]
fn for_each_f32_from_band(
    data: &BandData<'_>,
    indices: impl PixelIndices,
    mut emit: impl FnMut(f32),
) {
    match data {
        BandData::F32(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| emit(s[idx]));
        }
        BandData::F64(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| emit(s[idx] as f32));
        }
        BandData::U16 { data, nodata } => {
            let s = &data[..];
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if v == nd { f32::NAN } else { f32::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f32::from(s[idx])));
            }
        }
        BandData::U8 { data, nodata } => {
            let s = &data[..];
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if v == nd { f32::NAN } else { f32::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f32::from(s[idx])));
            }
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let rgb = &rgb[..];
            let ch = usize::from(*channel);
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = rgb[idx * 3 + ch];
                    emit(if v == nd { f32::NAN } else { f32::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f32::from(rgb[idx * 3 + ch])));
            }
        }
        BandData::I64 {
            data,
            nodata,
            valid,
        } => {
            let s = &data[..];
            let nd = *nodata;
            match valid.as_deref() {
                Some(m) => indices.for_each_idx(|idx| {
                    if m[idx] == 0 {
                        emit(f32::NAN);
                    } else {
                        let v = s[idx];
                        emit(if nd == Some(v) { f32::NAN } else { v as f32 });
                    }
                }),
                None => indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if nd == Some(v) { f32::NAN } else { v as f32 });
                }),
            }
        }
        BandData::U64 {
            data,
            nodata,
            valid,
        } => {
            let s = &data[..];
            let nd = *nodata;
            match valid.as_deref() {
                Some(m) => indices.for_each_idx(|idx| {
                    if m[idx] == 0 {
                        emit(f32::NAN);
                    } else {
                        let v = s[idx];
                        emit(if nd == Some(v) { f32::NAN } else { v as f32 });
                    }
                }),
                None => indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if nd == Some(v) { f32::NAN } else { v as f32 });
                }),
            }
        }
        BandData::ComplexF32Planar { re, im } => {
            let (re, im) = (&re[..], &im[..]);
            indices.for_each_idx(|idx| emit(complex_mag_f32(re[idx], im[idx])));
        }
        BandData::ComplexF32Interleaved(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| {
                let base = idx * 2;
                emit(complex_mag_f32(s[base], s[base + 1]));
            });
        }
        BandData::ComplexF64Planar { re, im } => {
            let (re, im) = (&re[..], &im[..]);
            indices.for_each_idx(|idx| emit(complex_mag_f64(re[idx], im[idx]) as f32));
        }
        BandData::ComplexF64Interleaved(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| {
                let base = idx * 2;
                emit(complex_mag_f64(s[base], s[base + 1]) as f32);
            });
        }
    }
}

/// Hoist `BandData` variant (and optional `valid`/`nodata` checks) outside `indices` iteration,
/// yielding each pixel as exact `f64`.
#[inline(always)]
fn for_each_f64_from_band(
    data: &BandData<'_>,
    indices: impl PixelIndices,
    mut emit: impl FnMut(f64),
) {
    match data {
        BandData::F64(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| emit(s[idx]));
        }
        BandData::F32(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| emit(f64::from(s[idx])));
        }
        BandData::U16 { data, nodata } => {
            let s = &data[..];
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if v == nd { f64::NAN } else { f64::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f64::from(s[idx])));
            }
        }
        BandData::U8 { data, nodata } => {
            let s = &data[..];
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = s[idx];
                    emit(if v == nd { f64::NAN } else { f64::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f64::from(s[idx])));
            }
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let rgb = &rgb[..];
            let ch = usize::from(*channel);
            if let Some(nd) = *nodata {
                indices.for_each_idx(|idx| {
                    let v = rgb[idx * 3 + ch];
                    emit(if v == nd { f64::NAN } else { f64::from(v) });
                });
            } else {
                indices.for_each_idx(|idx| emit(f64::from(rgb[idx * 3 + ch])));
            }
        }
        BandData::I64 { .. } | BandData::U64 { .. } => {
            unreachable!("handled before float conversion")
        }
        BandData::ComplexF32Planar { re, im } => {
            let (re, im) = (&re[..], &im[..]);
            indices.for_each_idx(|idx| emit(complex_mag_f32_as_f64(re[idx], im[idx])));
        }
        BandData::ComplexF32Interleaved(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| {
                let base = idx * 2;
                emit(complex_mag_f32_as_f64(s[base], s[base + 1]));
            });
        }
        BandData::ComplexF64Planar { re, im } => {
            let (re, im) = (&re[..], &im[..]);
            indices.for_each_idx(|idx| emit(complex_mag_f64(re[idx], im[idx])));
        }
        BandData::ComplexF64Interleaved(s) => {
            let s = &s[..];
            indices.for_each_idx(|idx| {
                let base = idx * 2;
                emit(complex_mag_f64(s[base], s[base + 1]));
            });
        }
    }
}

#[inline(always)]
fn push_f32_value(
    vals: &mut Vec<f32>,
    v: f32,
    nd_ov: Option<f32>,
    scale_offset: Option<(f64, f64)>,
) {
    if v.is_finite() && nd_ov != Some(v) {
        let out = match scale_offset {
            Some((sc, off)) => (f64::from(v) * sc + off) as f32,
            None => v,
        };
        if out.is_finite() {
            vals.push(out);
        }
    }
}

#[inline(always)]
fn push_f64_value(
    vals: &mut Vec<f64>,
    v: f64,
    nd_ov: Option<f64>,
    scale_offset: Option<(f64, f64)>,
) {
    if v.is_finite() && nd_ov != Some(v) {
        let out = match scale_offset {
            Some((sc, off)) => v * sc + off,
            None => v,
        };
        if out.is_finite() {
            vals.push(out);
        }
    }
}

// Compare both nodata sources before any potentially lossy scale conversion.
fn visit_integers<T: Copy + Eq + TryFrom<i128>>(
    data: &[T],
    valid: Option<&[u8]>,
    nodata: Option<T>,
    override_nd: Option<f64>,
    indices: impl PixelIndices,
    mut emit: impl FnMut(T),
) {
    let excluded = override_nd
        .filter(|v| v.fract() == 0.)
        .and_then(|v| T::try_from(v as i128).ok());
    indices.for_each_idx(|i| {
        let v = data[i];
        if valid.is_none_or(|m| m[i] != 0) && Some(v) != nodata && excluded != Some(v) {
            emit(v);
        }
    });
}

impl Acc {
    fn for_sample_type(st: SampleType, transform: ValueTransform, capacity_hint: usize) -> Self {
        match st {
            SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
                Self::HistU8(zeroed_hist())
            }
            SampleType::Uint12 | SampleType::Uint16 => Self::HistU16(zeroed_hist()),
            SampleType::Int64 if transform.identity_scale() => {
                Self::Signed(Vec::with_capacity(capacity_hint))
            }
            SampleType::Uint64 if transform.identity_scale() => {
                Self::Unsigned(Vec::with_capacity(capacity_hint))
            }
            s if s.needs_f64() => Self::Floats64(Vec::with_capacity(capacity_hint)),
            _ => Self::Floats(Vec::with_capacity(capacity_hint)),
        }
    }

    #[inline(always)]
    fn push_from_indices(
        &mut self,
        data: &BandData<'_>,
        params: ValueTransform,
        indices: impl PixelIndices,
    ) {
        // Integer and Float64 tiles can also pass through the f32 iterator.
        // Preserve exact override equality for those fallback conversions.
        let nd_ov = params.nodata_f32().filter(|&nd| {
            matches!(
                data,
                BandData::F32(_)
                    | BandData::ComplexF32Planar { .. }
                    | BandData::ComplexF32Interleaved(_)
            ) || Some(f64::from(nd)) == params.nodata
        });
        let nd64 = match data {
            BandData::F32(_) => nd_ov.map(f64::from),
            _ => params.nodata,
        };
        let scale_offset = params.scale_offset;
        // Choose storage from the first valid tile. Mixed storage formats
        // retain the existing floating-point fallback.
        if let Self::Floats64(v) = self
            && v.is_empty()
            && params.identity_scale()
        {
            match data {
                BandData::I64 { .. } => *self = Self::Signed(Vec::with_capacity(v.capacity())),
                BandData::U64 { .. } => *self = Self::Unsigned(Vec::with_capacity(v.capacity())),
                _ => {}
            }
        }
        match (&mut *self, data) {
            (
                Self::Signed(vals),
                BandData::I64 {
                    data,
                    valid,
                    nodata,
                },
            ) => {
                return visit_integers(data, valid.as_deref(), *nodata, nd64, indices, |v| {
                    vals.push(v)
                });
            }
            (
                Self::Unsigned(vals),
                BandData::U64 {
                    data,
                    valid,
                    nodata,
                },
            ) => {
                return visit_integers(data, valid.as_deref(), *nodata, nd64, indices, |v| {
                    vals.push(v)
                });
            }
            (Self::Signed(vals), _) => {
                *self = Self::Floats64(vals.drain(..).map(|v| v as f64).collect())
            }
            (Self::Unsigned(vals), _) => {
                *self = Self::Floats64(vals.drain(..).map(|v| v as f64).collect())
            }
            _ => {}
        }
        match self {
            Self::Signed(_) | Self::Unsigned(_) => unreachable!("integer tiles handled above"),
            Self::Floats64(vals) => match data {
                BandData::I64 {
                    data,
                    valid,
                    nodata,
                } => visit_integers(data, valid.as_deref(), *nodata, nd64, indices, |v| {
                    push_f64_value(vals, v as f64, None, scale_offset)
                }),
                BandData::U64 {
                    data,
                    valid,
                    nodata,
                } => visit_integers(data, valid.as_deref(), *nodata, nd64, indices, |v| {
                    push_f64_value(vals, v as f64, None, scale_offset)
                }),
                _ => match (nd64, scale_offset) {
                    (None, None) => for_each_f64_from_band(data, indices, |v| {
                        if v.is_finite() {
                            vals.push(v);
                        }
                    }),
                    (nd, so) => for_each_f64_from_band(data, indices, |v| {
                        push_f64_value(vals, v, nd, so);
                    }),
                },
            },
            Self::HistU8(hist) => for_each_f32_from_band(data, indices, |v| {
                push_hist_f32(&mut hist[..], 255.0, v, nd_ov);
            }),
            Self::HistU16(hist) => for_each_f32_from_band(data, indices, |v| {
                push_hist_f32(&mut hist[..], 65535.0, v, nd_ov);
            }),
            Self::Floats(vals) => match (nd_ov, scale_offset) {
                (None, None) => for_each_f32_from_band(data, indices, |v| {
                    if v.is_finite() {
                        vals.push(v);
                    }
                }),
                (nd, so) => for_each_f32_from_band(data, indices, |v| {
                    push_f32_value(vals, v, nd, so);
                }),
            },
        }
    }

    /// Accumulate an unmasked tile region `[0..x_max) x [0..y_max)` directly from `BandData`.
    fn push_tile_unmasked(
        &mut self,
        data: &BandData<'_>,
        tw: usize,
        x_max: usize,
        y_max: usize,
        transform: ValueTransform,
    ) -> Result<()> {
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        validate_tile_rect(data, tw, x_max, y_max)?;
        let nd_ov = transform.nodata_f32();
        let so64 = transform.scale_offset;
        let contiguous = tw == x_max;
        let count = y_max * x_max;
        match (self, data) {
            (
                Self::HistU8(hist),
                BandData::U8 {
                    data: slice,
                    nodata,
                },
            ) => {
                push_hist_unmasked_slice(&mut hist[..], slice, *nodata, tw, x_max, y_max);
            }
            (
                Self::HistU8(hist),
                BandData::RgbU8Channel {
                    rgb,
                    channel,
                    nodata,
                },
            ) => {
                let ch = *channel as usize;
                if let Some(nd) = *nodata {
                    for ly in 0..y_max {
                        let base = ly * tw * 3 + ch;
                        for lx in 0..x_max {
                            let v = rgb[base + lx * 3];
                            if v != nd {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        let base = ly * tw * 3 + ch;
                        for lx in 0..x_max {
                            hist[rgb[base + lx * 3] as usize] += 1;
                        }
                    }
                }
            }
            (
                Self::HistU16(hist),
                BandData::U16 {
                    data: slice,
                    nodata,
                },
            ) => {
                push_hist_unmasked_slice(&mut hist[..], slice, *nodata, tw, x_max, y_max);
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = &slab[..];
                if contiguous {
                    for &v in &slice[..count] {
                        push_f32_value(vals, v, nd_ov, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        for &v in &slice[ly * tw..ly * tw + x_max] {
                            push_f32_value(vals, v, nd_ov, so64);
                        }
                    }
                }
            }
            (Self::Floats(vals), BandData::ComplexF32Planar { re, im }) => {
                let (re, im) = (&re[..], &im[..]);
                if contiguous {
                    for (&r, &i) in re[..count].iter().zip(&im[..count]) {
                        push_f32_value(vals, complex_mag_f32(r, i), nd_ov, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        let start = ly * tw;
                        for (&r, &i) in re[start..start + x_max]
                            .iter()
                            .zip(&im[start..start + x_max])
                        {
                            push_f32_value(vals, complex_mag_f32(r, i), nd_ov, so64);
                        }
                    }
                }
            }
            (Self::Floats(vals), BandData::ComplexF32Interleaved(slab)) => {
                let slice = &slab[..];
                if contiguous {
                    for &[r, i] in slice[..count * 2].as_chunks::<2>().0 {
                        push_f32_value(vals, complex_mag_f32(r, i), nd_ov, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        let start = ly * tw * 2;
                        for &[r, i] in slice[start..start + x_max * 2].as_chunks::<2>().0 {
                            push_f32_value(vals, complex_mag_f32(r, i), nd_ov, so64);
                        }
                    }
                }
            }
            (Self::Floats64(vals), BandData::F64(slab)) => {
                let slice = &slab[..];
                if contiguous {
                    for &v in &slice[..count] {
                        push_f64_value(vals, v, transform.nodata, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        for &v in &slice[ly * tw..ly * tw + x_max] {
                            push_f64_value(vals, v, transform.nodata, so64);
                        }
                    }
                }
            }
            (Self::Floats64(vals), BandData::ComplexF64Planar { re, im }) => {
                let (re, im) = (&re[..], &im[..]);
                if contiguous {
                    for (&r, &i) in re[..count].iter().zip(&im[..count]) {
                        push_f64_value(vals, complex_mag_f64(r, i), transform.nodata, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        let start = ly * tw;
                        for (&r, &i) in re[start..start + x_max]
                            .iter()
                            .zip(&im[start..start + x_max])
                        {
                            push_f64_value(vals, complex_mag_f64(r, i), transform.nodata, so64);
                        }
                    }
                }
            }
            (Self::Floats64(vals), BandData::ComplexF64Interleaved(slab)) => {
                let slice = &slab[..];
                if contiguous {
                    for &[r, i] in slice[..count * 2].as_chunks::<2>().0 {
                        push_f64_value(vals, complex_mag_f64(r, i), transform.nodata, so64);
                    }
                } else {
                    for ly in 0..y_max {
                        let start = ly * tw * 2;
                        for &[r, i] in slice[start..start + x_max * 2].as_chunks::<2>().0 {
                            push_f64_value(vals, complex_mag_f64(r, i), transform.nodata, so64);
                        }
                    }
                }
            }
            // Fallback if tile storage variant differs from band sample type
            (acc, _) => {
                acc.push_from_indices(data, transform, UnmaskedRect { tw, x_max, y_max });
            }
        }
        Ok(())
    }

    /// Accumulate masked pixels from a tile where `mask_bits[ly * x_max + lx] != 0`.
    fn push_tile_masked(
        &mut self,
        data: &BandData<'_>,
        tw: usize,
        x_max: usize,
        y_max: usize,
        mask_bits: &[u8],
        transform: ValueTransform,
    ) -> Result<()> {
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        validate_tile_rect(data, tw, x_max, y_max)?;
        check_mask_len(mask_bits, x_max, y_max)?;
        match (self, data) {
            (
                Self::HistU8(hist),
                BandData::U8 {
                    data: slice,
                    nodata,
                },
            ) => {
                push_hist_masked_slice(&mut hist[..], slice, *nodata, tw, x_max, y_max, mask_bits);
            }
            (
                Self::HistU8(hist),
                BandData::RgbU8Channel {
                    rgb,
                    channel,
                    nodata,
                },
            ) => {
                let ch = *channel as usize;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw * 3 + ch;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = rgb[base + lx * 3];
                            if *nodata != Some(v) {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                }
            }
            (
                Self::HistU16(hist),
                BandData::U16 {
                    data: slice,
                    nodata,
                },
            ) => {
                push_hist_masked_slice(&mut hist[..], slice, *nodata, tw, x_max, y_max, mask_bits);
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = &slab[..];
                let nd_ov = transform.nodata_f32();
                let so64 = transform.scale_offset;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let row = &slice[ly * tw..ly * tw + x_max];
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            push_f32_value(vals, row[lx], nd_ov, so64);
                        }
                    }
                }
            }
            (acc, _) => {
                acc.push_from_indices(
                    data,
                    transform,
                    MaskedRect {
                        tw,
                        x_max,
                        y_max,
                        mask_bits,
                    },
                );
            }
        }
        Ok(())
    }

    /// Accumulate strided pixels; `mask_bits`, when present, is compact (one byte per sample).
    fn push_tile_strided(
        &mut self,
        data: &BandData<'_>,
        window: StrideWindow,
        mask_bits: Option<&[u8]>,
        params: ValueTransform,
    ) -> Result<()> {
        if window.lx0 >= window.x_max || window.ly0 >= window.y_max {
            return Ok(());
        }
        validate_tile_rect(data, window.tile_width, window.x_max, window.y_max)?;
        self.push_from_indices(
            data,
            params,
            StridedGrid {
                win: window,
                mask_bits,
            },
        );
        Ok(())
    }

    /// Accumulate the Cartesian product of local column and row indices.
    fn push_tile_coords(
        &mut self,
        data: &BandData<'_>,
        tw: usize,
        xs: &[usize],
        ys: &[usize],
        transform: ValueTransform,
    ) -> Result<()> {
        if xs.is_empty() || ys.is_empty() {
            return Ok(());
        }
        let max_x = xs.iter().copied().max().unwrap_or(0);
        let max_y = ys.iter().copied().max().unwrap_or(0);
        let required = max_y
            .checked_mul(tw)
            .and_then(|row| row.checked_add(max_x))
            .and_then(|idx| idx.checked_add(1))
            .ok_or_else(|| {
                Error::invalid(format!(
                    "tile coordinate index overflow: tw={tw}, max_x={max_x}, max_y={max_y}"
                ))
            })?;
        validate_band_len(data, required)?;
        self.push_from_indices(data, transform, CoordGrid { tw, xs, ys });
        Ok(())
    }
}

fn check_mask_len(mask_bits: &[u8], cols: usize, rows: usize) -> Result<()> {
    let needed = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::invalid(format!("mask dimensions overflow: {cols}x{rows}")))?;
    if mask_bits.len() < needed {
        return Err(Error::LengthMismatch {
            what: "tile mask",
            expected: needed,
            actual: mask_bits.len(),
        });
    }
    Ok(())
}

fn finite_f32(v: f64) -> Option<f32> {
    (v.abs() <= f64::from(f32::MAX)).then_some(v as f32)
}

fn histogram_categories(histogram: &Option<Histogram>) -> Option<Vec<CategoryStat>> {
    let Some(Histogram::Categorical(bins)) = histogram else {
        return None;
    };
    Some(
        bins.iter()
            .map(|&(value, count)| CategoryStat {
                value,
                count,
                area_m2: None,
            })
            .collect(),
    )
}

/// `(value, count)` pairs: the requested categories in order (zero when unobserved), or every
/// observed value.
fn categorical_pairs<T: Copy + Into<StatScalar>>(
    observed: &[(T, u64)],
    requested: Option<&[StatScalar]>,
) -> Vec<(StatScalar, f64)> {
    match requested {
        Some(req) => req
            .iter()
            .map(|&c| {
                let key = observed
                    .first()
                    .map_or_else(|| c.category(), |&(v, _)| c.for_band(v.into().category()));
                let n = observed
                    .binary_search_by_key(&key, |&(v, _)| v.into().category())
                    .map_or(0, |i| observed[i].1);
                (key, n as f64)
            })
            .collect(),
        None => observed
            .iter()
            .map(|&(v, n)| (v.into().category(), n as f64))
            .collect(),
    }
}

/// How a [`BandStatsAcc`] picks its histogram edge precision when the request does not.
#[derive(Debug, Clone, Copy)]
enum DtypeRule {
    /// From the band's sample type and transform (rio-tiler's rule).
    Sample(SampleType),
    /// From the values (whole numbers are taken to be an integer band).
    Infer,
}

/// Per-band statistics accumulator over decoded tiles.
///
/// 8- and 16-bit unsigned bands accumulate into exact counting histograms (constant memory, no
/// sort); other bands collect their valid values and sort them once at [`Self::finish`]. The
/// [`ValueTransform`] is bound at construction and applied the same way on every path.
///
/// ```
/// use std::borrow::Cow;
/// use exactcover::{BandData, BandStatsAcc, SampleType, StatsOptions, TileRegion, ValueTransform};
///
/// let mut acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
/// let tile = BandData::U8 { data: Cow::Borrowed(&[1, 2, 3, 4]), nodata: Some(4) };
/// acc.push_tile(&tile, TileRegion::new(2, 2, 2)).unwrap();
/// let stats = acc.finish(4, &StatsOptions::default()).unwrap();
/// assert_eq!(stats.mean, Some(2.0));
/// assert_eq!(stats.valid_percent, 75.0);
/// ```
pub struct BandStatsAcc {
    acc: Acc,
    transform: ValueTransform,
    dtype: DtypeRule,
}

impl std::fmt::Debug for BandStatsAcc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, len) = match &self.acc {
            Acc::HistU8(_) => ("hist_u8", 256),
            Acc::HistU16(_) => ("hist_u16", 65_536),
            Acc::Floats(v) => ("f32", v.len()),
            Acc::Floats64(v) => ("f64", v.len()),
            Acc::Signed(v) => ("i64", v.len()),
            Acc::Unsigned(v) => ("u64", v.len()),
        };
        f.debug_struct("BandStatsAcc")
            .field("storage", &kind)
            .field("len", &len)
            .field("transform", &self.transform)
            .finish_non_exhaustive()
    }
}

impl BandStatsAcc {
    /// Accumulator for a band of `sample` type, reserving `capacity_hint` values for bands that
    /// collect values.
    pub fn new(sample: SampleType, transform: ValueTransform, capacity_hint: usize) -> Self {
        Self {
            acc: Acc::for_sample_type(sample, transform, capacity_hint),
            transform,
            dtype: DtypeRule::Sample(sample),
        }
    }

    /// Build an accumulator taking ownership of an `f32` sample vector without copying.
    ///
    /// Non-finite values and values matching `transform.nodata()` are removed in place, and any
    /// `transform.scale_offset()` is applied in place in `f64` before narrowing back to `f32`;
    /// samples that overflow to non-finite after scaling are also removed.
    pub fn from_f32_vec(mut values: Vec<f32>, transform: ValueTransform) -> Self {
        let nd_ov = transform.nodata_f32();
        match transform.scale_offset {
            Some((sc, off)) => {
                values.retain_mut(|v| {
                    if !v.is_finite() || nd_ov == Some(*v) {
                        return false;
                    }
                    let out = (f64::from(*v) * sc + off) as f32;
                    if out.is_finite() {
                        *v = out;
                        true
                    } else {
                        false
                    }
                });
            }
            None => {
                values.retain(|&v| v.is_finite() && nd_ov != Some(v));
            }
        }
        Self {
            acc: Acc::Floats(values),
            transform,
            dtype: DtypeRule::Sample(SampleType::Float32),
        }
    }

    /// Build an accumulator taking ownership of an `f64` sample vector without copying.
    ///
    /// Non-finite values and values matching `transform.nodata()` are removed in place, and any
    /// `transform.scale_offset()` is applied in place; samples that overflow to non-finite after
    /// scaling are also removed.
    pub fn from_f64_vec(mut values: Vec<f64>, transform: ValueTransform) -> Self {
        let nd_ov = transform.nodata;
        match transform.scale_offset {
            Some((sc, off)) => {
                values.retain_mut(|v| {
                    if !v.is_finite() || nd_ov == Some(*v) {
                        return false;
                    }
                    let out = *v * sc + off;
                    if out.is_finite() {
                        *v = out;
                        true
                    } else {
                        false
                    }
                });
            }
            None => {
                values.retain(|&v| v.is_finite() && nd_ov != Some(v));
            }
        }
        Self {
            acc: Acc::Floats64(values),
            transform,
            dtype: DtypeRule::Sample(SampleType::Float64),
        }
    }

    /// The bound value transform.
    #[inline]
    pub fn transform(&self) -> ValueTransform {
        self.transform
    }

    /// Accumulate every sampled pixel of `region`.
    pub fn push_tile(&mut self, data: &BandData<'_>, region: TileRegion) -> Result<()> {
        if region.is_dense() {
            self.acc.push_tile_unmasked(
                data,
                region.row_stride,
                region.width,
                region.height,
                self.transform,
            )
        } else {
            self.acc
                .push_tile_strided(data, region.stride_window(), None, self.transform)
        }
    }

    /// Accumulate the sampled pixels of `region` whose mask byte is non-zero. The mask is
    /// row-major with one byte per sampled pixel (`width * height` bytes for a dense region).
    pub fn push_tile_masked(
        &mut self,
        data: &BandData<'_>,
        region: TileRegion,
        mask: &[u8],
    ) -> Result<()> {
        if region.is_dense() {
            self.acc.push_tile_masked(
                data,
                region.row_stride,
                region.width,
                region.height,
                mask,
                self.transform,
            )
        } else {
            let (nx, ny) = region.sampled_dims();
            check_mask_len(mask, nx, ny)?;
            self.acc
                .push_tile_strided(data, region.stride_window(), Some(mask), self.transform)
        }
    }

    /// Accumulate the Cartesian product of local columns `xs` and rows `ys` in a buffer of
    /// `row_stride` samples per row.
    pub fn push_tile_coords(
        &mut self,
        data: &BandData<'_>,
        row_stride: usize,
        xs: &[usize],
        ys: &[usize],
    ) -> Result<()> {
        self.acc
            .push_tile_coords(data, row_stride, xs, ys, self.transform)
    }

    /// Finalize an 8- or 16-bit unsigned integer histogram accumulator that was accumulated with
    /// [`ValueTransform::IDENTITY`], binding `transform` at finalization time.
    ///
    /// Fails if this accumulator does not use integer histogram storage (`Uint1`/`Uint4`/`Uint8`/
    /// `Uint12`/`Uint16`), already has a non-identity [`ValueTransform`] bound, or has an invalid
    /// histogram request.
    pub fn finish_raw_histogram(
        mut self,
        transform: ValueTransform,
        denom_pixels: usize,
        opts: &StatsOptions,
    ) -> Result<BandStats> {
        if !matches!(self.acc, Acc::HistU8(_) | Acc::HistU16(_)) {
            return Err(Error::invalid(
                "finish_raw_histogram requires an 8- or 16-bit unsigned integer histogram accumulator",
            ));
        }
        if self.transform != ValueTransform::IDENTITY {
            return Err(Error::invalid(
                "finish_raw_histogram requires an accumulator constructed with ValueTransform::IDENTITY",
            ));
        }
        self.transform = transform;
        self.finish(denom_pixels, opts)
    }

    /// The band's statistics. `denom_pixels` is the number of pixels sampled, valid or not, for
    /// `valid_percent` and `masked_pixels`. Histogram edges use the request's `dtype`, else the
    /// sample type's rio-tiler precision. Fails when the histogram request is invalid.
    // Runs once per band: keep it out of the caller that holds the per-tile accumulation loops.
    #[inline(never)]
    pub fn finish(self, denom_pixels: usize, opts: &StatsOptions) -> Result<BandStats> {
        opts.validate()?;
        let Self {
            acc,
            transform,
            dtype,
        } = self;
        let unscale = transform.unscale();
        // The dtype only shapes histogram edges: skip (possibly O(n)) inference without one.
        let rule = |infer: &dyn Fn() -> HistDtype| {
            if opts.histogram.is_none() {
                return HistDtype::Float64;
            }
            opts.hist_dtype().unwrap_or_else(|| match dtype {
                DtypeRule::Sample(st) => HistDtype::for_sample_type(st, unscale),
                DtypeRule::Infer => infer(),
            })
        };
        let finish_hist = |hist: &mut [u64], st: SampleType| {
            if let Some(nd) = transform.nodata
                && nd.is_finite()
                && (0.0..=(hist.len().saturating_sub(1) as f64)).contains(&nd)
                && nd.fract() == 0.0
            {
                hist[nd as usize] = 0;
            }
            let dt = rule(&|| HistDtype::for_sample_type(st, unscale));
            Self::finalize_hist(hist, denom_pixels, transform, opts, dt)
        };
        Ok(match acc {
            Acc::HistU8(mut hist) => finish_hist(&mut hist[..], SampleType::Uint8),
            Acc::HistU16(mut hist) => finish_hist(&mut hist[..], SampleType::Uint16),
            Acc::Floats(vals) => {
                let dt = rule(&|| {
                    if vals.is_empty() {
                        HistDtype::Float64
                    } else {
                        HistDtype::infer(vals.iter().copied())
                    }
                });
                // Unscaled small integers are exact, but scaling rounds the result to f32.
                let float32 = unscale
                    || matches!(
                        dtype,
                        DtypeRule::Infer
                            | DtypeRule::Sample(SampleType::Float32 | SampleType::ComplexFloat32)
                    );
                let opts = opts.with_category_precision(float32);
                Self::finalize_sorted(vals, denom_pixels, &opts, dt, sort_f32_radix)
            }
            Acc::Signed(vals) => Self::finalize_sorted(
                vals,
                denom_pixels,
                opts,
                rule(&|| HistDtype::Float64),
                |v| radix_sort_by_u64(v, |&k| k.cast_unsigned() ^ (1 << 63)),
            ),
            Acc::Unsigned(vals) => Self::finalize_sorted(
                vals,
                denom_pixels,
                opts,
                rule(&|| HistDtype::Float64),
                |v| radix_sort_by_u64(v, |&k| k),
            ),
            Acc::Floats64(vals) => {
                let dt = rule(&|| HistDtype::Float64);
                Self::finalize_sorted(vals, denom_pixels, opts, dt, sort_f64_radix)
            }
        })
    }
}

/// Unweighted statistics of a dense band, treating non-finite samples as masked. Quantiles use
/// rio-tiler's lower nearest-rank rule; histogram edges are inferred from the values unless the
/// request sets a `dtype`.
///
/// ```
/// use exactcover::{StatsOptions, dense_stats};
/// let stats = dense_stats(&[1.0_f32, f32::NAN, 3.0], &StatsOptions::default()).unwrap();
/// assert_eq!(stats.mean, Some(2.0));
/// assert_eq!(stats.valid_percent, 66.67);
/// ```
pub fn dense_stats<T: Sample>(pixels: &[T], opts: &StatsOptions) -> Result<BandStats> {
    opts.validate()?;
    let acc = if T::IS_F64 {
        let mut vals = Vec::with_capacity(pixels.len());
        for &v in pixels {
            let f = v.to_f64();
            if f.is_finite() {
                vals.push(f);
            }
        }
        Acc::Floats64(vals)
    } else {
        // `T` is `f32`, so the round trip through `f64` is exact.
        let mut vals = Vec::with_capacity(pixels.len());
        for &v in pixels {
            let f = v.to_f64() as f32;
            if f.is_finite() {
                vals.push(f);
            }
        }
        Acc::Floats(vals)
    };
    BandStatsAcc {
        acc,
        transform: ValueTransform::IDENTITY,
        dtype: DtypeRule::Infer,
    }
    .finish(pixels.len(), opts)
}

/// Unweighted statistics of a typed [`BandData`] buffer without intermediate copying or
/// pre-materialising complex magnitudes.
///
/// Unsigned 8- and 16-bit bands accumulate into exact counting histograms; floating-point,
/// 64-bit integer, and complex bands accumulate finite values directly (complex samples are
/// reduced by magnitude `hypot(re, im)`, with non-finite components treated as masked).
///
/// Fails when the band's internal layout is malformed (e.g. mismatched planar lengths, odd
/// interleaved complex length, or out-of-range RGB channel) or the histogram request is invalid.
///
/// ```
/// use exactcover::{BandData, StatsOptions, dense_stats_typed};
/// let band = BandData::complex_f32_planar(&[3.0_f32, f32::NAN][..], &[4.0_f32, 1.0][..]);
/// let stats = dense_stats_typed(&band, &StatsOptions::default()).unwrap();
/// assert_eq!(stats.mean, Some(5.0));
/// assert_eq!(stats.valid_percent, 50.0);
/// ```
pub fn dense_stats_typed(data: &BandData<'_>, opts: &StatsOptions) -> Result<BandStats> {
    opts.validate()?;
    let n = data.len();
    data.validate_exact_len("band", n)?;
    let (mut acc, dtype) = match data {
        BandData::U8 { .. } | BandData::RgbU8Channel { .. } => (
            Acc::HistU8(zeroed_hist()),
            DtypeRule::Sample(SampleType::Uint8),
        ),
        BandData::U16 { .. } => (
            Acc::HistU16(zeroed_hist()),
            DtypeRule::Sample(SampleType::Uint16),
        ),
        BandData::F32(_)
        | BandData::ComplexF32Planar { .. }
        | BandData::ComplexF32Interleaved(_) => {
            (Acc::Floats(Vec::with_capacity(n)), DtypeRule::Infer)
        }
        BandData::I64 { .. } => (Acc::Signed(Vec::with_capacity(n)), DtypeRule::Infer),
        BandData::U64 { .. } => (Acc::Unsigned(Vec::with_capacity(n)), DtypeRule::Infer),
        BandData::F64(_)
        | BandData::ComplexF64Planar { .. }
        | BandData::ComplexF64Interleaved(_) => {
            (Acc::Floats64(Vec::with_capacity(n)), DtypeRule::Infer)
        }
    };
    if n > 0 {
        acc.push_tile_unmasked(data, n, n, 1, ValueTransform::IDENTITY)?;
    }
    BandStatsAcc {
        acc,
        transform: ValueTransform::IDENTITY,
        dtype,
    }
    .finish(n, opts)
}

/// Pixel sample types accepted by the zonal and dense reducers: `f32` and `f64`.
///
/// This trait is sealed.
pub trait Sample: sealed::Sealed {}

impl Sample for f32 {}
impl Sample for f64 {}

pub(crate) mod sealed {
    use crate::histogram::HistDtype;

    /// Precision-preserving sort keys and conversions for [`super::Sample`].
    #[allow(unreachable_pub)]
    pub trait Sealed: Copy {
        type SortKey: Copy + Eq;
        const HIST_DTYPE: Option<HistDtype>;
        const IS_F64: bool;
        fn to_f64(self) -> f64;
        fn to_sort_key(self) -> Self::SortKey;
        fn sort_key_to_f64(k: Self::SortKey) -> f64;
        fn label(k: Self::SortKey) -> super::StatScalar {
            super::StatScalar::F64(Self::sort_key_to_f64(k))
        }
        fn sort_keys(keys: &mut [Self::SortKey]);
        fn sort_cov_vals(items: &mut [(Self::SortKey, f64)]);
        fn sort_weighted_vals(items: &mut [(Self::SortKey, f64, f64)]);
    }

    // Optional native samples represent invalid cells without reserving a sentinel.
    macro_rules! integer_sample {
        ($ty:ty,$sign:expr) => {
            impl Sealed for Option<$ty> {
                type SortKey = $ty;
                const HIST_DTYPE: Option<HistDtype> = Some(HistDtype::Float64);
                const IS_F64: bool = true;
                fn to_f64(self) -> f64 {
                    self.map_or(f64::NAN, |v| v as f64)
                }
                fn to_sort_key(self) -> $ty {
                    self.unwrap_or_default()
                }
                fn sort_key_to_f64(k: $ty) -> f64 {
                    k as f64
                }
                fn label(k: $ty) -> super::StatScalar {
                    k.into()
                }
                fn sort_keys(keys: &mut [$ty]) {
                    super::radix_sort_by_u64(keys, |&k| (k as u64) ^ $sign)
                }
                fn sort_cov_vals(items: &mut [($ty, f64)]) {
                    super::radix_sort_by_u64(items, |e| (e.0 as u64) ^ $sign)
                }
                fn sort_weighted_vals(items: &mut [($ty, f64, f64)]) {
                    super::radix_sort_by_u64(items, |e| (e.0 as u64) ^ $sign)
                }
            }
        };
    }
    integer_sample!(i64, 1 << 63);
    integer_sample!(u64, 0);

    impl Sealed for f32 {
        type SortKey = u32;
        const HIST_DTYPE: Option<HistDtype> = None;
        const IS_F64: bool = false;
        #[inline(always)]
        fn to_f64(self) -> f64 {
            f64::from(self)
        }
        #[inline(always)]
        fn to_sort_key(self) -> u32 {
            super::f32_to_sortable_u32(self)
        }
        #[inline(always)]
        fn sort_key_to_f64(k: u32) -> f64 {
            f64::from(super::sortable_u32_to_f32(k))
        }
        #[inline]
        fn sort_keys(keys: &mut [u32]) {
            super::radix_sort_by_u32(keys, |&k| k);
        }
        #[inline]
        fn sort_cov_vals(items: &mut [(u32, f64)]) {
            super::radix_sort_by_u32(items, |&(k, _)| k);
        }
        #[inline]
        fn sort_weighted_vals(items: &mut [(u32, f64, f64)]) {
            super::radix_sort_by_u32(items, |&(k, _, _)| k);
        }
    }

    impl Sealed for f64 {
        type SortKey = u64;
        const HIST_DTYPE: Option<HistDtype> = Some(HistDtype::Float64);
        const IS_F64: bool = true;
        #[inline(always)]
        fn to_f64(self) -> f64 {
            self
        }
        #[inline(always)]
        fn to_sort_key(self) -> u64 {
            super::f64_to_sortable_u64(self)
        }
        #[inline(always)]
        fn sort_key_to_f64(k: u64) -> f64 {
            super::sortable_u64_to_f64(k)
        }
        #[inline]
        fn sort_keys(keys: &mut [u64]) {
            super::radix_sort_by_u64(keys, |&k| k);
        }
        #[inline]
        fn sort_cov_vals(items: &mut [(u64, f64)]) {
            super::radix_sort_by_u64(items, |&(k, _)| k);
        }
        #[inline]
        fn sort_weighted_vals(items: &mut [(u64, f64, f64)]) {
            super::radix_sort_by_u64(items, |&(k, _, _)| k);
        }
    }
}

#[inline(always)]
fn sortable_u64_to_f64(k: u64) -> f64 {
    let mask = (((k ^ 0x8000_0000_0000_0000) as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    f64::from_bits(k ^ mask)
}

/// Unbiased binary exponent `e` of a positive finite `f64` such that `x = m * 2^e` with
/// `1.0 <= m < 2.0`, including subnormals (`-1074 <= e <= -1023`).
#[inline]
fn f64_ilogb_pos(x: f64) -> i32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    if biased_exp != 0 {
        biased_exp - 1023
    } else {
        let mantissa = bits & 0x000f_ffff_ffff_ffff;
        let lz = mantissa.leading_zeros() as i32 - 12;
        -1023 - lz
    }
}

/// Exact normal power of two `2^exp` for `exp` in `-1022..=1022`.
#[inline]
fn pow2_normal(exp: i32) -> f64 {
    debug_assert!((-1022..=1022).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Conditioned power-of-two scaling parameters for shifted first/second moments (`mean` and
/// population `std`) around an anchor (the median) inside `[min, max]`.
///
/// Using an exact normal power of two (`mul = 2^scale_exp`, `unscale = 2^-scale_exp` with
/// `scale_exp ∈ [-1022, 1022]`) prevents reciprocal overflow on subnormal deviations
/// (`1.0 / subnormal = +inf`), avoids non-power-of-two scaling rounding error, and keeps
/// shifted moments exact under large offsets (e.g. `2^53`).
#[derive(Clone, Copy)]
struct ShiftedMomentScale {
    anchor: f64,
    anchor_scaled: f64,
    mul: f64,
    unscale: f64,
    pre_scale: bool,
}

impl ShiftedMomentScale {
    /// Outside `2^-400..=2^400`, rescale deviations by an exact power of two so `d^2`
    /// never underflows to subnormal/zero or overflows `f64::MAX` even across `2^64` samples.
    const RESCALE_EXP_LIMIT: i32 = 400;

    #[inline]
    fn new(min: f64, max: f64, anchor: f64) -> Self {
        let diff_hi = (max - anchor).abs();
        let diff_lo = (min - anchor).abs();
        let pre_scale = !diff_hi.is_finite() || !diff_lo.is_finite();
        let scale_exp = if pre_scale {
            let max_abs = min.abs().max(max.abs());
            (-f64_ilogb_pos(max_abs)).clamp(-1022, 1022)
        } else {
            let max_diff = diff_hi.max(diff_lo);
            if max_diff == 0.0 {
                0
            } else {
                let exp = f64_ilogb_pos(max_diff);
                if exp.abs() > Self::RESCALE_EXP_LIMIT {
                    (-exp).clamp(-1022, 1022)
                } else {
                    0
                }
            }
        };
        let mul = pow2_normal(scale_exp);
        let unscale = pow2_normal(-scale_exp);
        Self {
            anchor,
            anchor_scaled: anchor * mul,
            mul,
            unscale,
            pre_scale,
        }
    }

    #[inline]
    fn diff_scaled(self, v: f64) -> f64 {
        if self.pre_scale {
            v * self.mul - self.anchor_scaled
        } else {
            (v - self.anchor) * self.mul
        }
    }

    #[inline]
    fn finish(self, min: f64, max: f64, n_f: f64, sum_d: f64, sum_d2: f64) -> (f64, f64) {
        if min == max {
            return (min, 0.0);
        }
        let mean_d = sum_d / n_f;
        let mean = if self.pre_scale {
            ((self.anchor_scaled + mean_d) * self.unscale).clamp(min, max)
        } else {
            (self.anchor + mean_d * self.unscale).clamp(min, max)
        };
        let var_scaled = (sum_d2 / n_f - mean_d * mean_d).max(0.0);
        let std = (var_scaled.sqrt() * self.unscale).min(f64::MAX);
        (mean, std)
    }
}

impl BandStatsAcc {
    fn finalize_hist(
        hist: &mut [u64],
        denom_pixels: usize,
        transform: ValueTransform,
        opts: &StatsOptions,
        dtype: HistDtype,
    ) -> BandStats {
        let (unscale, scale, offset) = (transform.unscale(), transform.scale(), transform.offset());
        let to_val = |k: usize| -> f64 {
            if unscale {
                (k as f64) * scale + offset
            } else {
                k as f64
            }
        };
        if unscale {
            for (k, c) in hist.iter_mut().enumerate() {
                if *c > 0 && !to_val(k).is_finite() {
                    *c = 0;
                }
            }
        }
        let valid_px: usize = hist.iter().map(|&c| c as usize).sum();
        let masked_px = denom_pixels.saturating_sub(valid_px);
        let valid_pct = if denom_pixels > 0 {
            (valid_px as f64 / denom_pixels as f64) * 100.0
        } else {
            0.0
        };
        if valid_px == 0 {
            return BandStats::empty(StatCount::Int(masked_px), opts, dtype);
        }
        let reverse = unscale && scale < 0.0;
        let rank_med = quantile_rank(valid_px, 0.5);
        let p_ranks: Vec<usize> = opts
            .percentiles
            .iter()
            .map(|&p| quantile_rank(valid_px, p.clamp(0.0, 100.0) / 100.0))
            .collect();
        let mut p_vals: Vec<f64> = vec![f64::NAN; p_ranks.len()];

        let mut min = f64::NAN;
        let mut max = f64::NAN;
        let mut median = f64::NAN;
        let mut sum = 0.0f64;
        let mut cum = 0usize;
        let mut unique = 0usize;
        let mut maj_val = f64::NAN;
        let mut maj_cnt = 0usize;
        let mut min_val = f64::NAN;
        let mut min_cnt = usize::MAX;
        let filter = opts.categories();
        let categorical = opts.is_categorical();
        let mut cat_observed = Vec::new();

        let mut flush_run = |v: f64, c: usize| {
            unique += 1;
            if categorical {
                cat_observed.push((v, c as u64));
            }
            if c > maj_cnt {
                maj_cnt = c;
                maj_val = v;
            }
            if c < min_cnt {
                min_cnt = c;
                min_val = v;
            }
            if min.is_nan() {
                min = v;
            }
            max = v;
            let prev = cum;
            cum += c;
            if prev <= rank_med && rank_med < cum {
                median = v;
            }
            for (idx, &rk) in p_ranks.iter().enumerate() {
                if prev <= rk && rk < cum {
                    p_vals[idx] = v;
                }
            }
            sum += v * (c as f64);
        };

        // Coalesce adjacent histogram buckets whose scaled `f64` values collide (e.g. distinct
        // raw integers with tiny `scale` rounding to the same `offset`) so `unique`, categorical
        // counts, majority, and minority reflect the post-unscale distribution.
        let mut pending: Option<(f64, usize)> = None;
        let n = hist.len();
        for step in 0..n {
            let k = if reverse { n - 1 - step } else { step };
            let c = hist[k] as usize;
            if c == 0 {
                continue;
            }
            let raw_v = to_val(k);
            let v = if raw_v == 0.0 { 0.0 } else { raw_v };
            match pending {
                Some((pv, ref mut pc)) if pv.to_bits() == v.to_bits() => {
                    *pc += c;
                }
                Some((pv, pc)) => {
                    flush_run(pv, pc);
                    pending = Some((v, c));
                }
                None => {
                    pending = Some((v, c));
                }
            }
        }
        if let Some((pv, pc)) = pending {
            flush_run(pv, pc);
        }

        let n_f = valid_px as f64;
        // Accumulate shifted, power-of-two-conditioned moments around the median (matching
        // `finalize_sorted`) so subnormal deviations never overflow reciprocals and large
        // offsets (e.g. `2^53`) preserve exact `std`.
        let moment_scale = ShiftedMomentScale::new(min, max, median);
        let mut sum_d = 0.0f64;
        let mut sum_d2 = 0.0f64;
        // Each distinct value goes to numpy's bin with its whole count.
        let edges = opts.hist_edges(Some((min, max)), dtype);
        let bins = edges.as_deref().unwrap_or_default();
        let mut counts = vec![0; bins.len().saturating_sub(1)];
        let mut ascending = AscendingBins::new(bins);
        for (k, &c) in hist.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let v = to_val(k);
            let cf = c as f64;
            let d = moment_scale.diff_scaled(v);
            sum_d += d * cf;
            sum_d2 += d * d * cf;
            let bin = if reverse {
                bin_of(bins, v)
            } else {
                ascending.bin_of(v)
            };
            if let Some(bin) = bin {
                counts[bin] += c;
            }
        }
        let (mean, std) = moment_scale.finish(min, max, n_f, sum_d, sum_d2);
        let histogram = if categorical {
            Some(Histogram::Categorical(categorical_pairs(
                &cat_observed,
                filter,
            )))
        } else {
            edges.map(|edges| Histogram::Numeric {
                counts: counts.iter().map(|&c| c as f64).collect(),
                edges,
            })
        };
        BandStats {
            min: Some(StatScalar::from(min)),
            max: Some(StatScalar::from(max)),
            mean: Some(mean),
            count: StatCount::Int(valid_px),
            sum,
            std: Some(std),
            median: Some(StatScalar::from(median)),
            majority: Some(StatScalar::from(maj_val)),
            minority: Some(StatScalar::from(min_val)),
            unique: Some(StatCount::Int(unique)),
            valid_percent: (valid_pct * 100.0).round() / 100.0,
            masked_pixels: StatCount::Int(masked_px),
            valid_pixels: StatCount::Int(valid_px),
            percentiles: opts
                .percentiles
                .iter()
                .zip(p_vals.iter())
                .map(|(&p, &pv)| (p, Some(StatScalar::from(pv))))
                .collect(),
            categories: histogram_categories(&histogram),
            histogram,
            measure: GeomMeasure::None,
            residual_pixel_set: false,
        }
    }

    fn finalize_sorted<T>(
        mut vals: Vec<T>,
        denom_pixels: usize,
        opts: &StatsOptions,
        dtype: HistDtype,
        sort_vals: impl FnOnce(&mut [T]),
    ) -> BandStats
    where
        T: Copy + PartialEq + Into<StatScalar>,
    {
        let numeric = |v: T| v.into().as_f64();
        let valid_px = vals.len();
        let masked_px = denom_pixels.saturating_sub(valid_px);
        let valid_pct = if denom_pixels > 0 {
            (valid_px as f64 / denom_pixels as f64) * 100.0
        } else {
            0.0
        };
        if valid_px == 0 {
            return BandStats::empty(StatCount::Int(masked_px), opts, dtype);
        }
        sort_vals(&mut vals);
        let min = vals[0];
        let max = vals[valid_px - 1];
        let min_f: f64 = numeric(min);
        let max_f: f64 = numeric(max);
        // Centering variance around the median removes DC offset in one pass (avoiding a
        // second full DRAM scan over `vals` while preserving numerical stability) and exact
        // power-of-two scaling prevents overflow/underflow across subnormal and extreme ranges.
        let anchor_f: f64 = numeric(vals[valid_px / 2]);
        let moment_scale = ShiftedMomentScale::new(min_f, max_f, anchor_f);
        let mut unique = 0usize;
        let mut maj_val = min;
        let mut maj_cnt = 0usize;
        let mut min_val = min;
        let mut min_cnt = usize::MAX;
        let mut run_val = min;
        let mut run_cnt = 0usize;
        let filter = opts.categories();
        let categorical = opts.is_categorical();
        let mut cat_observed = Vec::new();
        // Process in L1-resident 256-element blocks (identical sum/variance arithmetic
        // whether `categorical` is true or false):
        // (1) 4-way unrolled sum/variance loop auto-vectorizes cleanly with AVX2/NEON FMAs,
        // (2) run-length scan reuses the hot L1 block with zero extra DRAM traffic.
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut d0 = 0.0f64;
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        let mut d3 = 0.0f64;
        let mut q0 = 0.0f64;
        let mut q1 = 0.0f64;
        let mut q2 = 0.0f64;
        let mut q3 = 0.0f64;
        let diff_scaled = |vf: f64| -> f64 { moment_scale.diff_scaled(vf) };
        let mut flush_run = |val: T, cnt: usize| {
            unique += 1;
            if categorical {
                cat_observed.push((val, cnt as u64));
            }
            if cnt > maj_cnt {
                maj_cnt = cnt;
                maj_val = val;
            }
            if cnt < min_cnt {
                min_cnt = cnt;
                min_val = val;
            }
        };
        for block in vals.chunks(256) {
            let (chunks, remainder) = block.as_chunks::<4>();
            for &[c0, c1, c2, c3] in chunks {
                let v0 = numeric(c0);
                let v1 = numeric(c1);
                let v2 = numeric(c2);
                let v3 = numeric(c3);
                s0 += v0;
                s1 += v1;
                s2 += v2;
                s3 += v3;
                let x0 = diff_scaled(v0);
                let x1 = diff_scaled(v1);
                let x2 = diff_scaled(v2);
                let x3 = diff_scaled(v3);
                d0 += x0;
                d1 += x1;
                d2 += x2;
                d3 += x3;
                q0 += x0 * x0;
                q1 += x1 * x1;
                q2 += x2 * x2;
                q3 += x3 * x3;
            }
            for &v in remainder {
                let vf = numeric(v);
                s0 += vf;
                let x = diff_scaled(vf);
                d0 += x;
                q0 += x * x;
            }
            // Fast O(1) skip when the entire sorted block is a single constant run.
            let first = block[0];
            if first == block[block.len() - 1] {
                if first == run_val {
                    run_cnt += block.len();
                } else {
                    flush_run(run_val, run_cnt);
                    run_val = first;
                    run_cnt = block.len();
                }
            } else {
                for &v in block {
                    if v == run_val {
                        run_cnt += 1;
                    } else {
                        flush_run(run_val, run_cnt);
                        run_val = v;
                        run_cnt = 1;
                    }
                }
            }
        }
        let sum = (s0 + s1) + (s2 + s3);
        let sum_d = (d0 + d1) + (d2 + d3);
        let sum_d2 = (q0 + q1) + (q2 + q3);
        flush_run(run_val, run_cnt);
        let n_f = valid_px as f64;
        let (mean, std) = moment_scale.finish(min_f, max_f, n_f, sum_d, sum_d2);
        let edges = opts.hist_edges(Some((min_f, max_f)), dtype);
        let median = vals[quantile_rank(valid_px, 0.5)];
        let p_vals: Vec<T> = opts
            .percentiles
            .iter()
            .map(|&p| vals[quantile_rank(valid_px, p.clamp(0.0, 100.0) / 100.0)])
            .collect();
        let histogram = if categorical {
            Some(Histogram::Categorical(categorical_pairs(
                &cat_observed,
                filter,
            )))
        } else {
            edges.map(|edges| {
                let counts = sorted_bin_ranges(&vals, &edges, |&v| numeric(v))
                    .iter()
                    .map(|r| r.len() as f64)
                    .collect();
                Histogram::Numeric { counts, edges }
            })
        };
        BandStats {
            min: Some(min.into()),
            max: Some(max.into()),
            mean: Some(mean),
            count: StatCount::Int(valid_px),
            sum,
            std: Some(std),
            median: Some(median.into()),
            majority: Some(maj_val.into()),
            minority: Some(min_val.into()),
            unique: Some(StatCount::Int(unique)),
            valid_percent: (valid_pct * 100.0).round() / 100.0,
            masked_pixels: StatCount::Int(masked_px),
            valid_pixels: StatCount::Int(valid_px),
            percentiles: opts
                .percentiles
                .iter()
                .zip(p_vals.iter())
                .map(|(&p, &pv)| (p, Some(pv.into())))
                .collect(),
            categories: histogram_categories(&histogram),
            histogram,
            measure: GeomMeasure::None,
            residual_pixel_set: false,
        }
    }
}

/// Zero-based rank of a quantile fraction (0 to 1 inclusive) among `n` sorted values.
/// With unit pixel weights, rio-tiler selects the first value whose cumulative count
/// reaches `quantile_fraction * n`. An even count's median is the lower middle value.
///
/// See [`quantile_linear_type7`] for the full table of quantile rules used in this crate.
#[inline]
pub fn quantile_rank(n: usize, quantile_fraction: f64) -> usize {
    let target = quantile_fraction * n as f64;
    (target.ceil() as usize)
        .saturating_sub(1)
        .min(n.saturating_sub(1))
}

/// Linear-interpolated quantile (NumPy default / Hyndman-Fan type 7) on a sorted slice of finite
/// values, with probability `p` clamped to `[0.0, 1.0]`. Returns `NaN` for an empty slice.
///
/// # Quantile rules in this crate
///
/// | Rule | Function |
/// | --- | --- |
/// | Lower nearest rank (rio-tiler unweighted) | [`quantile_rank`] |
/// | Weighted step (rio-tiler weighted) | [`weighted_step_stats`] |
/// | Weighted midpoint-CDF interpolation | [`crate::weighted_stats`] (exact zonal statistics) |
/// | NumPy linear (Hyndman-Fan type 7) | [`quantile_linear_type7`] / [`quantile_linear_type7_f32`] |
///
/// `quantile_linear_type7(&[1.0, 2.0, 3.0, 4.0], 0.5) == 2.5`.
#[inline]
pub fn quantile_linear_type7<T: Copy + Into<f64>>(sorted: &[T], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0].into();
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    let a: f64 = sorted[lo].into();
    let b: f64 = sorted[hi].into();
    if frac == 0.0 {
        a
    } else if frac == 1.0 {
        b
    } else if frac == 0.5 {
        a.midpoint(b)
    } else if (a < 0.0) != (b < 0.0) {
        (1.0 - frac) * a + frac * b
    } else {
        a + frac * (b - a)
    }
}

/// `f32` wrapper for [`quantile_linear_type7`], promoting endpoints to `f64` before interpolating.
#[inline]
pub fn quantile_linear_type7_f32(sorted: &[f32], p: f64) -> f64 {
    quantile_linear_type7(sorted, p)
}

/// Overflow-safe Neumaier compensated summation step.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if t.is_finite() {
        if sum.abs() >= x.abs() {
            *comp += (*sum - t) + x;
        } else {
            *comp += (x - t) + *sum;
        }
        *sum = t;
    } else {
        *sum = t;
        *comp = 0.0;
    }
}

/// Overflow- and cancellation-resistant weighted `(mean, std)` over finite `(value, weight)` pairs.
///
/// Shift close values before subtracting their mean. Accumulate the first moment
/// exactly and scale the second moment by the exponent of each complete term.
pub(crate) fn weighted_mean_std(
    samples: impl Iterator<Item = (f64, f64)> + Clone,
    min_v: f64,
    max_v: f64,
    max_w: f64,
) -> (f64, f64) {
    if max_w <= 0.0 || !max_w.is_finite() || !min_v.is_finite() || !max_v.is_finite() {
        return (0.0, 0.0);
    }
    if min_v == max_v {
        return (min_v, 0.0);
    }
    let origin = if (min_v > 0.0 && max_v * 0.5 <= min_v) || (max_v < 0.0 && min_v * 0.5 >= max_v) {
        min_v.midpoint(max_v)
    } else {
        0.0
    };
    let mut mass = crate::exact_sum::Mass::default();
    let mut first = crate::exact_sum::ProductSum::default();
    for (v, w) in samples.clone() {
        if w > 0. {
            mass.add(w);
            first.add(w, v - origin);
        }
    }
    let (total, w_exp) = mass.total();
    let (m, e) = first.normalized();
    // Leave room for opposite-sign subtraction and keep subnormal offsets
    // precise until after the variance calculation.
    let max_dev = (max_v - origin).abs().max((min_v - origin).abs());
    let v_exp = f64_ilogb_pos(max_dev).min(0) + i32::from(max_dev > f64::MAX * 0.5);
    let center = ldexp_f64(m / total, e - w_exp - v_exp).clamp(
        ldexp_f64(min_v - origin, -v_exp),
        ldexp_f64(max_v - origin, -v_exp),
    );
    let mean = (origin + ldexp_f64(center, v_exp)).clamp(min_v, max_v);

    let (mut sum, mut comp) = (0., 0.);
    let mut scale = i32::MIN;
    for (v, w) in samples {
        if w <= 0. {
            continue;
        }
        let d = (ldexp_f64(v - origin, -v_exp) - center).abs();
        if d == 0. {
            continue;
        }
        let de = f64_ilogb_pos(d);
        let we = f64_ilogb_pos(w);
        let dm = ldexp_f64(d, -de);
        let term = ldexp_f64(w, -we) * dm * dm;
        let exp = we + 2 * de;
        if exp > scale {
            if sum != 0. {
                sum = ldexp_f64(sum, scale - exp);
                comp = ldexp_f64(comp, scale - exp);
            }
            scale = exp;
        }
        neumaier_add(&mut sum, &mut comp, ldexp_f64(term, exp - scale));
    }
    if sum == 0. {
        return (mean, 0.);
    }
    // Halve the exponent before rescaling so even an unrepresentable variance
    // can have a finite, nonzero standard deviation.
    let exp = scale - w_exp;
    let variance = ldexp_f64((sum + comp) / total, exp.rem_euclid(2));
    (mean, ldexp_f64(variance.sqrt(), v_exp + exp.div_euclid(2)))
}

/// Coverage-weighted band statistics using rio-tiler's weighted-step quantile rule
/// (`numpy.searchsorted(cumsum(weights), q * total)`).
///
/// Provides rio-tiler parity over a polygon's sub-pixel coverage grid: `values[i]` has weight
/// `coverage[i]`, zero-coverage cells (`coverage[i] == 0.0`) are excluded, and non-finite values
/// in covered cells are masked. Fails when the slices differ in length, any coverage weight is
/// negative or non-finite ([`Error::InvalidMeasure`]), or the histogram request is invalid.
pub fn weighted_step_stats(
    values: &[f64],
    coverage: &[f32],
    opts: &StatsOptions,
) -> Result<BandStats> {
    if values.len() != coverage.len() {
        return Err(Error::LengthMismatch {
            what: "coverage",
            expected: values.len(),
            actual: coverage.len(),
        });
    }
    opts.validate()?;
    if let Some(&w) = coverage.iter().find(|&&w| !(w.is_finite() && w >= 0.0)) {
        return Err(Error::InvalidMeasure {
            what: "coverage",
            value: f64::from(w),
        });
    }
    let mut pairs: Vec<(f64, f32)> = values
        .iter()
        .zip(coverage)
        .filter(|&(v, &w)| w > 0.0 && v.is_finite())
        .map(|(&v, &w)| (if v == 0.0 { 0.0 } else { v }, w))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let valid = pairs.len();
    let covered = coverage.iter().filter(|&&c| c > 0.0).count();
    let valid_percent = if covered == 0 {
        0.0
    } else {
        ((valid as f64 / covered as f64) * 100.0 * 100.0).round() / 100.0
    };

    let mut groups: Vec<(f64, u64)> = Vec::new();
    for &(v, _) in &pairs {
        if let Some((last, n)) = groups.last_mut()
            && *last == v
        {
            *n += 1;
        } else {
            groups.push((v, 1));
        }
    }
    let histogram = if opts.is_categorical() {
        Some(Histogram::Categorical(categorical_pairs(
            &groups,
            opts.categories(),
        )))
    } else {
        let min_max = pairs.first().zip(pairs.last()).map(|(a, b)| (a.0, b.0));
        let dtype = opts.hist_dtype().unwrap_or(HistDtype::Float64);
        opts.hist_edges(min_max, dtype).map(|edges| {
            let mut counts = vec![0.0; edges.len().saturating_sub(1)];
            let mut binner = AscendingBins::new(&edges);
            for &(v, _) in &pairs {
                if let Some(bin) = binner.bin_of(v) {
                    counts[bin] += 1.0;
                }
            }
            Histogram::Numeric { counts, edges }
        })
    };

    let mut stats = BandStats {
        min: None,
        max: None,
        mean: None,
        count: StatCount::Float(0.0),
        sum: 0.0,
        std: None,
        median: None,
        majority: None,
        minority: None,
        unique: Some(StatCount::Float(0.0)),
        valid_percent,
        masked_pixels: StatCount::Float((covered - valid) as f64),
        valid_pixels: StatCount::Float(valid as f64),
        percentiles: opts.percentiles.iter().map(|&p| (p, None)).collect(),
        categories: histogram_categories(&histogram),
        histogram,
        measure: GeomMeasure::None,
        residual_pixel_set: false,
    };
    if valid == 0 {
        return Ok(stats);
    }

    let (mut count_sum, mut count_comp) = (0.0_f64, 0.0_f64);
    let mut max_w = 0.0_f64;
    let mut max_prod = 0.0_f64;
    for &(v, w_f32) in &pairs {
        let w = f64::from(w_f32);
        neumaier_add(&mut count_sum, &mut count_comp, w);
        max_w = max_w.max(w);
        max_prod = max_prod.max((v * w).abs());
    }
    let count = count_sum + count_comp;
    if count <= 0.0 {
        return Ok(stats);
    }
    // Compensated sum; scale by a power of two when individual products approach `f64::MAX` so
    // opposite huge terms (e.g. `[-1e308, -1e308, 1e308, 1e308]`) cancel cleanly instead of
    // overflowing intermediate partial sums to `-inf + inf = NaN`.
    let sum = if max_prod > 1e290 || !max_prod.is_finite() {
        let (mut s, mut c) = (0.0_f64, 0.0_f64);
        for &(v, w_f32) in &pairs {
            let term = ldexp_f64(v, -512) * f64::from(w_f32);
            neumaier_add(&mut s, &mut c, term);
        }
        ldexp_f64(s + c, 512)
    } else {
        let (mut s, mut c) = (0.0_f64, 0.0_f64);
        for &(v, w_f32) in &pairs {
            neumaier_add(&mut s, &mut c, v * f64::from(w_f32));
        }
        s + c
    };
    let (mean, std) = weighted_mean_std(
        pairs.iter().map(|&(v, w)| (v, f64::from(w))),
        pairs[0].0,
        pairs[valid - 1].0,
        max_w,
    );

    let mut running = Vec::with_capacity(valid);
    let mut acc = 0f64;
    for p in &pairs {
        acc += f64::from(p.1);
        running.push(acc);
    }
    let total = acc;
    let quantile = |q: f64| -> f64 {
        if q >= 1.0 {
            return pairs[valid - 1].0;
        }
        let target = q * total;
        let at = running.partition_point(|c| *c < target).min(valid - 1);
        pairs[at].0
    };

    let most = groups.iter().map(|g| g.1).max().unwrap_or(0);
    let least = groups.iter().map(|g| g.1).min().unwrap_or(0);
    let first_with = |n: u64| {
        groups
            .iter()
            .find(|g| g.1 == n)
            .map_or(groups[0].0, |g| g.0)
    };

    stats.min = Some(StatScalar::F64(pairs[0].0));
    stats.max = Some(StatScalar::F64(pairs[valid - 1].0));
    stats.mean = Some(mean);
    stats.count = StatCount::Float(count);
    stats.sum = sum;
    stats.std = Some(std);
    stats.median = Some(StatScalar::F64(quantile(0.5)));
    stats.majority = Some(StatScalar::F64(first_with(most)));
    stats.minority = Some(StatScalar::F64(first_with(least)));
    stats.unique = Some(StatCount::Float(groups.len() as f64));
    stats.percentiles = opts
        .percentiles
        .iter()
        .map(|&p| (p, Some(StatScalar::F64(quantile(p / 100.0)))))
        .collect();
    Ok(stats)
}

#[inline(always)]
pub(crate) fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = (v + 0.0).to_bits();
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
pub(crate) fn sortable_u32_to_f32(k: u32) -> f32 {
    let mask = (((k ^ 0x8000_0000) as i32) >> 31) as u32 | 0x8000_0000;
    f32::from_bits(k ^ mask)
}

#[inline(always)]
pub(crate) fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = (v + 0.0).to_bits();
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

#[inline(always)]
fn scatter_pass<T: Copy>(
    data: &mut [T],
    tmp: &mut [T],
    in_tmp: &mut bool,
    counts: &mut [usize],
    bucket: impl Fn(&T) -> usize,
) {
    let mut sum = 0usize;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    let (src, dst): (&[T], &mut [T]) = if *in_tmp { (tmp, data) } else { (data, tmp) };
    for &item in src {
        let b = bucket(&item);
        let pos = counts[b];
        counts[b] = pos + 1;
        dst[pos] = item;
    }
    *in_tmp = !*in_tmp;
}

/// Fused-histogram 3-pass `11 + 11 + 10`-bit LSD radix sort keyed by an order-preserving `u32`:
/// computes all 3 histograms in ONE sequential read pass, skips uniform passes (e.g. narrow-range
/// floats where the top 10 bits are constant), and uses `O(N)` sequential-read scatter passes.
#[inline]
pub(crate) fn radix_sort_by_u32<T: Copy + Default>(data: &mut [T], key: impl Fn(&T) -> u32) {
    let n = data.len();
    if n < 512 {
        data.sort_unstable_by_key(|x| key(x));
        return;
    }

    // For >8 MiB slices (>2M elements), 2048-bucket 11-bit scatters exceed the 2048-entry
    // L2 sTLB and cause hardware page-table walks on every write. Using 256-bucket 8-bit
    // passes keeps all scatter streams well inside the L2 sTLB.
    if n > 2_097_152 {
        let mut c0 = [0usize; 256];
        let mut c1 = [0usize; 256];
        let mut c2 = [0usize; 256];
        let mut c3 = [0usize; 256];
        for item in data.iter() {
            let k = key(item);
            c0[(k & 0xFF) as usize] += 1;
            c1[((k >> 8) & 0xFF) as usize] += 1;
            c2[((k >> 16) & 0xFF) as usize] += 1;
            c3[(k >> 24) as usize] += 1;
        }
        return run_radix_passes(
            data,
            |v| u64::from(key(v)),
            [
                (0, 0xFF, &mut c0),
                (8, 0xFF, &mut c1),
                (16, 0xFF, &mut c2),
                (24, 0xFF, &mut c3),
            ],
        );
    }

    let mut c0 = [0usize; 2048];
    let mut c1 = [0usize; 2048];
    let mut c2 = [0usize; 1024];
    for item in data.iter() {
        let k = key(item);
        c0[(k & 0x7FF) as usize] += 1;
        c1[((k >> 11) & 0x7FF) as usize] += 1;
        c2[(k >> 22) as usize] += 1;
    }

    run_radix_passes(
        data,
        |v| u64::from(key(v)),
        [
            (0, 0x7FF, &mut c0),
            (11, 0x7FF, &mut c1),
            (22, 0x3FF, &mut c2),
        ],
    );
}

/// Sort finite `f32` slices in ascending numerical order using fused-histogram 3-pass
/// `11 + 11 + 10`-bit LSD radix sort (`O(N)`).
pub(crate) fn sort_f32_radix(data: &mut [f32]) {
    radix_sort_by_u32(data, |&v| f32_to_sortable_u32(v));
}

/// Fused-histogram LSD radix sort keyed by an order-preserving `u64`: computes all histograms in
/// one sequential pass, skips uniform passes (e.g. `f32`-promoted or narrow-range `f64`), and uses
/// `O(N)` sequential-read scatter passes.
#[inline]
pub(crate) fn radix_sort_by_u64<T: Copy + Default>(data: &mut [T], key: impl Fn(&T) -> u64) {
    let n = data.len();
    if n < 512 {
        data.sort_unstable_by_key(|x| key(x));
        return;
    }

    if n > 2_097_152 {
        let mut c0 = [0usize; 256];
        let mut c1 = [0usize; 256];
        let mut c2 = [0usize; 256];
        let mut c3 = [0usize; 256];
        let mut c4 = [0usize; 256];
        let mut c5 = [0usize; 256];
        let mut c6 = [0usize; 256];
        let mut c7 = [0usize; 256];
        for item in data.iter() {
            let k = key(item);
            c0[(k & 0xFF) as usize] += 1;
            c1[((k >> 8) & 0xFF) as usize] += 1;
            c2[((k >> 16) & 0xFF) as usize] += 1;
            c3[((k >> 24) & 0xFF) as usize] += 1;
            c4[((k >> 32) & 0xFF) as usize] += 1;
            c5[((k >> 40) & 0xFF) as usize] += 1;
            c6[((k >> 48) & 0xFF) as usize] += 1;
            c7[(k >> 56) as usize] += 1;
        }
        return run_radix_passes(
            data,
            key,
            [
                (0, 0xFF, &mut c0),
                (8, 0xFF, &mut c1),
                (16, 0xFF, &mut c2),
                (24, 0xFF, &mut c3),
                (32, 0xFF, &mut c4),
                (40, 0xFF, &mut c5),
                (48, 0xFF, &mut c6),
                (56, 0xFF, &mut c7),
            ],
        );
    }

    let mut c0 = [0usize; 2048];
    let mut c1 = [0usize; 2048];
    let mut c2 = [0usize; 2048];
    let mut c3 = [0usize; 2048];
    let mut c4 = [0usize; 1024];
    let mut c5 = [0usize; 1024];
    for item in data.iter() {
        let k = key(item);
        c0[(k & 0x7FF) as usize] += 1;
        c1[((k >> 11) & 0x7FF) as usize] += 1;
        c2[((k >> 22) & 0x7FF) as usize] += 1;
        c3[((k >> 33) & 0x7FF) as usize] += 1;
        c4[((k >> 44) & 0x3FF) as usize] += 1;
        c5[(k >> 54) as usize] += 1;
    }

    run_radix_passes(
        data,
        key,
        [
            (0, 0x7FF, &mut c0),
            (11, 0x7FF, &mut c1),
            (22, 0x7FF, &mut c2),
            (33, 0x7FF, &mut c3),
            (44, 0x3FF, &mut c4),
            (54, 0x3FF, &mut c5),
        ],
    );
}

/// Sort finite `f64` slices in ascending numerical order using fused-histogram LSD radix sort
/// (`O(N)`), skipping uniform passes (e.g. `f32`-promoted or integer-valued `f64` rasters skip the
/// bottom 2–3 passes).
pub(crate) fn sort_f64_radix(data: &mut [f64]) {
    radix_sort_by_u64(data, |&v| f64_to_sortable_u64(v));
}

fn run_radix_passes<T: Copy + Default, const N: usize>(
    data: &mut [T],
    key: impl Fn(&T) -> u64,
    passes: [(u32, u64, &mut [usize]); N],
) {
    let first = key(&data[0]);
    let n = data.len();
    let mut active = passes
        .into_iter()
        .filter(|(shift, mask, counts)| counts[((first >> shift) & mask) as usize] != n)
        .peekable();
    if active.peek().is_none() {
        return;
    }
    let mut tmp = vec![T::default(); n];
    let mut in_tmp = false;
    for (shift, mask, counts) in active {
        scatter_pass(data, &mut tmp, &mut in_tmp, counts, |item| {
            ((key(item) >> shift) & mask) as usize
        });
    }
    if in_tmp {
        data.copy_from_slice(&tmp);
    }
}

#[cfg(test)]
mod quantile_rank_tests;

#[cfg(test)]
mod band_stats_unit_tests;

/// TiTiler-shaped JSON for [`BandStats`], used by the tests to keep their wire-level
/// expectations readable. Not part of the API: shaping responses belongs to the caller.
#[cfg(test)]
pub(crate) mod test_json {
    use super::{BandStats, GeomMeasure, Histogram, StatCount, StatScalar};
    use serde_json::{Map, Value, json};

    fn scalar(v: Option<StatScalar>) -> Value {
        match v {
            Some(StatScalar::F32(v)) => json!(v),
            Some(StatScalar::F64(v)) => json!(v),
            Some(StatScalar::I64(v)) => json!(v),
            Some(StatScalar::U64(v)) => json!(v),
            None => Value::Null,
        }
    }

    fn count(c: StatCount) -> Value {
        match c {
            StatCount::Int(v) => json!(v),
            StatCount::Float(v) => json!(v),
        }
    }

    /// `percentile_2`, `percentile_2.5`, ...
    pub(crate) fn percentile_key(p: f64) -> String {
        if p.fract() == 0.0 {
            format!("percentile_{}", p as i64)
        } else {
            format!("percentile_{p}")
        }
    }

    /// The statistics object TiTiler would return (without `description`). Integer counts
    /// (unweighted statistics) serialize as JSON integers, and so do integral category labels.
    pub(crate) fn stats_json(s: &BandStats) -> Value {
        let int = matches!(s.count, StatCount::Int(_));
        let num = |v: f64| if int { json!(v as u64) } else { json!(v) };
        let label = |key: StatScalar| {
            let StatScalar::F64(v) = key else {
                return scalar(Some(key));
            };
            if int && v.fract() == 0.0 && v.abs() < 9.0e15 {
                json!(v as i64)
            } else {
                json!(v)
            }
        };
        let mut o = Map::new();
        o.insert("min".into(), scalar(s.min));
        o.insert("max".into(), scalar(s.max));
        o.insert("mean".into(), json!(s.mean));
        o.insert("count".into(), count(s.count));
        o.insert("sum".into(), json!(s.sum));
        o.insert("std".into(), json!(s.std));
        o.insert("median".into(), scalar(s.median));
        o.insert("majority".into(), scalar(s.majority));
        o.insert("minority".into(), scalar(s.minority));
        if let Some(u) = s.unique {
            o.insert("unique".into(), count(u));
        }
        o.insert("valid_percent".into(), json!(s.valid_percent));
        o.insert("masked_pixels".into(), count(s.masked_pixels));
        o.insert("valid_pixels".into(), count(s.valid_pixels));
        for &(p, v) in &s.percentiles {
            o.insert(percentile_key(p), scalar(v));
        }
        let hist = match &s.histogram {
            Some(Histogram::Numeric { counts, edges }) => {
                json!([counts.iter().map(|&c| num(c)).collect::<Vec<_>>(), edges])
            }
            Some(Histogram::Categorical(pairs)) => json!([
                pairs.iter().map(|&(_, c)| num(c)).collect::<Vec<_>>(),
                pairs.iter().map(|&(v, _)| label(v)).collect::<Vec<_>>(),
            ]),
            None => json!({"error": "histogram bins cannot be represented"}),
        };
        o.insert("histogram".into(), hist);
        if let Some(cats) = &s.categories {
            let counts: Map<String, Value> = cats
                .iter()
                .map(|c| (c.value.to_string(), num(c.count)))
                .collect();
            o.insert("categories".into(), Value::Object(counts));
            if cats.iter().any(|c| c.area_m2.is_some())
                || (cats.is_empty() && matches!(s.measure, GeomMeasure::Polygon { .. }))
            {
                let areas: Map<String, Value> = cats
                    .iter()
                    .map(|c| (c.value.to_string(), json!(c.area_m2)))
                    .collect();
                o.insert("category_areas".into(), Value::Object(areas));
            }
        }
        match s.measure {
            GeomMeasure::None => {}
            GeomMeasure::Polygon { area_m2 } => {
                o.insert("area".into(), json!(area_m2));
            }
            GeomMeasure::Line { length_m } => {
                o.insert("area".into(), Value::Null);
                o.insert("length".into(), json!(length_m));
            }
            GeomMeasure::Point => {
                o.insert("area".into(), Value::Null);
            }
        }
        Value::Object(o)
    }
}
