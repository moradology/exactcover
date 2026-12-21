//! `numpy.histogram`-compatible bin edges and binning (matching rio-tiler's `get_array_statistics`).
//!
//! - Equal bins: the edges are `numpy.linspace(first, last, n + 1)`, i.e. `k * ((last - first) / n)
//!   + first` with the last edge set to `last` exactly. `first, last` are the request's `range`, or
//!   else the data's least and greatest values, widened to `first - 0.5 .. last + 0.5` when they are
//!   equal (and `0 .. 1` when there is no data).
//! - numpy works the edges in the data's type when that is float32 (`linspace(..., dtype=float32)`)
//!   and in float64 otherwise. Between the data's own float32 least and greatest values the step and
//!   every edge are float32 arithmetic; between a range given in the request (Python floats) the
//!   edges are worked in float64 and cast to float32.
//! - A value lands in bin `i` when `edges[i] <= v < edges[i + 1]`, the last bin also holding a value
//!   equal to its upper edge; values outside `edges[0] ..= edges[n]` are dropped. This is what
//!   numpy's index estimate settles to after its correction against the edges, and it is the rule
//!   for custom edges (`bins` given as a list), where `range` is ignored.

use std::ops::Range;

/// The type numpy builds equal-width bin edges in: float32 for float32 data, float64 for any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistDtype {
    /// Edges computed in `f32`.
    Float32,
    /// Edges computed in `f64`.
    Float64,
}

impl HistDtype {
    /// The edge type numpy uses for a band read with this sample type. rio-tiler casts a band to
    /// float32 when it applies scales and offsets, so an unscaled band of any type is float32.
    pub fn for_sample_type(st: crate::band_data::SampleType, unscale: bool) -> Self {
        use crate::band_data::SampleType;
        if matches!(st, SampleType::Float32 | SampleType::ComplexFloat32)
            || (unscale && !matches!(st, SampleType::Float64 | SampleType::ComplexFloat64))
        {
            Self::Float32
        } else {
            Self::Float64
        }
    }

    /// The edge type for values whose source type is not known: whole numbers are taken to be an
    /// integer band (float64 edges), anything else a float32 band.
    pub fn infer(values: impl IntoIterator<Item = f32>) -> Self {
        if values
            .into_iter()
            .all(|v| !v.is_finite() || v.fract() == 0.0)
        {
            Self::Float64
        } else {
            Self::Float32
        }
    }

    /// numpy dtype name: `"float32"` or `"float64"`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
}

impl std::fmt::Display for HistDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`HistDtype`] from a string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseHistDtypeError {
    input: String,
}

impl ParseHistDtypeError {
    /// The rejected input.
    pub fn input(&self) -> &str {
        &self.input
    }
}

impl std::fmt::Display for ParseHistDtypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unknown histogram dtype '{}' (expected one of: float32, float64)",
            self.input
        )
    }
}

impl std::error::Error for ParseHistDtypeError {}

impl std::str::FromStr for HistDtype {
    type Err = ParseHistDtypeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => Ok(Self::Float32),
            "float64" | "f64" => Ok(Self::Float64),
            _ => Err(ParseHistDtypeError { input: s.into() }),
        }
    }
}

/// The bin edges `numpy.histogram` makes. `custom` edges (two or more) are returned as given;
/// otherwise `bins` equal bins span `range`, or the data's `min ..= max` (`None` when there is no
/// data). Generated edges must be finite and strictly increasing after rounding to the
/// requested precision. Returns an error if the range cannot accommodate that many bins.
pub fn bin_edges(
    bins: usize,
    custom: Option<&[f64]>,
    range: Option<(f64, f64)>,
    data_min_max: Option<(f64, f64)>,
    dtype: HistDtype,
) -> Result<Vec<f64>, crate::Error> {
    if let Some(edges) = custom
        && edges.len() >= 2
    {
        if !edges.iter().all(|x| !x.is_nan()) || !edges.windows(2).all(|w| w[0] <= w[1]) {
            return Err(crate::Error::InvalidInput(
                "custom histogram bin edges must be non-NaN and monotonically increasing".into(),
            ));
        }
        return Ok(edges.to_vec());
    }
    let n = bins.max(1);
    let (mut first, mut last) = range.or(data_min_max).unwrap_or((0.0, 1.0));
    let native_f32 = dtype == HistDtype::Float32 && range.is_none() && data_min_max.is_some();
    if native_f32 {
        first = f64::from(first as f32);
        last = f64::from(last as f32);
    }
    if first == last {
        first -= 0.5;
        last += 0.5;
    }
    let step32 = (last as f32 - first as f32) / n as f32;
    let step = (last - first) / n as f64;
    let cast = |v: f64| {
        if dtype == HistDtype::Float32 && first.abs().max(last.abs()) <= f64::from(f32::MAX) {
            f64::from(v as f32)
        } else {
            v
        }
    };
    let make_edges = |native: bool| {
        (0..=n)
            .map(|k| {
                if k == n {
                    cast(last)
                } else if native {
                    f64::from(k as f32 * step32 + first as f32)
                } else if step.is_normal() {
                    cast(k as f64 * step + first)
                } else {
                    let t = k as f64 / n as f64;
                    cast(if (last - first).is_finite() {
                        first + t * (last - first)
                    } else {
                        first * (1.0 - t) + last * t
                    })
                }
            })
            .collect::<Vec<_>>()
    };
    let increasing =
        |e: &[f64]| e.iter().all(|x| x.is_finite()) && e.windows(2).all(|w| w[0] < w[1]);
    // Preserve NumPy float32 rounding on ordinary ranges. A rounded step can
    // collapse or overshoot the last bins even when all edges are representable.
    if native_f32 && step32.is_normal() {
        let edges = make_edges(true);
        if increasing(&edges) {
            return Ok(edges);
        }
    }
    let edges = make_edges(false);
    if increasing(&edges) {
        Ok(edges)
    } else {
        Err(crate::Error::InvalidInput(format!(
            "{n} distinct histogram bins cannot be represented between {first} and {last} in {dtype}"
        )))
    }
}

/// The bin of `v` among `edges` (two or more, increasing), or `None` when `v` is non-finite or
/// outside them.
#[inline]
pub fn bin_of(edges: &[f64], v: f64) -> Option<usize> {
    let n = edges.len().checked_sub(1).filter(|&n| n > 0)?;
    if !(v.is_finite() && v >= edges[0] && v <= edges[n]) {
        return None;
    }
    Some(edges[1..n].partition_point(|&e| e <= v))
}

/// [`bin_of`] for values that arrive in ascending order: a pointer walks up the edges instead of
/// searching them for each value.
#[derive(Debug)]
pub struct AscendingBins<'a> {
    edges: &'a [f64],
    bin: usize,
}

impl<'a> AscendingBins<'a> {
    /// Walk the ascending bin `edges` (`n + 1` edges for `n` bins) from the first bin.
    pub fn new(edges: &'a [f64]) -> Self {
        Self { edges, bin: 0 }
    }

    /// The bin of `v`, which is not below any value given before.
    #[inline]
    pub fn bin_of(&mut self, v: f64) -> Option<usize> {
        let n = self.edges.len().checked_sub(1).filter(|&n| n > 0)?;
        if !(v.is_finite() && v >= self.edges[0] && v <= self.edges[n]) {
            return None;
        }
        while self.bin + 1 < n && v >= self.edges[self.bin + 1] {
            self.bin += 1;
        }
        Some(self.bin)
    }
}

/// [`bin_of`] with a constant-time guess for evenly spaced edges and binary search on a miss.
#[derive(Debug)]
pub struct Binner<'a> {
    edges: &'a [f64],
    n: usize,
    scale: f64,
    /// The outer edges, cut to finite values (NaN without bins): one range test then also drops
    /// NaN and infinities.
    first: f64,
    last: f64,
}

impl<'a> Binner<'a> {
    /// Prepare a binner over ascending bin `edges` (`n + 1` edges for `n` bins).
    pub fn new(edges: &'a [f64]) -> Self {
        let n = edges.len().saturating_sub(1);
        let span = if n > 0 { edges[n] - edges[0] } else { 0.0 };
        let scale = if span > 0.0 && span.is_finite() {
            n as f64 / span
        } else {
            0.0
        };
        let (first, last) = if n > 0 {
            (edges[0], edges[n])
        } else {
            (f64::NAN, f64::NAN)
        };
        Self {
            edges,
            n,
            scale,
            first: if first == f64::NEG_INFINITY {
                f64::MIN
            } else {
                first
            },
            last: if last == f64::INFINITY {
                f64::MAX
            } else {
                last
            },
        }
    }

    /// The bin that `v`, within the edges, would be in if they were even. It never falls as `v`
    /// rises.
    #[inline]
    fn guess(&self, v: f64) -> usize {
        // The scaled offset is never negative, so the cheaper signed conversion saturates to
        // the same bin.
        (((v - self.first) * self.scale) as i64 as usize).min(self.n - 1)
    }

    /// The bin of `v` with numpy semantics (last bin closed), or `None` when `v` is non-finite or
    /// outside the edges.
    #[inline]
    pub fn bin_of(&self, v: f64) -> Option<usize> {
        let (e, n) = (self.edges, self.n);
        if !(v >= self.first && v <= self.last) {
            return None;
        }
        let i = self.guess(v);
        if e[i] <= v && (i + 1 == n || v < e[i + 1]) {
            Some(i)
        } else {
            bin_of(e, v)
        }
    }

    /// For uneven edges, whose bins the guess misses: how many of the edges between bins have a
    /// lower guess than each bin (and all of them, last), for [`Self::count_among`]. `None` where
    /// a plain search is as fast: for even or few edges, and when most edges share one guess.
    fn edges_below(&self) -> Option<Vec<usize>> {
        let (e, n) = (self.edges, self.n);
        let even = |i: usize| self.guess(e[i]).abs_diff(i) < 2;
        if n < 16 || (1..8).all(|k| even(k * (n / 8))) {
            return None;
        }
        let mut below = vec![0; n + 1];
        for &e in &e[1..n] {
            below[self.guess(e) + 1] += 1;
        }
        if below.iter().any(|&same| same > n / 4 * 3) {
            return None;
        }
        for i in 0..n {
            below[i + 1] += below[i];
        }
        Some(below)
    }

    /// Add `values` to the `counts` of their bins, searching only the few edges with the same
    /// guess: guesses never fall, so edges with a lower one lie below the value and those with a
    /// higher one above it.
    ///
    /// Out of line, as beside the loop for even edges it cost that one an instruction per value.
    #[inline(never)]
    fn count_among(&self, below: &[usize], values: &[f32], counts: &mut [u64]) {
        for v in values.iter().map(|&v| v as f64) {
            if v >= self.first && v <= self.last {
                let i = self.guess(v);
                let (lo, hi) = (below[i], below[i + 1]);
                let edges = &self.edges[1 + lo..1 + hi];
                counts[lo + edges.partition_point(|&e| e <= v)] += 1;
            }
        }
    }
}

/// numpy's histogram counts of `values` in any order (non-finite values skipped), shared with a
/// few threads when there are many. `edges` must ascend.
pub fn unsorted_counts(values: &[f32], edges: &[f64]) -> Vec<u64> {
    let n = edges.len().saturating_sub(1);
    // Fewer than about four values per bin do not repay the table.
    let below = if values.len() / 4 < n {
        None
    } else {
        Binner::new(edges).edges_below()
    };
    let count = |counts: &mut [u64], values: &[f32]| {
        // Of a length known to hold every bin, which spares a check per value.
        let counts = &mut counts[..n];
        let binner = Binner::new(edges);
        if let Some(below) = &below {
            return binner.count_among(below, values, counts);
        }
        for &v in values {
            if let Some(b) = binner.bin_of(v as f64) {
                counts[b] += 1;
            }
        }
    };
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if values.len() >= 1 << 18 {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        // Threads only pay while CPUs sit idle. Another count already running in this process
        // holds a CPU and would want threads of its own, so then (or when the process may use
        // just one CPU) this call counts alone.
        static RUNNING: AtomicUsize = AtomicUsize::new(0);
        struct Running;
        impl Drop for Running {
            fn drop(&mut self) {
                RUNNING.fetch_sub(1, Relaxed);
            }
        }
        let alone = RUNNING.fetch_add(1, Relaxed) == 0;
        let _running = Running;
        // A helper has a count per bin to clear and add up, which few values do not repay.
        let most = match values.len() / n.max(1) {
            0 => 0,
            1..16 if values.len() < 1 << 20 => 4,
            _ => 7,
        };
        let spare = || std::thread::available_parallelism().map_or(0, |cpus| cpus.get() - 1);
        let helpers = if alone && most > 0 {
            most.min(spare())
        } else {
            0
        };
        if helpers > 0 {
            // The calling thread and its helpers claim chunks of 2^14 values until none are
            // left, so a helper that waits for a CPU (or cannot start) leaves its share to the
            // others. Counts are integers, so the order they are added in does not matter.
            //
            // Each counts into a vector of its own, whose ends keep the counts out of cache
            // lines (pairs of them on some CPUs) that the others read, such as those of `edges`.
            const ENDS: usize = 128 / size_of::<u64>();
            let bins = ENDS..ENDS + n;
            let next = AtomicUsize::new(0);
            let claim = || {
                let mut counts = vec![0u64; bins.end + ENDS];
                while let Some(chunk) = values.chunks(1 << 14).nth(next.fetch_add(1, Relaxed)) {
                    count(&mut counts[bins.clone()], chunk);
                }
                counts
            };
            let mut counts = std::thread::scope(|s| {
                let start = |_| std::thread::Builder::new().spawn_scoped(s, claim).ok();
                let helpers: Vec<_> = (0..helpers).map_while(start).collect();
                let mut counts = claim();
                for helper in helpers {
                    let more = helper
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    counts.iter_mut().zip(more).for_each(|(c, m)| *c += m);
                }
                counts
            });
            counts.truncate(bins.end);
            counts.drain(..bins.start);
            return counts;
        }
    }
    let mut counts = vec![0u64; n];
    count(&mut counts, values);
    counts
}

/// [`unsorted_counts`] with each value counted by its weight, values whose weight is not above
/// `min_weight` left out.
pub fn unsorted_weighted_counts(
    values: &[f32],
    weights: &[f64],
    min_weight: f64,
    edges: &[f64],
) -> Vec<f64> {
    let binner = Binner::new(edges);
    let mut counts = vec![0.0f64; edges.len().saturating_sub(1)];
    for (&v, &w) in values.iter().zip(weights) {
        if w > min_weight
            && let Some(b) = binner.bin_of(v as f64)
        {
            counts[b] += w;
        }
    }
    counts
}

/// For values sorted ascending (in `f64::total_cmp` order), the index range of the finite values
/// in each bin of `edges`.
pub fn sorted_bin_ranges<T>(
    sorted: &[T],
    edges: &[f64],
    value: impl Fn(&T) -> f64,
) -> Vec<Range<usize>> {
    let n = edges.len().saturating_sub(1);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    // Restrict binary searches to the contiguous finite subslice, skipping any leading
    // `-NaN` / `-Inf` and trailing `+Inf` / `+NaN` under `f64::total_cmp` ordering.
    let lo_finite = sorted.partition_point(|t| value(t).total_cmp(&f64::NEG_INFINITY).is_le());
    let hi_finite = lo_finite
        + sorted[lo_finite..].partition_point(|t| value(t).total_cmp(&f64::INFINITY).is_lt());
    let finite = &sorted[lo_finite..hi_finite];
    let mut start = finite.partition_point(|t| value(t) < edges[0]);
    for bin in 0..n {
        let hi = edges[bin + 1];
        let rest = &finite[start..];
        let end = start
            + if bin + 1 < n {
                rest.partition_point(|t| value(t) < hi)
            } else {
                rest.partition_point(|t| value(t) <= hi)
            };
        out.push((lo_finite + start)..(lo_finite + end));
        start = end;
    }
    out
}

#[cfg(test)]
mod tests;
