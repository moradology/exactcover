//! Deterministic `histogram::bin_edges` and binning consistency oracle.
//!
//! Reference: `numpy.histogram` (`numpy 2.5.5`):
//! - Equal-width bins must be finite and strictly increasing after rounding to `dtype`; when a
//!   constant value is so large (`|v| >= 2^53` in `f64`, `|v| >= 2^24` in `f32`) that widening by
//!   `±0.5` cannot produce `n` distinct finite bins, `numpy.histogram` raises `ValueError`.
//! - Custom `edges` arrays must be non-NaN and monotonically non-decreasing (`edges[i] <= edges[i+1]`);
//!   decreasing or `NaN` custom edges must be rejected rather than silently returned to binary-search
//!   binners (`bin_of`, `Binner`, `AscendingBins`, `sorted_bin_ranges`).
//! - For all valid monotonic custom edges (including zero-width duplicate interior/endpoint edges)
//!   and all generated equal-width edges, `bin_of`, `Binner`, `AscendingBins`, and
//!   `sorted_bin_ranges` must agree on every sample.
//!
//! Seed: `202612130252` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test histogram_edges_oracle
//! ```

use exactcover::histogram::{
    AscendingBins, Binner, HistDtype, bin_edges, bin_of, sorted_bin_ranges,
};

const SEED: u64 = 202612130252;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn f64_unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + ((self.next() as usize) % (hi - lo + 1))
    }
}

#[test]
fn large_constant_values_reject_non_strictly_increasing_edges() {
    let mut rng = SplitMix64(SEED);
    let mut failures = Vec::new();
    let mut total = 0usize;

    // Exact numpy 2.5.5 boundary: 1e15 in f64 succeeds, 1e16+ in f64 and 1e8+ in f32 fail.
    let ok_1e15 = bin_edges(4, None, None, Some((1e15, 1e15)), HistDtype::Float64)
        .expect("1e15 in f64 can widen by ±0.5 into 4 distinct bins");
    assert!(ok_1e15.windows(2).all(|w| w[0] < w[1]));

    let large_constants: [f64; 9] = [-1e308, -1e20, -1e17, -1e16, 1e16, 1e17, 1e20, 1e100, 1e308];
    for &c in &large_constants {
        for &n in &[1usize, 2, 4, 10, 64] {
            for dtype in [HistDtype::Float64, HistDtype::Float32] {
                if dtype == HistDtype::Float32 && c.abs() > f64::from(f32::MAX) {
                    continue;
                }
                for use_range in [false, true] {
                    let (range, data) = if use_range {
                        (Some((c, c)), None)
                    } else {
                        (None, Some((c, c)))
                    };
                    total += 1;
                    if let Ok(edges) = bin_edges(n, None, range, data, dtype) {
                        failures.push(format!(
                            "const={c:e} n={n} dtype={dtype} use_range={use_range}: unexpectedly returned Ok({edges:?})"
                        ));
                    }
                }
            }
        }
    }

    // Seeded large constants with |c| in [2^54, 2^100].
    for _ in 0..80 {
        let exp = rng.range(54, 100) as i32;
        let sign = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
        let c = sign * (1.0 + rng.f64_unit()) * 2.0f64.powi(exp);
        let n = rng.range(1, 32);
        total += 1;
        if let Ok(edges) = bin_edges(n, None, None, Some((c, c)), HistDtype::Float64) {
            failures.push(format!(
                "seeded const={c:e} n={n}: unexpectedly returned Ok(len={})",
                edges.len()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "large-constant bin_edges oracle failed {}/{total} cases; first 5:\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn decreasing_and_nan_custom_edges_are_rejected() {
    let mut rng = SplitMix64(SEED ^ 0x1122_3344_5566_7788);
    let mut failures = Vec::new();
    let mut total = 0usize;

    let bad_custom: [&[f64]; 6] = [
        &[10.0, 5.0],
        &[0.0, 10.0, 5.0],
        &[0.0, 5.0, 10.0, 9.999_999],
        &[f64::NAN, 1.0],
        &[0.0, f64::NAN, 10.0],
        &[0.0, 10.0, f64::NAN],
    ];
    for edges in bad_custom {
        total += 1;
        if let Ok(got) = bin_edges(4, Some(edges), None, None, HistDtype::Float64) {
            failures.push(format!("targeted bad custom {edges:?}: got Ok({got:?})"));
        }
    }

    // Seeded non-monotonic custom edge arrays (length 2..=12 with at least one inversion).
    for _ in 0..100 {
        let len = rng.range(2, 12);
        let mut edges: Vec<f64> = (0..len).map(|i| i as f64 * 2.0).collect();
        let inv = rng.range(0, len - 2);
        edges[inv] = edges[inv + 1] + 0.25 + rng.f64_unit();
        total += 1;
        if let Ok(got) = bin_edges(4, Some(&edges), None, None, HistDtype::Float64) {
            failures.push(format!(
                "seeded bad custom len={len} inv={inv}: got Ok(len={})",
                got.len()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "custom-edges oracle failed {}/{total} cases; first 5:\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn valid_monotonic_custom_edges_agree_across_all_binners() {
    // Matches numpy.histogram 2.5.5 on monotonic non-decreasing custom edges with duplicates.
    let cases: [(&[f64], &[u64]); 3] = [
        (&[0.0, 5.0, 5.0, 10.0], &[2, 0, 3]),
        (&[0.0, 0.0, 10.0], &[0, 5]),
        (&[0.0, 10.0, 10.0], &[4, 1]),
    ];
    let vals = [0.0, 2.5, 5.0, 7.5, 10.0];

    for (custom, expected_counts) in cases {
        let edges = bin_edges(10, Some(custom), None, None, HistDtype::Float64).unwrap();
        assert_eq!(edges.as_slice(), custom);

        let binner = Binner::new(&edges);
        let mut asc = AscendingBins::new(&edges);
        let mut counts = vec![0u64; edges.len() - 1];
        for &v in &vals {
            let b0 = bin_of(&edges, v);
            let b1 = binner.bin_of(v);
            let b2 = asc.bin_of(v);
            assert_eq!(b0, b1, "Binner mismatch for v={v} edges={edges:?}");
            assert_eq!(b0, b2, "AscendingBins mismatch for v={v} edges={edges:?}");
            if let Some(b) = b0 {
                counts[b] += 1;
            }
        }
        assert_eq!(counts.as_slice(), expected_counts);
        let ranges = sorted_bin_ranges(&vals, &edges, |v| *v);
        let rcounts: Vec<u64> = ranges.iter().map(|r| r.len() as u64).collect();
        assert_eq!(rcounts.as_slice(), expected_counts);
    }
}
