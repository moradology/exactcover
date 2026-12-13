//! Differential oracle for histogram-backed integer band statistics (`u8` / `u16`) under
//! extreme `ValueTransform` scale and offset parameters.
//!
//! Reference:
//! - Exact scaled-coordinate mean and population standard deviation (`ddof = 0`), where
//!   `std(scale * X + offset) == |scale| * std(X)` and `mean(scale * X + offset) == scale * mean(X) + offset`
//!   for all finite `scale`, `offset` such that every `x * scale + offset` is finite.
//! - Direct cross-path parity between the histogram accumulator (`SampleType::U8` / `SampleType::U16`
//!   -> `finalize_hist`) and the sorted `f64` accumulator (`BandStatsAcc::from_f64_vec` ->
//!   `finalize_sorted`) on identical physical `f64` sample values.
//!
//! Seed: `202612130932` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test hist_scale_offset_stats_oracle
//! ```

use exactcover::{BandData, BandStatsAcc, SampleType, StatsOptions, TileRegion, ValueTransform};

const SEED: u64 = 202612130932;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn exact_phys_mean_std(phys: &[f64]) -> (f64, f64) {
    let n = phys.len() as f64;
    let max_abs = phys.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / max_abs;
    let mean_s = phys.iter().map(|&v| v * inv).sum::<f64>() / n;
    let mean = mean_s * max_abs;
    let max_diff = phys
        .iter()
        .fold(0.0f64, |acc, &v| acc.max((v * inv - mean_s).abs()));
    if max_diff == 0.0 {
        return (mean, 0.0);
    }
    let inv_d = 1.0 / max_diff;
    let var_d = phys
        .iter()
        .map(|&v| {
            let d = (v * inv - mean_s) * inv_d;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var_d.sqrt() * max_diff * max_abs;
    (mean, std)
}

fn rel_close(got: f64, want: f64, tol: f64) -> bool {
    if !got.is_finite() || !want.is_finite() {
        return false;
    }
    if want == 0.0 {
        return got.abs() <= tol;
    }
    ((got - want) / want).abs() <= tol
}

#[test]
fn u8_histogram_stats_match_exact_scaled_mean_std_and_sorted_f64_path() {
    let mut rng = SplitMix64(SEED);
    let opts = StatsOptions::new();

    // Extreme tiny scales (variance underflow regime), extreme large scales (variance overflow
    // regime), and huge offsets (sum overflow regime), both positive and negative.
    let transforms: [(f64, f64); 14] = [
        (1e-160, 0.0),
        (-1e-160, 0.0),
        (1e-200, 0.0),
        (1e-300, 0.0),
        (1e-160, 1e-158),
        (1e155, 0.0),
        (-1e155, 0.0),
        (1e160, 0.0),
        (-1e160, 0.0),
        (1e200, 0.0),
        (1e305, 0.0),
        (-1e305, 0.0),
        (1.0, 1e308),
        (-1.0, -1e308),
    ];

    let mut total = 0usize;
    let mut failures = Vec::new();

    for &(scale, offset) in &transforms {
        let vt = ValueTransform::IDENTITY
            .with_scale_offset(scale, offset)
            .unwrap();
        for case_idx in 0..8usize {
            let n = match case_idx {
                0 => 2,
                1 => 3,
                2 => 16,
                3 => 64,
                _ => 128,
            };
            let pixels: Vec<u8> = match case_idx {
                // Binary extreme [0, 1]
                0 => vec![0, 1],
                // Constant band (must yield std == 0.0 and exact finite mean even at offset = ±1e308)
                1 => vec![0, 0, 0],
                // Spread across 0..=255
                2 => (0..n).map(|i| ((i * 17) & 0xff) as u8).collect(),
                _ => (0..n).map(|_| (rng.next() & 0xff) as u8).collect(),
            };

            let raw_f64: Vec<f64> = pixels.iter().map(|&v| f64::from(v)).collect();
            let phys_f64: Vec<f64> = raw_f64.iter().map(|&x| x * scale + offset).collect();
            if !phys_f64.iter().all(|v| v.is_finite()) {
                continue;
            }

            let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, n);
            acc.push_tile(
                &BandData::U8 {
                    data: std::borrow::Cow::Borrowed(&pixels),
                    nodata: None,
                },
                TileRegion::dense(n, 1),
            )
            .unwrap();
            let hist_stats = acc.finish(n, &opts).unwrap();

            let (want_mean, want_std) = exact_phys_mean_std(&phys_f64);
            let sorted_stats = BandStatsAcc::from_f64_vec(phys_f64, ValueTransform::IDENTITY)
                .finish(n, &opts)
                .unwrap();
            let got_mean = hist_stats.mean.unwrap();
            let got_std = hist_stats.std.unwrap();
            let sorted_mean = sorted_stats.mean.unwrap();
            let sorted_std = sorted_stats.std.unwrap();

            total += 2;
            if !rel_close(got_mean, want_mean, 1e-12) || !rel_close(got_mean, sorted_mean, 1e-12) {
                failures.push(format!(
                    "u8 mean scale={scale:e} offset={offset:e} case={case_idx}: hist={got_mean:e} sorted={sorted_mean:e} exact={want_mean:e}"
                ));
            }
            if !rel_close(got_std, want_std, 1e-12) || !rel_close(got_std, sorted_std, 1e-12) {
                failures.push(format!(
                    "u8 std scale={scale:e} offset={offset:e} case={case_idx}: hist={got_std:e} sorted={sorted_std:e} exact={want_std:e}"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "u8 histogram scale/offset oracle: {}/{total} checks failed (first 10):\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn u16_histogram_stats_match_exact_scaled_mean_std_and_sorted_f64_path() {
    let mut rng = SplitMix64(SEED ^ 0x5555_AAAA_1111_2222);
    let opts = StatsOptions::new();

    let transforms: [(f64, f64); 8] = [
        (1e-160, 0.0),
        (1e-250, 0.0),
        (1e155, 0.0),
        (-1e160, 0.0),
        (1e200, 0.0),
        (1e303, 0.0),
        (1.0, 1e308),
        (-1.0, -1e308),
    ];

    let mut total = 0usize;
    let mut failures = Vec::new();

    for &(scale, offset) in &transforms {
        let vt = ValueTransform::IDENTITY
            .with_scale_offset(scale, offset)
            .unwrap();
        let n = 64usize;
        let pixels: Vec<u16> = (0..n).map(|_| (rng.next() & 0xffff) as u16).collect();
        let raw_f64: Vec<f64> = pixels.iter().map(|&v| f64::from(v)).collect();
        let phys_f64: Vec<f64> = raw_f64.iter().map(|&x| x * scale + offset).collect();
        if !phys_f64.iter().all(|v| v.is_finite()) {
            continue;
        }

        let mut acc = BandStatsAcc::new(SampleType::Uint16, vt, n);
        acc.push_tile(
            &BandData::U16 {
                data: std::borrow::Cow::Borrowed(&pixels),
                nodata: None,
            },
            TileRegion::dense(n, 1),
        )
        .unwrap();
        let hist_stats = acc.finish(n, &opts).unwrap();

        let (want_mean, want_std) = exact_phys_mean_std(&phys_f64);
        let sorted_stats = BandStatsAcc::from_f64_vec(phys_f64, ValueTransform::IDENTITY)
            .finish(n, &opts)
            .unwrap();
        let got_mean = hist_stats.mean.unwrap();
        let got_std = hist_stats.std.unwrap();
        let sorted_mean = sorted_stats.mean.unwrap();
        let sorted_std = sorted_stats.std.unwrap();

        total += 2;
        if !rel_close(got_mean, want_mean, 1e-12) || !rel_close(got_mean, sorted_mean, 1e-12) {
            failures.push(format!(
                "u16 mean scale={scale:e} offset={offset:e}: hist={got_mean:e} sorted={sorted_mean:e} exact={want_mean:e}"
            ));
        }
        if !rel_close(got_std, want_std, 1e-12) || !rel_close(got_std, sorted_std, 1e-12) {
            failures.push(format!(
                "u16 std scale={scale:e} offset={offset:e}: hist={got_std:e} sorted={sorted_std:e} exact={want_std:e}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "u16 histogram scale/offset oracle: {}/{total} checks failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Regression oracle for #80 (part 1): post-ValueTransform infinities must be filtered
/// identically to float ingestion paths (`BandStatsAcc::from_f64_vec`).
#[test]
#[ignore = "tracks #80: finalize_hist retains post-transform ±inf"]
fn hist_filters_post_transform_infinities_80() {
    let opts = StatsOptions::default();
    let vt = ValueTransform::IDENTITY
        .with_scale_offset(1e308, 0.0)
        .unwrap();
    let raw = [0u8, 2u8];

    let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, 2);
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&raw),
            nodata: None,
        },
        TileRegion::dense(2, 1),
    )
    .unwrap();
    let hist = acc.finish(2, &opts).unwrap();
    let sorted = BandStatsAcc::from_f64_vec(vec![0.0, 2.0 * 1e308], ValueTransform::IDENTITY)
        .finish(2, &opts)
        .unwrap();

    assert_eq!(hist.valid_pixels, sorted.valid_pixels);
    assert_eq!(hist.max, sorted.max);
    assert_eq!(hist.mean, Some(0.0));
    assert_eq!(hist.std, Some(0.0));
}

/// Regression oracle for #80 (part 2): subnormal `max_diff < 5.56e-309` must not overflow
/// `inv_var_scale = 1.0 / var_scale` to `+inf` (producing `std = NaN` or `+inf`).
#[test]
#[ignore = "tracks #80: subnormal inv_var_scale overflows to +inf/NaN"]
fn hist_and_sorted_subnormal_std_no_reciprocal_overflow_80() {
    let opts = StatsOptions::default();
    for scale in [1e-309_f64, 1e-310, 1e-315] {
        let vt = ValueTransform::IDENTITY
            .with_scale_offset(scale, 0.0)
            .unwrap();
        let raw = [0u8, 1u8, 2u8];
        let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, 3);
        acc.push_tile(
            &BandData::U8 {
                data: std::borrow::Cow::Borrowed(&raw),
                nodata: None,
            },
            TileRegion::dense(3, 1),
        )
        .unwrap();
        let hist = acc.finish(3, &opts).unwrap();
        let phys: Vec<f64> = raw.iter().map(|&v| f64::from(v) * scale).collect();
        let sorted = BandStatsAcc::from_f64_vec(phys, ValueTransform::IDENTITY)
            .finish(3, &opts)
            .unwrap();

        let expected_std = (2.0_f64 / 3.0).sqrt() * scale;
        assert!(
            hist.std
                .is_some_and(|s| s.is_finite() && ((s - expected_std) / expected_std).abs() < 1e-6),
            "scale={scale:e}: hist.std={:?}, expected={expected_std:e}",
            hist.std
        );
        assert!(
            sorted
                .std
                .is_some_and(|s| s.is_finite() && ((s - expected_std) / expected_std).abs() < 1e-6),
            "scale={scale:e}: sorted.std={:?}, expected={expected_std:e}",
            sorted.std
        );
    }
}

/// Regression oracle for #80 (part 3): exact two-point analytical `std = |b - a| / 2`
/// under a large offset (`2^53`) where rounding the physical mean causes 41.4% std error.
#[test]
#[ignore = "tracks #80: large offset 2^53 causes 41.4% std error"]
fn hist_large_offset_two_point_exact_std_80() {
    let opts = StatsOptions::default();
    let offset = (1u64 << 53) as f64;
    let vt = ValueTransform::IDENTITY
        .with_scale_offset(2.0, offset)
        .unwrap();
    let raw = [0u8, 1u8];

    let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, 2);
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&raw),
            nodata: None,
        },
        TileRegion::dense(2, 1),
    )
    .unwrap();
    let hist = acc.finish(2, &opts).unwrap();
    let got_std = hist.std.unwrap();
    assert!(
        (got_std - 1.0).abs() < 1e-12,
        "expected exact population std 1.0, got {got_std}"
    );
}
