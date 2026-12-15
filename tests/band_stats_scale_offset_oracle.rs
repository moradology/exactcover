//! Differential oracle for `BandStatsAcc` scale/offset precision and post-scale finiteness
//! across all accumulation paths (`from_f32_vec`, `from_f64_vec`, `push_tile`, `push_tile_masked`,
//! `push_tile_coords`, and strided `push_tile`).
//!
//! Independent reference: evaluate `f64::from(v) * scale + offset` in double precision (matching
//! GDAL / rio-tiler physical unscaling), cast to the band's storage precision, and discard any
//! sample that is non-finite before or after scaling or matches raw `nodata`.
//!
//! Seed: `202612130512` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test band_stats_scale_offset_oracle
//! ```

use std::borrow::Cow;
use std::num::NonZeroUsize;

use exactcover::{
    BandData, BandStats, BandStatsAcc, SampleType, StatsOptions, TileRegion, ValueTransform,
};

const SEED: u64 = 2026_1213_0512;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

/// Exact Shewchuk floating-point expansion sum so the reference never suffers cancellation.
fn exact_sum(xs: &[f64]) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for &x in xs {
        let mut cur = x;
        let mut write = 0usize;
        for read in 0..partials.len() {
            let mut y = partials[read];
            if cur.abs() < y.abs() {
                std::mem::swap(&mut cur, &mut y);
            }
            let hi = cur + y;
            let lo = y - (hi - cur);
            if lo != 0.0 {
                partials[write] = lo;
                write += 1;
            }
            cur = hi;
        }
        partials.truncate(write);
        if cur != 0.0 {
            partials.push(cur);
        }
    }
    partials.into_iter().sum()
}

fn ref_f32_stats(
    vals: &[f32],
    nd: Option<f64>,
    scale: f64,
    offset: f64,
) -> (Option<f64>, Option<f64>, Option<f64>, usize) {
    let nd = nd
        .filter(|n| (f64::from(f32::MIN)..=f64::from(f32::MAX)).contains(n))
        .map(|n| n as f32);
    let mut kept: Vec<f64> = Vec::new();
    for &v in vals {
        let vf = f64::from(v);
        if !v.is_finite() || nd == Some(v) {
            continue;
        }
        let s = (vf * scale + offset) as f32;
        if s.is_finite() {
            kept.push(f64::from(s));
        }
    }
    if kept.is_empty() {
        return (None, None, None, 0);
    }
    let min = kept.iter().copied().fold(f64::INFINITY, f64::min);
    let max = kept.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = exact_sum(&kept) / (kept.len() as f64);
    (Some(min), Some(max), Some(mean), kept.len())
}

fn ref_f64_stats(
    vals: &[f64],
    nd: Option<f64>,
    scale: f64,
    offset: f64,
) -> (Option<f64>, Option<f64>, Option<f64>, usize) {
    let mut kept: Vec<f64> = Vec::new();
    for &v in vals {
        if !v.is_finite() || nd == Some(v) {
            continue;
        }
        let s = v * scale + offset;
        if s.is_finite() {
            kept.push(s);
        }
    }
    if kept.is_empty() {
        return (None, None, None, 0);
    }
    let min = kept.iter().copied().fold(f64::INFINITY, f64::min);
    let max = kept.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = exact_sum(&kept) / (kept.len() as f64);
    (Some(min), Some(max), Some(mean), kept.len())
}

fn check_stats(
    label: &str,
    got: &BandStats,
    exp: (Option<f64>, Option<f64>, Option<f64>, usize),
    failures: &mut Vec<String>,
) {
    let (emin, emax, emean, ecount) = exp;
    let approx = |a: Option<f64>, b: Option<f64>, extra_tol: f64| -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.is_finite()
                    && y.is_finite()
                    && (x - y).abs() <= y.abs() * 1e-5 + extra_tol + 1e-12
            }
            _ => false,
        }
    };
    let max_abs = emin
        .map(f64::abs)
        .unwrap_or(0.0)
        .max(emax.map(f64::abs).unwrap_or(0.0));
    let ok = approx(got.min.map(|s| s.as_f64()), emin, 0.0)
        && approx(got.max.map(|s| s.as_f64()), emax, 0.0)
        && approx(got.mean, emean, max_abs * 1e-12)
        && got.std.is_none_or(f64::is_finite)
        && got.sum.is_finite()
        && got.count.as_f64() == ecount as f64;
    if !ok {
        failures.push(format!(
            "{label}: got=(min={:?}, max={:?}, mean={:?}, std={:?}, count={}) exp=(min={emin:?}, max={emax:?}, mean={emean:?}, count={ecount})",
            got.min, got.max, got.mean, got.std, got.count
        ));
    }
}

#[test]
fn f32_scale_offset_precision_and_overflow_oracle() {
    let mut rng = SplitMix64(SEED);
    let opts = StatsOptions::default();
    let mut failures = Vec::new();
    let mut total = 0usize;

    // Cases where f64->f32 premature narrowing of (scale, offset) or missing post-scale
    // finiteness checks corrupt BandStats across all 5 f32 accumulation paths:
    //   1. `scale = 1e40_f64` (finite in f64, +Inf in f32): 0.0 * 1e40 + 5.0 == 5.0 (not NaN!),
    //      1e-40 * 1e40 + 5.0 == 6.0 (not +Inf!).
    //   2. `scale = 1e-40_f64` (finite in f64, 0.0 in f32): 1e38 * 1e-40 == 0.01 (not 0.0!).
    //   3. `scale = 100.0, offset = 0.0` with `1e38_f32`: overflows f32 to +Inf and must be
    //      discarded rather than polluting mean/max/std with Inf/NaN.
    //   4. High-precision f64 cancellation: `v * 1e-5 + (-1e-5 * 100_000.0)`.
    type F32Scenario = (&'static str, f64, f64, Option<f64>, Vec<f32>);
    let scenarios: [F32Scenario; 6] = [
        (
            "decimal_nodata_before_scale",
            2.0,
            1.0,
            Some(-999.9),
            vec![-999.9, 1.0, 2.0, -999.9, 3.0, 4.0, 5.0, f32::NAN, 6.0],
        ),
        (
            "large_f64_scale_zero_and_subnormal",
            1e40,
            5.0,
            None,
            vec![0.0, 1e-40, 2e-40, 0.0, 1e-40, 3e-40, 0.0, 1e-40, 2e-40],
        ),
        (
            "tiny_f64_scale_large_f32",
            1e-40,
            0.0,
            None,
            vec![1e38, 2e38, 3e38, -1e38, 0.0, 1e38, 2e38, 3e38, 1e38],
        ),
        (
            "post_scale_f32_overflow",
            100.0,
            0.0,
            Some(-9999.0),
            vec![1.0, 2.0, 1e38, -9999.0, 3.0, -1e38, 4.0, f32::NAN, 5.0],
        ),
        (
            "all_overflow_after_scale",
            1e10,
            0.0,
            None,
            vec![1e35, -1e35, 2e35, -2e35, 1e35, 1e35, 1e35, 1e35, 1e35],
        ),
        (
            "large_f64_offset_cancellation",
            1.0,
            -16_777_216.0,
            None,
            vec![
                16_777_216.0,
                16_777_218.0,
                16_777_220.0,
                16_777_216.0,
                16_777_218.0,
                16_777_220.0,
                16_777_216.0,
                16_777_218.0,
                16_777_220.0,
            ],
        ),
    ];

    for (name, scale, offset, nd, vals) in scenarios {
        let mut transform = ValueTransform::IDENTITY
            .with_scale_offset(scale, offset)
            .unwrap();
        if let Some(n) = nd {
            transform = transform.with_nodata(n);
        }
        let exp = ref_f32_stats(&vals, nd, scale, offset);

        // Path 1: from_f32_vec
        total += 1;
        let s1 = BandStatsAcc::from_f32_vec(vals.clone(), transform)
            .finish(vals.len(), &opts)
            .unwrap();
        check_stats(&format!("{name}/from_f32_vec"), &s1, exp, &mut failures);

        // Path 2: push_tile (unmasked dense 3x3)
        total += 1;
        let mut acc2 = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
        acc2.push_tile(
            &BandData::F32(Cow::Borrowed(&vals)),
            TileRegion::dense(3, 3),
        )
        .unwrap();
        let s2 = acc2.finish(vals.len(), &opts).unwrap();
        check_stats(&format!("{name}/push_tile"), &s2, exp, &mut failures);

        // Path 3: push_tile_masked (all-1 mask)
        total += 1;
        let mask = [1u8; 9];
        let mut acc3 = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
        acc3.push_tile_masked(
            &BandData::F32(Cow::Borrowed(&vals)),
            TileRegion::dense(3, 3),
            &mask,
        )
        .unwrap();
        let s3 = acc3.finish(vals.len(), &opts).unwrap();
        check_stats(&format!("{name}/push_tile_masked"), &s3, exp, &mut failures);

        // Path 4: push_tile_coords (3x3)
        total += 1;
        let mut acc4 = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
        acc4.push_tile_coords(
            &BandData::F32(Cow::Borrowed(&vals)),
            3,
            &[0, 1, 2],
            &[0, 1, 2],
        )
        .unwrap();
        let s4 = acc4.finish(vals.len(), &opts).unwrap();
        check_stats(&format!("{name}/push_tile_coords"), &s4, exp, &mut failures);

        // Path 5: strided push_tile (step=1 via TileRegion::strided)
        total += 1;
        let mut acc5 = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
        acc5.push_tile(
            &BandData::F32(Cow::Borrowed(&vals)),
            TileRegion::dense(3, 3).strided(0, 0, NonZeroUsize::new(1).unwrap()),
        )
        .unwrap();
        let s5 = acc5.finish(vals.len(), &opts).unwrap();
        check_stats(
            &format!("{name}/push_tile_strided"),
            &s5,
            exp,
            &mut failures,
        );
    }

    // Seeded randomized trials mixing subnormals, zeros, extremes, and extreme f64 scales
    let pool_vals: [f32; 8] = [0.0, -0.0, 1.0, -2.5, 1e-40, 1e38, -1e38, f32::NAN];
    let pool_scales: [f64; 6] = [1e-40, 1e-20, 0.5, 100.0, 1e20, 1e40];
    let pool_offsets: [f64; 4] = [0.0, 5.0, -100.0, 1e20];
    for trial in 0..40usize {
        let sc = pool_scales[rng.usize(pool_scales.len())];
        let off = pool_offsets[rng.usize(pool_offsets.len())];
        let vals: Vec<f32> = (0..16)
            .map(|_| pool_vals[rng.usize(pool_vals.len())])
            .collect();
        let transform = ValueTransform::IDENTITY.with_scale_offset(sc, off).unwrap();
        let exp = ref_f32_stats(&vals, None, sc, off);
        for (path_name, got) in [
            (
                "from_f32_vec",
                BandStatsAcc::from_f32_vec(vals.clone(), transform)
                    .finish(vals.len(), &opts)
                    .unwrap(),
            ),
            ("push_tile", {
                let mut acc = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
                acc.push_tile(
                    &BandData::F32(Cow::Borrowed(&vals)),
                    TileRegion::dense(4, 4),
                )
                .unwrap();
                acc.finish(vals.len(), &opts).unwrap()
            }),
            ("push_tile_masked", {
                let mut acc = BandStatsAcc::new(SampleType::Float32, transform, vals.len());
                acc.push_tile_masked(
                    &BandData::F32(Cow::Borrowed(&vals)),
                    TileRegion::dense(4, 4),
                    &[1u8; 16],
                )
                .unwrap();
                acc.finish(vals.len(), &opts).unwrap()
            }),
        ] {
            total += 1;
            check_stats(
                &format!("seeded_f32 trial={trial} sc={sc:e} off={off:e} {path_name}"),
                &got,
                exp,
                &mut failures,
            );
        }
    }

    assert!(
        failures.is_empty(),
        "f32 scale/offset oracle failed {}/{total} checks; first 10:\n{}",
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
fn f64_post_scale_overflow_is_discarded_across_paths() {
    let opts = StatsOptions::default();
    let mut failures = Vec::new();
    let mut total = 0usize;

    let scenarios: [(&str, f64, f64, Vec<f64>); 3] = [
        (
            "mixed_overflow",
            10.0,
            0.0,
            vec![1.0, 2.0, 1e308, -1e308, 3.0, 4.0, f64::NAN, 5.0, 6.0],
        ),
        (
            "offset_overflow",
            1.0,
            1e308,
            vec![
                -1e308, -1e308, 1e308, 1e308, -1e308, 1e308, -1e308, -1e308, -1e308,
            ],
        ),
        (
            "all_overflow",
            1e10,
            0.0,
            vec![
                1e305, -1e305, 2e305, -2e305, 1e305, 1e305, 1e305, 1e305, 1e305,
            ],
        ),
    ];

    for (name, scale, offset, vals) in scenarios {
        let transform = ValueTransform::IDENTITY
            .with_scale_offset(scale, offset)
            .unwrap();
        let exp = ref_f64_stats(&vals, None, scale, offset);

        total += 1;
        let s1 = BandStatsAcc::from_f64_vec(vals.clone(), transform)
            .finish(vals.len(), &opts)
            .unwrap();
        check_stats(&format!("{name}/from_f64_vec"), &s1, exp, &mut failures);

        total += 1;
        let mut acc2 = BandStatsAcc::new(SampleType::Float64, transform, vals.len());
        acc2.push_tile(
            &BandData::F64(Cow::Borrowed(&vals)),
            TileRegion::dense(3, 3),
        )
        .unwrap();
        let s2 = acc2.finish(vals.len(), &opts).unwrap();
        check_stats(&format!("{name}/push_tile"), &s2, exp, &mut failures);

        total += 1;
        let mut acc3 = BandStatsAcc::new(SampleType::Float64, transform, vals.len());
        acc3.push_tile_masked(
            &BandData::F64(Cow::Borrowed(&vals)),
            TileRegion::dense(3, 3),
            &[1u8; 9],
        )
        .unwrap();
        let s3 = acc3.finish(vals.len(), &opts).unwrap();
        check_stats(&format!("{name}/push_tile_masked"), &s3, exp, &mut failures);
    }

    assert!(
        failures.is_empty(),
        "f64 scale/offset oracle failed {}/{total} checks; first 10:\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
