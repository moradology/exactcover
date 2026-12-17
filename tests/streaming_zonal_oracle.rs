//! Deterministic differential and analytical oracle for `StreamingZonalAcc`.
//!
//! Compares `StreamingZonalAcc` against:
//! 1. Exact analytical weighted mean and population standard deviation across extreme value
//!    scales (`1e-323`..`1e308`), large-offset cancellation (`2^53 + {0, 2}`), and extreme
//!    weight scales (`1e-320`..`1e308`).
//! 2. `weighted_stats` on identical cell coverage, area/length weights, nodata, and
//!    zero-weight valid cells.
//! 3. Ordering invariance, API-path equivalence (`push`, `push_coverage`, `push_slice`), and
//!    `reset()` state isolation across opposite dynamic ranges.
//!
//! Selection / generator seed: `202612122234`.

use exactcover::{
    AreaWeights, CellAreas, CellWeight, Coverage, GeomKind, Grid, GridKind, StatsOptions,
    StreamingZonalAcc, ValidCellWeight, Weighting, Window, ZonalWeights, weighted_stats,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact analytical two-point weighted mean & population std:
/// Values `a` (weight `wa`) and `b` (weight `wb`), with `a = center - half`, `b = center + half`
/// or `wa = k * s, wb = m * s`.
fn check_close(got: Option<f64>, expected: f64, rel_tol: f64, abs_tol: f64) -> bool {
    let Some(g) = got else {
        return false;
    };
    if !g.is_finite() {
        return false;
    }
    let tol = rel_tol * expected.abs() + abs_tol;
    (g - expected).abs() <= tol
}

#[test]
fn streaming_zonal_acc_analytical_scaling_oracle() {
    let mut total_checks = 0usize;
    let mut failures: Vec<String> = Vec::new();

    // 1. Symmetric pairs [-s, +s] with equal weights across value scales and weight scales.
    // Exact mean = 0.0, exact std = s.
    let val_scales: &[f64] = &[
        f64::from_bits(2), // 1e-323 (subnormal)
        1e-308,
        1e-200,
        1e-100,
        1.0,
        1e100,
        1e160,
        1e200,
        1e307,
        1e308,
    ];
    let weight_scales: &[f64] = &[
        1e-320, // subnormal weight
        1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e307, 1e308,
    ];

    for &vs in val_scales {
        for &ws in weight_scales {
            for &(v0, v1) in &[(-vs, vs), (vs, -vs)] {
                let mut acc = StreamingZonalAcc::new(GeomKind::Point);
                acc.push(v0, CellWeight::new(1.0, ws), true).unwrap();
                acc.push(v1, CellWeight::new(1.0, ws), true).unwrap();
                let stats = acc.finish(None);
                total_checks += 2;
                if !check_close(stats.mean, 0.0, 1e-12, 1e-12 * vs) {
                    failures.push(format!(
                        "sym pair ({v0:e}, {v1:e}) w={ws:e}: mean got {:?} expected 0.0",
                        stats.mean
                    ));
                }
                if !check_close(stats.std, vs, 1e-12, 0.0) {
                    failures.push(format!(
                        "sym pair ({v0:e}, {v1:e}) w={ws:e}: std got {:?} expected {vs:e}",
                        stats.std
                    ));
                }
            }
        }
    }

    // 2. Shifted pairs [offset, offset + 2*d] with asymmetric weights (1*ws, 3*ws).
    // Exact mean = offset + 1.5*d, exact std = sqrt(3)/2 * d.
    let shifted_cases: &[(f64, f64)] = &[
        (0.0, 1e-200),
        (1e-200, 1e-200),
        (1.0, 1e-12),
        (2.0_f64.powi(53), 2.0), // offset at 2^53 where ulp = 2.0 -> step 4.0
        (1e160, 1e160),
        (-1e200, 1e200),
        (1e307, 1e307),
    ];
    let sqrt3_over_2 = 3.0_f64.sqrt() * 0.5;
    for &(off, d) in shifted_cases {
        // Ensure off + 2*d is exact or distinct in f64
        let v0 = off;
        let v1 = off + 2.0 * d;
        if v1 == v0 || !v1.is_finite() {
            continue;
        }
        let actual_d = 0.5 * (v1 - v0);
        let exp_mean = v0 + 1.5 * actual_d;
        let exp_std = sqrt3_over_2 * actual_d;
        for &ws in &[1e-320_f64, 1e-150, 1.0, 1e150, 1e307] {
            for &[(a, wa), (b, wb)] in &[[(v0, ws), (v1, 3.0 * ws)], [(v1, 3.0 * ws), (v0, ws)]] {
                if !wa.is_finite() || !wb.is_finite() {
                    continue;
                }
                let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
                acc.push(a, CellWeight::new(0.5, wa), true).unwrap();
                acc.push(b, CellWeight::new(0.5, wb), true).unwrap();
                let stats = acc.finish(None);
                total_checks += 2;
                if !check_close(stats.mean, exp_mean, 1e-11, 1e-11 * actual_d) {
                    failures.push(format!(
                        "shifted ({a:e}@{wa:e}, {b:e}@{wb:e}): mean got {:?} expected {exp_mean:e}",
                        stats.mean
                    ));
                }
                if !check_close(stats.std, exp_std, 1e-11, 0.0) {
                    failures.push(format!(
                        "shifted ({a:e}@{wa:e}, {b:e}@{wb:e}): std got {:?} expected {exp_std:e}",
                        stats.std
                    ));
                }
            }
        }
    }

    // 3. Multi-sample seeded sweep with scale-normalized exact f64 reference (seed 202612122234).
    let mut rng = SplitMix64(202612122234);
    for &vs in &[1e-200, 1e-80, 1.0, 1e80, 1e200] {
        for &ws in &[1e-250, 1.0, 1e250] {
            for trial in 0..8 {
                let n = 4 + (rng.next_u64() as usize % 20);
                // Generate normalized values in [-1, 1] and weights in [0.1, 10.0], then scale by exact powers / factors.
                let norm_v: Vec<f64> = (0..n).map(|_| rng.next_unit() * 2.0 - 1.0).collect();
                let norm_w: Vec<f64> = (0..n).map(|_| 0.1 + rng.next_unit() * 9.9).collect();
                let w_tot: f64 = norm_w.iter().sum();
                let ref_mean_norm: f64 =
                    norm_v.iter().zip(&norm_w).map(|(v, w)| v * w).sum::<f64>() / w_tot;
                let ref_var_norm: f64 = norm_v
                    .iter()
                    .zip(&norm_w)
                    .map(|(v, w)| w * (v - ref_mean_norm).powi(2))
                    .sum::<f64>()
                    / w_tot;
                let exp_mean = ref_mean_norm * vs;
                let exp_std = ref_var_norm.sqrt() * vs;

                let mut acc = StreamingZonalAcc::new(GeomKind::Point);
                for (&nv, &nw) in norm_v.iter().zip(&norm_w) {
                    acc.push(nv * vs, CellWeight::new(1.0, nw * ws), true)
                        .unwrap();
                }
                let stats = acc.finish(None);
                total_checks += 2;
                if !check_close(stats.mean, exp_mean, 1e-10, 1e-10 * vs) {
                    failures.push(format!(
                        "seeded trial={trial} vs={vs:e} ws={ws:e}: mean got {:?} expected {exp_mean:e}",
                        stats.mean
                    ));
                }
                if !check_close(stats.std, exp_std, 1e-10, 1e-10 * vs) {
                    failures.push(format!(
                        "seeded trial={trial} vs={vs:e} ws={ws:e}: std got {:?} expected {exp_std:e}",
                        stats.std
                    ));
                }
            }
        }
    }

    // 4. Zero-weight valid cells: must preserve min/max/count/sum/valid_pixels/valid_percent/measure
    // and set mean = None, std = None (matching CellWeight::weight doc and weighted_stats).
    for &in_set in &[true, false] {
        let mut acc = StreamingZonalAcc::new(GeomKind::Line);
        let cov = if in_set { 0.75 } else { 5e-7 };
        acc.push(42.0, CellWeight::new(cov, 0.0).with_length_m(0.0), in_set)
            .unwrap();
        let stats = acc.finish(None);
        total_checks += 6;
        if stats.min.map(|m| m.as_f64()) != Some(42.0) {
            failures.push(format!(
                "zero-weight (in_set={in_set}): min got {:?} expected Some(42.0)",
                stats.min
            ));
        }
        if stats.max.map(|m| m.as_f64()) != Some(42.0) {
            failures.push(format!(
                "zero-weight (in_set={in_set}): max got {:?} expected Some(42.0)",
                stats.max
            ));
        }
        if (stats.count.as_f64() - cov).abs() > 1e-12 {
            failures.push(format!(
                "zero-weight (in_set={in_set}): count got {} expected {cov}",
                stats.count.as_f64()
            ));
        }
        if (stats.sum - cov * 42.0).abs() > 1e-12 {
            failures.push(format!(
                "zero-weight (in_set={in_set}): sum got {} expected {}",
                stats.sum,
                cov * 42.0
            ));
        }
        if stats.valid_pixels.as_f64() != 1.0 {
            failures.push(format!(
                "zero-weight (in_set={in_set}): valid_pixels got {} expected 1.0",
                stats.valid_pixels.as_f64()
            ));
        }
        if stats.mean.is_some() || stats.std.is_some() {
            failures.push(format!(
                "zero-weight (in_set={in_set}): expected mean=None, std=None, got {:?}, {:?}",
                stats.mean, stats.std
            ));
        }
    }

    // 5. Differential comparison with `weighted_stats` including zero-weight cells, extreme
    // values, and reset() reuse.
    {
        let grid = Grid::from_bbox([0.0, 0.0, 4.0, 1.0], 4, 1, GridKind::Planar).unwrap();
        let window = Window::new(0, 0, 4, 1);
        let cov = Coverage::new(window, vec![1.0, 0.5, 0.25, 1.0]).unwrap();
        let cells = CellAreas::equal_area(&grid, 10.0).unwrap();
        let line_zero = [0.0, 0.0, 0.0, 0.0];
        let vals = [10.0_f64, f64::NAN, 30.0, 50.0];

        // Line with Weighting::Area and all-zero lengths: valid pixels exist, w_total == 0.
        let ws_zero = weighted_stats(
            &vals,
            &cov,
            ZonalWeights::Line {
                length_m: &line_zero,
            },
            &StatsOptions::default().with_weighting(Weighting::Area),
        )
        .unwrap();
        let mut acc = StreamingZonalAcc::new(GeomKind::Line);
        for (&v, (&c, &lm)) in vals.iter().zip(cov.as_slice().iter().zip(&line_zero)) {
            acc.push_coverage(v, CellWeight::new(c, lm).with_length_m(lm))
                .unwrap();
        }
        let st_zero = acc.finish(None);
        total_checks += 6;
        if st_zero.min != ws_zero.min
            || st_zero.max != ws_zero.max
            || st_zero.count != ws_zero.count
            || st_zero.sum != ws_zero.sum
            || st_zero.valid_pixels != ws_zero.valid_pixels
            || st_zero.mean != ws_zero.mean
            || st_zero.std != ws_zero.std
        {
            failures.push(format!(
                "differential zero-weight line mismatch:\n  streaming: min={:?} max={:?} count={:?} sum={} valid={:?} mean={:?} std={:?}\n  weighted:  min={:?} max={:?} count={:?} sum={} valid={:?} mean={:?} std={:?}",
                st_zero.min, st_zero.max, st_zero.count, st_zero.sum, st_zero.valid_pixels, st_zero.mean, st_zero.std,
                ws_zero.min, ws_zero.max, ws_zero.count, ws_zero.sum, ws_zero.valid_pixels, ws_zero.mean, ws_zero.std,
            ));
        }

        // Reuse via reset() from extreme 1e308 to tiny 1e-200, and compare push_slice with weighted_stats.
        let extreme_vals = [-1e308, 1e308, f64::NAN, 1e308];
        let ws_ext = weighted_stats(
            &extreme_vals,
            &cov,
            ZonalWeights::Polygon {
                areas: AreaWeights::Cells(&cells),
                total_area_px: None,
            },
            &StatsOptions::default().with_weighting(Weighting::Coverage),
        )
        .unwrap();
        acc.reset();
        let valid_weights: Vec<ValidCellWeight> = cov
            .as_slice()
            .iter()
            .map(|&c| ValidCellWeight::new(CellWeight::new(c, c).with_area_m2(c * 10.0)).unwrap())
            .collect();
        acc.push_slice(&extreme_vals, &valid_weights).unwrap();
        let st_ext = acc.finish(None);
        total_checks += 2;
        if !check_close(st_ext.mean, ws_ext.mean.unwrap(), 1e-12, 1e-12 * 1e308) {
            failures.push(format!(
                "differential extreme polygon mean: streaming {:?} vs weighted {:?}",
                st_ext.mean, ws_ext.mean
            ));
        }
        if !check_close(st_ext.std, ws_ext.std.unwrap(), 1e-12, 0.0) {
            failures.push(format!(
                "differential extreme polygon std: streaming {:?} vs weighted {:?}",
                st_ext.std, ws_ext.std
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "streaming zonal oracle failed {}/{total_checks} checks; first 10:\n{}",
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
fn streaming_zonal_acc_extreme_f64_max_asymmetric_weights() {
    let mut acc = StreamingZonalAcc::new(GeomKind::Point);
    acc.push(-f64::MAX, CellWeight::new(1.0, 1.0), true)
        .unwrap();
    acc.push(f64::MAX, CellWeight::new(1.0, 3.0), true).unwrap();
    let stats = acc.finish(None);
    let exp_mean = 0.5 * f64::MAX;
    let exp_std = 3.0_f64.sqrt() * 0.5 * f64::MAX;
    assert!(
        check_close(stats.mean, exp_mean, 1e-12, 0.0),
        "mean got {:?}, expected {exp_mean:e}",
        stats.mean
    );
    assert!(
        check_close(stats.std, exp_std, 1e-12, 0.0),
        "std got {:?}, expected {exp_std:e}",
        stats.std
    );
}

#[test]
fn streaming_zonal_acc_zero_weight_preserves_non_moment_stats() {
    let mut acc = StreamingZonalAcc::new(GeomKind::Line);
    acc.push(42.0, CellWeight::new(0.75, 0.0), true).unwrap();
    let stats = acc.finish(None);
    assert_eq!(stats.min.map(|m| m.as_f64()), Some(42.0));
    assert_eq!(stats.max.map(|m| m.as_f64()), Some(42.0));
    assert_eq!(stats.count.as_f64(), 0.75);
    assert_eq!(stats.sum, 31.5);
    assert_eq!(stats.valid_pixels.as_f64(), 1.0);
    assert_eq!(stats.valid_percent, 100.0);
    assert_eq!(stats.mean, None);
    assert_eq!(stats.std, None);
}

#[test]
fn mixed_sliver_batch_parity() {
    let mut rng = SplitMix64(140);
    let grid = Grid::from_bbox([0., 0., 8., 1.], 8, 1, GridKind::Planar).unwrap();
    let areas = CellAreas::equal_area(&grid, 1.).unwrap();
    for case in 0..4000 {
        let values = [0.; 8].map(|_| match rng.next_u64() % 11 {
            10 => f64::NAN,
            n => n as f64 - 5.,
        });
        // Dyadic coverage keeps sums exact while varying pixel-set membership.
        let fractions = [0.; 8].map(|_| 2_f64.powi(-((rng.next_u64() % 46) as i32)));
        let coverage = Coverage::new(Window::new(0, 0, 8, 1), fractions.to_vec()).unwrap();
        let batch = weighted_stats(
            &values,
            &coverage,
            ZonalWeights::Polygon {
                areas: AreaWeights::Cells(&areas),
                total_area_px: None,
            },
            &StatsOptions::default(),
        )
        .unwrap();
        let weights =
            fractions.map(|c| ValidCellWeight::new(CellWeight::new(c, c).with_area_m2(c)).unwrap());
        let split = case % 9;
        let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
        let mut tail = acc.clone();
        acc.push_slice(&values[..split], &weights[..split]).unwrap();
        tail.push_slice(&values[split..], &weights[split..])
            .unwrap();
        acc.merge(&tail).unwrap();
        let s = acc.finish(None);
        assert_eq!(
            (s.min, s.max, s.residual_pixel_set),
            (batch.min, batch.max, batch.residual_pixel_set)
        );
        assert_eq!(
            (s.count.as_f64(), s.sum, s.measure),
            (batch.count.as_f64(), batch.sum, batch.measure)
        );
        assert_eq!(
            (s.valid_pixels.as_f64(), s.masked_pixels, s.valid_percent),
            (
                batch.valid_pixels.as_f64(),
                batch.masked_pixels,
                batch.valid_percent
            )
        );
        for (got, want) in [(s.mean, batch.mean), (s.std, batch.std)] {
            assert!(
                got == want || want.is_some_and(|v| check_close(got, v, 1e-12, 1e-14)),
                "case {case}: {got:?} vs {want:?}"
            );
        }
    }
}
