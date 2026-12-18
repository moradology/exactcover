//! Allocation proof for `StreamingZonalAcc`: the exact sum keeps ordinary raster data in place,
//! so per-zone accumulation, merging and `finish` never touch the heap.
//!
//! Kept in a single-test binary so `StatsAlloc`'s process-wide counters are never perturbed by
//! concurrent test-harness threads.

use std::alloc::System;

use exactcover::{CellWeight, GeomKind, StreamingZonalAcc, ValidCellWeight};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn streaming_zonal_acc_does_not_allocate_for_raster_data() {
    // One variable per zone of 64 cells: f32 temperatures (in kelvin, or rescaled by 1e-15,
    // 1e12 or 1e30, which moves the fixed-point part's anchor), integer reflectances, or
    // full-precision values from 1e-6 to 1e5. Interior cells, edge cells, and slivers down to
    // 1e-11 on the temperatures in kelvin.
    let cells: Vec<(f64, f64)> = (0..8192)
        .map(|i| {
            let zone = i / 64;
            let t = (i as f64 * 0.618_033_988_749_895).fract();
            let v = match zone % 3 {
                0 => (270.0 + 40.0 * t) as f32 as f64 * [1.0, 1e-15, 1e12, 1e30][zone / 3 % 4],
                1 => (i * 37 % 10_000) as f64,
                _ => (1.0 + t) * 10f64.powi(i as i32 % 12 - 6),
            };
            let cov = match i % 7 {
                0 => t.max(1e-3),
                1 if zone % 12 == 0 => 1e-11,
                _ => 1.0,
            };
            (v, cov)
        })
        .collect();
    let values: Vec<f32> = cells.iter().map(|&(v, _)| v as f32).collect();
    let weights: Vec<ValidCellWeight> = cells
        .iter()
        .map(|&(_, cov)| ValidCellWeight::new(CellWeight::new(cov, cov)).unwrap())
        .collect();

    let reg = Region::new(GLOBAL);
    let mut total = StreamingZonalAcc::new(GeomKind::Polygon);
    let mut sum = 0.0;
    for (k, (chunk, (vs, ws))) in cells
        .chunks(64)
        .zip(values.chunks(64).zip(weights.chunks(64)))
        .enumerate()
    {
        let mut zone = StreamingZonalAcc::new(GeomKind::Polygon);
        for &(v, cov) in chunk {
            zone.push(v, CellWeight::new(cov, cov), cov > 1e-6).unwrap();
        }
        // Unscaled temperatures again through `push_slice`, merged into one total.
        if k % 12 == 0 {
            zone.push_slice(vs, ws).unwrap();
            total.merge(&zone).unwrap();
        }
        sum += zone.finish(None).sum;
    }
    let stats = total.finish(None);
    let change = reg.change();

    assert_eq!(
        change.allocations + change.reallocations,
        0,
        "expected no heap allocation in per-zone streaming, got {change:?}"
    );
    assert!(sum.is_finite() && stats.sum.is_finite());
}
