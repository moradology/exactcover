//! Automated allocation-count proofs for zero-copy complex SAR `BandData` views.
//!
//! Kept in a single-test binary so `StatsAlloc`'s process-wide counters are never perturbed by
//! concurrent test-harness threads.

use std::alloc::System;
use std::num::NonZeroUsize;

use exactcover::{
    AreaWeights, BandData, BandStatsAcc, CellAreas, Coverage, Grid, GridKind, PolygonMask,
    SampleType, StatsOptions, TileRegion, ValueTransform, ZonalWeights, ZoneGeometry,
    weighted_band_stats,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn complex_band_data_zero_copy_allocation_proof() {
    // 1. Streaming tile accumulation: pre-sized BandStatsAcc must perform ZERO heap allocations
    //    across dense, masked, strided, and coord pushes for all 4 complex BandData layouts.
    let tile_n = 64 * 64;
    let re32: Vec<f32> = (0..tile_n).map(|i| (i as f32) * 0.1).collect();
    let im32: Vec<f32> = (0..tile_n).map(|i| (i as f32) * 0.2).collect();
    let inter32: Vec<f32> = re32.iter().zip(&im32).flat_map(|(&r, &i)| [r, i]).collect();
    let re64: Vec<f64> = (0..tile_n).map(|i| (i as f64) * 0.1).collect();
    let im64: Vec<f64> = (0..tile_n).map(|i| (i as f64) * 0.2).collect();
    let inter64: Vec<f64> = re64.iter().zip(&im64).flat_map(|(&r, &i)| [r, i]).collect();
    let mask: Vec<u8> = (0..tile_n).map(|i| u8::from(i % 3 != 0)).collect();
    let xs: Vec<usize> = (0..64).step_by(2).collect();
    let ys: Vec<usize> = (0..64).step_by(2).collect();

    let mut acc32 = BandStatsAcc::new(
        SampleType::ComplexFloat32,
        ValueTransform::IDENTITY,
        tile_n * 5,
    );
    let mut acc64 = BandStatsAcc::new(
        SampleType::ComplexFloat64,
        ValueTransform::IDENTITY,
        tile_n * 5,
    );

    let p32 = BandData::complex_f32_planar(&re32[..], &im32[..]);
    let i32_b = BandData::complex_f32_interleaved(&inter32[..]);
    let p64 = BandData::complex_f64_planar(&re64[..], &im64[..]);
    let i64_b = BandData::complex_f64_interleaved(&inter64[..]);
    let region = TileRegion::new(64, 64, 64);
    let strided = region.strided(1, 1, NonZeroUsize::new(2).unwrap());

    let reg = Region::new(GLOBAL);
    acc32.push_tile(&p32, region).unwrap();
    acc32.push_tile(&i32_b, region).unwrap();
    acc32.push_tile_masked(&p32, region, &mask).unwrap();
    acc32.push_tile(&i32_b, strided).unwrap();
    acc32.push_tile_coords(&p32, 64, &xs, &ys).unwrap();

    acc64.push_tile(&p64, region).unwrap();
    acc64.push_tile(&i64_b, region).unwrap();
    acc64.push_tile_masked(&p64, region, &mask).unwrap();
    acc64.push_tile(&i64_b, strided).unwrap();
    acc64.push_tile_coords(&p64, 64, &xs, &ys).unwrap();
    let change = reg.change();

    assert_eq!(
        change.allocations + change.reallocations,
        0,
        "expected 0 heap allocations during complex tile accumulation, got {:?}",
        change
    );
    assert_eq!(change.bytes_allocated, 0);

    let s32 = acc32.finish(tile_n * 5, &StatsOptions::default()).unwrap();
    let s64 = acc64.finish(tile_n * 5, &StatsOptions::default()).unwrap();
    assert!(s32.mean.unwrap().is_finite());
    assert!(s64.mean.unwrap().is_finite());

    // 2. Sparse 1% polygon over a 256x256 complex SAR tile (65,536 pixels = 256 KiB f32 / 512 KiB f64):
    //    `weighted_band_stats` must NEVER allocate a full-tile magnitude Vec.
    let w = 256usize;
    let h = 256usize;
    let n = w * h;
    let big_re32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 50.0).collect();
    let big_im32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 50.0).collect();
    let big_inter32: Vec<f32> = big_re32
        .iter()
        .zip(&big_im32)
        .flat_map(|(&r, &i)| [r, i])
        .collect();
    let big_re64: Vec<f64> = big_re32.iter().map(|&v| f64::from(v)).collect();
    let big_im64: Vec<f64> = big_im32.iter().map(|&v| f64::from(v)).collect();
    let big_inter64: Vec<f64> = big_inter32.iter().map(|&v| f64::from(v)).collect();

    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [10.25, 10.25],
        [35.75, 10.25],
        [35.75, 35.75],
        [10.25, 35.75],
    ]]);
    let pmask = PolygonMask::from_geometry(&poly).unwrap();
    let projected = pmask.project(&grid).unwrap();
    let sub_cov = projected.coverage().unwrap();
    let mut full_cov = vec![0.0_f64; n];
    let sw = sub_cov.window();
    for dy in 0..sw.height {
        for dx in 0..sw.width {
            full_cov[(sw.row0 + dy) * w + (sw.col0 + dx)] = sub_cov.at(dx, dy);
        }
    }
    let cov = Coverage::new(grid.window(), full_cov).unwrap();
    let cells = CellAreas::equal_area(&grid, 1.0).unwrap();
    let weights = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&cells),
        total_area_px: Some(projected.area_px()),
    };
    let opts = StatsOptions::default();

    for (label, band, full_tile_mag_bytes) in [
        (
            "ComplexF32Planar",
            BandData::complex_f32_planar(&big_re32[..], &big_im32[..]),
            n * 4,
        ),
        (
            "ComplexF32Interleaved",
            BandData::complex_f32_interleaved(&big_inter32[..]),
            n * 4,
        ),
        (
            "ComplexF64Planar",
            BandData::complex_f64_planar(&big_re64[..], &big_im64[..]),
            n * 8,
        ),
        (
            "ComplexF64Interleaved",
            BandData::complex_f64_interleaved(&big_inter64[..]),
            n * 8,
        ),
    ] {
        let r = Region::new(GLOBAL);
        let stats = weighted_band_stats(&band, &cov, weights, &opts).unwrap();
        let ch = r.change();
        assert!(stats.mean.unwrap().is_finite());
        // Total bytes allocated must be far below a single full-tile magnitude buffer (256/512 KiB).
        assert!(
            ch.bytes_allocated < full_tile_mag_bytes / 4,
            "{label} allocated {} bytes (full-tile magnitude buffer alone is {full_tile_mag_bytes} bytes)",
            ch.bytes_allocated
        );
    }
}
