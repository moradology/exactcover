//! Allocation proof for #104: zonal statistics of a small zone on an 8192 x 8192 grid allocate
//! footprint-sized buffers, never full-grid `f64` planes (each of which would be 512 MiB).
//!
//! Kept in a single-test binary so `StatsAlloc`'s process-wide counters are never perturbed by
//! concurrent test-harness threads.

use std::alloc::System;

use exactcover::{
    CrsMapping, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats_band,
    zonal_stats_band_with,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Generous bound for a few-pixel zone: far below one full-grid plane (8192² × 8 B = 512 MiB).
const SMALL_ZONE_BYTES: usize = 1 << 20;

fn square(x0: f64, y0: f64, side: f64) -> PolygonMask {
    let ring = vec![
        [x0, y0],
        [x0 + side, y0],
        [x0 + side, y0 + side],
        [x0, y0 + side],
    ];
    PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring])).unwrap()
}

fn bytes_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let reg = Region::new(GLOBAL);
    let out = f();
    (out, reg.change().bytes_allocated)
}

#[test]
fn small_zone_on_8192_grid_allocates_only_its_footprint() {
    let n = 8192_usize;
    // Zero-initialised pages are mapped lazily, so the caller's band is cheap until touched.
    let mut band = vec![0.0_f32; n * n];
    for r in 4000..4004 {
        for c in 6000..6004 {
            band[r * n + c] = 2.0;
        }
    }
    let opts = StatsOptions::rio_tiler();

    // Planar grid: pixel (c, r) spans x in [c, c+1], y in [n-r-1, n-r].
    let planar = Grid::from_bbox(
        [0.0, 0.0, n as f64, n as f64],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let zone = square(6000.0, (n - 4004) as f64, 4.0);
    let (stats, bytes) = bytes_during(|| zonal_stats_band(&planar, &zone, &band, &opts));
    let stats = stats.unwrap();
    assert_eq!(stats.count.as_f64(), 16.0);
    assert_eq!(stats.mean, Some(2.0));
    assert!(bytes < SMALL_ZONE_BYTES, "planar: allocated {bytes} bytes");

    // Geographic grid: exact per-cell WGS84 areas are built for the footprint only.
    let geo = Grid::from_bbox(
        [-180.0, -90.0, 180.0, 90.0],
        n as u32,
        n as u32,
        GridKind::Geographic,
    )
    .unwrap();
    let (dx, dy) = (360.0 / n as f64, 180.0 / n as f64);
    let geo_zone = square(-180.0 + 6000.0 * dx, 90.0 - 4004.0 * dy, 4.0 * dx);
    let (stats, bytes) = bytes_during(|| zonal_stats_band(&geo, &geo_zone, &band, &opts));
    let stats = stats.unwrap();
    assert!(stats.count.as_f64() > 0.0);
    assert!(
        bytes < SMALL_ZONE_BYTES,
        "geographic: allocated {bytes} bytes"
    );

    // CRS mapping: areas measured through the caller's mapping, again footprint-only.
    let to_grid = |x: f64, y: f64| Some((x, y));
    let to_lonlat = |x: f64, y: f64| (x / 100_000.0, y / 100_000.0);
    let crs = CrsMapping {
        lonlat_to_grid: &to_grid,
        grid_to_lonlat: &to_lonlat,
    };
    let (stats, bytes) =
        bytes_during(|| zonal_stats_band_with(&planar, &zone, &band, &opts, Some(crs)));
    let stats = stats.unwrap();
    assert_eq!(stats.count.as_f64(), 16.0);
    assert!(
        bytes < SMALL_ZONE_BYTES,
        "crs mapping: allocated {bytes} bytes"
    );

    // A zone that misses the grid allocates (almost) nothing.
    let outside = square(-500.0, -500.0, 10.0);
    let (stats, bytes) = bytes_during(|| zonal_stats_band(&planar, &outside, &band, &opts));
    let stats = stats.unwrap();
    assert_eq!(stats.count.as_f64(), 0.0);
    assert!(bytes < 64 * 1024, "disjoint: allocated {bytes} bytes");
}
