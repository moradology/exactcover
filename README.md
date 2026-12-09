# `exactcover`

**Exact sub-pixel polygon coverage rasterization, WGS84 authalic area-weighted zonal statistics, and vector-to-raster burning in pure Rust.** Similar in spirit to C++ [`exactextract`](https://github.com/isciences/exactextract), with no GEOS, no PROJ, no I/O, and `#![forbid(unsafe_code)]`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Dependencies: `serde_json` and `thiserror`. Builds for `wasm32-unknown-unknown`. Not yet published to crates.io.

## What it does

- **Analytical coverage (`rasterize_exact_coverage`)**: scanline Green's-theorem fractional coverage per pixel for polygons with holes, multipolygons, lines, and points, plus union areas that count overlaps once. Coverage is exact (no small-value cutoff); separate polygons in one call combine by capped addition (`min(1, a + b)`), which equals the union for non-overlapping parts. Windows are size-checked before allocation (`try_rasterize_exact_coverage`).
- **WGS84 ellipsoidal area weighting**: authalic zone integrals (`wgs84_authalic_q`, `wgs84_geographic_cell_area_m2`), Karney geodesic line lengths (`wgs84_lonlat_segment_length_m`), and antimeridian longitude wrapping (`ring_lon_shifts`, `lon_period_px`).
- **Zonal reducers & histograms**: coverage- and area-weighted `BandStats`, `BandStatsAcc`, `StreamingZonalAcc`, type-7 quantiles, and `BandHistogram` / `Binner`.
- **Label burning (`burn_zones_to_grid`)**: constant, class-ID, instance-ID, and fractional-coverage modes with `last`/`first`/`min`/`max` overlap rules.

## Example

```rust
use exactcover::{PolygonMask, StatsOptions, compute_exact_grid_polygon_stats, rasterize_exact_coverage};

let polygon = vec![vec![(0.5, 1.0), (2.5, 1.0), (2.5, 3.0), (0.5, 3.0), (0.5, 1.0)]];
let cov = rasterize_exact_coverage(&[polygon], &[], &[], 0, 0, 4, 4);
assert_eq!(cov[4], 0.5);
assert_eq!(cov[5], 1.0);
assert!((cov.iter().sum::<f64>() - 4.0).abs() < 1e-12);

let (mask, _bbox) = PolygonMask::from_geojson(&serde_json::json!({
    "type": "Polygon",
    "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
}))
.unwrap();
let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
let stats = compute_exact_grid_polygon_stats(
    &[("b1", "band 1", &band[..])],
    [0.0, 0.0, 4.0, 4.0],
    4,
    4,
    &mask,
    &StatsOptions::default(),
)
.unwrap();
assert_eq!(stats["b1"]["count"], 4.0);
```

### Bring your own CRS

Functions assume geometries are in the grid's coordinate system. To transform on the fly (with adaptive edge densification for curved projections), pass a closure to the `*_with` entry points:

```rust
# use exactcover::*;
# let grid = BurnGrid { affine: Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), width: 4, height: 4, geographic: false };
# let features: Vec<ZoneFeature> = vec![];
let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
let labels = burn_zones_to_grid_with(&grid, &features, mode, |lon, lat| {
    Some((lon * 111_320.0, lat * 110_574.0))
})
.unwrap();
```

## Features and support

- `json` *(default)*: GeoJSON parsing/emission and the JSON-producing statistics modules
  (`band_stats`, `reducers`) via `serde_json`. Build with `default-features = false` for a
  `serde_json`-free core (coverage, burning, histograms, geodesics, polygon masks).
- MSRV: Rust 1.88. CI covers x86_64 and aarch64 Linux, and `wasm32-unknown-unknown` with and
  without default features.
- Fuzzing: `cargo +nightly fuzz run polygon_ingest` / `coverage_plane` (see `fuzz/`).

## What this is not

No GeoTIFF reader, no FlatGeobuf/GeoParquet reader, and no built-in CRS database (pair with `pure-proj` or `proj` via the `*_with` closures if you need reprojection). Multi-threaded scanline fan-out is disabled on `wasm32`.

## License

[MIT](LICENSE)
