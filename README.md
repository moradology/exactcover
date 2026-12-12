# `exactcover`

**Exact sub-pixel polygon coverage rasterization, WGS84 authalic area-weighted zonal statistics, and vector-to-raster burning in pure Rust.** Similar in spirit to C++ [`exactextract`](https://github.com/isciences/exactextract), with no native GEOS or PROJ, no I/O, and `#![forbid(unsafe_code)]`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

WGS84 distances use `pure-proj` and rectangular ring clipping uses `isoline`.
Both dependencies have their default features disabled, so exactcover alone
does not enable extended EPSG tables or MVT encoding. Other dependencies
include `thiserror` and, with the default `geojson` feature, `serde_json`.
Builds for `wasm32-unknown-unknown`.

Until the first registry releases, builds need Git access to both repositories.
Use `CARGO_NET_GIT_FETCH_WITH_CLI=true` with your usual Git SSH setup.
Publish compatible versions of `pure-proj` and `isoline` first, then verify
`cargo publish --dry-run` for exactcover without local overrides.

## What it does

- **Analytical coverage (`ProjectedMask::coverage`, `Coverage::rasterize`)**: scanline Green's-theorem fractional coverage per pixel for polygons with holes, multipolygons, lines, and points, plus union areas that count overlaps once. Coverage is exact (no small-value cutoff); separate polygons in one call combine by capped addition (`min(1, a + b)`), which equals the union for non-overlapping parts. Windows are size-checked before allocation.
- **WGS84 ellipsoidal area weighting**: per-cell ground areas (`CellAreas`) from authalic zone integrals (`wgs84::authalic_q`, `wgs84::geographic_cell_area_m2`), Karney geodesic line lengths (`wgs84::segment_length_m`), and antimeridian longitude wrapping on geographic grids.
- **Zonal statistics & histograms**: coverage- and area-weighted `BandStats` (`zonal_stats`, `zonal_stats_band`, `weighted_stats` using weighted midpoint-CDF quantiles), tile/dense accumulators (`BandStatsAcc`, `dense_stats` using lower nearest-rank quantiles; `weighted_step_stats` using weighted-step quantiles; `StreamingZonalAcc` for streaming cubes), standalone Hyndman-Fan type-7 quantile helpers (`support::quantile_linear_type7`), and `numpy.histogram`-compatible bins (`HistogramSpec`, `histogram::Binner`).
- **Label burning (`Burner`)**: constant, class-ID, instance-ID, and fractional-coverage modes with `last`/`first`/`min`/`max` overlap rules.

## Example

```rust
use exactcover::{
    Coverage, Grid, GridKind, PolygonMask, StatsOptions, Window, zonal_stats_band,
};

let ring = vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0], [0.5, 1.0]];
let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 4, 4)).unwrap();
assert_eq!(cov.at(0, 1), 0.5);
assert_eq!(cov.at(1, 1), 1.0);
assert!((cov.sum() - 4.0).abs() < 1e-12);

let mask = PolygonMask::from_geojson(&serde_json::json!({
    "type": "Polygon",
    "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
}))
.unwrap();
let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
let stats = zonal_stats_band(&grid, &mask, &band, &StatsOptions::default(), None).unwrap();
assert_eq!(stats.count.as_f64(), 4.0);
```

### Bring your own CRS

Functions assume geometries are in the grid's coordinate system. To transform on the fly (with adaptive edge densification for curved projections), pass a closure to the `*_with` entry points or `Burner::reproject`:

```rust
# use exactcover::*;
# let grid = Grid::new(Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), 4, 4, GridKind::Planar).unwrap();
# let features: Vec<ZoneFeature> = vec![];
let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
let mut burner = Burner::new(&grid, mode)
    .unwrap()
    .reproject(|lon, lat| Some((lon * 111_320.0, lat * 110_574.0)));
for feature in &features {
    burner.push(feature).unwrap();
}
let labels = burner.finish().unwrap();
assert_eq!(labels.data, LabelData::I32(vec![0; 16]));
```

## Features and support

- `geojson` *(default)*: GeoJSON parsing (`PolygonMask::from_geojson`, `from_planar_geojson`,
  `from_lonlat_geojson`) and emission (`ZoneGeometry::to_geojson`, `ZoneValue::to_json`) via
  `serde_json`. Build with `default-features = false` for a `serde_json`-free, single-threaded
  crate; everything else is available.
- `parallel` *(default)*: multi-threaded scanline fan-out for large coverage windows and histogram
  binning (automatically disabled on `wasm32`). Disable with `default-features = false` to avoid
  internal `std::thread::scope` spawning under concurrent server workloads.
- `geo-types`: `From<geo_types::*>` conversions for `ZoneGeometry` (`Polygon`, `MultiPolygon`,
  `LineString`, `MultiLineString`, `Point`, `MultiPoint`, `Rect`, `Geometry`) and
  `TryFrom<geo_types::*>` conversions directly into `PolygonMask`.
- MSRV: Rust 1.88. CI covers x86_64 and aarch64 Linux, and `wasm32-unknown-unknown` with
  `--all-features` and `--no-default-features`.
- Fuzzing: `cargo +nightly fuzz run polygon_ingest` / `coverage_plane` (see `fuzz/`).

## What this is not

No GeoTIFF reader, no FlatGeobuf/GeoParquet reader, and no built-in CRS database (pair with `pure-proj` or `proj` via the `*_with` closures if you need reprojection). Multi-threaded scanline fan-out is disabled on `wasm32`.

## License

[MIT](LICENSE)

## Release verification

Run the [oracle workflow](https://github.com/moradology/exactcover/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.

Run `cargo test --test exactextract_differential` to replay the committed cases. CI also regenerates weighted reductions with exactextract and independent WGS84 row areas. Count and sum use coverage. Mean and standard deviation use the selected weights. Allow 1e-6 relative plus 1e-6 absolute error for fractional coverage, with no absolute allowance on slivers. Single-cell coverage at or below 1e-12 is intentionally excluded from reductions.
