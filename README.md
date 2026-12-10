# `exactcover`

**Exact sub-pixel polygon coverage rasterization, WGS84 authalic area-weighted zonal statistics, and vector-to-raster burning in pure Rust.** Similar in spirit to C++ [`exactextract`](https://github.com/isciences/exactextract), with no GEOS, no PROJ, no I/O, and `#![forbid(unsafe_code)]`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Dependencies: `thiserror`, plus `serde_json` with the default `geojson` feature. Builds for `wasm32-unknown-unknown`. Not yet published to crates.io.

## What it does

- **Analytical coverage (`ProjectedMask::coverage`, `Coverage::rasterize`)**: scanline Green's-theorem fractional coverage per pixel for polygons with holes, multipolygons, lines, and points, plus union areas that count overlaps once. Coverage is exact (no small-value cutoff); separate polygons in one call combine by capped addition (`min(1, a + b)`), which equals the union for non-overlapping parts. Windows are size-checked before allocation.
- **WGS84 ellipsoidal area weighting**: per-cell ground areas (`CellAreas`) from authalic zone integrals (`wgs84::authalic_q`, `wgs84::geographic_cell_area_m2`), Karney geodesic line lengths (`wgs84::segment_length_m`), and antimeridian longitude wrapping on geographic grids.
- **Zonal statistics & histograms**: coverage- and area-weighted `BandStats` (`zonal_stats`, `weighted_stats`), tile accumulators (`BandStatsAcc`, `StreamingZonalAcc`), type-7 quantiles, and `numpy.histogram`-compatible bins (`HistogramSpec`, `histogram::Binner`).
- **Label burning (`Burner`)**: constant, class-ID, instance-ID, and fractional-coverage modes with `last`/`first`/`min`/`max` overlap rules.

## Example

```rust
use exactcover::{
    Affine2D, Band, Coverage, Grid, GridKind, PolygonMask, StatsOptions, Window, zonal_stats,
};

let polygon = vec![vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0], [0.5, 1.0]]];
let cov = Coverage::rasterize(&[polygon], &[], &[], Window::new(0, 0, 4, 4)).unwrap();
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
let stats = zonal_stats(
    &grid,
    &mask,
    &[Band { name: "b1", data: &band }],
    &StatsOptions::default(),
    None,
)
.unwrap();
assert_eq!(stats[0].count.as_f64(), 4.0);
```

### Bring your own CRS

Functions assume geometries are in the grid's coordinate system. To transform on the fly (with adaptive edge densification for curved projections), pass a closure to the `*_with` entry points or `Burner::reproject`:

```rust
# use exactcover::*;
# let grid = Grid::new(Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), 4, 4, GridKind::Planar).unwrap();
# let features: Vec<ZoneFeature> = vec![];
let to_grid = |lon: f64, lat: f64| Some((lon * 111_320.0, lat * 110_574.0));
let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
let mut burner = Burner::new(&grid, mode).unwrap().reproject(&to_grid);
for feature in &features {
    burner.push(feature).unwrap();
}
let labels = burner.finish().unwrap();
assert_eq!(labels.data, LabelData::I32(vec![0; 16]));
```

## Features and support

- `geojson` *(default)*: GeoJSON parsing (`PolygonMask::from_geojson`) and emission
  (`ZoneGeometry::to_geojson`, `ZoneValue::to_json`) via `serde_json`. Build with
  `default-features = false` for a `serde_json`-free crate; everything else is available.
- `geo-types`: `From<geo_types::Geometry<f64>>` for `ZoneGeometry`.
- MSRV: Rust 1.88. CI covers x86_64 and aarch64 Linux, and `wasm32-unknown-unknown` with and
  without default features.
- Fuzzing: `cargo +nightly fuzz run polygon_ingest` / `coverage_plane` (see `fuzz/`).

## What this is not

No GeoTIFF reader, no FlatGeobuf/GeoParquet reader, and no built-in CRS database (pair with `pure-proj` or `proj` via the `*_with` closures if you need reprojection). Multi-threaded scanline fan-out is disabled on `wasm32`.

## License

[MIT](LICENSE)
