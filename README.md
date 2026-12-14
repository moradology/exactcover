# exactcover

Exact sub-pixel polygon coverage, area-weighted zonal statistics, and
vector-to-raster burning for Rust.

exactcover computes the fraction of each raster cell covered by a polygon
analytically rather than by supersampling, following the approach of
[exactextract](https://github.com/isciences/exactextract). It is pure Rust:
no GEOS, no PROJ, no GDAL, no I/O, and `#![forbid(unsafe_code)]`. It builds
for `wasm32-unknown-unknown`.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Example

Exact sub-pixel coverage, folded over grid coordinates with `cov.cells()`
(only cells with non-zero coverage are yielded):

```rust
use exactcover::{Coverage, Window};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
// A 2 x 2 pixel rectangle offset by half a pixel in x.
let ring = vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0], [0.5, 1.0]];
let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 4, 4))?;
assert_eq!(cov.at(0, 1), 0.5);
assert_eq!(cov.at(1, 1), 1.0);

// Fold covered cells in grid coordinates: area-weighted centroid.
let (mut w, mut cx, mut cy) = (0.0, 0.0, 0.0);
for cell in cov.cells() {
    w += cell.weight;
    cx += cell.weight * (cell.col as f64 + 0.5);
    cy += cell.weight * (cell.row as f64 + 0.5);
}
assert!((w - 4.0).abs() < 1e-12);
assert!((cx / w - 1.5).abs() < 1e-12 && (cy / w - 2.0).abs() < 1e-12);
# Ok(())
# }
```

WGS84 ellipsoidal area-weighted zonal statistics. On a `Geographic` grid, each
cell is weighted by its coverage fraction times its ellipsoidal ground area by
default, so high-latitude cells count for less than equatorial ones. These
reductions are verified differentially against `exactextract` (see
[Correctness](#correctness)). `from_geojson` accepts a `Geometry`, a `Feature`,
or a `FeatureCollection`; a `FeatureCollection` is merged into a single zone.

```rust
use exactcover::{Grid, GridKind, PolygonMask};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
// 1-degree cells covering lon 0..4, lat 60..64.
let grid = Grid::from_bbox([0.0, 60.0, 4.0, 64.0], 4, 4, GridKind::Geographic)?;
let band: Vec<f32> = (0..16).map(|i| i as f32).collect();

let zone = PolygonMask::from_lonlat_geojson(&serde_json::json!({
    "type": "Polygon",
    "coordinates": [[[0.5, 60.5], [2.5, 60.5], [2.5, 62.5], [0.5, 62.5], [0.5, 60.5]]]
}))?;
let stats = zone.zonal_stats(&grid, &band)?;
println!("area-weighted mean = {:?}, median = {:?}", stats.mean, stats.median);
assert!(stats.mean.is_some());
# Ok(())
# }
```

> **Status:** pre-release. See [RELEASING.md](RELEASING.md) for release
> verification and publishing.

## What it does

- **Coverage** (`Coverage::rasterize`, `ProjectedMask::coverage`): per-cell
  fractional coverage via scanline Green's-theorem integration for polygons with
  holes, multipolygons, lines, and points. No small-value cutoff. Separate
  polygons in one call combine by capped addition, `min(1, a + b)`. Windows are
  size-checked before allocation.
- **WGS84 area weighting** (`CellAreas`, `wgs84`): ellipsoidal cell areas from
  authalic-latitude integrals, Karney geodesic segment lengths, and antimeridian
  wrapping on geographic grids.
- **Zonal statistics** (`zonal_stats`, `zonal_stats_band`, `weighted_stats`,
  `BandStatsAcc`, `StreamingZonalAcc`): coverage- and area-weighted count, sum,
  mean, standard deviation, min/max, and median, with tile and streaming
  accumulators. Percentiles and histograms (`HistogramSpec`, `histogram::Binner`,
  matching `numpy.histogram` binning) are opt-in via `StatsOptions::with_percentiles` /
  `with_histogram`, or `StatsOptions::rio_tiler()` for rio-tiler's defaults. Coverage is
  rasterized only over each zone's footprint, never the whole grid.
- **Burning** (`Burner`): constant, class-ID, instance-ID, and fractional-coverage
  modes with `last`/`first`/`min`/`max` overlap rules.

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
assert_eq!(burner.dropped_vertices(), 0);
let labels = burner.finish().unwrap();
assert_eq!(labels.data, LabelData::I32(vec![0; 16]));
```

Vertices the closure cannot map (`None` or non-finite) are dropped during projection and
burning and counted by `ProjectedMask::dropped_vertices` / `Burner::dropped_vertices`; zonal
statistics with a `CrsMapping` reject such zones with `Error::InvalidGeometry`.

## Features and support

- `geojson` *(default)*: GeoJSON parsing (`PolygonMask::from_geojson`,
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
- Safety: `#![forbid(unsafe_code)]` throughout.
- Fuzzing: `cargo +nightly fuzz run polygon_ingest` / `coverage_plane` (see `fuzz/`).

## What this is not

No GeoTIFF reader, no FlatGeobuf/GeoParquet reader, and no built-in CRS database (pair with `pure-proj` or `proj` via the `*_with` closures if you need reprojection). Multi-threaded scanline fan-out is disabled on `wasm32`.

## Correctness

Coverage and weighted reductions are checked against exactextract 0.3.0 in a
differential test suite. Reference fixtures are regenerated in CI from a pinned
exactextract version and must match the committed copy. Replay them locally with:

```sh
cargo test --test exactextract_differential
```

Tolerance is 1e-6 relative plus 1e-6 absolute for fractional coverage, with no
absolute allowance on slivers. Single-cell coverage at or below 1e-12 is
excluded from reductions.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution to exactextract
(Apache-2.0), whose algorithm this crate follows.
