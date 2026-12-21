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

# fn main() -> exactcover::Result<()> {
// A 2 x 2 pixel rectangle offset by half a pixel in x.
let ring = [[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0]];
let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 1, 3, 2))?;
let pixels = [[2., 4., 6.], [8., 10., 12.], [14., 16., 18.]];
let sum = cov.cells().fold(0.0, |sum, cell| {
    sum + pixels[cell.row][cell.col] * cell.weight
});
assert_eq!(sum, 52.0);
# Ok(())
# }
```

WGS84 ellipsoidal area-weighted zonal statistics. On a `Geographic` grid, each
cell is weighted by its coverage fraction times its ellipsoidal ground area by
default, so high-latitude cells count for less than equatorial ones.
The two rows below have equal pixel counts, but the southern row covers more ground and pulls the mean above 5.

```rust
use exactcover::{Grid, GridKind, PolygonMask, ZoneGeometry};

# fn main() -> exactcover::Result<()> {
let grid = Grid::from_bbox([0., 60., 1., 62.], 1, 2, GridKind::Geographic)?;
let zone = PolygonMask::from_lonlat_geometry(&ZoneGeometry::Polygon(vec![vec![
    [0., 60.], [1., 60.], [1., 62.], [0., 62.],
]]))?;
let stats = zone.zonal_stats(&grid, &[0.0_f32, 10.0])?;
assert_eq!(stats.count, 2.0);
assert!(stats.mean.is_some_and(|mean| mean > 5.0 && mean < 5.1));
# Ok(())
# }
```

For mixed sample types or complex bands, use `zonal_stats_typed`,
`weighted_stats_typed` and `dense_stats_typed` with `BandData`. Pass
`Some(mapping)` with a `CrsMapping` to the corresponding zonal `*_with` function for reprojection.

## Why exactcover

Coverage fractions are usually computed one of two ways: burn a binary mask (GDAL `rasterize`,
optionally on a supersampled grid and averaged), or use an exact algorithm. `exactcover` is the
exact kind, so the question is what exactness costs. Measured on six real country polygons
(Natural Earth 1:50m, 1024 px grid) against GEOS cell-by-cell intersection areas, with only the
core call timed (single thread, geometry already parsed; AMD Threadripper 3960X):

| Method | Mean abs. error per boundary cell | Time, 6 polygons |
| --- | ---: | ---: |
| GDAL rasterize, cell centre | 0.20 | **11.4 ms** |
| GDAL `all_touched` | 0.50 | 13.7 ms |
| GDAL 2x2 supersample | 0.074 | 25.1 ms |
| GDAL 4x4 supersample | 0.026 | 109 ms |
| GDAL 8x8 supersample | 0.009 | 314 ms |
| `exactextract` 0.3.0 (C++) | 9e-9 | 44 ms |
| **`exactcover`** | **1.6e-14** | **29.5 ms** |

![Coverage accuracy vs time: exactcover, exactextract and GDAL](https://raw.githubusercontent.com/moradology/exactcover/main/benchmarks/coverage_pareto.png)

`exactcover` costs about 2.6x the time of a cell-centre burn here and is more than ten orders of
magnitude more accurate. GDAL's 2x2 supersample is a little faster than the exact result but has an
error of 0.074; 4x4 and finer are slower and still far less accurate. `exactextract` is about 1.5x
slower; its 9e-9 error comes from storing coverage as `f32`. On a 256 px grid `exactcover` took
3.7 ms against 8.7 ms for `exactextract`. If you only need a rough mask and speed matters most, a
binary burn is still the cheaper choice.

These numbers come from one machine and six shapes. See
[`benchmarks/coverage`](benchmarks/coverage) to reproduce them.

Zonal statistics are exact too: `StreamingZonalAcc` and `zonal_stats_band` return the correctly
rounded sum of `coverage * value`, whatever the push order or merge grouping. Even so, 0.3.2 runs
faster than 0.3.0, which summed in plain `f64`. Across 25 workloads (one big zone, zones of 64 and
of 4 cells, merged strips, `push_slice`; f32, integer and wide-range `f64` data), the geometric
mean is 0.78x 0.3.0's time, against 1.88x for 0.3.1. The slowest case, zones of 4 cells, runs at
up to 1.02x 0.3.0. Batch `zonal_stats_band` takes 31.9 ns per cell against 36.2.

![Zonal statistics: time per cell in exactcover 0.3.0, 0.3.1 and 0.3.2](https://raw.githubusercontent.com/moradology/exactcover/main/benchmarks/zonal_speed.png)

The graph also covers unusual data. Unmasked nodata sentinels cost at most 1.08x 0.3.0's time,
when every zone of 64 starts with one. The one case where 0.3.2 is far slower than 0.3.0 is random
`f64` values spread over the whole exponent range, in zones of 4 cells: 64 ns per cell against 16.
Those terms fall outside the in-register sum, and 0.3.1 takes 70 ns. See
[`benchmarks/zonal`](benchmarks/zonal) to reproduce.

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
# fn main() -> exactcover::Result<()> {
let grid = Grid::from_bbox([0., 0., 4., 4.], 4, 4, GridKind::Planar)?;
let feature = ZoneFeature::new(ZoneGeometry::Point([0.00001, 0.00001]));
let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
let mut burner = Burner::new(&grid, mode)?
    .reproject(|lon, lat| Some((lon * 111_320.0, lat * 110_574.0)));
burner.push(&feature)?;
assert_eq!(burner.dropped_vertices(), 0);
let labels = burner.finish()?;
assert!(matches!(labels.data, LabelData::I32(values) if values[9] == 1));
# Ok(())
# }
```

Vertices the closure cannot map (`None` or non-finite) are dropped during projection and
burning and counted by `ProjectedMask::dropped_vertices` / `Burner::dropped_vertices`; zonal
statistics with a `CrsMapping` reject such zones with `Error::InvalidGeometry`.

## Features and support

- `geojson` *(default)*: GeoJSON parsing (`PolygonMask::from_geojson`,
  `from_lonlat_geojson`) and emission (`ZoneGeometry::to_geojson`, `ZoneValue::to_json`) via
  `serde_json`. Build with `default-features = false` for a `serde_json`-free, single-threaded
  crate; everything else is available.
- `parallel` *(default)*: histogram binning of large unsorted inputs fans out over a few threads
  when no other binning runs in the process (automatically disabled on `wasm32`). Coverage and
  masks always run on the calling thread. Disable with `default-features = false` to avoid any
  internal `std::thread::scope` spawning.
- `geo-types`: `From<geo_types::*>` conversions for `ZoneGeometry` (`Polygon`, `MultiPolygon`,
  `LineString`, `MultiLineString`, `Point`, `MultiPoint`, `Rect`, `Geometry`) and
  `TryFrom<geo_types::*>` conversions directly into `PolygonMask`.
- MSRV: Rust 1.88. CI covers x86_64 and aarch64 Linux, and `wasm32-unknown-unknown` with
  `--all-features` and `--no-default-features`.
- Safety: `#![forbid(unsafe_code)]` throughout.
- Fuzzing: `cargo +nightly fuzz run polygon_ingest` / `coverage_plane` (see `fuzz/`).

## What this is not

Exactcover uses `pure-proj-core` 0.2 for affine conversions and WGS84 calculations. Only tests depend on the full `pure-proj` engine.

No GeoTIFF reader, no FlatGeobuf/GeoParquet reader, and no built-in CRS database (pair with `pure-proj` or `proj` via the `*_with` closures if you need reprojection). Threaded histogram binning is disabled on `wasm32`.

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
