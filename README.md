# exactcover

Pure-Rust, dependency-light, **WASM-ready** exact sub-pixel polygon coverage in the style of
[`exactextract`](https://github.com/isciences/exactextract), with WGS84 authalic ellipsoidal area
weighting and vector-to-raster label burning.

- **Exact analytical coverage** — scanline Green's-theorem fractional coverage per pixel
  (`rasterize_exact_coverage`), including holes, multipolygons, lines and points; union areas that
  count overlaps once.
- **WGS84 area weighting** — authalic zone integral (`wgs84_authalic_q`), exact geographic cell areas
  (`wgs84_geographic_cell_area_m2`), per-pixel area models, and Karney geodesic line lengths
  (`wgs84_lonlat_segment_length_m`).
- **Antimeridian handling** — `ring_lon_shifts`, `lon_period_px`, and periodic-longitude union folding.
- **Exact zonal reducers** — coverage- and area-weighted `BandStats`, `BandStatsAcc`,
  `StreamingZonalAcc`, type-7 quantiles, and `numpy.histogram`-compatible `BandHistogram` / `Binner`.
- **Vector burning** — `burn_zones_to_grid` with constant / class-id / instance-id / exact-fractional
  modes and `last` / `first` / `min` / `max` overlap merging.
- **No I/O, no PROJ, no `unsafe`.** Works in pixel/grid space with a local `Affine2D`; bring your own
  CRS by passing a `Fn(f64, f64) -> Option<(f64, f64)>` closure to the `*_with` entry points.
  Dependencies: `serde_json`, `thiserror`.

## Quickstart

```toml
[dependencies]
exactcover = "0.1"
```

### Fractional coverage and exact zonal statistics

```rust
use exactcover::{PolygonMask, StatsOptions, compute_exact_grid_polygon_stats, rasterize_exact_coverage};

// A square covering pixels (1..3) x (1..3) of a 4x4 grid, shifted half a pixel in x.
let polygon = vec![vec![(0.5, 1.0), (2.5, 1.0), (2.5, 3.0), (0.5, 3.0), (0.5, 1.0)]];
let cov = rasterize_exact_coverage(&[polygon], &[], &[], 0, 0, 4, 4);
assert_eq!(cov[4], 0.5); // half of pixel (0, 1)
assert_eq!(cov[5], 1.0); // fully covered
assert!((cov.iter().sum::<f64>() - 4.0).abs() < 1e-12); // exact polygon area in pixels

// Weighted statistics of a WGS84 raster (bbox in degrees) under a GeoJSON polygon.
let (mask, _bbox) = PolygonMask::from_geojson(&serde_json::json!({
    "type": "Polygon",
    "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
}))
.unwrap();
let band: Vec<f32> = (0..16).map(|i| i as f32).collect(); // 4x4 pixels over [0,4] x [0,4]
let stats = compute_exact_grid_polygon_stats(
    &[("b1", "band 1", &band[..])],
    [0.0, 0.0, 4.0, 4.0],
    4,
    4,
    &mask,
    &StatsOptions::default(),
)
.unwrap();
println!("count = {}, area = {} m²", stats["b1"]["count"], stats["b1"]["area"]);
assert_eq!(stats["b1"]["count"], 4.0);
```

### Burn vector zones onto a raster grid

```rust
use exactcover::{Affine2D, BurnGrid, BurnMode, BurnedLabels, ZoneFeature, ZoneGeometry, ZoneValue, burn_zones_to_grid};

let grid = BurnGrid {
    affine: Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), // 1-unit pixels, north-up
    width: 4,
    height: 4,
    geographic: false,
};
let zone = ZoneFeature::new(ZoneGeometry::Polygon(vec![vec![
    [0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0],
]]))
.with_property("class", ZoneValue::Int(3));

let labels = burn_zones_to_grid(
    &grid,
    &[zone],
    BurnMode::ClassId {
        attribute: "class",
        class_map: None,
        background: 0,
        all_touched: false,
        merge: Default::default(),
    },
)
.unwrap();
let BurnedLabels::I32 { data, .. } = labels else { unreachable!() };
assert_eq!(data.iter().filter(|&&v| v == 3).count(), 4);
```

### Bring your own CRS

Geometry is assumed to be in the grid's coordinate system. To burn or measure data in another
system, pass a transform closure (return `None` for unprojectable vertices):

```rust
# use exactcover::*;
# let grid = BurnGrid { affine: Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), width: 4, height: 4, geographic: false };
# let features: Vec<ZoneFeature> = vec![];
let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
let labels = burn_zones_to_grid_with(&grid, &features, mode, |lon, lat| {
    Some((lon * 111_320.0, lat * 110_574.0)) // any lon/lat -> grid CRS function
})
.unwrap();
```

Straight source edges are adaptively densified so their curved images in the target CRS are
rasterized faithfully.

## WASM

`cargo check --target wasm32-unknown-unknown` is part of CI. Multi-threaded scanline fan-out is
disabled on `wasm32`.

## License

MIT
