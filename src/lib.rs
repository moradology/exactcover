//! # exactcover
//!
//! Pure-Rust, WASM-ready exact analytical sub-pixel polygon coverage in the style of
//! [`exactextract`](https://github.com/isciences/exactextract), WGS84 authalic ellipsoidal area
//! weighting, exact zonal statistics, deterministic histograms, and vector-to-raster label
//! burning.
//!
//! * [`Grid`] — a raster grid (affine transform, size, [`GridKind`]); [`Window`] — a pixel
//!   rectangle within it.
//! * [`PolygonMask`] — validated zone geometry, built from a [`ZoneGeometry`] or (feature
//!   `geojson`) a GeoJSON value. [`PolygonMask::project`] places it on a grid as a
//!   [`ProjectedMask`], which yields exact fractional [`Coverage`], areas in pixels and
//!   ground area through [`CellAreas`].
//! * [`zonal_stats`] / [`weighted_stats`] / [`dense_stats`] — exact (weighted) statistics,
//!   quantiles and `numpy.histogram`-compatible histograms ([`BandStats`]); [`BandStatsAcc`]
//!   and [`StreamingZonalAcc`] accumulate tile by tile.
//! * [`Burner`] — vector-to-raster label burning ([`BurnMode`], [`Labels`]).
//! * [`wgs84`] — authalic cell areas and geodesic segment lengths; [`histogram`] — bin edges and
//!   binning shared by every statistics path.
//!
//! The crate works in **pixel / grid space** using a local [`Affine2D`]; CRS handling is left to
//! the caller, who may pass a transform closure `Fn(f64, f64) -> Option<(f64, f64)>` to the
//! `*_with` entry points and [`Burner::reproject`].
//!
//! ## Cargo features
//!
//! * `geojson` *(default)* — GeoJSON parsing ([`PolygonMask::from_geojson`]) and emission
//!   ([`ZoneGeometry::to_geojson`], [`ZoneValue::to_json`]) via `serde_json`. Everything else
//!   works with `default-features = false`.
//! * `geo-types` — `From<geo_types::Geometry<f64>>` for [`ZoneGeometry`].
//!
//! ```
//! use exactcover::{Affine2D, Band, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats};
//!
//! let grid = Grid::new(Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), 4, 4, GridKind::Planar)
//!     .unwrap();
//! let square = ZoneGeometry::Polygon(vec![vec![[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]]]);
//! let mask = PolygonMask::from_geometry(&square).unwrap();
//! let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
//! let stats = zonal_stats(&grid, &mask, &[Band { name: "b1", data: &band }], &StatsOptions::default(), None)
//!     .unwrap();
//! assert_eq!(stats[0].count.as_f64(), 4.0);
//! assert_eq!(stats[0].mean, Some(2.5));
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

#[cfg(all(doctest, feature = "geojson"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod affine;
mod band_data;
mod band_stats;
mod burn;
mod clip;
mod coverage;
mod error;
mod geodesic;
#[cfg(feature = "geojson")]
mod geojson;
mod grid;
pub mod histogram;
mod polygon;
mod polygon_area;
mod reducers;
pub mod wgs84;
mod zone;

pub use self::affine::Affine2D;
pub use self::band_data::{BandData, SampleType};
pub use self::band_stats::{
    BandStats, BandStatsAcc, CategoryStat, GeomMeasure, Histogram, HistogramSpec, Sample,
    StatCount, StatScalar, StatsOptions, TileRegion, ValueTransform, Weighting, dense_band_stats,
    dense_stats, weighted_step_stats,
};
pub use self::burn::{BurnMerge, BurnMode, Burner, LabelData, Labels, ParseBurnMergeError};
pub use self::coverage::{CellAreas, CellAreasView, Coverage, CoveredAreas, ProjectedMask};
pub use self::error::{Error, ErrorKind, Result};
pub use self::grid::{Grid, GridKind, Window};
pub use self::polygon::{GeomKind, Polygon, PolygonMask, Ring};
pub use self::reducers::{
    AreaWeights, Band, CellWeight, CrsMapping, StreamingZonalAcc, ZonalWeights,
    weighted_band_stats, weighted_stats, zonal_band_stats, zonal_stats,
};
pub use self::zone::{ZoneFeature, ZoneGeometry, ZoneValue};
