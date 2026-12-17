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
//! the caller, who may pass a transform closure to the `*_with` entry points, [`CrsMapping`], and
//! [`Burner::reproject`].
//!
//! ## Coordinate transform conventions
//!
//! Closure failure semantics differ intentionally by stage:
//!
//! | Stage | Entry points | Closure signature | Failure signal & effect |
//! | --- | --- | --- | --- |
//! | Ingest | [`PolygonMask::from_geometry_with`], [`PolygonMask::from_geojson_with`] | `Fn(f64, f64) -> Option<(f64, f64)>` | `None` or non-finite **fails** with [`Error::InvalidInput`] |
//! | Project & burn | [`PolygonMask::project_with`], [`PolygonMask::rasterize_all_touched_with`], [`PolygonMask::rasterize_all_touched_bits_with`], [`Burner::reproject`] | `Fn(f64, f64) -> Option<(f64, f64)>` | `None` or non-finite **drops** the unprojectable vertex/point; the count is reported by [`ProjectedMask::dropped_vertices`] (via `project_with`) and [`Burner::dropped_vertices`] |
//! | Zonal | [`CrsMapping::lonlat_to_grid`] in [`zonal_stats`], [`zonal_stats_band`], [`zonal_band_stats`] | `Fn(f64, f64) -> Option<(f64, f64)>` | `None` or non-finite on any vertex/point **fails** with [`Error::InvalidGeometry`] |
//! | Area & geodesic | [`CellAreas::from_mapping`], [`ProjectedMask::integrate_area_with`], [`ProjectedMask::integrate_area_for_with`], [`ProjectedMask::line_lengths_m_with`], [`CrsMapping::grid_to_lonlat`] | `Fn(f64, f64) -> (f64, f64)` | Non-finite (`NaN`) signals an unmappable point (`CellAreas` skips invalid lattice nodes; area/length integrators fail with [`Error::InvalidGeometry`]) |
//!
//! ## Cargo features
//!
//! * `geojson` *(default)* — GeoJSON parsing ([`PolygonMask::from_geojson`],
//!   [`PolygonMask::from_geojson`], [`PolygonMask::from_lonlat_geojson`]) and emission
//!   ([`ZoneGeometry::to_geojson`], [`ZoneValue::to_json`]) via `serde_json`. Everything else
//!   works with `default-features = false`.
//! * `parallel` *(default)* — multi-threaded scanline fan-out for large coverage windows and
//!   histogram binning (no-op on `wasm32`). Disable with `default-features = false` in
//!   multi-tenant servers that manage their own thread pools.
//! * `geo-types` — `From<geo_types::*>` conversions for [`ZoneGeometry`] and `TryFrom<geo_types::*>`
//!   conversions for [`PolygonMask`].
//!
//! ```
//! use exactcover::{Affine2D, Grid, GridKind, PolygonMask, StatsOptions, ZoneGeometry, zonal_stats_band};
//!
//! let grid = Grid::new(Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]), 4, 4, GridKind::Planar)
//!     .unwrap();
//! let square = ZoneGeometry::Polygon(vec![vec![[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]]]);
//! let mask = PolygonMask::from_geometry(&square).unwrap();
//! let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
//! let stats = zonal_stats_band(&grid, &mask, &band, &StatsOptions::default(), None).unwrap();
//! assert_eq!(stats.count.as_f64(), 4.0);
//! assert_eq!(stats.mean, Some(2.5));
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
mod coverage;
mod edge_index;
mod error;
mod even_odd;
mod exact_sum;
#[cfg(feature = "geojson")]
mod geojson;
mod grid;
pub mod histogram;
mod polygon;
mod polygon_area;
mod reducers;

/// These internal helpers are unstable and are not covered by SemVer guarantees.
#[doc(hidden)]
pub mod sample_grid;
pub mod wgs84;
mod zone;

/// Low-level geometric, segment-traversal, snapping, and quantile primitives shared with
/// downstream geospatial crates.
///
/// These internal helpers are unstable and are not covered by SemVer guarantees.
#[doc(hidden)]
pub mod support {
    pub use crate::band_stats::{quantile_linear_type7, quantile_linear_type7_f32, quantile_rank};
    pub use crate::coverage::{
        SegmentBoundary, SmallShifts, SmallShiftsIter, finite_points_bounds, point_lon_shift,
        ring_lon_shifts_tol, ring_signed_area, snap_near_int, traverse_segment,
    };
    pub use crate::reducers::{snap_count, weighted_valid_percent_and_masked};
}

pub use self::affine::Affine2D;
pub use self::band_data::{BandData, SampleType};
pub use self::band_stats::{
    BandStats, BandStatsAcc, CategoryStat, GeomMeasure, Histogram, HistogramSpec, Sample,
    StatCount, StatScalar, StatsOptions, TileRegion, ValueTransform, Weighting, dense_band_stats,
    dense_stats, weighted_step_stats,
};
pub use self::burn::{
    BurnMerge, BurnMode, Burner, LabelData, Labels, ParseBurnMergeError, burn_features,
};
pub use self::coverage::{
    COV_EPS, Cell, CellAreas, CellAreasView, Coverage, CoverageScratch, CoverageView, CoveredAreas,
    PIXEL_SET_EPS, ProjectedMask,
};
pub use self::error::{Error, ErrorKind, Result};
pub use self::grid::{Grid, GridKind, Window};
pub use self::polygon::{GeomKind, Polygon, PolygonMask, Ring};
pub use self::reducers::{
    AreaWeights, CellWeight, CrsMapping, StreamingZonalAcc, ValidCellWeight, ZonalWeights,
    weighted_band_stats, weighted_stats, zonal_band_stats, zonal_stats, zonal_stats_band,
};
pub use self::zone::{ZoneFeature, ZoneGeometry, ZoneValue};
