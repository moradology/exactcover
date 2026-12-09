//! # exactcover
//!
//! Pure-Rust, WASM-ready exact analytical sub-pixel polygon coverage in the style of
//! [`exactextract`](https://github.com/isciences/exactextract), WGS84 authalic ellipsoidal area
//! weighting, exact zonal reducers, deterministic histograms, and vector-to-raster label burning.
//!
//! * [`coverage`] — scanline fractional-coverage rasterization
//!   ([`rasterize_exact_coverage`]), polygon / union areas in pixels, geodesic line lengths,
//!   WGS84 authalic cell areas ([`wgs84_authalic_q`], [`wgs84_geographic_cell_area_m2`]) and
//!   antimeridian handling ([`ring_lon_shifts`], [`lon_period_px`]).
//! * [`band_stats`] / [`reducers`] / [`histogram`] — exact (weighted) statistics, quantiles and
//!   `numpy.histogram`-compatible bins ([`BandStats`], [`BandStatsAcc`], [`StreamingZonalAcc`],
//!   [`BandHistogram`], [`Binner`]).
//! * [`burn`] — vector-to-raster label burning ([`burn_zones_to_grid`], [`BurnMode`],
//!   [`BurnedLabels`]).
//!
//! The crate works in **pixel / grid space** using a local [`Affine2D`]; CRS handling is left to
//! the caller, who may pass a transform closure `Fn(f64, f64) -> Option<(f64, f64)>` to the
//! `*_with` entry points.
//!
//! ## Cargo features
//!
//! * `json` *(default)* — GeoJSON parsing ([`PolygonMask::from_geojson`]), GeoJSON / attribute
//!   emission, and the JSON-producing statistics modules [`band_stats`] and [`reducers`] via
//!   `serde_json`. With `default-features = false` the crate has no `serde_json` dependency and
//!   provides coverage rasterization, burning, histograms, geodesics and polygon masks built
//!   from [`ZoneGeometry`].
//!
//! ```
//! use exactcover::{Affine2D, BurnGrid, BurnMode, BurnedLabels, ZoneFeature, ZoneGeometry, burn_zones_to_grid};
//!
//! let grid = BurnGrid {
//!     affine: Affine2D::from_gdal([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]),
//!     width: 2,
//!     height: 2,
//!     geographic: false,
//! };
//! let square = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]);
//! let mode = BurnMode::Constant { fill_value: 1, background: 0, all_touched: false };
//! let burned = burn_zones_to_grid(&grid, &[ZoneFeature::new(square)], mode).unwrap();
//! assert_eq!(burned, BurnedLabels::I32 { data: vec![1, 1, 1, 1], width: 2, height: 2 });
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

#[cfg(all(doctest, feature = "json"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod affine;
pub mod band_data;
#[cfg(feature = "json")]
pub mod band_stats;
pub mod burn;
mod clip;
pub mod coverage;
pub mod error;
pub mod geodesic;
#[cfg(feature = "json")]
mod geojson;
pub mod histogram;
pub mod polygon;
mod polygon_area;
#[cfg(feature = "json")]
pub mod reducers;
pub mod zone;

pub use self::affine::Affine2D;
pub use self::band_data::{BandData, SampleType};
#[cfg(feature = "json")]
pub use self::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    TileStrideWindow, TileTransformParams, compute_f32_band_stats, compute_f32_band_stats_typed,
    compute_f64_band_stats, compute_weighted_step_band_stats, empty_band_stats_json,
    format_category_key, percentile_key, quantile_linear_type7, quantile_linear_type7_f32,
    quantile_rank,
};
pub use self::burn::{
    BurnGrid, BurnMerge, BurnMode, BurnedLabels, DEFAULT_MAX_BURN_BYTES, ParseBurnMergeError,
    burn_zone_iter_to_grid, burn_zone_iter_to_grid_with, burn_zones_to_grid,
    burn_zones_to_grid_with,
};
#[cfg(feature = "json")]
pub use self::coverage::insert_empty_geom_fields;
pub use self::coverage::{
    COV_EPS, GridDesc, MAX_COVERAGE_WINDOW_CELLS, PIXEL_SET_EPS, PixelAreaModel, PlanarParts,
    ProjectedMaskWindow, SegmentBoundary, ZonalGeomKind, densify_ring_lonlat_with,
    finite_points_bounds, geo_point_lon_shift, geo_ring_lon_shifts, geom_kind_for_mask,
    lon_period_px, polygon_total_area_px, polygon_union_area_px, project_mask_to_grid,
    project_mask_to_grid_with, rasterize_exact_coverage, rasterize_line_geodesic_lengths_m,
    rasterize_line_geodesic_lengths_m_with, rasterize_lines_and_points_into, ring_area_px,
    ring_lon_shifts, ring_signed_area, snap_near_int, try_rasterize_exact_coverage,
    try_rasterize_exact_coverage_with_limit, visit_densified_lonlat, visit_segment_cells,
    wgs84_authalic_q, wgs84_geographic_cell_area_m2, wgs84_lonlat_segment_length_m,
    wgs84_radii_and_cos,
};
pub use self::error::{Error, ErrorKind, Result};
pub use self::histogram::{
    AscendingBins, Binner, HistDtype, ParseHistDtypeError, bin_edges, bin_of, sorted_bin_ranges,
    unsorted_counts, unsorted_weighted_counts,
};
pub use self::polygon::{MAX_POLYGON_VERTICES, Polygon, PolygonMask, Ring};
#[cfg(feature = "json")]
pub use self::polygon::{
    zone_geometry_to_geojson, zone_geometry_to_geojson_with, zone_value_to_json,
};
#[cfg(feature = "json")]
pub use self::reducers::{
    ExactGridSpec, PreparedZonalGeom, StreamingZonalAcc, WeightedGeom, WeightedStatsParams,
    compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_f64,
    compute_exact_grid_polygon_stats_with, compute_exact_grid_polygon_stats_with_f64,
    compute_typed_weighted_band_stats, compute_typed_weighted_f64_band_stats,
    compute_weighted_band_stats_with_params, compute_weighted_f64_band_stats_with_params,
    sort_f32_radix, weighted_valid_percent_and_masked,
};
pub use self::zone::{ZoneFeature, ZoneGeometry, ZoneValue};
