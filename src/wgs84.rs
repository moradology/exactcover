//! WGS84 authalic (equal-area) ellipsoid helpers: cell areas and segment lengths.
//!
//! Areas use the authalic latitude function `q(φ)`, so the area of a geographic cell
//! `[lon0, lon1] × [lat0, lat1]` is exact on the ellipsoid. Segment lengths are geodesic
//! (Karney inverse). Coordinates are `[lon, lat]` in degrees.

use crate::coverage::{
    wgs84_authalic_q, wgs84_geographic_cell_area_m2, wgs84_lonlat_segment_length_m,
};
use crate::error::Result;

/// WGS84 authalic zone integral `q(φ)` for geodetic latitude `phi_rad` in radians.
///
/// The ellipsoidal surface area between longitudes `[λ0, λ1]` and latitudes `[φ0, φ1]` is
/// `A = (b² / 2) · |λ1 − λ0| · |q(φ1) − q(φ0)|`.
#[inline]
pub fn authalic_q(phi_rad: f64) -> f64 {
    wgs84_authalic_q(phi_rad)
}

/// Exact WGS84 ellipsoidal area (m²) of the geographic cell spanning corners `a` and `b`
/// (`[lon, lat]` degrees).
///
/// ```
/// let a = exactcover::wgs84::geographic_cell_area_m2([0.0, 0.0], [1.0, 1.0]);
/// assert!((a - 1.2308e10).abs() < 1e7);
/// ```
#[inline]
pub fn geographic_cell_area_m2(a: [f64; 2], b: [f64; 2]) -> f64 {
    wgs84_geographic_cell_area_m2(a[0], b[0], a[1], b[1])
}

/// WGS84 inverse-geodesic distance in metres between `[lon, lat]` degree coordinates `a` and `b`.
///
/// Returns [`Error::InvalidGeometry`](crate::Error::InvalidGeometry) when a coordinate or the
/// resulting length is non-finite, or a latitude lies outside `[-90, 90]`.
#[inline]
pub fn segment_length_m(a: [f64; 2], b: [f64; 2]) -> Result<f64> {
    wgs84_lonlat_segment_length_m(a[0], a[1], b[0], b[1])
}
