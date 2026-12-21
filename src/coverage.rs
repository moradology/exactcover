//! Exact analytical (`exactextract`-style) sub-pixel coverage rasterizer, mask projection onto a
//! [`Grid`], and ellipsoidal per-cell area models.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::affine::Affine2D;
use crate::edge_index::EdgeIndex;
use crate::error::{Error, Result};
use crate::even_odd::{Normalized, RasterPolygon};
use crate::grid::{Grid, Window};
use crate::polygon::{GeomKind, Polygon, PolygonMask, Ring};
use pure_proj_core::geodesic::{WGS84_A, WGS84_E2, distance_m};

/// WGS84 semi-minor axis squared (m²).
const WGS84_B2: f64 = WGS84_A * WGS84_A * (1.0 - WGS84_E2);
/// Reusable thread-local scratch for polygon coverage, so repeated calls avoid re-allocating.
#[derive(Default)]
struct ZonalScratch {
    /// One band's plane rows of cell areas and run deltas, and a bit per entry marking the
    /// set ones.
    area: Vec<f64>,
    run_delta: Vec<f64>,
    touched: Vec<u64>,
}

thread_local! {
    static ZONAL_SCRATCH: RefCell<ZonalScratch> = RefCell::default();
}

/// WGS84 authalic zone integral `q(phi)` where `phi` is geodetic latitude in radians.
/// The ellipsoidal surface area between longitudes `[lam0, lam1]` and latitudes `[phi0, phi1]` is:
/// `A = (b^2 / 2) * |lam1 - lam0| * |q(phi1) - q(phi0)|`.
#[inline]
pub(crate) fn wgs84_authalic_q(phi_rad: f64) -> f64 {
    let e = WGS84_E2.sqrt();
    let s = phi_rad.sin();
    let es = e * s;
    s / (1.0 - es * es) + es.atanh() / e
}

/// Exact cancellation-free difference `q(lat1) - q(lat0)` of the WGS84 authalic zone integral
/// for geodetic latitudes in degrees (clamped to `[-90, 90]`).
///
/// Using `Δs = sin(φ1) - sin(φ0) = 2 · sin((φ1 - φ0)/2) · cos((φ1 + φ0)/2)` (with `cos` evaluated
/// via colatitude near `±90°`) avoids catastrophic cancellation when both latitudes lie near a pole.
#[inline]
pub(crate) fn wgs84_authalic_q_diff(lat0_deg: f64, lat1_deg: f64) -> f64 {
    let lat0 = lat0_deg.clamp(-90.0, 90.0);
    let lat1 = lat1_deg.clamp(-90.0, 90.0);
    let dphi_half = (0.5 * (lat1 - lat0)).to_radians();
    let mid_lat = 0.5 * (lat0 + lat1);
    let cos_mid = if mid_lat.abs() > 45.0 {
        let colat_deg = if mid_lat >= 0.0 {
            0.5 * ((90.0 - lat0) + (90.0 - lat1))
        } else {
            0.5 * ((90.0 + lat0) + (90.0 + lat1))
        };
        colat_deg.to_radians().sin()
    } else {
        mid_lat.to_radians().cos()
    };
    let ds = 2.0 * dphi_half.sin() * cos_mid;
    let s0 = lat0.to_radians().sin();
    let s1 = lat1.to_radians().sin();
    let e2 = WGS84_E2;
    let e = e2.sqrt();
    let e2_s0s1 = e2 * s0 * s1;
    let term1 = ds * (1.0 + e2_s0s1) / ((1.0 - e2 * s0 * s0) * (1.0 - e2 * s1 * s1));
    let term2 = (e * ds / (1.0 - e2_s0s1)).atanh() / e;
    term1 + term2
}

/// Exact WGS84 ellipsoidal area (m²) of a geographic cell `[lon0, lon1] × [lat0, lat1]` in degrees.
#[inline]
pub(crate) fn wgs84_geographic_cell_area_m2(
    lon0_deg: f64,
    lon1_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
) -> f64 {
    let dlam = (lon1_deg - lon0_deg).abs().to_radians();
    0.5 * WGS84_B2 * dlam * wgs84_authalic_q_diff(lat0_deg, lat1_deg).abs()
}

/// Wrap a longitude difference in degrees into `[-180, 180]`, preserving values already in range
/// without rounding error.
#[inline]
fn wrap_dlon_deg(d: f64) -> f64 {
    if d.abs() > 180.0 {
        (d + 180.0).rem_euclid(360.0) - 180.0
    } else {
        d
    }
}

/// Unbiased binary exponent `e` of a positive finite `f64` such that `x = m * 2^e` with
/// `1.0 <= m < 2.0`, including subnormals (`-1074 <= e <= -1023`).
#[inline]
pub(crate) fn f64_ilogb_pos(x: f64) -> i32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    if biased_exp != 0 {
        biased_exp - 1023
    } else {
        let mantissa = bits & 0x000f_ffff_ffff_ffff;
        let lz = mantissa.leading_zeros() as i32 - 12;
        -1023 - lz
    }
}

/// Exact normal power of two `2^exp` for `exp` in `-1022..=1022`.
#[inline]
fn pow2_normal(exp: i32) -> f64 {
    debug_assert!((-1022..=1022).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Scale `x` by `2^exp` using exact normal powers of two (no rounding error for normal results).
#[inline]
pub(crate) fn ldexp_f64(mut x: f64, exp: i32) -> f64 {
    let mut rem = exp.clamp(-2100, 2100);
    while rem > 1022 {
        x *= pow2_normal(1022);
        rem -= 1022;
    }
    while rem < -1022 {
        x *= pow2_normal(-1022);
        rem += 1022;
    }
    x * pow2_normal(rem)
}

/// Minimum per-pixel weight for weighted sums (`count`, `sum`, `area`, `mean`) and category totals.
pub(crate) const COV_EPS: f64 = 1e-12;

/// Minimum per-pixel weight for pixel-set statistics (`valid_pixels`, `masked_pixels`,
/// `valid_percent`, `min`, `max`, `unique`, `majority`, `minority`) so
/// `1e-9..1e-8 px²` CRS round-trip residue on aligned boundaries never admits neighbor pixels.
pub const PIXEL_SET_EPS: f64 = 1e-6;

/// Local WGS84 meridional radius `R_M`, prime-vertical radius `R_N`, and `|cos(phi)|` at `lat_deg`.
#[inline]
pub(crate) fn wgs84_radii_and_cos(lat_deg: f64) -> (f64, f64, f64) {
    let phi = lat_deg.clamp(-89.9999, 89.9999).to_radians();
    let s = phi.sin();
    let denom = 1.0 - WGS84_E2 * s * s;
    let sqrt_d = denom.sqrt();
    let rm = WGS84_A * (1.0 - WGS84_E2) / (denom * sqrt_d);
    let rn = WGS84_A / sqrt_d;
    (rm, rn, phi.cos().abs())
}

/// WGS84 inverse-geodesic distance in metres between two `(lon, lat)` degree coordinates.
///
/// Returns [`Error::InvalidGeometry`] when any endpoint coordinate or resulting length is
/// non-finite, or a latitude lies outside `[-90, 90]`.
#[inline]
pub(crate) fn wgs84_lonlat_segment_length_m(lo0: f64, la0: f64, lo1: f64, la1: f64) -> Result<f64> {
    if !(lo0.is_finite() && la0.is_finite() && lo1.is_finite() && la1.is_finite()) {
        return Err(Error::geometry(
            "non-finite cell-edge coordinate while measuring physical line length",
        ));
    }
    if la0.abs() > 90.0 || la1.abs() > 90.0 {
        return Err(Error::geometry("latitude outside [-90, 90]"));
    }
    let len = distance_m(lo0, la0, lo1, la1);
    if !len.is_finite() {
        return Err(Error::geometry("non-finite physical line segment length"));
    }
    Ok(len)
}

/// Snap values within `1e-6` of an integer onto it.
#[inline]
pub fn snap_near_int(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < 1e-6 { r } else { v }
}
/// Local WGS84 ellipsoidal ground area (m²) of 1 pixel centered at `(col + 0.5, row + 0.5)` via
/// central finite-difference Jacobian of `(col, row) -> (lon, lat)` and WGS84 principal radii of
/// curvature `R_M * R_N * cos(phi)`. `crs_to_lonlat` maps the grid's coordinate system to
/// `(lon, lat)` degrees (non-finite output marks an invalid location).
fn wgs84_projected_pixel_area_m2(
    crs_to_lonlat: &impl Fn(f64, f64) -> (f64, f64),
    p2c: &Affine2D,
    col: f64,
    row: f64,
) -> f64 {
    const EPS: f64 = 1e-3;
    let cx = col + 0.5;
    let cy = row + 0.5;
    let (sxc, syc) = p2c.forward(cx, cy);
    let (_, lac) = crs_to_lonlat(sxc, syc);
    let (sxm, sym) = p2c.forward(cx - EPS, cy);
    let (sxp, syp) = p2c.forward(cx + EPS, cy);
    let (sxn, syn) = p2c.forward(cx, cy - EPS);
    let (sxs, sys) = p2c.forward(cx, cy + EPS);
    let (lom, lam) = crs_to_lonlat(sxm, sym);
    let (lop, lap) = crs_to_lonlat(sxp, syp);
    let (lon, lan) = crs_to_lonlat(sxn, syn);
    let (los, las) = crs_to_lonlat(sxs, sys);
    if !(lac.is_finite()
        && lom.is_finite()
        && lam.is_finite()
        && lop.is_finite()
        && lap.is_finite()
        && lon.is_finite()
        && lan.is_finite()
        && los.is_finite()
        && las.is_finite())
    {
        return 0.0;
    }
    let inv_2eps = 0.5 / EPS;
    // Near either pole, `(lon, lat)` has a coordinate singularity (and `wgs84_radii_and_cos`
    // clamps latitude away from ±90°). Evaluate the surface area element directly in 3D WGS84
    // ECEF coordinates, `||∂P/∂c × ∂P/∂r||`, which is smooth across both poles and ±180°,
    // using a wider quarter-pixel stencil (`EPS_POLE = 0.25`, still strictly inside the cell)
    // so inverse projections that recover latitude via `asin(1 - O(r²))` (e.g. polar LAEA)
    // do not underflow to ±90° on metre-scale pixels.
    if lac.abs() >= 89.0
        || lam.abs() >= 89.0
        || lap.abs() >= 89.0
        || lan.abs() >= 89.0
        || las.abs() >= 89.0
    {
        const EPS_POLE: f64 = 0.5;
        let inv_2eps_pole = 0.5 / EPS_POLE;
        let (sxm, sym) = p2c.forward(cx - EPS_POLE, cy);
        let (sxp, syp) = p2c.forward(cx + EPS_POLE, cy);
        let (sxn, syn) = p2c.forward(cx, cy - EPS_POLE);
        let (sxs, sys) = p2c.forward(cx, cy + EPS_POLE);
        let (lom, lam) = crs_to_lonlat(sxm, sym);
        let (lop, lap) = crs_to_lonlat(sxp, syp);
        let (lon, lan) = crs_to_lonlat(sxn, syn);
        let (los, las) = crs_to_lonlat(sxs, sys);
        if !(lom.is_finite()
            && lam.is_finite()
            && lop.is_finite()
            && lap.is_finite()
            && lon.is_finite()
            && lan.is_finite()
            && los.is_finite()
            && las.is_finite())
        {
            return 0.0;
        }
        let ecef = |lon_deg: f64, lat_deg: f64| -> [f64; 3] {
            let (sin_phi, cos_phi) = lat_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
            let (sin_lam, cos_lam) = lon_deg.to_radians().sin_cos();
            let rn = WGS84_A / (1.0 - WGS84_E2 * sin_phi * sin_phi).sqrt();
            let r_xy = rn * cos_phi;
            [
                r_xy * cos_lam,
                r_xy * sin_lam,
                rn * (1.0 - WGS84_E2) * sin_phi,
            ]
        };
        let pm = ecef(lom, lam);
        let pp = ecef(lop, lap);
        let pn = ecef(lon, lan);
        let ps = ecef(los, las);
        let dc = [
            (pp[0] - pm[0]) * inv_2eps_pole,
            (pp[1] - pm[1]) * inv_2eps_pole,
            (pp[2] - pm[2]) * inv_2eps_pole,
        ];
        let dr = [
            (ps[0] - pn[0]) * inv_2eps_pole,
            (ps[1] - pn[1]) * inv_2eps_pole,
            (ps[2] - pn[2]) * inv_2eps_pole,
        ];
        let cx_v = dc[1] * dr[2] - dc[2] * dr[1];
        let cy_v = dc[2] * dr[0] - dc[0] * dr[2];
        let cz_v = dc[0] * dr[1] - dc[1] * dr[0];
        return (cx_v * cx_v + cy_v * cy_v + cz_v * cz_v).sqrt();
    }
    let wrap_dlon = |d: f64| -> f64 {
        if d > 180.0 {
            d - 360.0
        } else if d < -180.0 {
            d + 360.0
        } else {
            d
        }
    };
    let dlo_dc = wrap_dlon(lop - lom).to_radians() * inv_2eps;
    let dla_dc = (lap - lam).to_radians() * inv_2eps;
    let dlo_dr = wrap_dlon(los - lon).to_radians() * inv_2eps;
    let dla_dr = (las - lan).to_radians() * inv_2eps;
    let det = (dlo_dc * dla_dr - dlo_dr * dla_dc).abs();
    let (rm, rn, cos_phi) = wgs84_radii_and_cos(lac);
    det * rm * rn * cos_phi
}

/// Ellipsoidal pixel ground-area model over a native pixel window `[c0..c0+win_w) × [r0..r0+win_h)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AreaModel {
    /// Constant area per pixel (variation `< 1e-6` across the window, e.g. small UTM polygon).
    Constant(f64),
    /// Per-row exact area (m²) for Geographic and Web Mercator rasters (`O(win_h)`).
    PerRow(Vec<f64>),
    /// Coarse `N × N` bilinearly interpolated lattice for large projected windows.
    Lattice {
        nx: usize,
        ny: usize,
        vals: Vec<f64>,
        win_w: usize,
        win_h: usize,
    },
}

/// Maximum lattice nodes per axis for [`AreaModel::from_mapping`].
const MAX_LATTICE_NODES: usize = 1025;
/// Relative bilinear-vs-direct tolerance that triggers lattice refinement.
const LATTICE_REL_TOL: f64 = 1e-6;

impl AreaModel {
    /// Exact closed-form model for an axis-aligned WGS84 **geographic** (degrees) grid:
    /// per-row authalic band areas. Rotated grids fall back to [`Self::from_mapping`] with an
    /// identity mapping.
    pub(crate) fn geographic(
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
    ) -> Self {
        if win_w == 0 || win_h == 0 {
            return Self::Constant(0.0);
        }
        if p2c.is_axis_aligned() {
            let dlon = p2c.a.abs();
            return Self::build_per_row(win_h, |dy| {
                let r = r0 as f64 + dy as f64;
                let (_, y0) = p2c.forward(c0 as f64, r);
                let (_, y1) = p2c.forward(c0 as f64, r + 1.0);
                wgs84_geographic_cell_area_m2(0.0, dlon, y0, y1)
            });
        }
        Self::from_mapping(p2c, c0, r0, win_w, win_h, |x, y| (x, y))
    }

    /// Exact per-row model for an axis-aligned grid whose x coordinate maps to longitude and y
    /// coordinate to latitude independently. Rotated or sheared grids fall back to
    /// [`Self::from_mapping`] so off-diagonal affine terms are accounted for.
    pub(crate) fn axis_aligned(
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
        x_to_lon: impl Fn(f64) -> f64,
        y_to_lat: impl Fn(f64) -> f64,
    ) -> Self {
        if win_w == 0 || win_h == 0 {
            return Self::Constant(0.0);
        }
        if !p2c.is_axis_aligned() {
            return Self::from_mapping(p2c, c0, r0, win_w, win_h, |x, y| {
                (x_to_lon(x), y_to_lat(y))
            });
        }
        let (x0, _) = p2c.forward(c0 as f64, r0 as f64);
        let (x1, _) = p2c.forward(c0 as f64 + 1.0, r0 as f64);
        let lon0 = x_to_lon(x0);
        let lon_mid = x_to_lon(0.5 * (x0 + x1));
        let lon1 = x_to_lon(x1);
        // Sum two wrapped half-steps so antimeridian-wrapping `x_to_lon` closures (e.g.
        // `+179.5° -> -179.5°`) yield `1.0°` instead of `359.0°`, while wide cells up to `360°`
        // (e.g. `-180° -> 0° -> +180°`) keep their full span; wrapping the whole step at once
        // would collapse a `360°` cell to `0°`.
        let dlon = wrap_dlon_deg(lon_mid - lon0).abs() + wrap_dlon_deg(lon1 - lon_mid).abs();
        Self::build_per_row(win_h, |dy| {
            let r = r0 as f64 + dy as f64;
            let (_, y0) = p2c.forward(c0 as f64, r);
            let (_, y1) = p2c.forward(c0 as f64, r + 1.0);
            wgs84_geographic_cell_area_m2(0.0, dlon, y_to_lat(y0), y_to_lat(y1))
        })
    }

    /// General model for any projected / rotated grid: evaluates the exact WGS84 Jacobian on a
    /// adaptively refined lattice (5 nodes per axis, doubling up to 1025 and never exceeding the
    /// window size, until bilinear interpolation matches the direct Jacobian at node midpoints
    /// within `1e-6`).
    pub(crate) fn from_mapping(
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
        crs_to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        let mut vals = Vec::new();
        match build_area_lattice(&mut vals, p2c, c0, r0, win_w, win_h, &crs_to_lonlat) {
            LatticeShape::Constant(a) => Self::Constant(a),
            LatticeShape::Grid { nx, ny } => Self::Lattice {
                nx,
                ny,
                vals,
                win_w,
                win_h,
            },
        }
    }

    fn build_per_row(win_h: usize, mut row_area: impl FnMut(usize) -> f64) -> Self {
        let mut rows = Vec::with_capacity(win_h);
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        for dy in 0..win_h {
            let a = row_area(dy);
            min_a = min_a.min(a);
            max_a = max_a.max(a);
            rows.push(a);
        }
        if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
            return Self::Constant(0.5 * (min_a + max_a));
        }
        Self::PerRow(rows)
    }

    /// Whether every pixel in the window has the same area.
    #[inline(always)]
    pub(crate) fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Ground area (m²) of the full cell at window offset `(dx, dy)`.
    #[inline(always)]
    pub(crate) fn area_at(&self, dx: usize, dy: usize) -> f64 {
        match self {
            Self::Constant(a) => *a,
            Self::PerRow(rows) => rows[dy],
            Self::Lattice {
                nx,
                ny,
                vals,
                win_w,
                win_h,
            } => lattice_area_at(vals, *nx, *ny, *win_w, *win_h, dx, dy),
        }
    }
}

/// Result of [`build_area_lattice`].
enum LatticeShape {
    /// Every pixel has this area (m²).
    Constant(f64),
    /// `nx × ny` row-major node values were written to the caller's buffer.
    Grid { nx: usize, ny: usize },
}

/// Bilinear lookup of the ground area at window offset `(dx, dy)` on an `nx × ny` node lattice.
#[inline(always)]
fn lattice_area_at(
    vals: &[f64],
    nx: usize,
    ny: usize,
    win_w: usize,
    win_h: usize,
    dx: usize,
    dy: usize,
) -> f64 {
    let fx = if nx <= 1 || win_w <= 1 {
        0.0
    } else {
        (dx as f64 / ((win_w - 1) as f64)).clamp(0.0, 1.0) * ((nx - 1) as f64)
    };
    let fy = if ny <= 1 || win_h <= 1 {
        0.0
    } else {
        (dy as f64 / ((win_h - 1) as f64)).clamp(0.0, 1.0) * ((ny - 1) as f64)
    };
    let x0 = (fx.floor() as usize).min(nx.saturating_sub(1));
    let x1 = (x0 + 1).min(nx.saturating_sub(1));
    let y0 = (fy.floor() as usize).min(ny.saturating_sub(1));
    let y1 = (y0 + 1).min(ny.saturating_sub(1));
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let v00 = vals[y0 * nx + x0];
    let v10 = vals[y0 * nx + x1];
    let v01 = vals[y1 * nx + x0];
    let v11 = vals[y1 * nx + x1];
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

/// Builds the adaptive WGS84 Jacobian area lattice into `vals` (cleared and refilled, so a
/// reused buffer allocates nothing once it has grown). Node counts never exceed the window
/// size per axis, so a lattice with one node per pixel is exact.
fn build_area_lattice(
    vals: &mut Vec<f64>,
    p2c: &Affine2D,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    crs_to_lonlat: &impl Fn(f64, f64) -> (f64, f64),
) -> LatticeShape {
    vals.clear();
    if win_w == 0 || win_h == 0 {
        return LatticeShape::Constant(0.0);
    }
    let area_at_frac = |fx: f64, fy: f64| -> f64 {
        let col = c0 as f64 + fx * ((win_w - 1) as f64);
        let row = r0 as f64 + fy * ((win_h - 1) as f64);
        wgs84_projected_pixel_area_m2(crs_to_lonlat, p2c, col, row)
    };
    let frac = |i: usize, n: usize| {
        if n <= 1 {
            0.0
        } else {
            i as f64 / (n - 1) as f64
        }
    };
    let mut nx = 5.min(win_w);
    let mut ny = 5.min(win_h);
    let mut min_a;
    let mut max_a;
    let mut sum_a;
    let mut valid_nodes;
    loop {
        vals.clear();
        vals.reserve(nx * ny);
        min_a = f64::INFINITY;
        max_a = 0.0_f64;
        sum_a = 0.0_f64;
        valid_nodes = 0usize;
        for iy in 0..ny {
            for ix in 0..nx {
                let a = area_at_frac(frac(ix, nx), frac(iy, ny));
                if a > 0.0 {
                    min_a = min_a.min(a);
                    max_a = max_a.max(a);
                    sum_a += a;
                    valid_nodes += 1;
                }
                vals.push(a);
            }
        }
        // Compare bilinear interpolation with the direct Jacobian at node midpoints along
        // each axis; refine (double) only the axes that miss the tolerance.
        let (mut refine_x, mut refine_y) = (false, false);
        let can_x = nx > 1 && nx < MAX_LATTICE_NODES && nx < win_w;
        let can_y = ny > 1 && ny < MAX_LATTICE_NODES && ny < win_h;
        let rel_err = |direct: f64, interp: f64| {
            direct > 0.0 && interp > 0.0 && (direct - interp).abs() / direct > LATTICE_REL_TOL
        };
        if can_x {
            'x: for iy in 0..ny {
                for ix in 0..nx - 1 {
                    let interp = 0.5 * (vals[iy * nx + ix] + vals[iy * nx + ix + 1]);
                    let fx = 0.5 * (frac(ix, nx) + frac(ix + 1, nx));
                    if rel_err(area_at_frac(fx, frac(iy, ny)), interp) {
                        refine_x = true;
                        break 'x;
                    }
                }
            }
        }
        if can_y {
            'y: for iy in 0..ny - 1 {
                for ix in 0..nx {
                    let interp = 0.5 * (vals[iy * nx + ix] + vals[(iy + 1) * nx + ix]);
                    let fy = 0.5 * (frac(iy, ny) + frac(iy + 1, ny));
                    if rel_err(area_at_frac(frac(ix, nx), fy), interp) {
                        refine_y = true;
                        break 'y;
                    }
                }
            }
        }
        if !refine_x && !refine_y {
            break;
        }
        if refine_x {
            nx = ((nx - 1) * 2 + 1).min(MAX_LATTICE_NODES).min(win_w);
        }
        if refine_y {
            ny = ((ny - 1) * 2 + 1).min(MAX_LATTICE_NODES).min(win_h);
        }
    }
    if valid_nodes == 0 {
        return LatticeShape::Constant(0.0);
    }
    let mean_a = sum_a / (valid_nodes as f64);
    for v in vals.iter_mut() {
        if *v <= 0.0 {
            *v = mean_a;
        }
    }
    if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
        return LatticeShape::Constant(mean_a);
    }
    LatticeShape::Grid { nx, ny }
}

/// How a [`CellAreas`] maps pixels to the ground, which decides how
/// [`ProjectedMask::integrate_area`] measures partly covered cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AreaSource {
    /// Grid coordinates are WGS84 degrees.
    Geographic,
    /// Equal-area projection: ground area is proportional to planar area.
    EqualArea,
    /// A caller mapping to `(lon, lat)` that is not retained.
    Mapped,
}

/// Ground area (m²) of each full cell over a window of a [`Grid`].
///
/// Build it with [`Self::geographic`] (WGS84 degree grids, exact authalic bands),
/// [`Self::equal_area`] (equal-area projections, constant), [`Self::axis_aligned`] (independent
/// longitude / latitude axes such as Web Mercator) or [`Self::from_mapping`] (any projection,
/// via a grid-to-`(lon, lat)` closure). Feed it to [`crate::ZonalWeights`] through
/// [`crate::AreaWeights::Cells`], or integrate a polygon's covered area with
/// [`ProjectedMask::integrate_area`].
#[derive(Debug, Clone, PartialEq)]
pub struct CellAreas {
    model: AreaModel,
    /// `None` for window-independent (constant) areas.
    window: Option<Window>,
    source: AreaSource,
}

/// Read-only view of a [`CellAreas`] layout, e.g. for uploading to a GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CellAreasView<'a> {
    /// Every cell has this area (m²).
    Constant(f64),
    /// Area (m²) per window row, `height` long.
    PerRow(&'a [f64]),
    /// `nx × ny` row-major lattice of areas (m²) spanning the window corners to the window's
    /// last pixel centres, interpolated bilinearly.
    Lattice {
        /// Lattice nodes along x.
        nx: usize,
        /// Lattice nodes along y.
        ny: usize,
        /// Row-major node areas (m²), `nx * ny` long.
        values: &'a [f64],
        /// Window width in cells.
        width: usize,
        /// Window height in cells.
        height: usize,
    },
}

impl CellAreas {
    /// Exact per-row WGS84 authalic areas for a geographic (degree) grid over `window`. Rotated
    /// grids use the Jacobian lattice of [`Self::from_mapping`] with an identity mapping.
    pub fn geographic(grid: &Grid, window: Window) -> Self {
        let t = grid.affine();
        Self {
            model: AreaModel::geographic(&t, window.col0, window.row0, window.width, window.height),
            window: Some(window),
            source: AreaSource::Geographic,
        }
    }

    /// Constant per-cell area for a grid in an ellipsoidal **equal-area** projection (Albers,
    /// LAEA, cylindrical equal-area, ...): `|det(affine)| * unit_m²`, where `unit_m` is the
    /// length of one grid unit in metres. Fails unless `unit_m` is finite and positive.
    pub fn equal_area(grid: &Grid, unit_m: f64) -> Result<Self> {
        if !(unit_m.is_finite() && unit_m > 0.0) {
            return Err(Error::InvalidMeasure {
                what: "equal-area unit length",
                value: unit_m,
            });
        }
        let t = grid.affine();
        // Condition each row of the linear part and `unit_m` by exact powers of two so
        // intermediate products (`t.a * t.e`, `unit_m * unit_m`) neither overflow nor underflow
        // when the true physical area `|det(affine)| * unit_m²` is representable.
        let r0_max = t.a.abs().max(t.b.abs());
        let r1_max = t.d.abs().max(t.e.abs());
        let area = if r0_max == 0.0 || r1_max == 0.0 {
            0.0
        } else {
            let e0 = f64_ilogb_pos(r0_max);
            let e1 = f64_ilogb_pos(r1_max);
            let eu = f64_ilogb_pos(unit_m);
            let na = ldexp_f64(t.a, -e0);
            let nb = ldexp_f64(t.b, -e0);
            let nd = ldexp_f64(t.d, -e1);
            let ne = ldexp_f64(t.e, -e1);
            let nu = ldexp_f64(unit_m, -eu);
            let ndet = (na * ne - nb * nd).abs();
            ldexp_f64(ndet * (nu * nu), e0 + e1 + 2 * eu)
        };
        if !area.is_finite() {
            return Err(Error::InvalidMeasure {
                what: "equal-area cell area",
                value: area,
            });
        }
        Ok(Self {
            model: AreaModel::Constant(area),
            window: None,
            source: AreaSource::EqualArea,
        })
    }

    /// Exact per-row areas for an axis-aligned grid whose `x` maps to longitude and `y` to
    /// latitude independently (e.g. spherical Web Mercator). `x_to_lon` and `y_to_lat` convert
    /// grid coordinates to degrees.
    pub fn axis_aligned(
        grid: &Grid,
        window: Window,
        x_to_lon: impl Fn(f64) -> f64,
        y_to_lat: impl Fn(f64) -> f64,
    ) -> Self {
        let t = grid.affine();
        Self {
            model: AreaModel::axis_aligned(
                &t,
                window.col0,
                window.row0,
                window.width,
                window.height,
                x_to_lon,
                y_to_lat,
            ),
            window: Some(window),
            source: AreaSource::Mapped,
        }
    }

    /// Areas for any projected or rotated grid: the exact WGS84 Jacobian of `to_lonlat` (grid
    /// coordinates to `(lon, lat)` degrees) on an adaptively refined lattice of in-window pixel centres,
    /// interpolated bilinearly (constant when the variation is below `1e-6`).
    pub fn from_mapping(
        grid: &Grid,
        window: Window,
        to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        let t = grid.affine();
        Self {
            model: AreaModel::from_mapping(
                &t,
                window.col0,
                window.row0,
                window.width,
                window.height,
                to_lonlat,
            ),
            window: Some(window),
            source: AreaSource::Mapped,
        }
    }

    /// The window these areas describe; `None` when they are the same everywhere on the grid.
    #[inline]
    pub fn window(&self) -> Option<Window> {
        self.window
    }

    /// Area (m²) of the full cell at window-local `(local_col, local_row)`.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    #[inline]
    pub fn at(&self, local_col: usize, local_row: usize) -> f64 {
        self.model.area_at(local_col, local_row)
    }

    /// Whether every cell has the same area.
    #[inline]
    pub fn is_constant(&self) -> bool {
        self.model.is_constant()
    }

    /// Read-only view of the layout.
    #[inline]
    pub fn view(&self) -> CellAreasView<'_> {
        match &self.model {
            AreaModel::Constant(a) => CellAreasView::Constant(*a),
            AreaModel::PerRow(rows) => CellAreasView::PerRow(rows),
            AreaModel::Lattice {
                nx,
                ny,
                vals,
                win_w,
                win_h,
            } => CellAreasView::Lattice {
                nx: *nx,
                ny: *ny,
                values: vals,
                width: *win_w,
                height: *win_h,
            },
        }
    }

    pub(crate) fn model(&self) -> &AreaModel {
        &self.model
    }

    /// Check these areas describe `window` (window-independent areas always do).
    pub(crate) fn check_window(&self, window: Window) -> Result<()> {
        match self.window {
            Some(w) if w != window => Err(Error::WindowMismatch {
                what: "cell areas",
                expected: window,
                actual: w,
            }),
            _ => Ok(()),
        }
    }
}

/// Ground area (m²) of a polygon's interior inside each cell of a window, already integrated
/// over the cell's coverage. Produced by [`ProjectedMask::integrate_area`] and its variants.
#[derive(Debug, Clone, PartialEq)]
pub struct CoveredAreas {
    window: Window,
    values: Vec<f64>,
    matches_cell_product: bool,
}

impl CoveredAreas {
    /// The window the areas cover.
    #[inline]
    pub fn window(&self) -> Window {
        self.window
    }

    /// Row-major covered areas (m²), `width * height` long.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Number of cells in the window (`width * height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` when the window holds no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Iterator over row-major covered areas (m²).
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, f64> {
        self.values.iter()
    }

    /// Covered area (m²) of the cell at window-local `(local_col, local_row)`.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics when `(local_col, local_row)` is outside the window.
    #[inline]
    pub fn at(&self, local_col: usize, local_row: usize) -> f64 {
        assert!(
            local_col < self.window.width && local_row < self.window.height,
            "cell ({local_col}, {local_row}) outside area window"
        );
        self.values[local_row * self.window.width + local_col]
    }

    /// Total covered area (m²).
    #[inline]
    pub fn total(&self) -> f64 {
        self.values.iter().sum()
    }

    /// `true` when every cell's covered area equals `coverage * cell_area` (e.g. equal-area grids
    /// or polygon-only masks with no partially covered boundary cells), so callers do not need to
    /// rescan the window or store a separate per-cell area plane.
    #[inline]
    pub fn matches_cell_product(&self) -> bool {
        self.matches_cell_product
    }
}

impl AsRef<[f64]> for CoveredAreas {
    #[inline]
    fn as_ref(&self) -> &[f64] {
        &self.values
    }
}

impl std::ops::Index<(usize, usize)> for CoveredAreas {
    type Output = f64;

    /// Index by window-local `(local_col, local_row)` — 0-indexed from `window.col0, window.row0`,
    /// `(col, row)` order, NOT `(row, col)`.
    #[inline]
    fn index(&self, (local_col, local_row): (usize, usize)) -> &f64 {
        assert!(
            local_col < self.window.width && local_row < self.window.height,
            "cell ({local_col}, {local_row}) outside area window"
        );
        &self.values[local_row * self.window.width + local_col]
    }
}

/// Up to three antimeridian longitude shifts (`0.0`, `+360.0`, `-360.0`) stored inline on the
/// stack without heap allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmallShifts {
    vals: [f64; 3],
    len: u8,
}

impl SmallShifts {
    /// Single zero shift `[0.0]`.
    #[inline]
    pub const fn zero() -> Self {
        Self {
            vals: [0.0, 0.0, 0.0],
            len: 1,
        }
    }

    /// Slice view of the active shifts (`1..=3` elements).
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.vals[..usize::from(self.len)]
    }

    /// Number of shifts stored (`1..=3`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Always `false` for outputs of [`ring_lon_shifts_tol`].
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn push(&mut self, v: f64) {
        let idx = usize::from(self.len);
        if idx < 3 {
            self.vals[idx] = v;
            self.len += 1;
        }
    }
}

impl std::ops::Deref for SmallShifts {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl AsRef<[f64]> for SmallShifts {
    #[inline]
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

/// By-value iterator over [`SmallShifts`].
#[derive(Debug, Clone)]
pub struct SmallShiftsIter {
    shifts: SmallShifts,
    idx: u8,
}

impl Iterator for SmallShiftsIter {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<f64> {
        if self.idx < self.shifts.len {
            let v = self.shifts.vals[usize::from(self.idx)];
            self.idx += 1;
            Some(v)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = usize::from(self.shifts.len - self.idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for SmallShiftsIter {}

impl IntoIterator for SmallShifts {
    type Item = f64;
    type IntoIter = SmallShiftsIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        SmallShiftsIter {
            shifts: self,
            idx: 0,
        }
    }
}

/// Antimeridian longitude shifts (`0°`, `+360°`, `-360°`) at which `ring` overlaps `x_span`
/// widened by `eps` on each side. Always returns at least one shift (falling back to `[0.0]`).
pub fn ring_lon_shifts_tol(ring: &[[f64; 2]], x_span: (f64, f64), eps: f64) -> SmallShifts {
    if ring.is_empty() {
        return SmallShifts::zero();
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    // Plain comparisons: which of two equal zeros is kept cannot change the overlap tests.
    let (mut r_lo, mut r_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[lon, _] in ring {
        if lon.is_finite() {
            r_lo = if lon < r_lo { lon } else { r_lo };
            r_hi = if lon > r_hi { lon } else { r_hi };
        }
    }
    if !r_lo.is_finite() {
        return SmallShifts::zero();
    }
    let mut shifts = SmallShifts {
        vals: [0.0; 3],
        len: 0,
    };
    for shift in [0.0_f64, 360.0, -360.0] {
        let overlaps = if eps > 0.0 {
            r_hi + shift >= x_lo - eps && r_lo + shift <= x_hi + eps
        } else {
            r_lo + shift < x_hi && r_hi + shift > x_lo
        };
        if overlaps {
            shifts.push(shift);
        }
    }
    if shifts.is_empty() {
        shifts.push(0.0);
    }
    shifts
}

/// Shift a single point's longitude by `±360°` if needed to land inside `[x_lo, x_hi]`.
#[inline]
pub fn point_lon_shift(lon: f64, x_span: (f64, f64)) -> f64 {
    if !lon.is_finite() {
        return lon;
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    if lon < x_lo && lon + 360.0 <= x_hi {
        lon + 360.0
    } else if lon > x_hi && lon - 360.0 >= x_lo {
        lon - 360.0
    } else {
        lon
    }
}

/// Bounding box of the finite points, in `[min_x, min_y, max_x, max_y]` order.
pub fn finite_points_bounds<'a>(
    points: impl IntoIterator<Item = &'a [f64; 2]>,
) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    for &[x, y] in points {
        if x.is_finite() && y.is_finite() {
            any = true;
            b[0] = b[0].min(x);
            b[1] = b[1].min(y);
            b[2] = b[2].max(x);
            b[3] = b[3].max(y);
        }
    }
    any.then_some(b)
}

/// Kahan's FMA-accurate `a * b - c * d` (within 1.5 ulps even under near-cancellation).
#[inline]
fn diff_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    let err = (-c).mul_add(d, cd);
    a.mul_add(b, -cd) + err
}

/// Signed planar shoelace area, implicitly closing the ring. Counterclockwise rings are positive.
#[inline]
pub fn ring_signed_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    // Anchor each axis at the vertex coordinate with smallest magnitude rather than `ring[0]`.
    // Subtracting a huge outlier vertex (e.g. `(2^54, 2^54)` in `[(2^54, 2^54), (0, 0), (1, 0)]`)
    // rounds small coordinates identically and zeroes out valid rings, whereas the min-magnitude
    // coordinate preserves both near-zero vertices and tightly clustered large-offset rings.
    let [mut ox, mut oy] = ring[0];
    let [mut abs_ox, mut abs_oy] = [ox.abs(), oy.abs()];
    for &[x, y] in &ring[1..] {
        if x.abs() < abs_ox {
            (ox, abs_ox) = (x, x.abs());
        }
        if y.abs() < abs_oy {
            (oy, abs_oy) = (y, y.abs());
        }
    }
    // The plain offsets serve unless their largest magnitude is outside [1e-150, 1e150].
    let (twice_area, max_abs) = shoelace(ring, |[x, y]| [x - ox, y - oy]);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return if max_abs == 0.0 { 0.0 } else { f64::NAN };
    }
    if (1e-150..=1e150).contains(&max_abs) {
        return 0.5 * twice_area;
    }
    let scale_exp = f64_ilogb_pos(max_abs);
    let scaled = |[x, y]: [f64; 2]| [ldexp_f64(x - ox, -scale_exp), ldexp_f64(y - oy, -scale_exp)];
    ldexp_f64(0.5 * shoelace(ring, scaled).0, 2 * scale_exp)
}

/// Twice the signed area of `ring` after mapping each vertex through `offset`, summed with
/// compensation, and the largest offset coordinate magnitude (NaN offsets are skipped).
#[inline(always)]
fn shoelace(ring: &[[f64; 2]], offset: impl Fn([f64; 2]) -> [f64; 2]) -> (f64, f64) {
    let (mut sum, mut comp, mut max_abs) = (0.0_f64, 0.0_f64, 0.0_f64);
    let [mut ax, mut ay] = offset(ring[0]);
    let mut edge_to = |b: [f64; 2]| {
        let [bx, by] = offset(b);
        for d in [bx.abs(), by.abs()] {
            max_abs = if d > max_abs { d } else { max_abs };
        }
        let term = diff_of_products(ax, by, bx, ay);
        let t = sum + term;
        let (big, small) = if sum.abs() >= term.abs() {
            (sum, term)
        } else {
            (term, sum)
        };
        comp += (big - t) + small;
        sum = t;
        [ax, ay] = [bx, by];
    };
    for &b in &ring[1..] {
        edge_to(b);
    }
    edge_to(ring[0]);
    // A sum that overflows stays non-finite, and the compensation is dropped.
    let total = if sum.is_finite() {
        sum + comp
    } else {
        sum + 0.0
    };
    (total, max_abs)
}

#[derive(Clone, Copy)]
struct EdgeGridWindow {
    c0: i64,
    r0: i64,
    win_w: usize,
    win_h: usize,
}

/// Traverse one directed edge `[x0, y0] -> [x1, y1]` across the pixel grid `[c0..c1) × [r0..r1)`
/// and accumulate exact Green's-theorem per-cell area and scanline run deltas.
fn accumulate_edge_exact(
    p0: [f64; 2],
    p1: [f64; 2],
    window: EdgeGridWindow,
    area: &mut [f64],
    run_delta: &mut [f64],
) {
    let (win_w, stride_delta) = (window.win_w, window.win_w + 1);
    edge_pieces(
        p0,
        p1,
        window,
        0..window.win_h,
        |row, slot, cell_area, delta| {
            // A piece left of the window (slot zero) shifts every cell in its row.
            if slot > 0 {
                area[row * win_w + slot - 1] += cell_area;
            }
            run_delta[row * stride_delta + slot] += delta;
        },
    );
}

/// Split one directed edge `[x0, y0] -> [x1, y1]` at the row and column lines of the pixel grid
/// `[c0..c1) × [r0..r1)` and report each piece within the window `rows`, in order along the
/// edge, as `piece(row, slot, area, delta)`: its window row; `slot` zero for a piece left of the
/// window and `col + 1` for one in window column `col`, whose cell gains the exact
/// Green's-theorem `area`; and the scanline run delta it adds to every cell right of it. Pieces
/// right of the window add nothing and are skipped.
///
/// Restricting to `rows` only drops pieces: the edge is clipped to the whole window's rows
/// first, which fixes the column lines it crosses, and it is split at every row line anyway, so
/// the pieces within `rows` start and end where the whole window's do. Clipping to `rows` alone
/// would not do: the rounded x at their first row line can lie past a column line that the edge
/// crosses just inside, and that crossing would be missed.
///
/// Kept out of the loop over a band's edges natively, where inlining it there measured 5-10%
/// slower; on wasm32 inlining measured up to 7% faster.
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn edge_pieces(
    [x0, y0]: [f64; 2],
    [x1, y1]: [f64; 2],
    window: EdgeGridWindow,
    rows: Range<usize>,
    mut piece: impl FnMut(usize, usize, f64, f64),
) {
    let EdgeGridWindow {
        c0,
        r0,
        win_w,
        win_h,
    } = window;
    if y0 == y1 || !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let r1 = r0 + win_h as i64;
    let c1 = c0 + win_w as i64;
    let r0_f = r0 as f64;
    let r1_f = r1 as f64;
    let (b0, b1) = (r0 + rows.start as i64, r0 + rows.end as i64);
    let (b0_f, b1_f) = (b0 as f64, b1 as f64);

    // Quick vertical reject if edge is completely outside the rows to visit. (The coordinates
    // are finite, so plain comparisons serve; `f64::min` and `max` cost more on wasm32.)
    let ascending_y = y1 > y0;
    let (y_min, y_max) = if ascending_y { (y0, y1) } else { (y1, y0) };
    if y_max <= b0_f || y_min >= b1_f {
        return;
    }
    // Pieces end at every row line they meet, so each lies in the row of its lower end (which
    // is what `containing_cell` gives for it).
    let mut emit = |ay: f64, by: f64, ax: f64, bx: f64| {
        let seg_dy = by - ay;
        let r = (if ascending_y { ay } else { by }).floor() as i64;
        if r >= b0 && r < b1 {
            let row = (r - r0) as usize;
            let c = containing_cell(ax, bx);
            if c < c0 {
                piece(row, 0, 0.0, -seg_dy);
            } else if c < c1 {
                // Average offsets so a half-cell survives even when the ULP at c is 1.
                let right = c as f64 + 1.0;
                let area = (ax - right).midpoint(bx - right) * seg_dy;
                piece(row, (c - c0) as usize + 1, area, -seg_dy);
            }
        }
    };
    let (x_lo, x_hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    // An edge within the rows that crosses no row or column line is a single piece between its
    // own ends, as the walk below would find. Densified and finely detailed rings consist
    // mostly of such edges.
    if y_min >= b0_f && y_max <= b1_f && y_min.floor() + 1.0 >= y_max && x_lo.ceil() > x_hi.floor()
    {
        emit(y0, y1, x0, x1);
        return;
    }

    // Scale coordinates by exact powers of two so differences and the 2x2 line determinant
    // never overflow even for extreme far-outside vertices (up to f64::MAX), and evaluate
    // crossings directly in window y-coordinates to avoid global-t cancellation.
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(x0, x1);
    let sy = axis_scale(y0, y1);
    // Dividing by an exact power of two equals multiplying by its exact inverse.
    let (inv_sx, inv_sy) = (1.0 / sx, 1.0 / sy);
    let x0s = x0 * inv_sx;
    let x1s = x1 * inv_sx;
    let y0s = y0 * inv_sy;
    let y1s = y1 * inv_sy;
    let dxs = x1s - x0s;
    let dys = y1s - y0s;
    if dys == 0.0 {
        return;
    }
    let prod = x1s * y0s;
    let cross = x0s.mul_add(y1s, -prod) - x1s.mul_add(y0s, -prod);
    let x_at = |y: f64| -> f64 {
        if dxs == 0.0 {
            x0
        } else {
            (sx * ((y * inv_sy).mul_add(dxs, cross) / dys)).clamp(x_lo, x_hi)
        }
    };
    // The height at which the edge's line crosses the column line `cx`.
    let y_at = |cx: i64| sy * ((cx as f64 * inv_sx).mul_add(dys, -cross) / dxs);

    // Clip segment directly to y ∈ [r0, r1].
    let (sy0, sx0, sy1, sx1) = if ascending_y {
        let sy0 = if y0 < r0_f { r0_f } else { y0 };
        let sx0 = if y0 < r0_f { x_at(r0_f) } else { x0 };
        let sy1 = if y1 > r1_f { r1_f } else { y1 };
        let sx1 = if y1 > r1_f { x_at(r1_f) } else { x1 };
        (sy0, sx0, sy1, sx1)
    } else {
        let sy0 = if y0 > r1_f { r1_f } else { y0 };
        let sx0 = if y0 > r1_f { x_at(r1_f) } else { x0 };
        let sy1 = if y1 < r0_f { r0_f } else { y1 };
        let sx1 = if y1 < r0_f { x_at(r0_f) } else { x1 };
        (sy0, sx0, sy1, sx1)
    };
    let (sy_lo, sy_hi) = if ascending_y { (sy0, sy1) } else { (sy1, sy0) };
    if sy_hi <= sy_lo || !sx0.is_finite() || !sx1.is_finite() {
        return;
    }
    // The column lines within [c0, c1] the clipped edge may cross, in order along the edge.
    let (sx_lo, sx_hi) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
    let (first, last) = (
        (sx_lo.ceil() as i64).max(c0),
        (sx_hi.floor() as i64).min(c1),
    );
    let (mut cx, cx_end, col_step) = if dxs == 0.0 || first > last {
        (0, 0, 1)
    } else if dxs > 0.0 {
        (first, last + 1, 1)
    } else {
        (last, first - 1, -1)
    };

    // Clip again to the rows to visit, at row lines where the edge is split anyway.
    let (ay0, ax0) = if sy0 < b0_f {
        (b0_f, x_at(b0_f))
    } else if sy0 > b1_f {
        (b1_f, x_at(b1_f))
    } else {
        (sy0, sx0)
    };
    let (ay1, ax1) = if sy1 < b0_f {
        (b0_f, x_at(b0_f))
    } else if sy1 > b1_f {
        (b1_f, x_at(b1_f))
    } else {
        (sy1, sx1)
    };
    let (lo_y, hi_y) = if ascending_y { (ay0, ay1) } else { (ay1, ay0) };
    // Column crossings move along the edge as the column steps toward its end (rounding is
    // monotone), so those inside (lo_y, hi_y) are consecutive.
    let before = |y: f64| if ascending_y { y <= lo_y } else { y >= hi_y };
    if ay0 != sy0 && cx != cx_end {
        // The start moved to a row line: begin at the column line next to it, and step to the
        // first crossing past it.
        let start = cx;
        cx = if col_step > 0 {
            (ax0.ceil() as i64).clamp(first, last + 1)
        } else {
            (ax0.floor() as i64).clamp(first - 1, last)
        };
        while cx != start && !before(y_at(cx - col_step)) {
            cx -= col_step;
        }
        while cx != cx_end && before(y_at(cx)) {
            cx += col_step;
        }
    }
    // Row lines strictly inside (lo_y, hi_y), in order along the edge.
    let (mut ry, ry_end, row_step) = if ascending_y {
        (lo_y.floor() as i64 + 1, hi_y.ceil() as i64, 1)
    } else {
        (hi_y.ceil() as i64 - 1, lo_y.floor() as i64, -1)
    };

    // Break the edge at the row lines and column crossings strictly inside (lo_y, hi_y). Each
    // kind arrives in order along the edge, so merging the two visits the breaks in the order
    // sorting them would; equal breaks only bound empty pieces.
    let (mut ay, mut ax) = (ay0, ax0);
    let mut col_y = None;
    loop {
        // The next column crossing inside, unless one is waiting.
        while col_y.is_none() && cx != cx_end {
            let y = y_at(cx);
            cx += col_step;
            if y > lo_y && y < hi_y {
                col_y = Some(y);
            } else if !before(y) {
                // Past the end, and so are the rest.
                cx = cx_end;
            }
        }
        let row_y = (ry != ry_end).then_some(ry as f64);
        let by = match (row_y, col_y) {
            (Some(a), Some(b)) if (a <= b) == ascending_y || a == b => {
                ry += row_step;
                a
            }
            (Some(a), None) => {
                ry += row_step;
                a
            }
            (_, Some(b)) => {
                col_y = None;
                b
            }
            (None, None) => break,
        };
        if by != ay {
            let bx = x_at(by);
            emit(ay, by, ax, bx);
            ax = bx;
        }
        ay = by;
    }
    if ay1 != ay {
        emit(ay, ay1, ax, ax1);
    }
}

/// Index of the unit cell containing the segment between coordinates `a` and `b` (both within
/// one cell). The midpoint can round onto a neighbouring integer at large magnitudes (e.g.
/// `2^52 + 0.5`), so the result is clamped to the cells the endpoints actually span.
fn containing_cell(a: f64, b: f64) -> i64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let min_cell = lo.floor() as i64;
    let max_cell = (hi.ceil() as i64).saturating_sub(1).max(min_cell);
    ((0.5 * (lo + hi)).floor() as i64).clamp(min_cell, max_cell)
}

/// Default cap on the number of cells in one [`try_rasterize_exact_coverage`] window
/// (`8192 × 8192`).
///
/// The coverage is one `f64` plane, 512 MiB at the cap. Queries through the edge index
/// ([`ProjectedMask::coverage_in`] and its relatives) need two scratch planes as large, about
/// 1.5 GiB in all. Larger areas should be processed as stitched subwindows, which produce
/// bit-identical results.
pub(crate) const MAX_COVERAGE_WINDOW_CELLS: usize = 1 << 26;

/// Cap on the number of cells in an all-touched mask (one byte per cell, `2^32` ≈ 4 GiB).
///
/// Checked before the mask is allocated so a hostile grid cannot trigger a capacity-overflow
/// panic or exhaust memory.
#[cfg(target_pointer_width = "64")]
pub(crate) const MAX_TOUCHED_MASK_CELLS: usize = 1 << 32;
/// On 32-bit targets `1 << 32` overflows `usize`; cap at the largest allocatable size instead.
#[cfg(not(target_pointer_width = "64"))]
pub(crate) const MAX_TOUCHED_MASK_CELLS: usize = isize::MAX as usize;

/// Largest window origin + extent accepted on either axis (`2^53`), so every cell index is an
/// exactly representable `f64` and `i64` arithmetic on window bounds cannot overflow.
const MAX_WINDOW_COORD: u64 = 1 << 53;

/// Validate a coverage window and return its cell count, without allocating.
fn checked_window_cells(
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    max_cells: usize,
) -> Result<usize> {
    // The output holds one `f64` per cell, and a `Vec` cannot exceed `isize::MAX` bytes.
    let max_cells = max_cells.min(isize::MAX as usize / std::mem::size_of::<f64>());
    let too_large = || Error::WindowTooLarge {
        width: win_w,
        height: win_h,
        max_cells,
    };
    let n_px = win_w.checked_mul(win_h).ok_or_else(too_large)?;
    if n_px > max_cells {
        return Err(too_large());
    }
    let fits = |origin: usize, extent: usize| {
        origin
            .checked_add(extent)
            .is_some_and(|end| end as u64 <= MAX_WINDOW_COORD)
    };
    if !fits(c0, win_w) || !fits(r0, win_h) {
        return Err(Error::InvalidInput(format!(
            "coverage window origin ({c0}, {r0}) + extent ({win_w}, {win_h}) exceeds 2^53"
        )));
    }
    Ok(n_px)
}

/// Rasterize exact analytical coverage fractions for pixel-space polygons, polylines and points
/// over window `[c0..c0+win_w) × [r0..r0+win_h)`, rejecting windows above
/// [`MAX_COVERAGE_WINDOW_CELLS`] before allocating. See [`Coverage::rasterize`] for the
/// semantics.
pub(crate) fn try_rasterize_exact_coverage<P: RasterPolygon>(
    polygons_px: &[P],
    lines_px: &[Ring],
    points_px: &[[f64; 2]],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Result<Vec<f64>> {
    try_rasterize_exact_coverage_with_limit(
        polygons_px,
        lines_px,
        points_px,
        c0,
        r0,
        win_w,
        win_h,
        MAX_COVERAGE_WINDOW_CELLS,
    )
}

/// [`try_rasterize_exact_coverage`] with a caller-chosen cap on `win_w × win_h` cells.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_rasterize_exact_coverage_with_limit<P: RasterPolygon>(
    polygons_px: &[P],
    lines_px: &[Ring],
    points_px: &[[f64; 2]],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    max_cells: usize,
) -> Result<Vec<f64>> {
    let n_px = checked_window_cells(c0, r0, win_w, win_h, max_cells)?;
    let mut cov = vec![0.0_f64; n_px];
    if n_px == 0 {
        return Ok(cov);
    }
    rasterize_polygons_into(polygons_px, c0, r0, win_w, win_h, &mut cov);
    rasterize_lines_and_points_into(
        lines_px,
        points_px,
        polygons_px.iter().any(|p| !p.as_ref().is_empty()),
        None,
        c0,
        r0,
        win_w,
        win_h,
        &mut cov,
    );
    Ok(cov)
}

/// Whether `poly` has at least one ring that can contribute coverage.
fn polygon_has_area(poly: &[Ring]) -> bool {
    poly.iter().any(|ring| ring.len() >= 3)
}

/// Fold one row of `run_delta` prefix sums plus boundary-cell area into `cov_row` for the first
/// polygon, overwriting `cov_row` directly (avoiding a prior `cov.fill(0.0)` pass) and clearing
/// any non-zero entries of `delta_row` and `area_row` back to `0.0` in-place so the next
/// strip/polygon never needs `area.fill(0.0)` or `run_delta.fill(0.0)`.
#[inline]
fn scan_coverage_row_first_and_clear(
    delta_row: &mut [f64],
    area_row: &mut [f64],
    cov_row: &mut [f64],
) {
    let win_w = cov_row.len();
    let mut prefix = 0.0_f64;
    let mut i = 0usize;
    let chunks_end = win_w & !3;
    while i < chunks_end {
        let d0 = delta_row[i];
        let d1 = delta_row[i + 1];
        let d2 = delta_row[i + 2];
        let d3 = delta_row[i + 3];
        let a0 = area_row[i];
        let a1 = area_row[i + 1];
        let a2 = area_row[i + 2];
        let a3 = area_row[i + 3];
        let any_nonzero = d0.to_bits()
            | d1.to_bits()
            | d2.to_bits()
            | d3.to_bits()
            | a0.to_bits()
            | a1.to_bits()
            | a2.to_bits()
            | a3.to_bits();
        if any_nonzero == 0 {
            let v = prefix.clamp(0.0, 1.0);
            let out = if v > 0.0 { v } else { 0.0 };
            cov_row[i] = out;
            cov_row[i + 1] = out;
            cov_row[i + 2] = out;
            cov_row[i + 3] = out;
        } else {
            for k in 0..4 {
                let idx = i + k;
                let d = delta_row[idx];
                if d != 0.0 {
                    delta_row[idx] = 0.0;
                    prefix += d;
                }
                let a = area_row[idx];
                if a != 0.0 {
                    area_row[idx] = 0.0;
                }
                let v = (prefix + a).clamp(0.0, 1.0);
                cov_row[idx] = if v > 0.0 { v } else { 0.0 };
            }
        }
        i += 4;
    }
    while i < win_w {
        let d = delta_row[i];
        if d != 0.0 {
            delta_row[i] = 0.0;
            prefix += d;
        }
        let a = area_row[i];
        if a != 0.0 {
            area_row[i] = 0.0;
        }
        let v = (prefix + a).clamp(0.0, 1.0);
        cov_row[i] = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
    // Clear the trailing sentinel column (`win_w`) written by edges in the last column.
    if let Some(last) = delta_row.last_mut()
        && *last != 0.0
    {
        *last = 0.0;
    }
}

/// Subsequent-polygon variant of [`scan_coverage_row_first_and_clear`] that accumulates with
/// capped addition and clears non-zero `delta_row` / `area_row` entries back to `0.0` in-place.
#[inline]
fn scan_coverage_row_add_and_clear(
    delta_row: &mut [f64],
    area_row: &mut [f64],
    cov_row: &mut [f64],
) {
    let win_w = cov_row.len();
    let mut prefix = 0.0_f64;
    let mut i = 0usize;
    let chunks_end = win_w & !3;
    while i < chunks_end {
        let any_nonzero = delta_row[i].to_bits()
            | delta_row[i + 1].to_bits()
            | delta_row[i + 2].to_bits()
            | delta_row[i + 3].to_bits()
            | area_row[i].to_bits()
            | area_row[i + 1].to_bits()
            | area_row[i + 2].to_bits()
            | area_row[i + 3].to_bits();
        if any_nonzero == 0 {
            let v = prefix.clamp(0.0, 1.0);
            if v > 0.0 {
                cov_row[i] = (cov_row[i] + v).min(1.0);
                cov_row[i + 1] = (cov_row[i + 1] + v).min(1.0);
                cov_row[i + 2] = (cov_row[i + 2] + v).min(1.0);
                cov_row[i + 3] = (cov_row[i + 3] + v).min(1.0);
            }
        } else {
            for k in 0..4 {
                let idx = i + k;
                let d = delta_row[idx];
                if d != 0.0 {
                    delta_row[idx] = 0.0;
                    prefix += d;
                }
                let a = area_row[idx];
                if a != 0.0 {
                    area_row[idx] = 0.0;
                }
                let v = (prefix + a).clamp(0.0, 1.0);
                if v > 0.0 {
                    cov_row[idx] = (cov_row[idx] + v).min(1.0);
                }
            }
        }
        i += 4;
    }
    while i < win_w {
        let d = delta_row[i];
        if d != 0.0 {
            delta_row[i] = 0.0;
            prefix += d;
        }
        let a = area_row[i];
        if a != 0.0 {
            area_row[i] = 0.0;
        }
        let v = (prefix + a).clamp(0.0, 1.0);
        if v > 0.0 {
            cov_row[i] = (cov_row[i] + v).min(1.0);
        }
        i += 1;
    }
    if let Some(last) = delta_row.last_mut()
        && *last != 0.0
    {
        *last = 0.0;
    }
}

/// Accumulate exact polygon coverage into `cov` (length `win_w * win_h`, already validated).
fn rasterize_polygons_into<P: RasterPolygon>(
    polygons_px: &[P],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
) {
    for poly in polygons_px {
        polygon_coverage_runs(poly, (c0, r0, win_w, win_h), |row, cols, v| {
            let start = row * win_w;
            for c in &mut cov[start + cols.start..start + cols.end] {
                *c = (*c + v).min(1.0);
            }
        });
    }
}

/// Exact coverage of one polygon over `[c0..c0+win_w) × [r0..r0+win_h)`, visited as
/// `visit(row, cols, v)`: window-relative runs of cells within one row that share coverage
/// `v > 0`, in row-major order.
///
/// Each cell's coverage is `clamp(prefix + area, 0, 1)`: the areas of its pieces summed in edge
/// order, and its row's run deltas summed left to right into `prefix`, as whole-window planes
/// would sum them. Only a cell holding a piece can differ from its left neighbour, so the scan
/// visits just the marked cells. The planes hold a band of the polygon's rows at a time, filled
/// from the edges that reach those rows in ring and edge order; [`edge_pieces`] makes the same
/// pieces in a band as in the whole window.
fn polygon_coverage_runs<P: RasterPolygon>(
    source: &P,
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
    visit: impl FnMut(usize, Range<usize>, f64),
) {
    let poly = source.as_ref();
    let window = EdgeGridWindow {
        c0: c0 as i64,
        r0: r0 as i64,
        win_w,
        win_h,
    };
    if !polygon_has_area(poly) {
        return;
    }
    let Some(span) = plane_span(poly, window) else {
        return;
    };
    // Filter out non-finite projected vertices (e.g. poles/far-antimeridian vertices outside a
    // projected CRS domain) so each ring remains closed instead of leaking unmatched run deltas
    // across scanlines.
    let finite = |&&[x, y]: &&[f64; 2]| x.is_finite() && y.is_finite();
    let clean: Vec<Ring>;
    let rings = if poly.iter().flatten().all(|p| finite(&p)) {
        poly
    } else {
        clean = poly
            .iter()
            .map(|ring| ring.iter().filter(finite).copied().collect())
            .collect();
        &clean
    };
    // Walk the rings with area so that exteriors add and holes subtract.
    let backwards = rings
        .iter()
        .enumerate()
        .map(|(i, ring)| {
            let area = if ring.len() < 3 {
                0.0
            } else {
                ring_signed_area(ring)
            };
            (area.is_finite() && area != 0.0).then(|| source.is_hole(i) == (area > 0.0))
        })
        .collect();
    let polygon = DirectedRings { rings, backwards };
    ZONAL_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        sum_bands(&mut scratch, &polygon, window, span, visit);
        // Keep at most 4 MiB on threads that once rasterized a large window.
        if scratch.area.capacity() > 4 * BAND_CELLS {
            *scratch = ZonalScratch::default();
        }
    });
}

/// A polygon's closed rings, each with whether to walk it backwards (`None`: leave it out).
struct DirectedRings<'a> {
    rings: &'a [Ring],
    backwards: Vec<Option<bool>>,
}

/// Consecutive edges of [`DirectedRings`], numbering those of all rings in turn: edges
/// `start..end`, the first of them from vertex `vertex` of ring `ring`.
#[derive(Clone)]
struct EdgeRun {
    ring: usize,
    vertex: usize,
    start: usize,
    end: usize,
}

/// Most runs of edges listed for one band by [`DirectedRings::band_runs`].
const MAX_BAND_RUNS: usize = 1 << 13;

impl DirectedRings<'_> {
    /// Visit the edges of `run` as `edge(from, to)`, in its rings' directions.
    #[inline]
    fn visit_edges(&self, run: &EdgeRun, mut edge: impl FnMut([f64; 2], [f64; 2])) {
        let (mut ring, mut vertex, mut left) = (run.ring, run.vertex, run.end - run.start);
        while left > 0 {
            let pts = &self.rings[ring];
            let n = left.min(pts.len() - vertex);
            if let Some(backwards) = self.backwards[ring] {
                for i in vertex..vertex + n {
                    let (a, b) = (pts[i], pts[if i + 1 < pts.len() { i + 1 } else { 0 }]);
                    let (from, to) = if backwards { (b, a) } else { (a, b) };
                    edge(from, to);
                }
            }
            (ring, vertex, left) = (ring + 1, 0, left - n);
        }
    }

    /// The runs of edges to walk for each of `bands` bands of `height` rows, the first from the
    /// row line `base` up: every edge with an end in the band or ends on both sides of it, in
    /// ring and edge order. The outer bands also take the edges beyond them.
    ///
    /// A run bridges gaps of up to `edges / MAX_BAND_RUNS` edges, which bounds the lists for any
    /// polygon: two runs of a band start more than `edges / MAX_BAND_RUNS + 1` edges apart, so
    /// it has at most [`MAX_BAND_RUNS`]. That is 256 KiB for a band of at least 2^15 cells
    /// (see [`BAND_CELLS`]), or 8 bytes per cell. A bridged edge has no piece in the band, so
    /// it only costs the comparisons that turn it away.
    fn band_runs(&self, base: f64, height: usize, bands: usize) -> Vec<Vec<EdgeRun>> {
        let edges = self.rings.iter().map(Vec::len).sum();
        if bands == 1 {
            return vec![vec![EdgeRun {
                ring: 0,
                vertex: 0,
                start: 0,
                end: edges,
            }]];
        }
        let gap = edges / MAX_BAND_RUNS;
        let mut runs: Vec<Vec<EdgeRun>> = vec![Vec::new(); bands];
        let mut list = |band: usize, run: EdgeRun| match runs[band].last_mut() {
            Some(last) if run.start <= last.end + gap => last.end = run.end,
            _ => runs[band].push(run),
        };
        let band_of = |y: f64| {
            let row = if y > base { (y - base) as usize } else { 0 };
            (row / height).min(bands - 1)
        };
        let line = |band: usize| match band {
            0 => f64::NEG_INFINITY,
            b if b == bands => f64::INFINITY,
            b => base + (b * height) as f64,
        };
        let heights = |band: usize| line(band)..line(band + 1);
        let mut start = 0;
        for (ring, pts) in self.rings.iter().enumerate() {
            let run = |vertex: usize, end: usize| EdgeRun {
                ring,
                vertex,
                start: start + vertex,
                end: start + end,
            };
            if self.backwards[ring].is_some() {
                // Follow the ring from band to band: most vertices stay in the band of the one
                // before. `since` is the edge that came into this band (or the ring's first).
                let (mut here, mut since) = (band_of(pts[0][1]), 0);
                let mut within = heights(here);
                for i in 0..pts.len() {
                    let y = pts[if i + 1 < pts.len() { i + 1 } else { 0 }][1];
                    if within.contains(&y) {
                        continue;
                    }
                    let next = band_of(y);
                    list(here, run(since, i + 1));
                    (here.min(next) + 1..here.max(next)).for_each(|b| list(b, run(i, i + 1)));
                    (here, since, within) = (next, i, heights(next));
                }
                list(here, run(since, pts.len()));
            }
            start += pts.len();
        }
        runs
    }
}

/// Sum the pieces of a polygon for [`polygon_coverage_runs`], all within the window's `rows` and
/// `slots`, one band of rows at a time.
fn sum_bands(
    scratch: &mut ZonalScratch,
    polygon: &DirectedRings<'_>,
    window: EdgeGridWindow,
    (rows, slots): (Range<usize>, Range<usize>),
    mut visit: impl FnMut(usize, Range<usize>, f64),
) {
    // A row wider than a band is filled in two parts.
    let width = if slots.len() > BAND_CELLS {
        slots.len().div_ceil(2)
    } else {
        slots.len()
    };
    let band = (BAND_CELLS / width).clamp(1, rows.len());
    let (bands, words) = (rows.len().div_ceil(band), width.div_ceil(64));
    let ZonalScratch {
        area,
        run_delta,
        touched,
    } = scratch;
    // The planes are zero between uses, as each scan clears what it reads.
    if area.len() < band * width {
        area.resize(band * width, 0.0);
        run_delta.resize(band * width, 0.0);
    }
    if touched.len() < band * words {
        touched.resize(band * words, 0);
    }
    let base = (window.r0 as usize + rows.start) as f64;
    let runs = polygon.band_runs(base, band, bands);
    for (b, runs) in runs.iter().enumerate() {
        let first = rows.start + b * band;
        let band_rows = first..rows.end.min(first + band);
        let line = |row: usize| (window.r0 + row as i64) as f64;
        let (low, high) = (line(band_rows.start), line(band_rows.end));
        let mut prefix = 0.0;
        for start in slots.clone().step_by(width) {
            let end = slots.end.min(start + width);
            let column = |slot: usize| (window.c0 + slot as i64 - 1) as f64;
            let (left, right) = (column(start), column(end));
            let mut add = |from: [f64; 2], to: [f64; 2]| {
                // A band of one wide row can hold far more bridged edges than edges that reach
                // it, so turn those away without a call. (`edge_pieces` is inlined on wasm32, and
                // checking twice costs narrower windows 1-5%.)
                if cfg!(not(target_arch = "wasm32"))
                    && band == 1
                    && ((from[1] <= low && to[1] <= low) || (from[1] >= high && to[1] >= high))
                {
                    return;
                }
                // An edge's pieces lie in the columns it spans, or left of the window (slot 0).
                if (from[0] >= right && to[0] >= right)
                    || (start > 0 && from[0] < left && to[0] < left)
                {
                    return;
                }
                edge_pieces(from, to, window, band_rows.clone(), |row, slot, a, d| {
                    let slot = slot.wrapping_sub(start);
                    if slot < width {
                        let (cell, word) = ((row - first) * width, (row - first) * words);
                        area[cell + slot] += a;
                        run_delta[cell + slot] += d;
                        touched[word + slot / 64] |= 1 << (slot % 64);
                    }
                })
            };
            runs.iter()
                .for_each(|run| polygon.visit_edges(run, &mut add));
            // Past the last slot the row's prefix (perhaps a rounding residue) runs on.
            let until = if end == slots.end {
                window.win_w
            } else {
                end - 1
            };
            for (r, row) in band_rows.clone().enumerate() {
                prefix = scan_coverage_runs(
                    (
                        &mut area[r * width..][..width],
                        &mut run_delta[r * width..][..width],
                    ),
                    &mut touched[r * words..][..words],
                    (start, if start == slots.start { 0.0 } else { prefix }),
                    until,
                    |cols, v| visit(row, cols, v),
                );
            }
        }
    }
}

/// Plane cells (areas and run deltas, 1 MiB) in one band of [`polygon_coverage_runs`]: few enough
/// to stay in each core's own cache while every core rasterizes. A band has more than half as
/// many, or a whole wider row, unless the polygon has fewer rows left.
const BAND_CELLS: usize = 1 << 16;

/// The window rows and slots (zero for the cells left of the window, `col + 1` for column
/// `col`) between the outermost vertices of `poly`, if any. (Plain comparisons pass over NaN,
/// and `f64::min` and `max` cost more on wasm32.)
fn plane_span(poly: &[Ring], window: EdgeGridWindow) -> Option<(Range<usize>, Range<usize>)> {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in poly.iter().flatten() {
        for k in 0..2 {
            lo[k] = if p[k] < lo[k] { p[k] } else { lo[k] };
            hi[k] = if p[k] > hi[k] { p[k] } else { hi[k] };
        }
    }
    // The cells of `first..first + len` from the floor of `lo` to that of `hi`.
    let span = |lo: f64, hi: f64, first: i64, len: usize| {
        let (first, last) = (first as f64, (first + len as i64 - 1) as f64);
        let lo = (if lo > first { lo } else { first }).floor() - first;
        let hi = (if hi < last { hi } else { last }).floor() - first;
        (lo <= hi).then(|| lo as usize..hi as usize + 1)
    };
    let rows = span(lo[1], hi[1], window.r0, window.win_h)?;
    // Slot zero gathers every column left of the window.
    let left = window.c0 as f64 - 1.0;
    let x_hi = if hi[0] > left { hi[0] } else { left };
    let slots = span(lo[0], x_hi, window.c0 - 1, window.win_w + 1)?;
    Some((rows, slots))
}

/// Visit the coverage of a plane row (areas and run deltas) as `visit(cols, v)` runs with
/// `v > 0` up to column `until`, clearing the entries it reads. Slot zero of the window's row
/// holds the pieces left of the window and slot `col + 1` those in column `col`; the plane row
/// begins at slot `start`, past run deltas that sum to `prefix`. `touched` marks the set
/// entries, and no other entry is set. Returns the prefix past the row.
fn scan_coverage_runs(
    (area, run_delta): (&mut [f64], &mut [f64]),
    touched: &mut [u64],
    (start, mut prefix): (usize, f64),
    until: usize,
    mut visit: impl FnMut(Range<usize>, f64),
) -> f64 {
    // Between set slots every cell has the same coverage, from the prefix alone.
    let mut next = start.saturating_sub(1);
    for (word, bits) in touched.iter_mut().enumerate() {
        let mut bits = std::mem::take(bits);
        while bits != 0 {
            let i = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let a = std::mem::take(&mut area[i]);
            if let Some(col) = (start + i).checked_sub(1) {
                let v = prefix.clamp(0.0, 1.0);
                if next < col && v > 0.0 {
                    visit(next..col, v);
                }
                let v = (prefix + a).clamp(0.0, 1.0);
                if v > 0.0 {
                    visit(col..col + 1, v);
                }
                next = col + 1;
            }
            prefix += std::mem::take(&mut run_delta[i]);
        }
    }
    let v = prefix.clamp(0.0, 1.0);
    if next < until && v > 0.0 {
        visit(next..until, v);
    }
    prefix
}

/// Accumulate exact polygon coverage from a pre-oriented [`EdgeIndex`] into `cov` using
/// caller-owned scratch buffers (no thread-local access and zero heap allocations once warm).
///
/// Invariant: `area` and `run_delta` are all-zero on entry and are restored to all-zero on exit
/// by clearing touched entries in-place during the scanline pass.
///
/// Returns `true` if `cov` was initialized by at least one overlapping polygon; if `false`, the
/// caller must zero `cov`.
#[allow(clippy::too_many_arguments)]
fn rasterize_indexed_polygons_into(
    index: &EdgeIndex,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
    area: &mut Vec<f64>,
    run_delta: &mut Vec<f64>,
    active_edges: &mut Vec<u32>,
) -> bool {
    if index.polygons().is_empty() || cov.is_empty() {
        return false;
    }
    let n_px = cov.len();
    let c0_i = c0 as i64;
    let r0_i = r0 as i64;
    let c1_i = c0_i + win_w as i64;
    let r1_i = r0_i + win_h as i64;
    let stride_delta = win_w + 1;
    let n_delta = win_h * stride_delta;
    let window = EdgeGridWindow {
        c0: c0_i,
        r0: r0_i,
        win_w,
        win_h,
    };

    let mut cov_initialized = false;
    for poly in index.polygons() {
        if !poly.may_overlap(c1_i, r0_i, r1_i) {
            continue;
        }
        if area.len() < n_px {
            area.resize(n_px, 0.0);
        }
        if run_delta.len() < n_delta {
            run_delta.resize(n_delta, 0.0);
        }
        let area_buf = &mut area[..n_px];
        let delta_buf = &mut run_delta[..n_delta];

        let mut any_edge = false;
        poly.visit_edges_in_rows(r0_i, r1_i, active_edges, |p0, p1| {
            any_edge = true;
            accumulate_edge_exact(p0, p1, window, area_buf, delta_buf);
        });

        if !any_edge {
            continue;
        }

        // Only rows inside the polygon's own span can hold deltas/areas; scanning the rest of
        // the window would make multi-part inputs O(parts × window).
        let (lo, hi) = poly.row_span(r0_i, r1_i);
        if !cov_initialized {
            // First polygon: rows outside its span must still be initialized to zero.
            cov[..lo * win_w].fill(0.0);
            cov[hi * win_w..].fill(0.0);
        }
        let rows = cov[lo * win_w..hi * win_w]
            .chunks_exact_mut(win_w)
            .zip(delta_buf[lo * stride_delta..hi * stride_delta].chunks_exact_mut(stride_delta))
            .zip(area_buf[lo * win_w..hi * win_w].chunks_exact_mut(win_w));
        if !cov_initialized {
            for ((cov_row, delta_row), area_row) in rows {
                scan_coverage_row_first_and_clear(delta_row, area_row, cov_row);
            }
            cov_initialized = true;
        } else {
            for ((cov_row, delta_row), area_row) in rows {
                scan_coverage_row_add_and_clear(delta_row, area_row, cov_row);
            }
        }
    }
    cov_initialized
}

/// Visit exact polygon coverage over `[c0..c0+win_w) × [r0..r0+win_h)` in row-major tiles of at
/// most `max_tile_cells` cells, so arbitrarily large (already-validated) output windows can be
/// burned without one huge coverage plane. `visit(tc0, tr0, tw, th, cov)` receives each tile's
/// origin, size and coverage. Results are identical to a single whole-window rasterization.
pub(crate) fn for_each_polygon_coverage_tile(
    polygons_px: &[impl RasterPolygon],
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
    max_tile_cells: usize,
    mut visit: impl FnMut(usize, usize, usize, usize, &[f64]),
) -> Result<()> {
    if win_w == 0 || win_h == 0 || !polygons_px.iter().any(|p| polygon_has_area(p.as_ref())) {
        return Ok(());
    }
    for (tc0, tr0, tw, th) in coverage_tiles((c0, r0, win_w, win_h), max_tile_cells) {
        let cov = try_rasterize_exact_coverage_with_limit(
            polygons_px,
            &[],
            &[],
            tc0,
            tr0,
            tw,
            th,
            max_tile_cells,
        )?;
        visit(tc0, tr0, tw, th, &cov);
    }
    Ok(())
}

/// Row-major tiles `(c0, r0, width, height)` of at most `max_tile_cells` cells covering a window.
fn coverage_tiles(
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
    max_tile_cells: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let max_tile_cells = max_tile_cells.max(1);
    let cols = win_w.min(max_tile_cells).max(1);
    let rows = (max_tile_cells / cols).clamp(1, win_h.max(1));
    (0..win_h).step_by(rows).flat_map(move |ty| {
        (0..win_w)
            .step_by(cols)
            .map(move |tx| (c0 + tx, r0 + ty, cols.min(win_w - tx), rows.min(win_h - ty)))
    })
}

/// Visit the cells of `[c0..c0+win_w) × [r0..r0+win_h)` whose exact polygon coverage, as
/// [`for_each_polygon_coverage_tile`] computes it (polygons combined by capped addition),
/// exceeds [`COV_EPS`], as row runs `visit(row, cols)` (absolute indices, a cell possibly more
/// than once).
///
/// Capped addition never lowers a cell, so a polygon whose own coverage exceeds `COV_EPS` marks
/// the cell whatever the others add. Fainter values matter only where several polygons add up:
/// those are kept and summed per cell in polygon order, as the coverage plane would sum them.
pub(crate) fn for_each_covered_run(
    polygons_px: &[impl RasterPolygon],
    window: (usize, usize, usize, usize),
    mut visit: impl FnMut(usize, Range<usize>),
) {
    let with_area = || polygons_px.iter().filter(|p| polygon_has_area(p.as_ref()));
    let several = with_area().nth(1).is_some();
    let mut faint: Vec<(usize, Range<usize>, f64, usize)> = Vec::new();
    for (tc0, tr0, tw, th) in coverage_tiles(window, MAX_COVERAGE_WINDOW_CELLS) {
        for (index, poly) in with_area().enumerate() {
            polygon_coverage_runs(poly, (tc0, tr0, tw, th), |row, cols, v| {
                if v > COV_EPS {
                    visit(tr0 + row, tc0 + cols.start..tc0 + cols.end);
                } else if several {
                    faint.push((row, cols, v, index));
                }
            });
        }
        // Group the faint values by row, each row's in polygon order.
        faint.sort_by_key(|f| f.0);
        let mut sums = Vec::new();
        for group in faint.chunk_by(|a, b| a.0 == b.0) {
            // One polygon's faint values never overlap. Every cell's sum is at most the row
            // total, plus rounding far below 2x, so a row total of at most COV_EPS / 2 marks
            // nothing.
            if group.iter().all(|f| f.3 == group[0].3)
                || group.iter().map(|f| f.2).sum::<f64>() <= COV_EPS / 2.0
            {
                continue;
            }
            let lo = group.iter().map(|f| f.1.start).min().unwrap_or(0);
            let hi = group.iter().map(|f| f.1.end).max().unwrap_or(0);
            sums.clear();
            sums.resize(hi - lo, 0.0_f64);
            for (_, cols, v, _) in group {
                for sum in &mut sums[cols.start - lo..cols.end - lo] {
                    *sum += v;
                }
            }
            let mut col = 0;
            while col < sums.len() {
                let start = col;
                while col < sums.len() && sums[col] > COV_EPS {
                    col += 1;
                }
                if col > start {
                    visit(tr0 + group[0].0, tc0 + lo + start..tc0 + lo + col);
                }
                col += 1;
            }
        }
        faint.clear();
    }
}

/// Rasterize pixel-space polylines and points into an existing `cov` buffer over
/// `[c0..c0+win_w) × [r0..r0+win_h)`.
///
/// `has_polygons` controls mixed-geometry accumulation semantics: without polygons, lines
/// accumulate unconstrained pixel-unit length and points accumulate counts; when polygons are
/// present, line coverage is capped at `1.0` and points set their pixel to `1.0`.
///
/// `grid_dims`, when `Some((grid_w, grid_h))`, enables outer-edge epsilon clamping solely at the
/// enclosing raster boundaries `[0, grid_w] × [0, grid_h]` while keeping internal tile boundaries
/// strictly half-open `[c0, c0 + win_w) × [r0, r0 + win_h)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rasterize_lines_and_points_into(
    lines_px: &[Ring],
    points_px: &[[f64; 2]],
    has_polygons: bool,
    grid_dims: Option<(usize, usize)>,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
) {
    let Ok(n_px) = checked_window_cells(c0, r0, win_w, win_h, usize::MAX) else {
        return;
    };
    if n_px == 0 || cov.len() < n_px {
        return;
    }
    let c0_i = c0 as i64;
    let r0_i = r0 as i64;

    for_each_clipped_line_cell_segment(lines_px, c0, r0, win_w, win_h, |idx, a, b| {
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        cov[idx] += length;
        if has_polygons {
            cov[idx] = cov[idx].min(1.0);
        }
    });

    // Point / MultiPoint: weight 1.0 per point at its containing pixel.
    // Outer-edge epsilon clamping applies only at the full raster extent `[0, grid_w] × [0, grid_h]`
    // when a grid is known (or the requested window itself for gridless `Coverage::rasterize`).
    // Internal tile seams use strict half-open `[c0, c0 + win_w) × [r0, r0 + win_h)` ownership so
    // tiled rasterization matches whole-window rasterization without double-counting.
    let c_end_i = c0_i + win_w as i64;
    let r_end_i = r0_i + win_h as i64;
    let (ext_c0, ext_r0, ext_c1, ext_r1) = match grid_dims {
        Some((grid_w, grid_h)) => {
            if grid_w == 0 || grid_h == 0 {
                return;
            }
            (0_i64, 0_i64, grid_w as i64, grid_h as i64)
        }
        None => (c0_i, r0_i, c_end_i, r_end_i),
    };
    let ext_c0_f = ext_c0 as f64;
    let ext_r0_f = ext_r0 as f64;
    let ext_c1_f = ext_c1 as f64;
    let ext_r1_f = ext_r1 as f64;
    const POINT_EDGE_EPS: f64 = 1e-9;
    for &[px, py] in points_px {
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        if px < ext_c0_f - POINT_EDGE_EPS
            || px > ext_c1_f + POINT_EDGE_EPS
            || py < ext_r0_f - POINT_EDGE_EPS
            || py > ext_r1_f + POINT_EDGE_EPS
        {
            continue;
        }
        let c = (px.floor() as i64).clamp(ext_c0, ext_c1 - 1);
        let r = (py.floor() as i64).clamp(ext_r0, ext_r1 - 1);
        if c < c0_i || c >= c_end_i || r < r0_i || r >= r_end_i {
            continue;
        }
        let idx = (r - r0_i) as usize * win_w + (c - c0_i) as usize;
        if !has_polygons {
            cov[idx] += 1.0;
        } else {
            cov[idx] = 1.0;
        }
    }
}

/// Visit the positive-length spans of a polyline with their window-local cell indices.
fn for_each_clipped_line_cell_segment(
    lines_px: &[Ring],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    mut visit: impl FnMut(usize, [f64; 2], [f64; 2]),
) {
    for line in lines_px {
        for seg in line.windows(2) {
            traverse_segment(
                (c0..c0 + win_w, r0..r0 + win_h),
                seg[0],
                seg[1],
                SegmentBoundary::PositiveLength,
                |col, row, a, b| visit((row - r0) * win_w + (col - c0), a, b),
            );
        }
    }
}

/// Compute per-cell WGS84 geodesic segment lengths (metres) for `LineString` / `MultiLineString`
/// features over `[c0..c0+win_w) × [r0..r0+win_h)` using a caller-supplied pixel-to-`(lon, lat)`
/// mapping.
///
/// Returns [`Error::InvalidGeometry`] if any clipped cell-edge endpoint maps to a non-finite
/// `(lon, lat)` coordinate or produces a non-finite segment length, and
/// [`Error::WindowTooLarge`] / [`Error::InvalidInput`] (before allocating) for a window that
/// [`try_rasterize_exact_coverage`] would reject.
pub(crate) fn rasterize_line_geodesic_lengths_m_with<F>(
    lines_px: &[Ring],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    max_cells: usize,
    mut pixel_to_lonlat: F,
) -> Result<Vec<f64>>
where
    F: FnMut(f64, f64) -> (f64, f64),
{
    let n_px = checked_window_cells(c0, r0, win_w, win_h, max_cells)?;
    let mut len_m = vec![0.0_f64; n_px];
    if win_w == 0 || win_h == 0 || lines_px.is_empty() {
        return Ok(len_m);
    }
    let mut err: Option<Error> = None;
    for_each_clipped_line_cell_segment(
        lines_px,
        c0,
        r0,
        win_w,
        win_h,
        |idx, [ax, ay], [bx, by]| {
            if err.is_some() {
                return;
            }
            let (lo0, la0) = pixel_to_lonlat(ax, ay);
            let (lo1, la1) = pixel_to_lonlat(bx, by);
            match wgs84_lonlat_segment_length_m(lo0, la0, lo1, la1) {
                Ok(seg_m) => len_m[idx] += seg_m,
                Err(e) => err = Some(e),
            }
        },
    );
    if let Some(e) = err {
        return Err(e);
    }
    Ok(len_m)
}

/// Per-cell planar segment lengths (grid units) over `[c0..c0+win_w) × [r0..r0+win_h)`, each
/// clipped pixel-space span mapped through `p2c`.
pub(crate) fn rasterize_line_planar_lengths(
    lines_px: &[Ring],
    p2c: &Affine2D,
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
    max_cells: usize,
) -> Result<Vec<f64>> {
    let n_px = checked_window_cells(c0, r0, win_w, win_h, max_cells)?;
    let mut len = vec![0.0_f64; n_px];
    if n_px == 0 {
        return Ok(len);
    }
    for_each_clipped_line_cell_segment(lines_px, c0, r0, win_w, win_h, |idx, a, b| {
        let (ax, ay) = p2c.forward(a[0], a[1]);
        let (bx, by) = p2c.forward(b[0], b[1]);
        len[idx] += (bx - ax).hypot(by - ay);
    });
    Ok(len)
}

/// Exact shoelace area (in squared native pixels) of a single polygon ring.
pub(crate) fn ring_area_px(ring: &[[f64; 2]]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let finite: Vec<[f64; 2]>;
    let eff: &[[f64; 2]] = if ring.iter().all(|&[x, y]| x.is_finite() && y.is_finite()) {
        ring
    } else {
        finite = ring
            .iter()
            .copied()
            .filter(|&[x, y]| x.is_finite() && y.is_finite())
            .collect();
        if finite.len() < 3 {
            return 0.0;
        }
        &finite
    };
    ring_signed_area(eff).abs()
}

/// Largest grid [`polygon_union_area_px`] rasterizes a geometry's own extent on (2048²); larger
/// extents are measured on a proportionally coarser grid.
const UNION_AREA_MAX_CELLS: f64 = 4_194_304.0;

// The extent of a multipart union can dwarf the admitted statistics window.
// Keep each secondary burn at or below 32K cells (at most 1 MiB of raster planes),
// visiting pixels in the same row-major order as a single full-extent burn.
fn sum_union_coverage(polys: &[Polygon], width: usize, height: usize) -> f64 {
    const MAX_CELLS: usize = 32 * 1024;
    let polys = crate::even_odd::polygons(polys);
    let cols = width.clamp(1, MAX_CELLS);
    let rows = MAX_CELLS / cols;
    let mut sum = 0.0;
    for y in (0..height).step_by(rows) {
        for x in (0..width).step_by(cols) {
            // Tiles are at most 32K cells at small origins, so the window check cannot fail.
            let coverage = try_rasterize_exact_coverage(
                &polys,
                &[],
                &[],
                x,
                y,
                cols.min(width - x),
                rows.min(height - y),
            )
            .unwrap_or_default();
            for fraction in coverage {
                sum += fraction;
            }
        }
    }
    sum
}

/// Area (in squared native pixels) of the union of a geometry's polygon parts, including any part
/// outside the raster, with overlapping parts counted once.
///
/// `planar_polys_px` holds one copy of each part, all projected without an antimeridian shift (see
/// [`PlanarParts`]); it is empty for a single part. On a geographic grid whose columns are linear
/// in longitude, `lon_period_px` is the width of one 360° turn in columns: the parts are then
/// measured on the wrapped longitude axis, so parts written a turn apart (`[-20, -10]` and
/// `[340, 350]`) count as the same ground, as they do when the raster is read. `parts_area_px` is
/// the exact sum of the parts' own areas ([`polygon_total_area_px`] over one copy each); it is
/// returned as is for a single part and bounds the result.
///
/// For several parts the union is measured from clamped coverage: from `window_cov` when the
/// caller rasterized it from exactly these polygons (no shifted copies) over
/// `[c0, c0 + win_w) × [r0, r0 + win_h)`, every vertex lies in that window and the window is no
/// wider than one turn (no extra work); otherwise by rasterizing the parts again over their own
/// extent (folded into one turn when it is wider), on a grid of at most 2048²
/// cells. Parts spanning more than eight longitude turns are approximated using their first
/// eight turns. Overlaps that only partly cover a pixel are measured at that clamped-coverage precision.
#[allow(clippy::too_many_arguments)]
pub(crate) fn polygon_union_area_px(
    planar_polys_px: &[Polygon],
    parts_area_px: f64,
    lon_period_px: Option<f64>,
    window_cov: Option<&[f64]>,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> f64 {
    if planar_polys_px.len() <= 1 {
        return parts_area_px;
    }
    let exteriors = planar_polys_px
        .iter()
        .filter_map(|poly| poly.first())
        .flatten();
    let Some([x0, y0, x1, y1]) = finite_points_bounds(exteriors) else {
        return parts_area_px;
    };
    // Fold only a whole number of columns per turn, so folded columns line up with each other.
    let period = lon_period_px
        .filter(|p| p.is_finite() && *p >= 1.0 && (p - p.round()).abs() < 1e-6)
        .map(f64::round);
    let in_window = x0 >= c0 as f64
        && y0 >= r0 as f64
        && x1 <= (c0 + win_w) as f64
        && y1 <= (r0 + win_h) as f64
        && period.is_none_or(|p| win_w as f64 <= p);
    let union = match window_cov {
        Some(cov) if in_window && cov.len() == win_w * win_h => cov.iter().sum::<f64>(),
        _ => {
            let (ox, oy) = (x0.floor(), y0.floor());
            let h = (y1 - oy).ceil().max(1.0);
            let fold = period.filter(|&p| x1 - ox > p);
            // Fast path: if all parts' bounding boxes (folded onto one turn when `fold` is active)
            // are pairwise disjoint, their union area is identically `parts_area_px` — skip the
            // expensive 2048² second-pass rasterization and ~100 MB transient buffer allocation.
            let mut bboxes: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(planar_polys_px.len());
            let mut self_wrapping = false;
            for poly in planar_polys_px {
                let Some(outer) = poly.first() else {
                    continue;
                };
                let Some([px0, py0, px1, py1]) = finite_points_bounds(outer) else {
                    continue;
                };
                if px1 <= px0 || py1 <= py0 {
                    continue;
                }
                if let Some(p) = fold {
                    if px1 - px0 >= p {
                        self_wrapping = true;
                        break;
                    }
                    let shift = ((px0 - ox) / p).floor() * p;
                    let a0 = px0 - ox - shift;
                    let a1 = px1 - ox - shift;
                    if a1 <= p {
                        bboxes.push((a0, py0, a1, py1));
                    } else {
                        bboxes.push((a0, py0, p, py1));
                        bboxes.push((0.0, py0, a1 - p, py1));
                    }
                } else {
                    bboxes.push((px0, py0, px1, py1));
                }
            }
            if !self_wrapping && bboxes.len() >= 2 {
                bboxes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut any_overlap = false;
                'sweep: for i in 0..bboxes.len() {
                    let (_, ay0, ax1, ay1) = bboxes[i];
                    for &(bx0, by0, _, by1) in &bboxes[i + 1..] {
                        if bx0 >= ax1 {
                            break;
                        }
                        if by0 < ay1 && by1 > ay0 {
                            any_overlap = true;
                            break 'sweep;
                        }
                    }
                }
                if !any_overlap {
                    return parts_area_px;
                }
            }
            let w = fold.unwrap_or_else(|| (x1 - ox).ceil().max(1.0));
            if !w.is_finite() || !h.is_finite() {
                return parts_area_px;
            }
            let mut k = ((w * h) / UNION_AREA_MAX_CELLS).sqrt().ceil().max(1.0);
            let (gw, gh, sx, sy) = if fold.is_some() {
                // Fit a whole number of columns into one turn. Size rows independently
                // so even a one-column turn can accommodate a very tall extent.
                let cols = (w / k).ceil().clamp(1.0, UNION_AREA_MAX_CELLS);
                let rows = (h / k)
                    .ceil()
                    .clamp(1.0, (UNION_AREA_MAX_CELLS / cols).floor());
                (cols as usize, rows as usize, w / cols, h / rows)
            } else {
                while (w / k).ceil() * (h / k).ceil() > UNION_AREA_MAX_CELLS {
                    k *= 2.0;
                }
                ((w / k).ceil() as usize, (h / k).ceil() as usize, k, k)
            };
            let mut scaled: Vec<Polygon> = Vec::new();
            for poly in planar_polys_px {
                // Each turn offset n at which the part reaches the window `[ox, ox + w)`.
                let (lo, hi) = poly.first().map_or((0.0, 0.0), |outer| {
                    outer
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &[x, _]| {
                            (lo.min(x), hi.max(x))
                        })
                });
                let turns = match fold {
                    Some(p) if lo.is_finite() => {
                        ((lo - ox) / p).floor() as i64..=((hi - ox) / p).floor() as i64
                    }
                    _ => 0..=0,
                };
                // Limit full geometry copies for pathological multi-turn parts.
                const MAX_TURNS_PER_PART: usize = 8;
                for n in turns.take(MAX_TURNS_PER_PART) {
                    let dx = ox + n as f64 * fold.unwrap_or(0.0);
                    scaled.push(
                        poly.iter()
                            .map(|ring| {
                                ring.iter()
                                    .map(|&[x, y]| [(x - dx) / sx, (y - oy) / sy])
                                    .collect()
                            })
                            .collect(),
                    );
                }
            }
            sum_union_coverage(&scaled, gw, gh) * sx * sy
        }
    };
    union.min(parts_area_px)
}

/// Total unclipped area (in squared native pixels) of a polygon / MultiPolygon in pixel
/// coordinates, including any portion extending outside the raster extent.
pub(crate) fn polygon_total_area_px(polys_px: &[impl RasterPolygon]) -> f64 {
    let mut total = 0.0_f64;
    for poly in polys_px {
        if let Some(outer) = poly.as_ref().first() {
            let mut a = ring_area_px(outer);
            for (i, ring) in poly.as_ref().iter().enumerate().skip(1) {
                let area = ring_area_px(ring);
                a += if poly.is_hole(i) { -area } else { area };
            }
            total += a.max(0.0);
        }
    }
    total
}

/// A polygon's rings in pixel coordinates.
pub(crate) type PolygonPx = Polygon;

/// One unshifted copy of each polygon part, collected while a projection loop pushes every
/// antimeridian-shifted copy of each part into its own list. Only multi-part geometries need it
/// ([`polygon_union_area_px`] returns the parts' area for one part), so it stays empty otherwise.
#[derive(Debug, Clone)]
pub(crate) struct PlanarParts {
    multi: bool,
    shifted: bool,
    /// One unshifted pixel-space copy per polygon part (empty for single-part geometries).
    pub(crate) polys_px: Vec<Polygon>,
    /// The grid's [`Grid::lon_period_px`], passed on to [`polygon_union_area_px`].
    pub(crate) lon_period_px: Option<f64>,
}

impl PlanarParts {
    /// Start collecting for a geometry with `parts` polygon parts on a grid whose longitude
    /// period is `lon_period_px` columns (see [`Grid::lon_period_px`]).
    pub(crate) fn new(parts: usize, lon_period_px: Option<f64>) -> Self {
        Self {
            multi: parts > 1,
            shifted: false,
            polys_px: Vec::new(),
            lon_period_px,
        }
    }

    /// Record one part from its `(shift, projected copy)` pairs; `project` projects the part with
    /// a given shift, and runs only when several copies exist and none is unshifted.
    pub(crate) fn add(
        &mut self,
        copies: &[(f64, PolygonPx)],
        project: impl FnOnce(f64) -> PolygonPx,
    ) {
        self.shifted |= copies.len() > 1;
        if !self.multi {
            return;
        }
        let copy = match copies {
            // A single copy is already normalized into the raster's periodic longitude frame
            // (e.g. `[-20, -10]` shifted by `+360` aligns with `[340, 350]` on a `0..360` raster).
            [(_, only)] => only.clone(),
            _ => match copies.iter().find(|(shift, _)| *shift == 0.0) {
                Some((_, copy)) => copy.clone(),
                None => project(0.0),
            },
        };
        self.polys_px.push(copy);
    }

    /// Whether coverage rasterized from all copies can stand in for the union: no part had more
    /// than one copy. (A part whose only copy is shifted puts its unshifted copy outside the
    /// window, which [`polygon_union_area_px`] already checks.)
    pub(crate) fn coverage_matches(&self) -> bool {
        !self.shifted
    }
}

/// A [`PolygonMask`] projected into a [`Grid`]'s pixel space, with the window of grid pixels it
/// touches. Produced by [`PolygonMask::project`] / [`PolygonMask::project_with`].
#[derive(Debug, Clone)]
pub struct ProjectedMask {
    /// Pixel-space polygons, including antimeridian-shifted copies.
    polys_px: Vec<Normalized<'static>>,
    planar: PlanarParts,
    /// Exact total area of the polygon parts in squared pixels (one copy per part).
    poly_area_px: f64,
    lines_px: Vec<Ring>,
    pts_px: Vec<[f64; 2]>,
    window: Option<Window>,
    clipped_outside: bool,
    /// Source vertices and points the mask-to-grid transform failed on (see
    /// [`ProjectedMask::dropped_vertices`]).
    dropped_vertices: usize,
    kind: Option<GeomKind>,
    grid: Grid,
    /// Lazily constructed y-bucketed spatial edge index for random-access strip/tile coverage.
    edge_index: OnceLock<Arc<EdgeIndex>>,
}

impl ProjectedMask {
    /// The grid pixels the geometry touches, clamped to the grid; `None` when it misses the grid.
    #[inline]
    pub fn window(&self) -> Option<Window> {
        self.window
    }

    /// Whether part of the geometry lies outside the grid.
    #[inline]
    pub fn clipped_outside(&self) -> bool {
        self.clipped_outside
    }

    /// Number of mask vertices and points that were dropped because the mask-to-grid transform
    /// passed to [`PolygonMask::project_with`] returned `None` or a non-finite coordinate for
    /// them. Always `0` for [`PolygonMask::project`].
    ///
    /// Projection never fails on an unmappable vertex: the ring is closed over the remaining
    /// vertices, so a non-zero count means the projected geometry may be distorted (a polygon
    /// can lose area, a line can be shortened). Check it when the transform can fail (e.g. a
    /// projection with a limited domain) and treat the result accordingly. The zonal entry
    /// points ([`crate::zonal_stats`] and friends) reject such a projection with
    /// [`Error::InvalidGeometry`].
    ///
    /// ```
    /// use exactcover::{Grid, GridKind, PolygonMask, ZoneGeometry};
    /// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
    /// let sq = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]);
    /// let mask = PolygonMask::from_geometry(&sq).unwrap();
    /// assert_eq!(mask.project(&grid).dropped_vertices(), 0);
    /// // A transform undefined at the origin drops that vertex.
    /// let p = mask.project_with(&grid, |x, y| (x != 0.0 || y != 0.0).then_some((x, y)));
    /// assert_eq!(p.dropped_vertices(), 1);
    /// ```
    #[inline]
    pub fn dropped_vertices(&self) -> usize {
        self.dropped_vertices
    }

    /// The mask's geometry kind (`None` for an empty mask).
    #[inline]
    pub fn kind(&self) -> Option<GeomKind> {
        self.kind
    }

    /// The grid the mask was projected onto.
    #[inline]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Area in squared pixels of the union of the polygon parts, including any part outside the
    /// grid, with overlapping parts (and parts a whole longitude turn apart on a geographic grid)
    /// counted once. Zero for masks without polygons.
    pub fn area_px(&self) -> f64 {
        self.union_area_px(None)
    }

    /// Like [`Self::area_px`], reusing a precomputed polygon-only [`Coverage`] when it covers the
    /// whole geometry without antimeridian duplication (avoiding a secondary rasterization pass).
    pub fn union_area_px_for(&self, poly_cov: &Coverage) -> f64 {
        self.union_area_px(Some(poly_cov))
    }

    /// Union area; `poly_cov` is polygon-only coverage over any window, used when it holds the
    /// whole geometry.
    pub(crate) fn union_area_px(&self, poly_cov: Option<&Coverage>) -> f64 {
        let w = poly_cov.map_or(self.window.unwrap_or_default(), |c| c.window);
        let cov = poly_cov
            .filter(|_| self.planar.coverage_matches())
            .map(Coverage::as_slice);
        polygon_union_area_px(
            &self.planar.polys_px,
            self.poly_area_px,
            self.planar.lon_period_px,
            cov,
            w.col0,
            w.row0,
            w.width,
            w.height,
        )
    }

    /// Coverage of polygons, lines and points over [`Self::window`] (an empty coverage when the
    /// mask misses the grid), with the [`Coverage::DEFAULT_MAX_CELLS`] cap. See
    /// [`Coverage::rasterize`] for how parts combine.
    pub fn coverage(&self) -> Result<Coverage> {
        self.coverage_with_limit(Coverage::DEFAULT_MAX_CELLS)
    }

    /// [`Self::coverage`] with a caller-chosen cap on the window's cell count.
    pub fn coverage_with_limit(&self, max_cells: usize) -> Result<Coverage> {
        let mut cov = self.polygon_coverage(max_cells)?;
        self.add_lines_and_points(&mut cov);
        Ok(cov)
    }

    /// Coverage of polygons, lines and points over an arbitrary `window` (e.g. a horizontal strip
    /// or tile), with the [`Coverage::DEFAULT_MAX_CELLS`] cap.
    ///
    /// Uses a lazily constructed spatial edge index on `self` so repeated random-access strip or
    /// tile queries avoid rescanning the full polygon. For zero-allocation reuse across repeated
    /// strips, prefer [`Self::coverage_into`].
    pub fn coverage_in(&self, window: Window) -> Result<Coverage> {
        self.coverage_in_with_limit(window, Coverage::DEFAULT_MAX_CELLS)
    }

    /// [`Self::coverage_in`] with a caller-chosen cap on the window's cell count.
    pub fn coverage_in_with_limit(&self, window: Window, max_cells: usize) -> Result<Coverage> {
        let mut scratch = CoverageScratch::new();
        let view = self.coverage_into_with_limit(window, max_cells, &mut scratch)?;
        Ok(Coverage {
            window: view.window,
            values: scratch.values,
        })
    }

    /// Rasterize exact coverage of polygons, lines and points over `window` into caller-owned
    /// `scratch`, returning a borrowed [`CoverageView`] backed by `scratch`, with the
    /// [`Coverage::DEFAULT_MAX_CELLS`] cap.
    ///
    /// Once `self`'s internal spatial edge index is initialized and `scratch` is warmed up for the
    /// window size, repeated calls across arbitrary (including out-of-order) strips or tiles
    /// perform **zero heap allocations** and produce results bit-identical to [`Self::coverage`].
    pub fn coverage_into<'a>(
        &self,
        window: Window,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>> {
        self.coverage_into_with_limit(window, Coverage::DEFAULT_MAX_CELLS, scratch)
    }

    /// [`Self::coverage_into`] with a caller-chosen cap on the window's cell count.
    pub fn coverage_into_with_limit<'a>(
        &self,
        window: Window,
        max_cells: usize,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>> {
        let n_px = checked_window_cells(
            window.col0,
            window.row0,
            window.width,
            window.height,
            max_cells,
        )?;
        if scratch.values.len() != n_px {
            scratch.values.resize(n_px, 0.0);
        }
        if n_px == 0 {
            return Ok(CoverageView {
                window,
                values: &scratch.values,
                areas: ViewAreas::None,
            });
        }
        let index = self.edge_index();
        let CoverageScratch {
            values,
            area,
            run_delta,
            active_edges,
            ..
        } = scratch;
        let initialized = rasterize_indexed_polygons_into(
            index,
            window.col0,
            window.row0,
            window.width,
            window.height,
            values,
            area,
            run_delta,
            active_edges,
        );
        if !initialized {
            values.fill(0.0);
        }
        rasterize_lines_and_points_into(
            &self.lines_px,
            &self.pts_px,
            !self.polys_px.is_empty(),
            Some((self.grid.width() as usize, self.grid.height() as usize)),
            window.col0,
            window.row0,
            window.width,
            window.height,
            values,
        );
        Ok(CoverageView {
            window,
            values: &scratch.values,
            areas: ViewAreas::None,
        })
    }

    /// Rasterize exact coverage and exact per-cell covered polygon ground area (m²) over `window`
    /// into caller-owned `scratch`, returning a borrowed [`CoverageView`] backed by `scratch`,
    /// with the [`Coverage::DEFAULT_MAX_CELLS`] cap.
    ///
    /// * On **planar** grids (`!grid.is_geographic()`), grid units are treated as metres of an
    ///   equal-area plane (`|det(affine)|` per full cell), matching [`crate::zonal_stats_band`],
    ///   with zero clipping overhead and zero extra buffer writes for polygon-only masks.
    /// * On **geographic** grids (`grid.is_geographic()`), fully covered cells use exact WGS84
    ///   authalic cell areas and partially covered boundary cells are clipped and integrated
    ///   exactly on the WGS84 ellipsoid — matching [`crate::zonal_stats_band`] even on fractional
    ///   high-latitude boundary cells.
    ///
    /// Once `self`'s internal spatial edge index is initialized and `scratch` is warmed up for the
    /// window size, repeated calls across arbitrary (including out-of-order) strips or tiles
    /// perform **zero heap allocations**. Access the covered area of each cell via
    /// [`CoverageView::area_at`], [`CoverageView::get_area`], or [`CoverageView::area_sum`].
    pub fn coverage_and_area_into<'a>(
        &self,
        window: Window,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>> {
        self.coverage_and_area_into_with_limit(window, Coverage::DEFAULT_MAX_CELLS, scratch)
    }

    /// [`Self::coverage_and_area_into`] with a caller-chosen cap on the window's cell count.
    pub fn coverage_and_area_into_with_limit<'a>(
        &self,
        window: Window,
        max_cells: usize,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>> {
        self.coverage_and_area_into_impl::<fn(f64, f64) -> (f64, f64)>(
            window, max_cells, None, scratch,
        )
    }

    /// [`Self::coverage_and_area_into`] for projected grids, measuring per-cell ground areas on
    /// the WGS84 ellipsoid through `to_lonlat` (grid coordinates to `(lon, lat)` degrees).
    pub fn coverage_and_area_into_with<'a, F>(
        &self,
        window: Window,
        to_lonlat: F,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>>
    where
        F: Fn(f64, f64) -> (f64, f64),
    {
        self.coverage_and_area_into_impl(
            window,
            Coverage::DEFAULT_MAX_CELLS,
            Some(to_lonlat),
            scratch,
        )
    }

    fn coverage_and_area_into_impl<'a, F>(
        &self,
        window: Window,
        max_cells: usize,
        to_lonlat: Option<F>,
        scratch: &'a mut CoverageScratch,
    ) -> Result<CoverageView<'a>>
    where
        F: Fn(f64, f64) -> (f64, f64),
    {
        let n_px = checked_window_cells(
            window.col0,
            window.row0,
            window.width,
            window.height,
            max_cells,
        )?;
        if scratch.values.len() != n_px {
            scratch.values.resize(n_px, 0.0);
        }
        if n_px == 0 {
            return Ok(CoverageView {
                window,
                values: &scratch.values,
                areas: ViewAreas::PlanarConstant(0.0),
            });
        }
        let index = self.edge_index();
        let CoverageScratch {
            values,
            area,
            run_delta,
            active_edges,
            covered_areas,
            row_areas,
            lattice_vals,
            clip_scratch,
        } = scratch;
        let initialized = rasterize_indexed_polygons_into(
            index,
            window.col0,
            window.row0,
            window.width,
            window.height,
            values,
            area,
            run_delta,
            active_edges,
        );
        if !initialized {
            values.fill(0.0);
        }

        let has_polys = !self.polys_px.is_empty();
        let mixed = !self.lines_px.is_empty() || !self.pts_px.is_empty();

        // Compute covered polygon ground areas from polygon-only coverage BEFORE lines/points are
        // added to `values` (matching `zonal_stats_band`).
        let area_kind = if !has_polys {
            AreaKind::Constant(0.0)
        } else if to_lonlat.is_none() && !self.grid.is_geographic() {
            let cell_area = match CellAreas::equal_area(&self.grid, 1.0)?.model {
                AreaModel::Constant(a) => a,
                _ => 0.0,
            };
            if mixed {
                covered_areas.resize(n_px, 0.0);
                for (dst, &c) in covered_areas.iter_mut().zip(values.iter()) {
                    *dst = c * cell_area;
                }
                AreaKind::Exact
            } else {
                AreaKind::Constant(cell_area)
            }
        } else {
            let t = self.grid.affine();
            let has_boundary = values.iter().any(|&c| c > COV_EPS && c < 1.0);
            if to_lonlat.is_none() && t.is_axis_aligned() {
                let dlon = t.a.abs();
                row_areas.clear();
                row_areas.reserve(window.height);
                for dy in 0..window.height {
                    let r = window.row0 as f64 + dy as f64;
                    let (_, y0) = t.forward(window.col0 as f64, r);
                    let (_, y1) = t.forward(window.col0 as f64, r + 1.0);
                    row_areas.push(wgs84_geographic_cell_area_m2(0.0, dlon, y0, y1));
                }
                if !mixed && !has_boundary {
                    AreaKind::PerRow
                } else {
                    crate::polygon_area::covered_areas_into(
                        |_dx, dy| row_areas[dy],
                        &self.polys_px,
                        values,
                        [window.col0, window.row0],
                        window.width,
                        has_boundary,
                        |x, y| t.forward(x, y),
                        covered_areas,
                        clip_scratch,
                    )?;
                    AreaKind::Exact
                }
            } else {
                let map_crs = |x: f64, y: f64| match &to_lonlat {
                    Some(f) => f(x, y),
                    None => (x, y),
                };
                let shape = build_area_lattice(
                    lattice_vals,
                    &t,
                    window.col0,
                    window.row0,
                    window.width,
                    window.height,
                    &map_crs,
                );
                let lattice_vals: &[f64] = lattice_vals;
                crate::polygon_area::covered_areas_into(
                    |dx, dy| match shape {
                        LatticeShape::Constant(a) => a,
                        LatticeShape::Grid { nx, ny } => lattice_area_at(
                            lattice_vals,
                            nx,
                            ny,
                            window.width,
                            window.height,
                            dx,
                            dy,
                        ),
                    },
                    &self.polys_px,
                    values,
                    [window.col0, window.row0],
                    window.width,
                    has_boundary,
                    |x, y| {
                        let (gx, gy) = t.forward(x, y);
                        map_crs(gx, gy)
                    },
                    covered_areas,
                    clip_scratch,
                )?;
                AreaKind::Exact
            }
        };

        rasterize_lines_and_points_into(
            &self.lines_px,
            &self.pts_px,
            has_polys,
            Some((self.grid.width() as usize, self.grid.height() as usize)),
            window.col0,
            window.row0,
            window.width,
            window.height,
            values,
        );

        let areas = match area_kind {
            AreaKind::Constant(a) => ViewAreas::PlanarConstant(a),
            AreaKind::PerRow => ViewAreas::PerRow(&scratch.row_areas),
            AreaKind::Exact => ViewAreas::Exact(&scratch.covered_areas),
        };
        Ok(CoverageView {
            window,
            values: &scratch.values,
            areas,
        })
    }

    #[inline]
    fn edge_index(&self) -> &EdgeIndex {
        self.edge_index.get_or_init(|| {
            Arc::new(EdgeIndex::build(
                &self.polys_px,
                self.grid.height() as usize,
            ))
        })
    }

    /// Coverage of the polygon parts only, over [`Self::window`].
    pub(crate) fn polygon_coverage(&self, max_cells: usize) -> Result<Coverage> {
        self.polygon_coverage_in(self.window.unwrap_or_default(), max_cells)
    }

    /// Coverage of the polygon parts only, over `w`.
    pub(crate) fn polygon_coverage_in(&self, w: Window, max_cells: usize) -> Result<Coverage> {
        let values = try_rasterize_exact_coverage_with_limit(
            &self.polys_px,
            &[],
            &[],
            w.col0,
            w.row0,
            w.width,
            w.height,
            max_cells,
        )?;
        Ok(Coverage { window: w, values })
    }

    pub(crate) fn add_lines_and_points(&self, cov: &mut Coverage) {
        let w = cov.window;
        rasterize_lines_and_points_into(
            &self.lines_px,
            &self.pts_px,
            !self.polys_px.is_empty(),
            Some((self.grid.width() as usize, self.grid.height() as usize)),
            w.col0,
            w.row0,
            w.width,
            w.height,
            &mut cov.values,
        );
    }

    /// Ground area (m²) of the polygon interior inside each cell of [`Self::window`].
    ///
    /// Fully covered cells take their area from `cells`; partly covered cells are clipped and
    /// integrated exactly through the grid's mapping to the ellipsoid. That mapping is known for
    /// [`CellAreas::geographic`] (grid coordinates are degrees) and [`CellAreas::equal_area`]
    /// (area is proportional to coverage); for other cell areas use
    /// [`Self::integrate_area_with`].
    ///
    /// If you already computed a polygon [`Coverage`], prefer [`Self::integrate_area_for`] to
    /// avoid rasterizing the polygon a second time.
    pub fn integrate_area(&self, cells: &CellAreas) -> Result<CoveredAreas> {
        if matches!(cells.source, AreaSource::Mapped) {
            return Err(Error::invalid(
                "cell areas built from a caller mapping need `integrate_area_with`",
            ));
        }
        cells.check_window(self.window.unwrap_or_default())?;
        let poly_cov = self.polygon_coverage(Coverage::DEFAULT_MAX_CELLS)?;
        self.integrate_area_for(cells, &poly_cov)
    }

    /// Like [`Self::integrate_area`], reusing a precomputed polygon [`Coverage`] instead of
    /// rasterizing the polygon again.
    pub fn integrate_area_for(
        &self,
        cells: &CellAreas,
        poly_cov: &Coverage,
    ) -> Result<CoveredAreas> {
        let t = self.grid.affine();
        let has_non_polygons = !self.lines_px.is_empty() || !self.pts_px.is_empty();
        let (values, has_boundary) = match cells.source {
            AreaSource::Geographic => {
                self.covered_values(cells, poly_cov, true, true, |x, y| t.forward(x, y))?
            }
            AreaSource::EqualArea => {
                self.covered_values(cells, poly_cov, true, false, |_, _| (f64::NAN, f64::NAN))?
            }
            AreaSource::Mapped => {
                return Err(Error::invalid(
                    "cell areas built from a caller mapping need `integrate_area_with`",
                ));
            }
        };
        Ok(CoveredAreas {
            window: poly_cov.window,
            values: values.unwrap_or_default(),
            matches_cell_product: !has_non_polygons && !has_boundary,
        })
    }

    /// [`Self::integrate_area`] measuring partly covered cells through `to_lonlat`, which maps
    /// grid coordinates to `(lon, lat)` degrees.
    ///
    /// If you already computed a polygon [`Coverage`], prefer [`Self::integrate_area_for_with`]
    /// to avoid rasterizing the polygon a second time.
    pub fn integrate_area_with(
        &self,
        cells: &CellAreas,
        to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Result<CoveredAreas> {
        cells.check_window(self.window.unwrap_or_default())?;
        let poly_cov = self.polygon_coverage(Coverage::DEFAULT_MAX_CELLS)?;
        self.integrate_area_for_with(cells, &poly_cov, to_lonlat)
    }

    /// Like [`Self::integrate_area_with`], reusing a precomputed polygon [`Coverage`] instead of
    /// rasterizing the polygon again.
    pub fn integrate_area_for_with(
        &self,
        cells: &CellAreas,
        poly_cov: &Coverage,
        to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Result<CoveredAreas> {
        let t = self.grid.affine();
        let has_non_polygons = !self.lines_px.is_empty() || !self.pts_px.is_empty();
        let (values, has_boundary) = self.covered_values(cells, poly_cov, true, true, |x, y| {
            let (gx, gy) = t.forward(x, y);
            to_lonlat(gx, gy)
        })?;
        Ok(CoveredAreas {
            window: poly_cov.window,
            values: values.unwrap_or_default(),
            matches_cell_product: !has_non_polygons && !has_boundary,
        })
    }

    /// Covered ground areas from polygon-only coverage. Returns `(None, false)` (full-cell areas
    /// suffice) unless `force`, mixed geometry, or partly covered cells require them. `exact`
    /// clips partly covered cells through `px_to_lonlat`; otherwise they take `coverage * area`.
    pub(crate) fn covered_values<F>(
        &self,
        cells: &CellAreas,
        poly_cov: &Coverage,
        force: bool,
        exact: bool,
        px_to_lonlat: F,
    ) -> Result<(Option<Vec<f64>>, bool)>
    where
        F: Fn(f64, f64) -> (f64, f64),
    {
        cells.check_window(poly_cov.window)?;
        let w = poly_cov.window;
        let mixed = force || !self.lines_px.is_empty() || !self.pts_px.is_empty();
        if !exact {
            // Equal-area cells: covered area is exactly coverage times cell area. It only needs
            // materializing when lines or points will be added to the coverage (or forced).
            return Ok((
                mixed.then(|| {
                    poly_cov
                        .values
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| c * cells.model().area_at(i % w.width, i / w.width))
                        .collect()
                }),
                false,
            ));
        }
        crate::polygon_area::covered_areas(
            cells.model(),
            &self.polys_px,
            &poly_cov.values,
            [w.col0, w.row0],
            w.width,
            mixed,
            px_to_lonlat,
        )
    }

    /// Geodesic WGS84 length (m) of the lines inside each cell of [`Self::window`]. On a
    /// geographic grid the grid coordinates are taken as `(lon, lat)` degrees; on a planar grid
    /// the planar length in grid units is returned. Use [`Self::line_lengths_m_with`] for
    /// projected grids.
    pub fn line_lengths_m(&self) -> Result<Vec<f64>> {
        self.line_lengths_in(
            self.window.unwrap_or_default(),
            None,
            MAX_COVERAGE_WINDOW_CELLS,
        )
    }

    /// Geodesic WGS84 length (m) of the lines inside each cell, mapping grid coordinates to
    /// `(lon, lat)` degrees with `to_lonlat`. Fails with [`Error::InvalidGeometry`] when a clipped
    /// span maps to a non-finite coordinate.
    pub fn line_lengths_m_with(
        &self,
        to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Result<Vec<f64>> {
        self.line_lengths_in(
            self.window.unwrap_or_default(),
            Some(&to_lonlat),
            MAX_COVERAGE_WINDOW_CELLS,
        )
    }

    pub(crate) fn line_lengths_in(
        &self,
        w: Window,
        to_lonlat: Option<&dyn Fn(f64, f64) -> (f64, f64)>,
        max_cells: usize,
    ) -> Result<Vec<f64>> {
        let t = self.grid.affine();
        let lengths = |f: &dyn Fn(f64, f64) -> (f64, f64)| {
            rasterize_line_geodesic_lengths_m_with(
                &self.lines_px,
                w.col0,
                w.row0,
                w.width,
                w.height,
                max_cells,
                |px, py| {
                    let (x, y) = t.forward(px, py);
                    f(x, y)
                },
            )
        };
        match to_lonlat {
            Some(f) => lengths(f),
            None if self.grid.is_geographic() => lengths(&|x, y| (x, y)),
            None => rasterize_line_planar_lengths(
                &self.lines_px,
                &t,
                (w.col0, w.row0, w.width, w.height),
                max_cells,
            ),
        }
    }
}

/// One covered cell yielded by [`Coverage::cells`] / [`CoverageView::cells`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    /// Grid column (window origin included).
    pub col: usize,
    /// Grid row (window origin included).
    pub row: usize,
    /// Covered fraction (strictly positive).
    pub weight: f64,
}

fn cells_of(window: Window, values: &[f64]) -> impl Iterator<Item = Cell> + '_ {
    let width = window.width.max(1);
    values
        .iter()
        .enumerate()
        .filter(|&(_, &weight)| weight > 0.0)
        .map(move |(i, &weight)| Cell {
            col: window.col0 + i % width,
            row: window.row0 + i / width,
            weight,
        })
}

/// Exact per-cell coverage over a [`Window`].
///
/// For polygons a value is the covered fraction of the cell, in `[0, 1]`. Lines add their
/// clipped pixel-space length and points their count; combined with polygons both are capped at
/// `1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Coverage {
    window: Window,
    values: Vec<f64>,
}

impl Coverage {
    /// Default cap on the number of cells in one coverage window (`8192 × 8192`).
    ///
    /// The coverage is one `f64` plane, 512 MiB at the cap. [`ProjectedMask::coverage_in`],
    /// [`ProjectedMask::coverage_into`] and [`ProjectedMask::coverage_and_area_into`] need two
    /// scratch planes as large, about 1.5 GiB in all.
    /// Larger areas should be processed as stitched subwindows, which produce bit-identical
    /// results.
    pub const DEFAULT_MAX_CELLS: usize = MAX_COVERAGE_WINDOW_CELLS;

    /// Wrap externally computed coverage (e.g. from a GPU). Fails unless `window` has valid
    /// bounds (origin + extent within `2^53`) and `values` has one finite, non-negative value per
    /// cell of `window`.
    pub fn new(window: Window, values: Vec<f64>) -> Result<Self> {
        let cells = checked_window_cells(
            window.col0,
            window.row0,
            window.width,
            window.height,
            usize::MAX,
        )?;
        if values.len() != cells {
            return Err(Error::LengthMismatch {
                what: "coverage",
                expected: cells,
                actual: values.len(),
            });
        }
        if let Some(&v) = values.iter().find(|v| !(v.is_finite() && **v >= 0.0)) {
            return Err(Error::InvalidMeasure {
                what: "coverage",
                value: v,
            });
        }
        Ok(Self { window, values })
    }

    /// Rasterize exact analytical coverage for pixel-space geometry (`[col, row]` coordinates in
    /// the GDAL corner convention) over `window`, with the [`Self::DEFAULT_MAX_CELLS`] cap.
    ///
    /// * Polygons (`[outer_ring, hole1, ...]`) give their exact covered fraction per cell, with
    ///   no small-value cutoff: a polygon of area `2⁻⁴⁰ px²` yields `≈ 9.09e-13` in its cell.
    ///   Holes subtract from their own polygon. Separate polygons combine by **capped
    ///   addition** (`min(1, a + b)`), which equals the union for non-overlapping parts but
    ///   over-counts overlaps up to the cap; dissolve overlapping inputs first if true union
    ///   coverage is needed.
    /// * Lines add their clipped length per cell, points `1` at their containing cell. Without
    ///   polygons they accumulate without a cap; with polygons both are capped at `1`.
    ///
    /// Fails with [`Error::WindowTooLarge`] when the window's cell count overflows or exceeds the
    /// cap, and [`Error::InvalidInput`] when its origin plus extent exceeds `2^53`. Both checks
    /// happen before any allocation.
    ///
    /// ```
    /// use exactcover::{Coverage, Window};
    /// let square = vec![vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0]]];
    /// let cov = Coverage::rasterize(&[square], &[], &[], Window::new(0, 0, 4, 4)).unwrap();
    /// assert_eq!(cov.at(0, 1), 0.5);
    /// assert_eq!(cov.at(1, 1), 1.0);
    /// assert_eq!(cov.sum(), 4.0);
    /// ```
    pub fn rasterize(
        polygons: &[Polygon],
        lines: &[Ring],
        points: &[[f64; 2]],
        window: Window,
    ) -> Result<Self> {
        Self::rasterize_with_limit(polygons, lines, points, window, Self::DEFAULT_MAX_CELLS)
    }

    /// Rasterize a single polygon (`[outer_ring, hole1, ...]`) from arrays, slices or vectors.
    /// This copies the rings for normalization. For an existing [`Polygon`], use
    /// [`Self::rasterize`] to borrow simple rings directly.
    ///
    /// ```
    /// use exactcover::{Coverage, Window};
    /// let ring = vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0]];
    /// let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 4, 4)).unwrap();
    /// assert_eq!(cov.at(0, 1), 0.5);
    /// assert_eq!(cov.sum(), 4.0);
    /// ```
    pub fn rasterize_polygon(rings: &[impl AsRef<[[f64; 2]]>], window: Window) -> Result<Self> {
        let rings: Vec<Ring> = rings.iter().map(|ring| ring.as_ref().to_vec()).collect();
        Self::rasterize_normalized(
            &[crate::even_odd::owned(rings)],
            &[],
            &[],
            window,
            Self::DEFAULT_MAX_CELLS,
        )
    }

    /// [`Self::rasterize`] with a caller-chosen cap on the window's cell count.
    pub fn rasterize_with_limit(
        polygons: &[Polygon],
        lines: &[Ring],
        points: &[[f64; 2]],
        window: Window,
        max_cells: usize,
    ) -> Result<Self> {
        let polygons = crate::even_odd::polygons(polygons);
        Self::rasterize_normalized(&polygons, lines, points, window, max_cells)
    }

    fn rasterize_normalized(
        polygons: &[impl RasterPolygon],
        lines: &[Ring],
        points: &[[f64; 2]],
        window: Window,
        max_cells: usize,
    ) -> Result<Self> {
        let values = try_rasterize_exact_coverage_with_limit(
            polygons,
            lines,
            points,
            window.col0,
            window.row0,
            window.width,
            window.height,
            max_cells,
        )?;
        Ok(Self { window, values })
    }

    /// The window the values cover.
    #[inline]
    pub fn window(&self) -> Window {
        self.window
    }

    /// Row-major values, `width * height` long.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Number of cells in the window (`width * height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` when the window holds no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Iterator over row-major coverage values.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, f64> {
        self.values.iter()
    }

    /// Take the row-major values.
    #[inline]
    pub fn into_vec(self) -> Vec<f64> {
        self.values
    }

    /// Value at window-local `(local_col, local_row)`.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics when `(local_col, local_row)` is outside the window.
    #[inline]
    pub fn at(&self, local_col: usize, local_row: usize) -> f64 {
        assert!(
            local_col < self.window.width,
            "column {local_col} outside coverage window"
        );
        assert!(
            local_row < self.window.height,
            "row {local_row} outside coverage window"
        );
        self.values[local_row * self.window.width + local_col]
    }

    /// Sum of all values.
    #[inline]
    pub fn sum(&self) -> f64 {
        self.values.iter().sum()
    }

    /// Value at window-local `(local_col, local_row)`, or `None` when out of bounds.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    #[inline]
    pub fn get(&self, local_col: usize, local_row: usize) -> Option<f64> {
        if local_col < self.window.width && local_row < self.window.height {
            Some(self.values[local_row * self.window.width + local_col])
        } else {
            None
        }
    }

    /// Iterator over covered cells (`weight > 0.0`) in row-major order, in **grid** coordinates
    /// (window origin added back), not window-local ones.
    ///
    /// ```
    /// use exactcover::{Coverage, Window};
    /// let ring = vec![[1.5, 1.0], [2.5, 1.0], [2.5, 2.0], [1.5, 2.0]];
    /// let cov = Coverage::rasterize_polygon(&[ring], Window::new(1, 1, 3, 2)).unwrap();
    /// let cells: Vec<_> = cov.cells().collect();
    /// assert_eq!(cells.len(), 2);
    /// assert_eq!((cells[0].col, cells[0].row, cells[0].weight), (1, 1, 0.5));
    /// assert_eq!((cells[1].col, cells[1].row, cells[1].weight), (2, 1, 0.5));
    /// ```
    pub fn cells(&self) -> impl Iterator<Item = Cell> + '_ {
        cells_of(self.window, &self.values)
    }

    /// Borrowed [`CoverageView`] over this coverage.
    #[inline]
    pub fn view(&self) -> CoverageView<'_> {
        CoverageView {
            window: self.window,
            values: &self.values,
            areas: ViewAreas::None,
        }
    }
}

/// Internal tag for selecting which scratch plane backs [`CoverageView`]'s area lookup.
enum AreaKind {
    Constant(f64),
    PerRow,
    Exact,
}

/// Reusable scratch buffers for zero-allocation strip and tile coverage via
/// [`ProjectedMask::coverage_into`], [`ProjectedMask::coverage_into_with_limit`],
/// [`ProjectedMask::coverage_and_area_into`], and [`ProjectedMask::coverage_and_area_into_with`].
///
/// Holds both the output coverage/area planes and the internal scanline and polygon-clipping
/// working buffers so callers own allocation lifetime explicitly without thread-local storage.
#[derive(Debug, Clone, Default)]
pub struct CoverageScratch {
    values: Vec<f64>,
    area: Vec<f64>,
    run_delta: Vec<f64>,
    active_edges: Vec<u32>,
    covered_areas: Vec<f64>,
    row_areas: Vec<f64>,
    lattice_vals: Vec<f64>,
    clip_scratch: crate::polygon_area::AreaClipScratch,
}

impl CoverageScratch {
    /// Create an empty scratch buffer (allocates nothing until first use).
    #[inline]
    pub const fn new() -> Self {
        Self {
            values: Vec::new(),
            area: Vec::new(),
            run_delta: Vec::new(),
            active_edges: Vec::new(),
            covered_areas: Vec::new(),
            row_areas: Vec::new(),
            lattice_vals: Vec::new(),
            clip_scratch: crate::polygon_area::AreaClipScratch::new(),
        }
    }

    /// Create a scratch buffer pre-sized for windows of up to `cells` cells.
    pub fn with_capacity(cells: usize) -> Self {
        Self {
            values: Vec::with_capacity(cells),
            area: Vec::with_capacity(cells),
            run_delta: Vec::with_capacity(cells.saturating_add(cells / 16).max(cells)),
            active_edges: Vec::with_capacity(256),
            covered_areas: Vec::new(),
            row_areas: Vec::new(),
            lattice_vals: Vec::new(),
            clip_scratch: crate::polygon_area::AreaClipScratch::new(),
        }
    }

    /// Create a scratch buffer pre-sized for `width × height` windows so even the first
    /// [`ProjectedMask::coverage_into`] call avoids resizing the cell planes.
    pub fn for_window(width: usize, height: usize) -> Self {
        let cells = width.saturating_mul(height);
        let delta_cells = height.saturating_mul(width.saturating_add(1));
        Self {
            values: Vec::with_capacity(cells),
            area: Vec::with_capacity(cells),
            run_delta: Vec::with_capacity(delta_cells),
            active_edges: Vec::with_capacity(256),
            covered_areas: Vec::new(),
            row_areas: Vec::new(),
            lattice_vals: Vec::new(),
            clip_scratch: crate::polygon_area::AreaClipScratch::new(),
        }
    }

    /// Allocated cell capacity of the output coverage plane.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Clear logical lengths to zero while retaining all allocated capacities for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.values.clear();
        self.area.clear();
        self.run_delta.clear();
        self.active_edges.clear();
        self.covered_areas.clear();
        self.row_areas.clear();
        self.clip_scratch.clear();
    }

    /// Clear and shrink retained capacities down toward `min_cells` (passing `0` frees excess
    /// memory).
    pub fn shrink_to(&mut self, min_cells: usize) {
        self.clear();
        self.values.shrink_to(min_cells);
        self.area.shrink_to(min_cells);
        self.run_delta.shrink_to(min_cells);
        self.active_edges.shrink_to(min_cells.min(256));
        self.covered_areas.shrink_to(min_cells);
        self.row_areas.shrink_to(min_cells.min(256));
        self.clip_scratch.shrink_to(min_cells.min(256));
    }

    /// Shrink all retained buffers as close as possible to their current lengths.
    pub fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
        self.area.shrink_to_fit();
        self.run_delta.shrink_to_fit();
        self.active_edges.shrink_to_fit();
        self.covered_areas.shrink_to_fit();
        self.row_areas.shrink_to_fit();
        self.clip_scratch.shrink_to_fit();
    }
}

/// Optional per-cell covered polygon ground area representation held by [`CoverageView`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum ViewAreas<'a> {
    /// Areas were not computed (`coverage_into`, `Coverage::view`).
    None,
    /// Constant full-cell area (m²): covered area is `coverage * cell_area`.
    PlanarConstant(f64),
    /// Per-row full-cell area (m²) for axis-aligned geographic windows with no partial cells.
    PerRow(&'a [f64]),
    /// Exact per-cell covered polygon ground area (m²), row-major `width * height` long.
    Exact(&'a [f64]),
}

/// Borrowed view of exact per-cell coverage (and optionally exact covered polygon ground area)
/// over a [`Window`], returned by [`ProjectedMask::coverage_into`],
/// [`ProjectedMask::coverage_and_area_into`], and [`Coverage::view`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageView<'a> {
    window: Window,
    values: &'a [f64],
    areas: ViewAreas<'a>,
}

impl<'a> CoverageView<'a> {
    /// The window the values cover.
    #[inline]
    pub fn window(&self) -> Window {
        self.window
    }

    /// Row-major values, `width * height` long.
    #[inline]
    pub fn as_slice(&self) -> &'a [f64] {
        self.values
    }

    /// Number of cells in the window (`width * height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` when the window holds no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Iterator over covered cells (`weight > 0.0`) in row-major order, in **grid** coordinates
    /// (window origin added back), not window-local ones.
    ///
    pub fn cells(&self) -> impl Iterator<Item = Cell> + 'a {
        cells_of(self.window, self.values)
    }

    /// Iterator over row-major coverage values.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'a, f64> {
        self.values.iter()
    }

    /// Value at window-local `(local_col, local_row)`, or `None` when out of bounds.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    #[inline]
    pub fn get(&self, local_col: usize, local_row: usize) -> Option<f64> {
        if local_col < self.window.width && local_row < self.window.height {
            Some(self.values[local_row * self.window.width + local_col])
        } else {
            None
        }
    }

    /// Value at window-local `(local_col, local_row)`.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics when `(local_col, local_row)` is outside the window.
    #[inline]
    pub fn at(&self, local_col: usize, local_row: usize) -> f64 {
        assert!(
            local_col < self.window.width,
            "column {local_col} outside coverage window"
        );
        assert!(
            local_row < self.window.height,
            "row {local_row} outside coverage window"
        );
        self.values[local_row * self.window.width + local_col]
    }

    /// Sum of all values.
    #[inline]
    pub fn sum(&self) -> f64 {
        self.values.iter().sum()
    }

    /// `true` when covered polygon ground areas were computed (via
    /// [`ProjectedMask::coverage_and_area_into`] or its variants).
    #[inline]
    pub fn has_areas(&self) -> bool {
        !matches!(self.areas, ViewAreas::None)
    }

    /// Covered polygon ground area (m²) at window-local `(local_col, local_row)`, or `None` when
    /// areas were not computed (e.g. from [`ProjectedMask::coverage_into`] or [`Coverage::view`]).
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics when `(local_col, local_row)` is outside the window.
    #[inline]
    pub fn area_at(&self, local_col: usize, local_row: usize) -> Option<f64> {
        assert!(
            local_col < self.window.width,
            "column {local_col} outside coverage window"
        );
        assert!(
            local_row < self.window.height,
            "row {local_row} outside coverage window"
        );
        let idx = local_row * self.window.width + local_col;
        match self.areas {
            ViewAreas::None => None,
            ViewAreas::PlanarConstant(cell_area) => Some(self.values[idx] * cell_area),
            ViewAreas::PerRow(rows) => Some(self.values[idx] * rows[local_row]),
            ViewAreas::Exact(areas) => Some(areas[idx]),
        }
    }

    /// Covered polygon ground area (m²) at window-local `(local_col, local_row)`, or `None` when
    /// out of bounds or when areas were not computed.
    ///
    /// Indices are 0-indexed from `window.col0, window.row0`, in `(col, row)` order — NOT
    /// `(row, col)`.
    #[inline]
    pub fn get_area(&self, local_col: usize, local_row: usize) -> Option<f64> {
        if local_col < self.window.width && local_row < self.window.height {
            self.area_at(local_col, local_row)
        } else {
            None
        }
    }

    /// Total covered polygon ground area (m²) over the window, or `None` when areas were not
    /// computed.
    #[inline]
    pub fn area_sum(&self) -> Option<f64> {
        match self.areas {
            ViewAreas::None => None,
            ViewAreas::PlanarConstant(cell_area) => {
                Some(self.values.iter().sum::<f64>() * cell_area)
            }
            ViewAreas::PerRow(rows) => {
                let w = self.window.width;
                let mut total = 0.0;
                for (dy, &row_area) in rows.iter().enumerate() {
                    let row_sum: f64 = self.values[dy * w..(dy + 1) * w].iter().sum();
                    total += row_sum * row_area;
                }
                Some(total)
            }
            ViewAreas::Exact(areas) => Some(areas.iter().sum()),
        }
    }

    /// Clone the borrowed values into an owned [`Coverage`].
    #[inline]
    pub fn to_coverage(&self) -> Coverage {
        Coverage {
            window: self.window,
            values: self.values.to_vec(),
        }
    }
}

impl AsRef<[f64]> for CoverageView<'_> {
    #[inline]
    fn as_ref(&self) -> &[f64] {
        self.values
    }
}

impl std::ops::Index<(usize, usize)> for CoverageView<'_> {
    type Output = f64;

    /// Index by window-local `(local_col, local_row)` — 0-indexed from `window.col0, window.row0`,
    /// `(col, row)` order, NOT `(row, col)`.
    #[inline]
    fn index(&self, (local_col, local_row): (usize, usize)) -> &f64 {
        assert!(
            local_col < self.window.width,
            "column {local_col} outside coverage window"
        );
        assert!(
            local_row < self.window.height,
            "row {local_row} outside coverage window"
        );
        &self.values[local_row * self.window.width + local_col]
    }
}

impl AsRef<[f64]> for Coverage {
    #[inline]
    fn as_ref(&self) -> &[f64] {
        &self.values
    }
}

impl std::ops::Index<(usize, usize)> for Coverage {
    type Output = f64;

    /// Index by window-local `(local_col, local_row)` — 0-indexed from `window.col0, window.row0`,
    /// `(col, row)` order, NOT `(row, col)`.
    #[inline]
    fn index(&self, (local_col, local_row): (usize, usize)) -> &f64 {
        assert!(
            local_col < self.window.width,
            "column {local_col} outside coverage window"
        );
        assert!(
            local_row < self.window.height,
            "row {local_row} outside coverage window"
        );
        &self.values[local_row * self.window.width + local_col]
    }
}

/// Default function-pointer type used when [`GridProjector`] has no source-to-grid transform.
pub(crate) type IdentityGridFn = fn(f64, f64) -> Option<(f64, f64)>;

type Pt = [f64; 2];

/// A vertex in source, grid and pixel coordinates.
type Vertex = (Pt, Pt, Pt);

/// A path being refined by [`GridProjector::subdivide`], in grid coordinates.
#[derive(Default)]
struct Refined {
    points: Vec<Pt>,
    /// About how many more pieces those left as they are because they miss the grid would give.
    saved: f64,
}

/// An edge of a path with such pieces.
struct Coarse {
    /// The index of its first vertex.
    from: usize,
    /// The points it gave: all after its first vertex.
    points: std::ops::Range<usize>,
    /// As in [`Refined`].
    saved: f64,
}

/// Shared source-to-pixel projector unifying mask projection, all-touched masks, burning, and
/// zonal statistics. Source coordinates optionally pass through a caller-supplied transform
/// into the grid's coordinate system, then through the inverse affine into pixel space.
pub(crate) struct GridProjector<F = IdentityGridFn> {
    grid: Grid,
    to_grid: Option<F>,
    lon_span: Option<(f64, f64)>,
    lon_span_eps: f64,
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Source vertices and points the transform failed on (returned `None` or a non-finite
    /// coordinate) and that were therefore dropped. Densification midpoints are not counted.
    dropped: AtomicUsize,
}

impl GridProjector<IdentityGridFn> {
    pub(crate) fn identity(grid: &Grid) -> Self {
        let (width, height) = grid.dims();
        Self {
            grid: *grid,
            to_grid: None,
            lon_span: grid.lon_span(),
            lon_span_eps: grid.lon_span_eps(),
            width,
            height,
            dropped: AtomicUsize::new(0),
        }
    }
}

impl<F> GridProjector<F>
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    pub(crate) fn with_transform(grid: &Grid, to_grid: F) -> Self {
        let (width, height) = grid.dims();
        Self {
            grid: *grid,
            to_grid: Some(to_grid),
            lon_span: grid.lon_span(),
            lon_span_eps: grid.lon_span_eps(),
            width,
            height,
            dropped: AtomicUsize::new(0),
        }
    }

    /// Whether a source-to-grid transform is installed.
    #[inline]
    pub(crate) fn has_transform(&self) -> bool {
        self.to_grid.is_some()
    }

    /// Map grid-CRS `(x, y)` to pixel `[col, row]`.
    #[inline]
    pub(crate) fn target_to_pixel(&self, x: f64, y: f64) -> Pt {
        let (c, r) = self.grid.world_to_pixel(x, y);
        [c, r]
    }

    /// Source vertices and points dropped so far because the transform failed on them.
    #[inline]
    pub(crate) fn dropped_vertices(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Seed the dropped counter (e.g. to carry a cumulative count across a projector swap).
    #[must_use]
    pub(crate) fn with_dropped(self, n: usize) -> Self {
        self.dropped.store(n, Ordering::Relaxed);
        self
    }

    /// Record one source vertex or point that could not be placed.
    #[inline]
    fn count_dropped(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// Source coordinate to grid-CRS coordinate; `None` (counted as a dropped vertex) if the
    /// transform fails or is non-finite.
    #[inline]
    fn map_to_target(&self, x: f64, y: f64) -> Option<Pt> {
        let mapped = match &self.to_grid {
            Some(f) => f(x, y),
            None => Some((x, y)),
        };
        let out = mapped
            .filter(|(tx, ty)| tx.is_finite() && ty.is_finite())
            .map(|(tx, ty)| [tx, ty]);
        if out.is_none() {
            self.count_dropped();
        }
        out
    }

    /// Antimeridian shifts for a ring or line given in **grid** coordinates.
    #[inline]
    pub(crate) fn lon_shifts(&self, target_coords: &[Pt]) -> SmallShifts {
        self.lon_span
            .map(|span| ring_lon_shifts_tol(target_coords, span, self.lon_span_eps))
            .unwrap_or_else(SmallShifts::zero)
    }

    /// Project one point to pixel space, wrapping its longitude into the grid span when geographic.
    pub(crate) fn point_to_pixel(&self, x: f64, y: f64) -> Option<Pt> {
        let [tx, ty] = self.map_to_target(x, y)?;
        let tx = self.lon_span.map_or(tx, |span| point_lon_shift(tx, span));
        Some(self.target_to_pixel(tx, ty))
    }

    /// Transform a source path into grid coordinates. With a transform present, straight source
    /// edges are adaptively subdivided until their projected midpoint lies within a tight pixel
    /// tolerance of the chord (probing both halves to catch inflections). Vertices that fail to
    /// transform are dropped. A closed path repeats its first vertex at the end.
    pub(crate) fn densify_target(&self, path: &[[f64; 2]], closed: bool) -> Vec<Pt> {
        self.densify(path, closed, false).1
    }

    /// [`Self::densify_target`] for a mask of the grid's cells: pieces of an edge that miss the
    /// grid are not subdivided. They can affect the mask only through the rows between their
    /// ends, if at all.
    ///
    /// Such a piece can cross another edge of a ring where its curve does not. That matters only
    /// to [`crate::even_odd`], as splitting the ring there is much slower than refining the edge.
    /// With `apart`, for a closed path, such edges are refined after all. Then the result also
    /// says whether the ring is known to need no splitting: it does not cross or touch itself, or
    /// lies beyond one side of the grid.
    pub(crate) fn densify_near_grid(
        &self,
        path: &[[f64; 2]],
        closed: bool,
        apart: bool,
    ) -> (Vec<Pt>, bool) {
        let (verts, mut points, mut coarse) = self.densify(path, closed, true);
        let Some(f) = self.to_grid.as_ref().filter(|_| apart) else {
            return (points, false);
        };
        // A refined edge can meet another coarse one, so the second time all get refined.
        for last in [false, true] {
            if coarse.is_empty() {
                break;
            }
            let saved: f64 = coarse.iter().map(|c| c.saved).sum();
            if saved * 16.0 <= points.len() as f64 {
                // Less work than looking for crossings.
                return (self.refine(&verts, f, &points, coarse, |_| true).0, false);
            }
            let px: Vec<Pt> = points
                .iter()
                .map(|p| self.target_to_pixel(p[0], p[1]))
                .collect();
            let beyond = |axis: usize, size: usize| {
                px.iter().all(|p| p[axis] < 0.0) || px.iter().all(|p| p[axis] > size as f64)
            };
            if beyond(1, self.height) || (self.lon_span.is_none() && beyond(0, self.width)) {
                return (points, true);
            }
            let (mut simple, mut met) = (true, vec![false; coarse.len()]);
            crate::even_odd::for_each_contact(&px, |i, j| {
                simple = false;
                // The piece from point `i` to the next came with the latter.
                for end in [i + 1, j + 1] {
                    let k = coarse.partition_point(|c| c.points.end <= end);
                    if coarse.get(k).is_some_and(|c| c.points.contains(&end)) {
                        met[k] = true;
                    }
                }
            });
            if !met.contains(&true) {
                return (points, simple);
            }
            (points, coarse) = self.refine(&verts, f, &points, coarse, |k| last || met[k]);
        }
        (points, false)
    }

    /// The vertices of a path, its points for [`Self::densify_target`] or, with `near`, for
    /// [`Self::densify_near_grid`], and its coarse edges in order.
    fn densify(
        &self,
        path: &[[f64; 2]],
        closed: bool,
        near: bool,
    ) -> (Vec<Vertex>, Vec<Pt>, Vec<Coarse>) {
        let Some(f) = &self.to_grid else {
            // Without a transform, finite vertices map to themselves.
            if path
                .iter()
                .fold(true, |ok, &[x, y]| ok & x.is_finite() & y.is_finite())
            {
                return (Vec::new(), path.to_vec(), Vec::new());
            }
            let mapped = path.iter().filter_map(|&[x, y]| self.map_to_target(x, y));
            return (Vec::new(), mapped.collect(), Vec::new());
        };
        // Each vertex as (source, grid, pixel) coordinates; edges share their end vertices.
        let mut verts: Vec<Vertex> = path
            .iter()
            .filter_map(|&[x, y]| {
                let t = self.map_to_target(x, y)?;
                Some(([x, y], t, self.target_to_pixel(t[0], t[1])))
            })
            .collect();
        let Some(&first) = verts.first() else {
            return Default::default();
        };
        let mut out = Refined::default();
        out.points.push(first.1);
        if closed && verts.last().map(|v| v.0) != Some(first.0) {
            verts.push(first);
        }
        // A turn on a rotated longitude grid crosses rows too, so no piece is surely beyond one.
        let near = near
            && (self.lon_span.is_none() || self.grid.lon_period_px().is_some())
            && !verts.iter().all(|v| self.in_grid(v.2));
        let mut coarse = Vec::new();
        for (from, edge) in verts.windows(2).enumerate() {
            if near {
                let start = out.points.len();
                self.subdivide::<true>(edge[0], edge[1], 0, f, &mut out);
                if out.saved > 0.0 {
                    coarse.push(Coarse {
                        from,
                        points: start..out.points.len(),
                        saved: std::mem::take(&mut out.saved),
                    });
                }
            } else {
                self.subdivide::<false>(edge[0], edge[1], 0, f, &mut out);
            }
        }
        (verts, out.points, coarse)
    }

    /// Refine the edges among `coarse` that `pick` holds for, by index. Returns the new points of
    /// the path and the edges still coarse.
    fn refine(
        &self,
        verts: &[Vertex],
        f: &F,
        points: &[Pt],
        coarse: Vec<Coarse>,
        pick: impl Fn(usize) -> bool,
    ) -> (Vec<Pt>, Vec<Coarse>) {
        let (mut out, mut rest) = (Refined::default(), Vec::new());
        let mut done = 0;
        for (k, edge) in coarse.into_iter().enumerate() {
            out.points
                .extend_from_slice(&points[done..edge.points.start]);
            done = edge.points.end;
            let start = out.points.len();
            if pick(k) {
                let (a, b) = (verts[edge.from], verts[edge.from + 1]);
                self.subdivide::<false>(a, b, 0, f, &mut out);
            } else {
                out.points.extend_from_slice(&points[edge.points.clone()]);
                rest.push(Coarse {
                    points: start..out.points.len(),
                    ..edge
                });
            }
        }
        out.points.extend_from_slice(&points[done..]);
        (out.points, rest)
    }

    fn subdivide<const NEAR: bool>(
        &self,
        (a, ta, pa): Vertex,
        (b, tb, pb): Vertex,
        depth: u32,
        f: &F,
        out: &mut Refined,
    ) {
        let m = [a[0].midpoint(b[0]), a[1].midpoint(b[1])];
        let mapped = f(m[0], m[1]).filter(|t| t.0.is_finite() && t.1.is_finite());
        if let Some((tmx, tmy)) = mapped.filter(|_| depth < 16) {
            let (tm, pm) = ([tmx, tmy], self.target_to_pixel(tmx, tmy));
            if bends(pa, pb, pm, depth == 0)
                && (depth == 0
                    || !NEAR
                    || self.in_grid(pa)
                    || !self.misses_grid(pa, pm, pb, &mut out.saved))
            {
                self.subdivide::<NEAR>((a, ta, pa), (m, tm, pm), depth + 1, f, out);
                self.subdivide::<NEAR>((m, tm, pm), (b, tb, pb), depth + 1, f, out);
                return;
            }
        }
        out.points.push(tb);
    }

    /// Whether pixel point `p` lies in the grid.
    #[inline]
    fn in_grid(&self, p: Pt) -> bool {
        p[0] >= 0.0 && p[0] <= self.width as f64 && p[1] >= 0.0 && p[1] <= self.height as f64
    }

    /// Whether the piece of an edge with ends `pa` and `pb` and midpoint `pm`, in pixels, stays
    /// beyond one side of the grid: all three lie there, farther away than the piece is long. A
    /// curve that strays farther than that from its samples is not one that sampling can follow.
    /// Pieces shrink towards the grid, so the number of them grows only with the logarithm of an
    /// edge's length.
    ///
    /// On a longitude grid a piece may also show a turn away, so there only its rows count.
    ///
    /// Adds to `saved` about how many pieces it would give. Out of line, as merged into
    /// [`Self::subdivide`] it slows the pieces that never get here.
    #[inline(never)]
    fn misses_grid(&self, pa: Pt, pm: Pt, pb: Pt, saved: &mut f64) -> bool {
        // How far beyond the side nearest to them all three points lie, if positive.
        let gap = |axis: usize, size: usize| {
            let (a, m, b) = (pa[axis], pm[axis], pb[axis]);
            if a < 0.0 {
                let highest = if m > b { m } else { b };
                -(if a > highest { a } else { highest })
            } else {
                let lowest = if m < b { m } else { b };
                (if a < lowest { a } else { lowest }) - size as f64
            }
        };
        let beyond = |gap: f64| {
            let step = |a: Pt, b: Pt| (b[0] - a[0]).abs() + (b[1] - a[1]).abs();
            gap > 1.0 && gap > 1.0 + step(pa, pm) + step(pm, pb)
        };
        let misses =
            beyond(gap(1, self.height)) || (self.lon_span.is_none() && beyond(gap(0, self.width)));
        if misses {
            *saved += pieces(pa, pb, pm);
        }
        misses
    }

    /// Convert a grid-coordinate path to pixels, applying a longitude `shift` (degrees) and
    /// optionally snapping near-integer coordinates onto the grid.
    ///
    /// The snapping floor is 1e-8 pixels to absorb CRS round-trip jitter on aligned
    /// boundaries, including small protrusions on wider rings. This is well below
    /// the 2^-21 pixel overlap in #141. Preserve a closed ring's nonzero span on
    /// either axis if snapping would flatten the entire ring, even below 1e-8.
    /// Open lines need no area protection and always snap when requested.
    pub(crate) fn project_to_pixels(
        &self,
        target_path: &[Pt],
        shift: f64,
        snap: bool,
        closed: bool,
    ) -> Vec<Pt> {
        let mut pixels: Vec<_> = target_path
            .iter()
            .map(|&[x, y]| self.target_to_pixel(x + shift, y))
            .collect();
        if snap {
            // Keep this tolerance separate from the 1e-6 coverage-count snap.
            let round_pixel = |v: f64| {
                let r = v.round();
                if (v - r).abs() <= 1e-8 { r } else { v }
            };
            let preserve = if closed {
                collapsed_axes(&pixels, round_pixel)
            } else {
                [false; 2]
            };
            for point in &mut pixels {
                for axis in 0..2 {
                    if !preserve[axis] {
                        point[axis] = round_pixel(point[axis]);
                    }
                }
            }
        }
        pixels
    }

    /// Project a ring or line into pixel space for every antimeridian shift, snapping only when
    /// a non-identity coordinate transform is active.
    pub(crate) fn project_shifted(&self, path: &[[f64; 2]], closed: bool) -> Vec<Vec<Pt>> {
        let t = self.densify_target(path, closed);
        let snap = self.has_transform();
        self.lon_shifts(&t)
            .into_iter()
            .map(|s| self.project_to_pixels(&t, s, snap, closed))
            .collect()
    }
}

/// About how many pieces refining an edge with pixel chord `pa -> pb` whose source midpoint lands
/// on `pm` gives, at least one: halving a piece quarters its deviation, until [`bends`] tolerates
/// it.
fn pieces(pa: Pt, pb: Pt, pm: Pt) -> f64 {
    let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
    let chord = dx.hypot(dy);
    let deviation = (dx * (pm[1] - pa[1]) - dy * (pm[0] - pa[0])).abs() / chord;
    let pieces = (deviation / (chord * 1e-6)).max((deviation / 0.01).sqrt());
    // Refining stops at 16 levels. Without a chord there is no estimate.
    if pieces > 1.0 {
        pieces.min(65536.0)
    } else {
        1.0
    }
}

/// Whether [`GridProjector::subdivide`] splits an edge with pixel chord `pa -> pb` whose source
/// midpoint lands on `pm`: on the `first` level whenever the midpoint's deviation from the chord
/// is finite, and below it while the deviation exceeds a tolerance relative to the chord length.
fn bends(pa: Pt, pb: Pt, pm: Pt, first: bool) -> bool {
    let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
    let (x, y) = (pm[0] - pa[0], pm[1] - pa[1]);
    // With moderate offsets every quantity below stays finite, so the first level always splits.
    // Below it, compare the squared deviation (to the chord, or to its nearer end beyond it) with
    // the squared tolerance, without the square roots and divisions. For chords shorter than
    // 1e5 pixels both deviations agree to within 1e-7 of the tolerance, so a margin of 1e-6
    // decides the same way; nearer ties take the exact path.
    if [dx, dy, x, y].iter().all(|v| v.abs() < 1e100) {
        if first {
            return true;
        }
        let chord = dx * dx + dy * dy;
        if chord > 1e-100 && chord < 1e10 {
            let along = dx * x + dy * y;
            let squared = if along <= 0.0 {
                x * x + y * y
            } else if along >= chord {
                (x - dx) * (x - dx) + (y - dy) * (y - dy)
            } else {
                let cross = dx * y - dy * x;
                cross * cross / chord
            };
            let limit = (chord * 1e-12).clamp(1e-12, 1e-4);
            if squared > limit * (1.0 + 1e-6) {
                return true;
            }
            if squared < limit * (1.0 - 1e-6) {
                return false;
            }
        }
    }
    let length = dx.hypot(dy);
    let (ex, ey) = if length > 0.0 {
        let (ux, uy) = (dx / length, dy / length);
        let along = (x * ux + y * uy).clamp(0.0, length);
        (x - along * ux, y - along * uy)
    } else {
        (x, y)
    };
    let tolerance = (length * 1e-6).clamp(1e-6, 0.01);
    // The deviation is `ex.hypot(ey)`. A finite square decides unless it lies within 1e-9 of the
    // squared tolerance, a margin millions of ulps wider than the error of hypot or of the
    // square, so the hypot call is only needed on such near ties.
    let squared = ex * ex + ey * ey;
    let limit = tolerance * tolerance;
    if !squared.is_finite() {
        let error = ex.hypot(ey);
        error.is_finite() && (first || error > tolerance)
    } else if first || squared > limit * (1.0 + 1e-9) {
        true
    } else if squared < limit * (1.0 - 1e-9) {
        false
    } else {
        ex.hypot(ey) > tolerance
    }
}

/// Preserve nonzero spans that would snap entirely onto a single grid line.
/// A constant coordinate can still snap without changing the path's extent.
fn collapsed_axes(path: &[Pt], snap: impl Fn(f64) -> f64) -> [bool; 2] {
    let Some(first) = path.first() else {
        return [false; 2];
    };
    [0, 1].map(|axis| {
        let line = snap(first[axis]);
        line.fract() == 0.0
            && path.iter().all(|p| snap(p[axis]) == line)
            && path.iter().any(|p| p[axis] != first[axis])
    })
}

#[derive(Clone, Copy)]
pub(crate) struct RasterWindow {
    pub(crate) c0: usize,
    pub(crate) r0: usize,
    pub(crate) win_w: usize,
    pub(crate) win_h: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl RasterWindow {
    #[inline]
    pub(crate) fn full(width: usize, height: usize) -> Self {
        Self {
            c0: 0,
            r0: 0,
            win_w: width,
            win_h: height,
            width,
            height,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TouchedPolicy {
    /// `PolygonMask::rasterize_all_touched` semantics: positive exact coverage for polygons
    /// and `1e-9` edge-clamped point acceptance.
    Mask,
    /// Discrete burns also include ring edges crossing cell interiors and use strict
    /// `[0, width) × [0, height)` point acceptance.
    Burn,
}

/// Receives the `(col, row)` cells an all-touched pass marks, singly or as runs along a row.
pub(crate) trait TouchSink {
    fn cell(&mut self, col: usize, row: usize);

    fn run(&mut self, row: usize, cols: Range<usize>) {
        for col in cols {
            self.cell(col, row);
        }
    }
}

impl<F: FnMut(usize, usize)> TouchSink for F {
    #[inline]
    fn cell(&mut self, col: usize, row: usize) {
        self(col, row)
    }
}

pub(crate) struct TouchedRasterizer<F> {
    window: RasterWindow,
    policy: TouchedPolicy,
    emit: F,
}

impl<F: TouchSink> TouchedRasterizer<F> {
    #[inline]
    pub(crate) fn new(window: RasterWindow, policy: TouchedPolicy, emit: F) -> Self {
        Self {
            window,
            policy,
            emit,
        }
    }

    /// `known_simple` as for [`crate::even_odd::polygons_known`].
    pub(crate) fn polygons(&mut self, polys_px: &[Polygon], known_simple: &[bool]) {
        if polys_px.is_empty() {
            return;
        }
        let RasterWindow {
            c0,
            r0,
            win_w,
            win_h,
            ..
        } = self.window;
        let emit = &mut self.emit;
        // Tiling keeps each coverage plane under the cap; tiles stitch to the whole-window result.
        // Ignore sub-`COV_EPS` floating-point residue along aligned boundaries.
        let normalized = crate::even_odd::polygons_known(polys_px, known_simple);
        for_each_covered_run(&normalized, (c0, r0, win_w, win_h), |row, cols| {
            emit.run(row, cols)
        });
        if matches!(self.policy, TouchedPolicy::Burn) {
            // Keep slivers below COV_EPS and spikes that enter a cell. PositiveLength
            // excludes corner-only contacts, but still assigns grid-aligned spans to
            // their floor cell. Leave those edges entirely to the area pass.
            let repaired = normalized.iter().any(Normalized::repaired);
            for ring in polys_px.iter().flatten() {
                let crossed = repaired && crate::even_odd::repair(ring).is_some();
                let snap = |v: f64| {
                    let r = v.round();
                    if (v - r).abs() <= COV_EPS { r } else { v }
                };
                let preserve = collapsed_axes(ring, snap);
                let vertex = |p: Pt| {
                    [0, 1].map(|axis| {
                        if preserve[axis] {
                            p[axis]
                        } else {
                            snap(p[axis])
                        }
                    })
                };
                for (i, from) in ring.iter().copied().enumerate() {
                    let to = ring[(i + 1) % ring.len()];
                    // Decimal grid transforms can move grid-aligned vertices or edges to
                    // either side of a grid line by roundoff. Snap coordinates within
                    // COV_EPS of an integer so both axis-aligned edges and diagonal
                    // grid-corner vertices behave identically across origins.
                    let from = vertex(from);
                    let to = vertex(to);
                    if (from[0] == to[0] && from[0].fract() == 0.0)
                        || (from[1] == to[1] && from[1].fract() == 0.0)
                    {
                        continue;
                    }
                    // GDAL steps left to right. On a rising line in world space
                    // it visits the floor cell at a grid corner before moving
                    // up a row. Use the original edges, skipping slab seams.
                    if crossed {
                        let ([x, y], [u, v]) = if from[0] < to[0] {
                            (from, to)
                        } else {
                            (to, from)
                        };
                        if x < u && y > v {
                            for col in
                                (x.ceil() as usize).max(c0)..(u.ceil() as usize).min(c0 + win_w)
                            {
                                let row = y + (col as f64 - x) * ((v - y) / (u - x));
                                if row.fract() == 0.
                                    && row >= r0 as f64
                                    && row < (r0 + win_h) as f64
                                {
                                    emit.cell(col, row as usize);
                                }
                            }
                        }
                    }
                    traverse_segment(
                        (c0..c0 + win_w, r0..r0 + win_h),
                        from,
                        to,
                        SegmentBoundary::PositiveLength,
                        |col, row, _, _| emit.cell(col, row),
                    );
                }
            }
        }
    }

    #[inline]
    pub(crate) fn segment(&mut self, from: [f64; 2], to: [f64; 2]) {
        traverse_segment(
            (0..self.window.width, 0..self.window.height),
            from,
            to,
            SegmentBoundary::FloorEndpoints,
            |col, row, _, _| self.emit.cell(col, row),
        );
    }

    #[inline]
    pub(crate) fn line(&mut self, line_px: &[[f64; 2]]) {
        for seg in line_px.windows(2) {
            self.segment(seg[0], seg[1]);
        }
    }

    #[inline]
    pub(crate) fn point(&mut self, [fx, fy]: [f64; 2]) -> bool {
        let w = self.window.width;
        let h = self.window.height;
        match self.policy {
            TouchedPolicy::Mask => {
                const EDGE_EPS: f64 = 1e-9;
                if fx.is_finite()
                    && fy.is_finite()
                    && fx >= -EDGE_EPS
                    && fx <= (w as f64) + EDGE_EPS
                    && fy >= -EDGE_EPS
                    && fy <= (h as f64) + EDGE_EPS
                {
                    let ix = (fx.floor() as isize).clamp(0, (w as isize) - 1);
                    let iy = (fy.floor() as isize).clamp(0, (h as isize) - 1);
                    self.emit.cell(ix as usize, iy as usize);
                    true
                } else {
                    false
                }
            }
            TouchedPolicy::Burn => {
                let col = fx.floor() as isize;
                let row = fy.floor() as isize;
                if col >= 0 && col < w as isize && row >= 0 && row < h as isize {
                    self.emit.cell(col as usize, row as usize);
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Pixel-space bounding-box accumulator shared by mask projection ([`PolygonMask::project`])
/// and vector label burning ([`crate::Burner`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PixelBoundsAcc {
    min_c: f64,
    max_c: f64,
    min_r: f64,
    max_r: f64,
}

impl Default for PixelBoundsAcc {
    fn default() -> Self {
        Self {
            min_c: f64::INFINITY,
            max_c: f64::NEG_INFINITY,
            min_r: f64::INFINITY,
            max_r: f64::NEG_INFINITY,
        }
    }
}

impl PixelBoundsAcc {
    #[inline]
    pub(crate) fn include_padded(&mut self, c: f64, r: f64, pad: f64) -> bool {
        if c.is_finite() && r.is_finite() {
            self.min_c = self.min_c.min(c);
            self.max_c = self.max_c.max(c + pad);
            self.min_r = self.min_r.min(r);
            self.max_r = self.max_r.max(r + pad);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn include_pt(&mut self, c: f64, r: f64) {
        self.include_padded(c, r, 0.0);
    }

    /// [`Self::include_pt`] for every point of `pts`. Tracking the negated maxima makes all four
    /// bounds one vector minimum. (Which of two equal zeros is kept cannot change the window.)
    #[inline]
    pub(crate) fn include_pts(&mut self, pts: &[Pt]) {
        let mut acc = [self.min_c, self.min_r, -self.max_c, -self.max_r];
        for &[c, r] in pts {
            if c.is_finite() & r.is_finite() {
                let v = [c, r, -c, -r];
                for k in 0..4 {
                    acc[k] = if v[k] < acc[k] { v[k] } else { acc[k] };
                }
            }
        }
        [self.min_c, self.min_r] = [acc[0], acc[1]];
        [self.max_c, self.max_r] = [-acc[2], -acc[3]];
    }

    #[inline]
    pub(crate) fn include_cell_pt(&mut self, c: f64, r: f64) {
        self.include_padded(c, r, 1.0);
    }

    /// Return `Some((c0, c1, r0, r1))` clamped to `[0..width] × [0..height]` when non-empty.
    pub(crate) fn clamped_window(
        &self,
        width: usize,
        height: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let (c0, c1, r0, r1, _) = self.clamped_bounds(width, height)?;
        (c1 > c0 && r1 > r0).then_some((c0, c1, r0, r1))
    }

    /// Return `Some((c0, c1, r0, r1, clipped_outside))` clamped to `[0..width] × [0..height]`,
    /// or `None` if no finite point was recorded.
    pub(crate) fn clamped_bounds(
        &self,
        width: usize,
        height: usize,
    ) -> Option<(usize, usize, usize, usize, bool)> {
        if !self.min_c.is_finite() || !self.min_r.is_finite() {
            return None;
        }
        let wf = width as f64;
        let hf = height as f64;
        let clipped_outside =
            self.min_c < 0.0 || self.max_c > wf || self.min_r < 0.0 || self.max_r > hf;
        let c0 = self.min_c.floor().clamp(0.0, wf) as usize;
        let c1 = self.max_c.ceil().clamp(c0 as f64, wf) as usize;
        let r0 = self.min_r.floor().clamp(0.0, hf) as usize;
        let r1 = self.max_r.ceil().clamp(r0 as f64, hf) as usize;
        Some((c0, c1, r0, r1, clipped_outside))
    }
}

/// Project a polygon's rings across `shifts` with the outer-ring-collapse guard (never promote
/// a hole ring to exterior when the outer ring is degenerate/clipped away).
pub(crate) fn collect_shifted_polygon_rings(
    shifts: &[f64],
    ring_count: usize,
    require_positive_area: bool,
    out: &mut Vec<Polygon>,
    mut on_ring: impl FnMut(&[[f64; 2]]),
    mut project_ring: impl FnMut(usize, f64) -> Ring,
) {
    for &shift in shifts {
        let mut rings_px: Polygon = Vec::with_capacity(ring_count);
        let mut outer_ok = true;
        for ring_idx in 0..ring_count {
            let rpx = project_ring(ring_idx, shift);
            let degenerate = rpx.len() < 3
                || (require_positive_area
                    && ring_area_px(&rpx) <= 0.0
                    && crate::even_odd::repair(&rpx)
                        .is_none_or(|parts| parts.iter().all(|r| ring_area_px(r) <= 0.)));
            if degenerate {
                if ring_idx == 0 {
                    // Never promote a hole ring to exterior when outer ring is degenerate/clipped.
                    outer_ok = false;
                    break;
                }
                continue;
            }
            on_ring(&rpx);
            rings_px.push(rpx);
        }
        if outer_ok && !rings_px.is_empty() {
            out.push(rings_px);
        }
    }
}

/// Row-major all-touched mask packed into 32-bit words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitMask {
    /// Pixel `i` occupies bit `i % 32` of word `i / 32`.
    pub words: Vec<u32>,
    /// Number of set pixels.
    pub covered: usize,
}

/// A row-major all-touched mask of `bool` cells.
struct BoolCells {
    cells: Vec<bool>,
    width: usize,
}

impl BoolCells {
    fn new(width: usize, height: usize) -> Self {
        Self {
            cells: vec![false; width * height],
            width,
        }
    }
}

impl TouchSink for BoolCells {
    #[inline]
    fn cell(&mut self, col: usize, row: usize) {
        self.cells[row * self.width + col] = true;
    }

    fn run(&mut self, row: usize, cols: Range<usize>) {
        let start = row * self.width;
        self.cells[start + cols.start..start + cols.end].fill(true);
    }
}

/// A row-major all-touched mask packed like [`BitMask::words`].
struct BitCells {
    words: Vec<u32>,
    width: usize,
}

impl BitCells {
    fn new(width: usize, height: usize) -> Self {
        Self {
            words: vec![0; (width * height).div_ceil(32)],
            width,
        }
    }

    fn into_bit_mask(self) -> BitMask {
        let covered = self.words.iter().map(|w| w.count_ones() as usize).sum();
        BitMask {
            words: self.words,
            covered,
        }
    }
}

impl TouchSink for BitCells {
    #[inline]
    fn cell(&mut self, col: usize, row: usize) {
        let i = row * self.width + col;
        self.words[i / 32] |= 1 << (i % 32);
    }

    fn run(&mut self, row: usize, cols: Range<usize>) {
        if cols.is_empty() {
            return;
        }
        let (start, last) = (
            row * self.width + cols.start,
            row * self.width + cols.end - 1,
        );
        let (first_word, last_word) = (start / 32, last / 32);
        let head = u32::MAX << (start % 32);
        let tail = u32::MAX >> (31 - last % 32);
        if first_word == last_word {
            self.words[first_word] |= head & tail;
        } else {
            self.words[first_word] |= head;
            self.words[first_word + 1..last_word].fill(u32::MAX);
            self.words[last_word] |= tail;
        }
    }
}

impl PolygonMask {
    /// Project onto `grid`, whose coordinate system the mask's coordinates are already in. On a
    /// geographic grid, rings and lines crossing the antimeridian are replicated at `±360°`
    /// shifts (see [`Grid`]).
    pub fn project(&self, grid: &Grid) -> ProjectedMask {
        self.project_impl(grid, GridProjector::identity(grid))
    }

    /// [`Self::project`] with a mask-to-grid coordinate transform. Straight mask edges are
    /// adaptively densified so their curved images are honoured; vertices for which `to_grid`
    /// returns `None` are dropped.
    pub fn project_with(
        &self,
        grid: &Grid,
        to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> ProjectedMask {
        self.project_impl(grid, GridProjector::with_transform(grid, to_grid))
    }

    fn project_impl<F>(&self, grid: &Grid, proj: GridProjector<F>) -> ProjectedMask
    where
        F: Fn(f64, f64) -> Option<(f64, f64)>,
    {
        let mut bounds = PixelBoundsAcc::default();

        let polygons = self.polygons();
        let mut polys_px = Vec::with_capacity(polygons.len());
        let mut poly_area_px = 0.0_f64;
        let mut planar = PlanarParts::new(polygons.len(), grid.lon_period_px());
        for poly in polygons {
            let targets: Vec<Vec<Pt>> = poly
                .iter()
                .map(|ring| proj.densify_target(ring, true))
                .collect();
            let shifts = targets
                .first()
                .map(|outer| proj.lon_shifts(outer))
                .unwrap_or_else(SmallShifts::zero);
            let snap = proj.has_transform();
            let project_poly = |shift: f64| -> Polygon {
                targets
                    .iter()
                    .map(|t| proj.project_to_pixels(t, shift, snap, true))
                    .collect()
            };
            let copies: Vec<(f64, Polygon)> = shifts
                .iter()
                .map(|&shift| (shift, project_poly(shift)))
                .collect();
            for ring in copies.iter().flat_map(|(_, copy)| copy) {
                bounds.include_pts(ring);
            }
            planar.add(&copies, project_poly);
            for (i, (_, copy)) in copies.into_iter().enumerate() {
                let poly = crate::even_odd::owned(copy);
                if i == 0 {
                    poly_area_px += polygon_total_area_px(std::slice::from_ref(&poly));
                }
                if !poly.as_ref().is_empty() {
                    polys_px.push(poly);
                }
            }
        }

        let mut lines_px = Vec::with_capacity(self.lines().len());
        for line in self.lines() {
            for lp in proj.project_shifted(line, false) {
                for &[c, r] in &lp {
                    bounds.include_cell_pt(c, r);
                }
                lines_px.push(lp);
            }
        }

        const POINT_EDGE_EPS: f64 = 1e-9;
        let wf = proj.width as f64;
        let hf = proj.height as f64;
        let mut pts_px = Vec::with_capacity(self.points().len());
        for &[x, y] in self.points() {
            let Some([c, r]) = proj.point_to_pixel(x, y) else {
                continue;
            };
            if c.is_finite() && r.is_finite() {
                // Match `rasterize_lines_and_points_into`'s boundary semantics: a point within
                // `POINT_EDGE_EPS` of the grid boundary lands in the edge pixel rather than
                // collapsing `projected.window()` to empty on the right/bottom grid border.
                if proj.width > 0
                    && proj.height > 0
                    && c >= -POINT_EDGE_EPS
                    && c <= wf + POINT_EDGE_EPS
                    && r >= -POINT_EDGE_EPS
                    && r <= hf + POINT_EDGE_EPS
                {
                    let bc = c.clamp(0.0, (proj.width - 1) as f64);
                    let br = r.clamp(0.0, (proj.height - 1) as f64);
                    bounds.include_padded(bc, br, 1.0);
                }
                // Points outside the accepted tolerance cover no cell: they must not widen
                // the footprint window.
                pts_px.push([c, r]);
            } else {
                proj.count_dropped();
            }
        }

        let (window, clipped_outside) = match bounds.clamped_bounds(proj.width, proj.height) {
            Some((c0, c1, r0, r1, clipped)) => (
                (c1 > c0 && r1 > r0).then(|| Window::new(c0, r0, c1 - c0, r1 - r0)),
                clipped,
            ),
            None => (None, false),
        };
        ProjectedMask {
            polys_px,
            planar,
            poly_area_px,
            lines_px,
            pts_px,
            window,
            clipped_outside,
            dropped_vertices: proj.dropped_vertices(),
            kind: self.kind(),
            grid: *grid,
            edge_index: OnceLock::new(),
        }
    }

    /// Rasterize onto `grid` with GDAL's `ALL_TOUCHED=TRUE` semantics: a pixel is `true` if the
    /// geometry covers any positive part of it, a line passes through it, or a point lies in it.
    /// Mask coordinates are taken to already be in the grid's coordinate system. Fails with
    /// [`Error::WindowTooLarge`] when the grid has more than `2^32` pixels.
    pub fn rasterize_all_touched(&self, grid: &Grid) -> Result<Vec<bool>> {
        let mask = self.touched_impl(grid, GridProjector::identity(grid), BoolCells::new)?;
        Ok(mask.cells)
    }

    /// [`Self::rasterize_all_touched`] with a mask-to-grid coordinate transform; edges are
    /// adaptively densified so curved images of straight edges are honoured.
    pub fn rasterize_all_touched_with(
        &self,
        grid: &Grid,
        to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<Vec<bool>> {
        let proj = GridProjector::with_transform(grid, to_grid);
        Ok(self.touched_impl(grid, proj, BoolCells::new)?.cells)
    }

    /// Mark the touched cells of a `w × h` grid in the mask `new_mask(w, h)` allocates.
    fn touched_impl<F, M: TouchSink>(
        &self,
        grid: &Grid,
        proj: GridProjector<F>,
        new_mask: impl FnOnce(usize, usize) -> M,
    ) -> Result<M>
    where
        F: Fn(f64, f64) -> Option<(f64, f64)>,
    {
        let (w, h) = grid.dims();
        let too_large = || Error::WindowTooLarge {
            width: w,
            height: h,
            max_cells: MAX_TOUCHED_MASK_CELLS,
        };
        let n = w.checked_mul(h).ok_or_else(too_large)?;
        if n > MAX_TOUCHED_MASK_CELLS {
            return Err(too_large());
        }
        let mut rast = TouchedRasterizer::new(
            RasterWindow::full(w, h),
            TouchedPolicy::Mask,
            new_mask(w, h),
        );

        if !self.polygons().is_empty() {
            let mut polys_px: Vec<Polygon> = Vec::with_capacity(self.polygons().len());
            let mut known_simple = Vec::with_capacity(self.polygons().len());
            for poly in self.polygons() {
                let (targets, simple): (Vec<Vec<Pt>>, Vec<bool>) = poly
                    .iter()
                    .map(|r| proj.densify_near_grid(r, true, true))
                    .unzip();
                let shifts = targets
                    .first()
                    .map(|outer| proj.lon_shifts(outer))
                    .unwrap_or_else(SmallShifts::zero);
                collect_shifted_polygon_rings(
                    &shifts,
                    targets.len(),
                    false,
                    &mut polys_px,
                    |_| {},
                    |ring_idx, shift| {
                        proj.project_to_pixels(
                            &targets[ring_idx],
                            shift,
                            proj.has_transform(),
                            true,
                        )
                        .into_iter()
                        .filter(|&[x, y]| x.is_finite() && y.is_finite())
                        .collect()
                    },
                );
                known_simple.resize(polys_px.len(), simple.iter().all(|&s| s));
            }
            rast.polygons(&polys_px, &known_simple);
        }

        for line in self.lines() {
            let (t, _) = proj.densify_near_grid(line, false, false);
            for shift in proj.lon_shifts(&t) {
                let px = proj.project_to_pixels(&t, shift, false, false);
                rast.line(&px);
            }
        }

        for &[x, y] in self.points() {
            if let Some(p) = proj.point_to_pixel(x, y) {
                rast.point(p);
            }
        }

        Ok(rast.emit)
    }

    /// [`Self::rasterize_all_touched`] packed into a 1-bit-per-pixel `Vec<u32>` (bit `i % 32` of
    /// word `i / 32` is row-major pixel `i`), with the number of touched pixels.
    pub fn rasterize_all_touched_bits(&self, grid: &Grid) -> Result<BitMask> {
        let mask = self.touched_impl(grid, GridProjector::identity(grid), BitCells::new)?;
        Ok(mask.into_bit_mask())
    }

    /// [`Self::rasterize_all_touched_with`] packed into a 1-bit-per-pixel `Vec<u32>` (bit `i % 32`
    /// of word `i / 32` is row-major pixel `i`), with the number of touched pixels.
    pub fn rasterize_all_touched_bits_with(
        &self,
        grid: &Grid,
        to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<BitMask> {
        let proj = GridProjector::with_transform(grid, to_grid);
        Ok(self
            .touched_impl(grid, proj, BitCells::new)?
            .into_bit_mask())
    }
}

/// Which cells own contacts at grid boundaries during [`traverse_segment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentBoundary {
    /// Emit only positive-length spans. Grid-aligned spans belong to their floor cell.
    PositiveLength,
    /// Also emit the floor cells of both clipped endpoints. Contacts along the outer right and
    /// bottom boundaries are assigned to the last column and row.
    FloorEndpoints,
}

// Pin each cut to its window edge before walking the cells.
fn clip_axis(
    bounds: &Range<usize>,
    (a, p): (&mut f64, &mut f64),
    (b, q): (&mut f64, &mut f64),
    intersect: impl Fn(f64) -> f64,
) -> bool {
    let (lo, hi) = (bounds.start as f64, bounds.end as f64);
    if a.max(*b) < lo || a.min(*b) > hi {
        return false;
    }
    let (min, max) = (p.min(*q), p.max(*q));
    for (v, other) in [(a, p), (b, q)] {
        if *v < lo || *v > hi {
            *v = v.clamp(lo, hi);
            *other = intersect(*v).clamp(min, max);
        }
    }
    true
}

/// Walk a pixel-space segment `from -> to` through the given `(cols, rows)` ranges in input order.
///
/// The callback receives `(col, row, entry, exit)` with absolute pixel indices and entry/exit
/// coordinates in the input pixel coordinate system. A point-only contact has `entry == exit`.
/// Empty windows, non-finite coordinates and segments outside the window emit nothing.
pub fn traverse_segment(
    (cols, rows): (Range<usize>, Range<usize>),
    mut from: [f64; 2],
    mut to: [f64; 2],
    boundary: SegmentBoundary,
    mut emit: impl FnMut(usize, usize, [f64; 2], [f64; 2]),
) {
    if cols.is_empty()
        || rows.is_empty()
        || ![from[0], from[1], to[0], to[1]]
            .into_iter()
            .all(f64::is_finite)
    {
        return;
    }
    let increasing_x = from[0] <= to[0];
    let descending = increasing_x != (from[1] <= to[1]);

    // Keep the same line equation for clipping and for grid crossings. Deriving a
    // new slope from rounded clip points can move an exact corner into a side cell.
    // Scale the axes independently by powers of two to keep the determinant finite.
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(from[0], to[0]);
    let sy = axis_scale(from[1], to[1]);
    let dx = to[0] / sx - from[0] / sx;
    let dy = to[1] / sy - from[1] / sy;
    let near = if from[0].abs().max(from[1].abs()) <= to[0].abs().max(to[1].abs()) {
        from
    } else {
        to
    };
    // Anchor at a nearby endpoint coordinate where possible, so subpixel offsets
    // survive translation on large grids. Otherwise evaluate from the grid origin.
    let origin = |p: f64, bounds: &Range<usize>| {
        if (bounds.start as f64..=bounds.end as f64).contains(&p) {
            p
        } else {
            0.0
        }
    };
    let x0 = origin(near[0], &cols) / sx;
    let y0 = origin(near[1], &rows) / sy;
    // Compensate the rounded product when testing which side of an exact corner we cross.
    let cross = |x: f64, y: f64| {
        let product = dy * x;
        dx.mul_add(y, -product) - dy.mul_add(x, -product)
    };
    let offset = cross(near[0] / sx - x0, near[1] / sy - y0);
    let y_at = |x| (y0 + dy.mul_add(x / sx - x0, offset) / dx) * sy;
    let x_at = |y| (x0 + dx.mul_add(y / sy - y0, -offset) / dy) * sx;

    let ([mut fx, mut fy], [mut tx, mut ty]) = (from, to);
    if !clip_axis(&cols, (&mut fx, &mut fy), (&mut tx, &mut ty), y_at)
        || !clip_axis(&rows, (&mut fy, &mut fx), (&mut ty, &mut tx), x_at)
    {
        return;
    }
    from = [fx, fy];
    to = [tx, ty];

    let cell = |[x, y]: [f64; 2]| {
        let (col, row) = (x as usize, y as usize);
        if boundary == SegmentBoundary::FloorEndpoints {
            (col.min(cols.end - 1), row.min(rows.end - 1))
        } else {
            (col, row)
        }
    };
    let (mut col, mut row) = cell(from);
    let (end_col, end_row) = cell(to);
    let mut entry = from;
    loop {
        // Compare the next vertical and horizontal grid crossings on the line.
        // Each step advances at least one index toward the clipped endpoint.
        let x = (col + usize::from(col < end_col)) as f64;
        let y = (row + usize::from(row < end_row)) as f64;
        let done = col == end_col && row == end_row;
        let (step_x, step_y) = if col == end_col {
            (false, !done)
        } else if row == end_row {
            (true, false)
        } else {
            let side = cross(x / sx - x0, y / sy - y0) - offset;
            let side = if descending { -side } else { side };
            (side >= 0.0, side <= 0.0)
        };
        let exit = if done || (step_x && x == to[0]) || (step_y && y == to[1]) {
            to
        } else if (step_x && x == from[0]) || (step_y && y == from[1]) {
            from
        } else if step_x && step_y {
            [x, y]
        } else if step_x {
            [x, y_at(x)]
        } else {
            [x_at(y), y]
        };
        let owns_contact = match boundary {
            SegmentBoundary::PositiveLength => false,
            SegmentBoundary::FloorEndpoints => true,
        };
        if (entry != exit || owns_contact) && cols.contains(&col) && rows.contains(&row) {
            emit(col, row, entry, exit);
        }
        if done {
            break;
        }
        if step_x {
            col = if col < end_col { col + 1 } else { col - 1 };
        }
        if step_y {
            row = if row < end_row { row + 1 } else { row - 1 };
        }
        entry = exit;
    }
}

#[cfg(test)]
mod tests;
