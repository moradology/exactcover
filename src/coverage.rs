//! Exact analytical (`exactextract`-style) sub-pixel coverage rasterizer,
//! ellipsoidal area models, and geodesic ring densification.

use std::cell::RefCell;
use std::ops::Range;

use crate::affine::Affine2D;
use crate::error::Error;
use crate::geodesic::{WGS84_A, WGS84_E2, geodesic_inverse};
use crate::polygon::PolygonMask;

/// WGS84 semi-minor axis squared (m²).
const WGS84_B2: f64 = WGS84_A * WGS84_A * (1.0 - WGS84_E2);
/// Reusable thread-local scratch buffers so repeated zonal statistics calls avoid re-allocating.
struct ZonalScratch {
    area: Vec<f64>,
    run_delta: Vec<f64>,
    t_breaks: Vec<f64>,
}

impl ZonalScratch {
    fn new() -> Self {
        Self {
            area: Vec::new(),
            run_delta: Vec::new(),
            t_breaks: Vec::with_capacity(64),
        }
    }
}

thread_local! {
    static ZONAL_SCRATCH: RefCell<ZonalScratch> = RefCell::new(ZonalScratch::new());
}

/// WGS84 authalic zone integral `q(phi)` where `phi` is geodetic latitude in radians.
/// The ellipsoidal surface area between longitudes `[lam0, lam1]` and latitudes `[phi0, phi1]` is:
/// `A = (b^2 / 2) * |lam1 - lam0| * |q(phi1) - q(phi0)|`.
#[inline]
pub fn wgs84_authalic_q(phi_rad: f64) -> f64 {
    let e = WGS84_E2.sqrt();
    let s = phi_rad.sin();
    let es = e * s;
    s / (1.0 - es * es) + es.atanh() / e
}

/// Exact WGS84 ellipsoidal area (m²) of a geographic cell `[lon0, lon1] × [lat0, lat1]` in degrees.
#[inline]
pub fn wgs84_geographic_cell_area_m2(
    lon0_deg: f64,
    lon1_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
) -> f64 {
    let dlam = (lon1_deg - lon0_deg).abs().to_radians();
    let phi0 = lat0_deg.clamp(-90.0, 90.0).to_radians();
    let phi1 = lat1_deg.clamp(-90.0, 90.0).to_radians();
    0.5 * WGS84_B2 * dlam * (wgs84_authalic_q(phi1) - wgs84_authalic_q(phi0)).abs()
}

/// Minimum per-pixel weight to accumulate into weighted sums (`count`, `sum`, `area`, `mean`).
pub const COV_EPS: f64 = 1e-12;

/// Minimum per-pixel weight for pixel-set statistics (`valid_pixels`, `masked_pixels`,
/// `valid_percent`, `min`, `max`, `unique`, `majority`, `minority`, categorical keys) so
/// `1e-9..1e-8 px²` CRS round-trip residue on aligned boundaries never admits neighbor pixels.
pub const PIXEL_SET_EPS: f64 = 1e-6;

/// Dominant geometry dimension of a zone, which selects the zonal weighting scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZonalGeomKind {
    /// Areal zone: pixels weighted by fractional coverage.
    Polygon,
    /// Linear zone: pixels weighted by clipped line length.
    Line,
    /// Point zone: each containing pixel weighted by point count.
    Point,
}

/// Local WGS84 meridional radius `R_M`, prime-vertical radius `R_N`, and `|cos(phi)|` at `lat_deg`.
#[inline]
pub fn wgs84_radii_and_cos(lat_deg: f64) -> (f64, f64, f64) {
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
/// WGS84 inverse-geodesic distance in metres between two `(lon, lat)` degree coordinates.
///
/// Returns [`Error::InvalidGeometry`] when any endpoint coordinate or resulting length is
/// non-finite, or a latitude lies outside `[-90, 90]`.
#[inline]
pub fn wgs84_lonlat_segment_length_m(lo0: f64, la0: f64, lo1: f64, la1: f64) -> Result<f64, Error> {
    if !(lo0.is_finite() && la0.is_finite() && lo1.is_finite() && la1.is_finite()) {
        return Err(Error::InvalidGeometry(
            "non-finite cell-edge coordinate while measuring physical line length".into(),
        ));
    }
    if la0.abs() > 90.0 || la1.abs() > 90.0 {
        return Err(Error::InvalidGeometry("latitude outside [-90, 90]".into()));
    }
    let len = geodesic_inverse(lo0, la0, lo1, la1).distance_m;
    if !len.is_finite() {
        return Err(Error::InvalidGeometry(
            "non-finite physical line segment length".into(),
        ));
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
    let wrap_dlon = |d: f64| -> f64 {
        if d > 180.0 {
            d - 360.0
        } else if d < -180.0 {
            d + 360.0
        } else {
            d
        }
    };
    let inv_2eps = 0.5 / EPS;
    let dlo_dc = wrap_dlon(lop - lom).to_radians() * inv_2eps;
    let dla_dc = (lap - lam).to_radians() * inv_2eps;
    let dlo_dr = wrap_dlon(los - lon).to_radians() * inv_2eps;
    let dla_dr = (las - lan).to_radians() * inv_2eps;
    let det = (dlo_dc * dla_dr - dlo_dr * dla_dc).abs();
    let (rm, rn, cos_phi) = wgs84_radii_and_cos(lac);
    det * rm * rn * cos_phi
}

/// Ellipsoidal pixel ground-area model over a native pixel window `[c0..c0+win_w) × [r0..r0+win_h)`.
#[derive(Debug, Clone)]
pub enum PixelAreaModel {
    /// Constant area per pixel (variation `< 1e-6` across the window, e.g. small UTM polygon).
    /// Allows skipping per-pixel area weighting in mean/std/quantiles (zero overhead).
    Constant(f64),
    /// Per-row exact area (m²) for Geographic and Web Mercator rasters (`O(win_h)`).
    PerRow(Vec<f64>),
    /// Separable `col_widths[dx] * row_factors[dy]` exact area (m²) for non-uniform 1D geographic grids (`O(win_w + win_h)`).
    Separable {
        /// Per-column width factor, `win_w` long.
        col_widths: Vec<f64>,
        /// Per-row factor, `win_h` long.
        row_factors: Vec<f64>,
    },
    /// Per-cell exact WGS84 ellipsoidal quad area (m²) for curvilinear / general non-affine grids.
    PerCell {
        /// Row-major per-cell area (m²), `win_w * win_h` long.
        vals: Vec<f64>,
        /// Window width in cells (row stride of `vals`).
        win_w: usize,
    },
    /// Ground area of the clipped polygon in each cell, already integrated over its coverage.
    Covered {
        /// Row-major covered ground area (m²) per cell, `win_w * win_h` long.
        vals: Vec<f64>,
        /// Window width in cells (row stride of `vals`).
        win_w: usize,
    },
    /// Coarse `N × N` bilinearly interpolated lattice for large projected polygons.
    Lattice {
        /// Lattice nodes along x.
        nx: usize,
        /// Lattice nodes along y.
        ny: usize,
        /// Row-major lattice node areas (m²), `nx * ny` long.
        vals: Vec<f64>,
        /// Window width in cells the lattice spans.
        win_w: usize,
        /// Window height in cells the lattice spans.
        win_h: usize,
    },
}

impl PixelAreaModel {
    /// Exact closed-form model for an axis-aligned WGS84 **geographic** (degrees) grid:
    /// per-row authalic band areas. Rotated grids fall back to [`Self::from_mapping`] with an
    /// identity mapping.
    pub fn geographic(p2c: &Affine2D, c0: usize, r0: usize, win_w: usize, win_h: usize) -> Self {
        if win_w == 0 || win_h == 0 {
            return Self::Constant(0.0);
        }
        if p2c.is_axis_aligned() {
            return Self::axis_aligned(p2c, c0, r0, win_w, win_h, |x| x, |y| y);
        }
        Self::from_mapping(p2c, c0, r0, win_w, win_h, |x, y| (x, y))
    }

    /// Exact per-row model for an axis-aligned grid whose x coordinate maps to longitude and y
    /// coordinate to latitude independently (e.g. geographic degrees or spherical Web Mercator).
    ///
    /// `x_to_lon` and `y_to_lat` convert grid coordinates to degrees; each pixel row is the exact
    /// authalic band between its two latitudes, and the column width is measured at column `c0`.
    pub fn axis_aligned(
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
        let (x0, _) = p2c.forward(c0 as f64, r0 as f64);
        let (x1, _) = p2c.forward((c0 + 1) as f64, r0 as f64);
        let dlon = (x_to_lon(x1) - x_to_lon(x0)).abs();
        Self::build_per_row(win_h, |dy| {
            let r = (r0 + dy) as f64;
            let (_, y0) = p2c.forward(c0 as f64, r);
            let (_, y1) = p2c.forward(c0 as f64, r + 1.0);
            wgs84_geographic_cell_area_m2(0.0, dlon, y_to_lat(y0), y_to_lat(y1))
        })
    }

    /// Constant per-pixel area for grids in an ellipsoidal **equal-area** projection (Albers,
    /// LAEA, cylindrical equal-area, ...): `|det(p2c)| * linear_unit_m²`.
    pub fn equal_area(p2c: &Affine2D, linear_unit_m: f64) -> Self {
        let det = (p2c.a * p2c.e - p2c.b * p2c.d).abs();
        Self::Constant(det * linear_unit_m * linear_unit_m)
    }

    /// General model for any projected / rotated grid: evaluates the exact WGS84 Jacobian on a
    /// 5×5 lattice of in-window pixel centres. `crs_to_lonlat` maps grid coordinates to
    /// `(lon, lat)` degrees.
    pub fn from_mapping(
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
        crs_to_lonlat: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        if win_w == 0 || win_h == 0 {
            return Self::Constant(0.0);
        }
        let nx = if win_w <= 1 { 1 } else { 5 };
        let ny = if win_h <= 1 { 1 } else { 5 };
        let mut vals = Vec::with_capacity(nx * ny);
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        let mut sum_a = 0.0_f64;
        let mut valid_nodes = 0usize;
        for iy in 0..ny {
            let fy = if ny == 1 {
                0.0
            } else {
                iy as f64 / (ny - 1) as f64
            };
            let row = r0 as f64 + fy * ((win_h - 1) as f64);
            for ix in 0..nx {
                let fx = if nx == 1 {
                    0.0
                } else {
                    ix as f64 / (nx - 1) as f64
                };
                let col = c0 as f64 + fx * ((win_w - 1) as f64);
                let a = wgs84_projected_pixel_area_m2(&crs_to_lonlat, p2c, col, row);
                if a > 0.0 {
                    min_a = min_a.min(a);
                    max_a = max_a.max(a);
                    sum_a += a;
                    valid_nodes += 1;
                }
                vals.push(a);
            }
        }
        if valid_nodes == 0 {
            return Self::Constant(0.0);
        }
        let mean_a = sum_a / (valid_nodes as f64);
        for v in &mut vals {
            if *v <= 0.0 {
                *v = mean_a;
            }
        }
        if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
            return Self::Constant(mean_a);
        }
        Self::Lattice {
            nx,
            ny,
            vals,
            win_w,
            win_h,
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

    /// Whether every pixel in the window has the same area ([`PixelAreaModel::Constant`]).
    #[inline(always)]
    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Physical polygon area, using the prepared boundary integral when available.
    #[inline]
    pub fn covered_area_at(&self, dx: usize, dy: usize, coverage: f64) -> f64 {
        let area = self.area_at(dx, dy);
        if matches!(self, Self::Covered { .. }) {
            area
        } else {
            coverage * area
        }
    }

    /// Area represented at this cell (m²). For a prepared polygon this is its covered area.
    #[inline(always)]
    pub fn area_at(&self, dx: usize, dy: usize) -> f64 {
        match self {
            Self::Constant(a) => *a,
            Self::PerRow(rows) => rows[dy],
            Self::Separable {
                col_widths,
                row_factors,
            } => col_widths[dx] * row_factors[dy],
            Self::PerCell { vals, win_w } | Self::Covered { vals, win_w } => vals[dy * win_w + dx],
            Self::Lattice {
                nx,
                ny,
                vals,
                win_w,
                win_h,
            } => {
                let fx = if *nx <= 1 || *win_w <= 1 {
                    0.0
                } else {
                    (dx as f64 / ((*win_w - 1) as f64)).clamp(0.0, 1.0) * ((*nx - 1) as f64)
                };
                let fy = if *ny <= 1 || *win_h <= 1 {
                    0.0
                } else {
                    (dy as f64 / ((*win_h - 1) as f64)).clamp(0.0, 1.0) * ((*ny - 1) as f64)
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
        }
    }
}

pub(crate) fn ring_lon_shifts_tol(ring: &[(f64, f64)], x_span: (f64, f64), eps: f64) -> Vec<f64> {
    if ring.is_empty() {
        return vec![0.0];
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    let (mut r_lo, mut r_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(lon, _) in ring {
        if lon.is_finite() {
            r_lo = r_lo.min(lon);
            r_hi = r_hi.max(lon);
        }
    }
    if !r_lo.is_finite() {
        return vec![0.0];
    }
    let mut shifts = Vec::with_capacity(2);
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

/// Compute uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a whole ring so that
/// every overlapping shift intersects a geographic raster's native `[x_lo, x_hi]` longitude span
/// without tearing or inverting rings that cross `0°` or `±180°`.
pub fn ring_lon_shifts(ring: &[(f64, f64)], x_span: (f64, f64)) -> Vec<f64> {
    ring_lon_shifts_tol(ring, x_span, 0.0)
}
/// Compute uniform `360°` longitude shifts for a whole ring against a geographic grid's native
/// longitude span (`[0.0]` when the grid is not geographic).
pub fn geo_ring_lon_shifts(ring: &[(f64, f64)], grid: &GridDesc, is_geo_dataset: bool) -> Vec<f64> {
    if !is_geo_dataset {
        return vec![0.0];
    }
    ring_lon_shifts(
        ring,
        affine_lon_span(
            &grid.pixel_to_crs,
            grid.width as usize,
            grid.height as usize,
        ),
    )
}

/// Shift a single point's longitude by `±360°` if needed to land inside `[x_lo, x_hi]`.
pub(crate) fn point_lon_shift(lon: f64, x_span: (f64, f64)) -> f64 {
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

/// Shift a single point's longitude by `±360°` if needed to land inside a geographic raster's
/// native `[x_lo, x_hi]` span.
pub fn geo_point_lon_shift(lon: f64, grid: &GridDesc, is_geo_dataset: bool) -> f64 {
    if !is_geo_dataset {
        return lon;
    }
    point_lon_shift(
        lon,
        affine_lon_span(
            &grid.pixel_to_crs,
            grid.width as usize,
            grid.height as usize,
        ),
    )
}

/// Visit vertices and optional intermediate samples of a WGS84 path with at least two points.
/// Set `close_ring` for an open ring to sample its closing edge without repeating the first vertex.
pub fn visit_densified_lonlat(
    ring: &[(f64, f64)],
    densify_lonlat: bool,
    total_vertices_hint: usize,
    close_ring: bool,
    mut visit: impl FnMut(f64, f64),
) {
    if ring.len() < 2 {
        return;
    }
    if !densify_lonlat {
        for &(lo, la) in ring {
            visit(lo, la);
        }
        return;
    }
    let max_step_deg = if total_vertices_hint > 2048 {
        0.1
    } else {
        0.01
    };
    for i in 0..ring.len() {
        let (x0, y0) = ring[i];
        visit(x0, y0);
        if i + 1 < ring.len() || close_ring {
            let (x1, y1) = ring[(i + 1) % ring.len()];
            let dist = (x1 - x0).hypot(y1 - y0);
            if dist > max_step_deg {
                let segs = ((dist / max_step_deg).ceil() as usize).clamp(1, 64);
                for k in 1..segs {
                    let t = k as f64 / segs as f64;
                    visit(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
                }
            }
        }
    }
}

/// Densify a ring in WGS84 `(lon, lat)` degrees (when `densify_lonlat` is `true`) and project
/// each vertex to pixel coordinates with `project_lonlat`, snapping near-integer grid coordinates
/// via [`snap_near_int`].
///
/// Tolerance: `0.01°` (~1.1 km) for normal polygons (`<= 2048` vertices), relaxed to `0.1°` for
/// high-vertex polygons (`> 2048` vertices), capped at 64 subdivisions per edge.
/// Vertices where `project_lonlat` returns `None` are emitted as `(f64::NAN, f64::NAN)`.
pub fn densify_ring_lonlat_with(
    ring: &[(f64, f64)],
    densify_lonlat: bool,
    total_vertices_hint: usize,
    project_lonlat: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    if ring.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ring.len());
    visit_densified_lonlat(
        ring,
        densify_lonlat,
        total_vertices_hint,
        false,
        |lon, lat| {
            let (col, row) = project_lonlat(lon, lat).unwrap_or((f64::NAN, f64::NAN));
            // Snap vertices within 1e-6 px of an integer grid line onto it before clipping so
            // CRS round-trip noise (e.g. UTM -> WGS84 -> UTM ~1e-9 px) never bleeds into neighbors.
            out.push((snap_near_int(col), snap_near_int(row)));
        },
    );
    out
}

/// Bounding box of the finite points, in `[min_x, min_y, max_x, max_y]` order.
pub fn finite_points_bounds<'a>(
    points: impl IntoIterator<Item = &'a (f64, f64)>,
) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    for &(x, y) in points {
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

/// Signed planar shoelace area, implicitly closing the ring. Counterclockwise rings are positive.
#[inline]
pub fn ring_signed_area(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let (ox, oy) = ring[0];
    0.5 * ring[1..]
        .windows(2)
        .map(|edge| {
            let (ax, ay) = edge[0];
            let (bx, by) = edge[1];
            (ax - ox) * (by - oy) - (bx - ox) * (ay - oy)
        })
        .sum::<f64>()
}

#[derive(Clone, Copy)]
struct EdgeGridWindow {
    c0: i64,
    r0: i64,
    win_w: usize,
    win_h: usize,
}

/// Traverse one directed edge `(x0, y0) -> (x1, y1)` across the pixel grid `[c0..c1) × [r0..r1)`
/// and accumulate exact Green's-theorem per-cell area and scanline run deltas.
fn accumulate_edge_exact(
    (x0, y0): (f64, f64),
    (x1, y1): (f64, f64),
    window: EdgeGridWindow,
    scratch: &mut ZonalScratch,
) {
    let EdgeGridWindow {
        c0,
        r0,
        win_w,
        win_h,
    } = window;
    let ZonalScratch {
        area,
        run_delta,
        t_breaks,
    } = scratch;
    let dy_total = y1 - y0;
    if dy_total == 0.0 || !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let r1 = r0 + win_h as i64;
    let c1 = c0 + win_w as i64;

    // Quick vertical reject if edge is completely outside [r0, r1].
    let y_min = y0.min(y1);
    let y_max = y0.max(y1);
    if y_max <= r0 as f64 || y_min >= r1 as f64 {
        return;
    }

    // Clip segment to y ∈ [r0, r1].
    let mut t_start = 0.0_f64;
    let mut t_end = 1.0_f64;
    if dy_total > 0.0 {
        if y0 < r0 as f64 {
            t_start = t_start.max((r0 as f64 - y0) / dy_total);
        }
        if y1 > r1 as f64 {
            t_end = t_end.min((r1 as f64 - y0) / dy_total);
        }
    } else {
        if y0 > r1 as f64 {
            t_start = t_start.max((r1 as f64 - y0) / dy_total);
        }
        if y1 < r0 as f64 {
            t_end = t_end.min((r0 as f64 - y0) / dy_total);
        }
    }
    if t_end <= t_start {
        return;
    }

    let dx_total = x1 - x0;
    let sx0 = x0 + t_start * dx_total;
    let sy0 = y0 + t_start * dy_total;
    let sx1 = x0 + t_end * dx_total;
    let sy1 = y0 + t_end * dy_total;

    t_breaks.clear();
    t_breaks.push(t_start);
    t_breaks.push(t_end);

    // Collect all horizontal grid-line crossings y = k strictly inside (t_start, t_end).
    let ry_lo = sy0.min(sy1).ceil() as i64;
    let ry_hi = sy0.max(sy1).floor() as i64;
    for ry in ry_lo.max(r0)..=ry_hi.min(r1) {
        let t = (ry as f64 - y0) / dy_total;
        if t > t_start && t < t_end {
            t_breaks.push(t);
        }
    }

    // Collect all vertical grid-line crossings x = k strictly inside (t_start, t_end) and within [c0, c1].
    if dx_total != 0.0 {
        let cx_lo = sx0.min(sx1).ceil() as i64;
        let cx_hi = sx0.max(sx1).floor() as i64;
        for cx in cx_lo.max(c0)..=cx_hi.min(c1) {
            let t = (cx as f64 - x0) / dx_total;
            if t > t_start && t < t_end {
                t_breaks.push(t);
            }
        }
    }

    t_breaks.sort_unstable_by(|a, b| a.total_cmp(b));

    let stride_delta = win_w + 1;
    for k in 0..t_breaks.len() - 1 {
        let ta = t_breaks[k];
        let tb = t_breaks[k + 1];
        if tb <= ta {
            continue;
        }
        let ax = x0 + ta * dx_total;
        let ay = y0 + ta * dy_total;
        let bx = x0 + tb * dx_total;
        let by = y0 + tb * dy_total;
        let seg_dy = by - ay;
        if seg_dy == 0.0 {
            continue;
        }
        let r = containing_cell(ay, by);
        if r < r0 || r >= r1 {
            continue;
        }
        let row_idx = (r - r0) as usize;
        let mid_x = 0.5 * (ax + bx);
        let c = containing_cell(ax, bx);
        if c < c0 {
            // Segment lies strictly to the left of the window: contributes -seg_dy to every cell in this row.
            run_delta[row_idx * stride_delta] += -seg_dy;
        } else if c < c1 {
            let col_idx = (c - c0) as usize;
            area[row_idx * win_w + col_idx] += (mid_x - (c as f64 + 1.0)) * seg_dy;
            run_delta[row_idx * stride_delta + col_idx + 1] += -seg_dy;
        }
        // If c >= c1, segment lies strictly to the right of the window: zero contribution to [c0, c1).
    }
}

/// Index of the unit cell containing the segment between coordinates `a` and `b` (both within
/// one cell). The midpoint can round onto a neighbouring integer at large magnitudes (e.g.
/// `2^52 + 0.5`), so the result is clamped to the cells the endpoints actually span.
fn containing_cell(a: f64, b: f64) -> i64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let min_cell = lo.floor() as i64;
    let max_cell = ((hi.ceil() as i64) - 1).max(min_cell);
    ((0.5 * (lo + hi)).floor() as i64).clamp(min_cell, max_cell)
}

/// Default cap on the number of cells in one [`try_rasterize_exact_coverage`] window
/// (`8192 × 8192`).
///
/// Polygon coverage needs three `f64` planes per window (the output plus two scratch planes), so
/// this bounds the transient allocation at roughly 1.5 GiB. Larger areas should be processed as
/// stitched subwindows, which produce bit-identical results.
pub const MAX_COVERAGE_WINDOW_CELLS: usize = 1 << 26;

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
) -> Result<usize, Error> {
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
        return Err(Error::BadRequest(format!(
            "coverage window origin ({c0}, {r0}) + extent ({win_w}, {win_h}) exceeds 2^53"
        )));
    }
    Ok(n_px)
}

/// Rasterize exact analytical coverage fractions `∈ [0.0, 1.0]` for a collection of polygons
/// (each polygon = `[outer_ring, hole1, ...]`, coordinates in native pixel space), optional
/// polylines (weighted by clipped segment length per cell, clamped to `1.0`), and optional
/// points (weight `1.0` at the containing pixel) over window `[c0..c0+win_w) × [r0..r0+win_h)`.
///
/// This is the infallible legacy entry point. It applies the same window validation as
/// [`try_rasterize_exact_coverage`] (default cap [`MAX_COVERAGE_WINDOW_CELLS`]) and returns an
/// **empty** vector, without allocating, when the window is rejected. Prefer
/// [`try_rasterize_exact_coverage`] to observe the error.
///
/// # Coverage semantics
///
/// * Cell coverage is exact: no small-value cutoff is applied, so a polygon of area
///   `2⁻⁴⁰ px²` yields `≈ 9.09e-13` in its cell. Consumers that want to ignore floating-point
///   residue should threshold themselves (see [`COV_EPS`] / [`PIXEL_SET_EPS`]).
/// * Holes subtract from their own polygon's outer ring.
/// * Separate polygons in `polygons_px` are combined by **capped addition**: each polygon's
///   per-cell coverage is clamped to `[0, 1]`, then added to the running cell value, which is
///   clamped to `1.0`. For non-overlapping parts (any OGC-valid `MultiPolygon`) this equals the
///   exact union. For overlapping parts it over-counts the overlap up to the `1.0` cap: two
///   identical quarter-cell polygons give `0.5`, not `0.25`. Dissolve overlapping inputs first
///   if true union coverage is needed.
pub fn rasterize_exact_coverage(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Vec<f64> {
    try_rasterize_exact_coverage(polygons_px, lines_px, points_px, c0, r0, win_w, win_h)
        .unwrap_or_default()
}

/// Fallible [`rasterize_exact_coverage`] with the default [`MAX_COVERAGE_WINDOW_CELLS`] cap.
///
/// Returns [`Error::WindowTooLarge`] when `win_w × win_h` overflows or exceeds the cap, and
/// [`Error::BadRequest`] when the window origin plus extent exceeds `2^53` on either axis. Both
/// checks happen before any allocation.
pub fn try_rasterize_exact_coverage(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Result<Vec<f64>, Error> {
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
pub fn try_rasterize_exact_coverage_with_limit(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    max_cells: usize,
) -> Result<Vec<f64>, Error> {
    let n_px = checked_window_cells(c0, r0, win_w, win_h, max_cells)?;
    let mut cov = vec![0.0_f64; n_px];
    if n_px == 0 {
        return Ok(cov);
    }
    rasterize_polygons_into(polygons_px, c0, r0, win_w, win_h, &mut cov);
    rasterize_lines_and_points_into(
        lines_px,
        points_px,
        !polygons_px.is_empty(),
        c0,
        r0,
        win_w,
        win_h,
        &mut cov,
    );
    Ok(cov)
}

/// Whether `poly` has at least one ring that can contribute coverage.
fn polygon_has_area(poly: &[Vec<(f64, f64)>]) -> bool {
    poly.iter().any(|ring| ring.len() >= 3)
}

/// Fold one row of `run_delta` prefix sums plus boundary-cell area into `cov_row`, using capped
/// addition. Shared by the serial and threaded scans so both produce identical results.
#[inline]
fn scan_coverage_row(delta_row: &[f64], area_row: &[f64], cov_row: &mut [f64]) {
    let mut prefix = 0.0_f64;
    for ((cov, &delta), &area) in cov_row.iter_mut().zip(delta_row).zip(area_row) {
        prefix += delta;
        let v = (prefix + area).clamp(0.0, 1.0);
        if v > 0.0 {
            *cov = (*cov + v).min(1.0);
        }
    }
}

/// Minimum window size (cells) for the multi-threaded scanline pass.
const THREADED_SCAN_MIN_CELLS: usize = 65_536;
/// Minimum window height (rows) for the multi-threaded scanline pass.
const THREADED_SCAN_MIN_ROWS: usize = 16;

/// Accumulate exact polygon coverage into `cov` (length `win_w * win_h`, already validated).
fn rasterize_polygons_into(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
) {
    // Skip the two scratch planes entirely when no polygon can contribute coverage.
    if !polygons_px.iter().any(|poly| polygon_has_area(poly)) {
        return;
    }
    let n_px = cov.len();
    let c0_i = c0 as i64;
    let r0_i = r0 as i64;
    let stride_delta = win_w + 1;
    let n_delta = win_h * stride_delta;

    ZONAL_SCRATCH.with(|cell| {
        let mut st = cell.borrow_mut();
        st.area.resize(n_px, 0.0);
        st.run_delta.resize(n_delta, 0.0);

        for poly in polygons_px {
            if !polygon_has_area(poly) {
                continue;
            }
            st.area[..n_px].fill(0.0);
            st.run_delta[..n_delta].fill(0.0);

            for (ring_idx, ring) in poly.iter().enumerate() {
                if ring.len() < 3 {
                    continue;
                }
                // Filter out non-finite projected vertices (e.g. poles/far-antimeridian vertices
                // outside a projected CRS domain) so the ring remains closed instead of leaking
                // unmatched `run_delta` across scanlines. Zero-alloc on the all-finite hot path.
                let finite_ring: Vec<(f64, f64)>;
                let eff_ring: &[(f64, f64)] =
                    if ring.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
                        ring
                    } else {
                        finite_ring = ring
                            .iter()
                            .copied()
                            .filter(|&(x, y)| x.is_finite() && y.is_finite())
                            .collect();
                        if finite_ring.len() < 3 {
                            continue;
                        }
                        &finite_ring
                    };
                let sa = ring_signed_area(eff_ring);
                if !sa.is_finite() || sa == 0.0 {
                    continue;
                }
                // Outer ring (ring_idx == 0) must be positively oriented (CCW: sa > 0);
                // Holes (ring_idx > 0) must be negatively oriented (CW: sa < 0) so they subtract.
                let need_reverse = if ring_idx == 0 { sa < 0.0 } else { sa > 0.0 };
                let n = eff_ring.len();
                let window = EdgeGridWindow {
                    c0: c0_i,
                    r0: r0_i,
                    win_w,
                    win_h,
                };
                if need_reverse {
                    for i in 0..n {
                        accumulate_edge_exact(eff_ring[(i + 1) % n], eff_ring[i], window, &mut st);
                    }
                } else {
                    for i in 0..n {
                        accumulate_edge_exact(eff_ring[i], eff_ring[(i + 1) % n], window, &mut st);
                    }
                }
            }

            // Single linear scanline pass per row: combine prefix run with boundary cell area.
            let area_slice = &st.area[..n_px];
            let delta_slice = &st.run_delta[..n_delta];
            let scan_rows = |row_start: usize, cov_rows: &mut [f64]| {
                for (r, cov_row) in cov_rows.chunks_exact_mut(win_w).enumerate() {
                    let row = row_start + r;
                    scan_coverage_row(
                        &delta_slice[row * stride_delta..row * stride_delta + win_w],
                        &area_slice[row * win_w..(row + 1) * win_w],
                        cov_row,
                    );
                }
            };
            let threaded = cfg!(not(target_arch = "wasm32"))
                && n_px >= THREADED_SCAN_MIN_CELLS
                && win_h >= THREADED_SCAN_MIN_ROWS;
            if threaded {
                let threads = std::thread::available_parallelism()
                    .map(|p| p.get().clamp(2, 8))
                    .unwrap_or(4);
                let rows_per = win_h.div_ceil(threads);
                std::thread::scope(|s| {
                    for (ci, cov_chunk) in cov.chunks_mut(rows_per * win_w).enumerate() {
                        s.spawn(move || scan_rows(ci * rows_per, cov_chunk));
                    }
                });
            } else {
                scan_rows(0, cov);
            }
        }

        // Shrink oversized thread-local scratch buffers so blocking pool threads never retain
        // hundreds of MiB after a large 4096×4096 polygon request.
        const MAX_RETAINED_ELEMS: usize = 512 * 512;
        if st.area.capacity() > MAX_RETAINED_ELEMS {
            st.area = Vec::new();
        }
        if st.run_delta.capacity() > MAX_RETAINED_ELEMS {
            st.run_delta = Vec::new();
        }
        if st.t_breaks.capacity() > 4096 {
            st.t_breaks = Vec::new();
        }
    });
}

/// Visit exact polygon coverage over `[c0..c0+win_w) × [r0..r0+win_h)` in row-major tiles of at
/// most `max_tile_cells` cells, so arbitrarily large (already-validated) output windows can be
/// burned without one huge coverage plane. `visit(tc0, tr0, tw, th, cov)` receives each tile's
/// origin, size and coverage. Results are identical to a single whole-window rasterization.
pub(crate) fn for_each_polygon_coverage_tile(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
    max_tile_cells: usize,
    mut visit: impl FnMut(usize, usize, usize, usize, &[f64]),
) -> Result<(), Error> {
    if win_w == 0 || win_h == 0 || !polygons_px.iter().any(|p| polygon_has_area(p)) {
        return Ok(());
    }
    let max_tile_cells = max_tile_cells.max(1);
    let cols = win_w.min(max_tile_cells);
    let rows = (max_tile_cells / cols).clamp(1, win_h);
    for ty in (0..win_h).step_by(rows) {
        for tx in (0..win_w).step_by(cols) {
            let (tw, th) = (cols.min(win_w - tx), rows.min(win_h - ty));
            let cov = try_rasterize_exact_coverage_with_limit(
                polygons_px,
                &[],
                &[],
                c0 + tx,
                r0 + ty,
                tw,
                th,
                max_tile_cells,
            )?;
            visit(c0 + tx, r0 + ty, tw, th, &cov);
        }
    }
    Ok(())
}

/// Rasterize pixel-space polylines and points into an existing `cov` buffer over
/// `[c0..c0+win_w) × [r0..r0+win_h)`.
///
/// `has_polygons` controls mixed-geometry accumulation semantics: pure lines accumulate
/// unconstrained pixel-unit length and pure points accumulate counts, whereas when polygons are
/// present line coverage is capped at `1.0` and points set their pixel to `1.0`.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_lines_and_points_into(
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    has_polygons: bool,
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
        let length = (b.0 - a.0).hypot(b.1 - a.1);
        cov[idx] += length;
        if has_polygons {
            cov[idx] = cov[idx].min(1.0);
        }
    });

    // Point / MultiPoint: weight 1.0 per point at its containing pixel.
    // A point lying directly on the right (`px == c0 + win_w`) or bottom (`py == r0 + win_h`)
    // boundary of its own bounding window (e.g. MultiPoint extrema on a `max_size`-capped grid)
    // belongs to the last column/row of the window rather than being dropped.
    let c_min_f = c0_i as f64;
    let r_min_f = r0_i as f64;
    let c_max_f = (c0_i + win_w as i64) as f64;
    let r_max_f = (r0_i + win_h as i64) as f64;
    const EDGE_EPS: f64 = 1e-9;
    for &(px, py) in points_px {
        if px.is_finite() && py.is_finite() {
            if px < c_min_f - EDGE_EPS
                || px > c_max_f + EDGE_EPS
                || py < r_min_f - EDGE_EPS
                || py > r_max_f + EDGE_EPS
            {
                continue;
            }
            let c = (px.floor() as i64).clamp(c0_i, c0_i + win_w as i64 - 1);
            let r = (py.floor() as i64).clamp(r0_i, r0_i + win_h as i64 - 1);
            let idx = (r - r0_i) as usize * win_w + (c - c0_i) as usize;
            if !has_polygons && lines_px.is_empty() {
                cov[idx] += 1.0;
            } else {
                cov[idx] = 1.0;
            }
        }
    }
}

/// Visit the positive-length spans of a polyline with their window-local cell indices.
fn for_each_clipped_line_cell_segment(
    lines_px: &[Vec<(f64, f64)>],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    mut visit: impl FnMut(usize, (f64, f64), (f64, f64)),
) {
    for line in lines_px {
        for seg in line.windows(2) {
            visit_segment_cells(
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
/// [`Error::WindowTooLarge`] / [`Error::BadRequest`] (before allocating) for a window that
/// [`try_rasterize_exact_coverage`] would reject.
pub fn rasterize_line_geodesic_lengths_m_with<F>(
    lines_px: &[Vec<(f64, f64)>],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    mut pixel_to_lonlat: F,
) -> Result<Vec<f64>, Error>
where
    F: FnMut(f64, f64) -> (f64, f64),
{
    let n_px = checked_window_cells(c0, r0, win_w, win_h, MAX_COVERAGE_WINDOW_CELLS)?;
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
        |idx, (ax, ay), (bx, by)| {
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

/// Compute per-cell WGS84 geodesic segment lengths (metres) for `LineString` / `MultiLineString`
/// features over `[c0..c0+win_w) × [r0..r0+win_h)` on an affine grid. `crs_to_lonlat` maps grid
/// coordinates to `(lon, lat)` degrees (identity for a WGS84 geographic grid).
///
/// Returns [`Error::InvalidGeometry`] if any clipped cell-edge endpoint maps to a non-finite
/// `(lon, lat)` coordinate or produces a non-finite segment length.
pub fn rasterize_line_geodesic_lengths_m(
    lines_px: &[Vec<(f64, f64)>],
    p2c: &Affine2D,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    crs_to_lonlat: impl Fn(f64, f64) -> (f64, f64),
) -> Result<Vec<f64>, Error> {
    rasterize_line_geodesic_lengths_m_with(lines_px, c0, r0, win_w, win_h, |px, py| {
        let (sx, sy) = p2c.forward(px, py);
        crs_to_lonlat(sx, sy)
    })
}

/// Exact shoelace area (in squared native IFD pixels) of a single polygon ring.
pub fn ring_area_px(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let finite: Vec<(f64, f64)>;
    let eff: &[(f64, f64)] = if ring.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
        ring
    } else {
        finite = ring
            .iter()
            .copied()
            .filter(|&(x, y)| x.is_finite() && y.is_finite())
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
fn sum_union_coverage(polys: &[Vec<Vec<(f64, f64)>>], width: usize, height: usize) -> f64 {
    const MAX_CELLS: usize = 32 * 1024;
    let cols = width.clamp(1, MAX_CELLS);
    let rows = MAX_CELLS / cols;
    let mut sum = 0.0;
    for y in (0..height).step_by(rows) {
        for x in (0..width).step_by(cols) {
            let coverage = rasterize_exact_coverage(
                polys,
                &[],
                &[],
                x,
                y,
                cols.min(width - x),
                rows.min(height - y),
            );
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
pub fn polygon_union_area_px(
    planar_polys_px: &[Vec<Vec<(f64, f64)>>],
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
            let mut scaled: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
            for poly in planar_polys_px {
                // Each turn offset n at which the part reaches the window `[ox, ox + w)`.
                let (lo, hi) = poly.first().map_or((0.0, 0.0), |outer| {
                    outer
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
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
                                    .map(|&(x, y)| ((x - dx) / sx, (y - oy) / sy))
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

/// Width of one 360° longitude turn in pixel columns for a geographic grid whose columns map
/// linearly to longitude (no rotation), else `None`.
pub fn lon_period_px(pixel_to_crs: &Affine2D, is_geographic: bool) -> Option<f64> {
    (is_geographic && pixel_to_crs.b == 0.0 && pixel_to_crs.d == 0.0 && pixel_to_crs.a != 0.0)
        .then(|| 360.0 / pixel_to_crs.a.abs())
}

/// Total unclipped area (in squared native IFD pixels) of a polygon / MultiPolygon in IFD pixel
/// coordinates, including any portion extending outside the raster extent.
pub fn polygon_total_area_px(polys_px: &[Vec<Vec<(f64, f64)>>]) -> f64 {
    let mut total = 0.0_f64;
    for poly in polys_px {
        if let Some(outer) = poly.first() {
            let mut a = ring_area_px(outer);
            for hole in poly.iter().skip(1) {
                a -= ring_area_px(hole);
            }
            total += a.max(0.0);
        }
    }
    total
}

/// One unshifted copy of each polygon part, collected while a projection loop pushes every
/// antimeridian-shifted copy of each part into its own list. Only multi-part geometries need it
/// ([`polygon_union_area_px`] returns the parts' area for one part), so it stays empty otherwise.
#[derive(Debug, Default)]
pub struct PlanarParts {
    multi: bool,
    shifted: bool,
    /// One unshifted pixel-space copy per polygon part (empty for single-part geometries).
    pub polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    /// The grid's [`lon_period_px`], passed on to [`polygon_union_area_px`].
    pub lon_period_px: Option<f64>,
}

impl PlanarParts {
    /// Start collecting for a geometry with `parts` polygon parts on a grid whose longitude
    /// period is `lon_period_px` columns (see [`lon_period_px`]).
    pub fn new(parts: usize, lon_period_px: Option<f64>) -> Self {
        Self {
            multi: parts > 1,
            shifted: false,
            polys_px: Vec::new(),
            lon_period_px,
        }
    }

    /// Record one part, given its shifts and its projected copies in the same order; `project`
    /// projects the part with a given shift, and runs only when no copy is unshifted.
    pub fn add(
        &mut self,
        shifts: &[f64],
        copies: &[Vec<Vec<(f64, f64)>>],
        project: impl FnOnce(f64) -> Vec<Vec<(f64, f64)>>,
    ) {
        self.shifted |= copies.len() > 1;
        if !self.multi {
            return;
        }
        if copies.len() == 1 {
            // A single copy is already normalized into the raster's periodic longitude frame
            // (e.g. `[-20, -10]` shifted by `+360` aligns with `[340, 350]` on a `0..360` raster).
            self.polys_px.push(copies[0].clone());
        } else {
            // `shifts` and `copies` should be in lockstep; if they are not, a missing copy falls
            // back to projecting the part unshifted instead of indexing out of bounds.
            match shifts
                .iter()
                .position(|&s| s == 0.0)
                .and_then(|i| copies.get(i))
            {
                Some(copy) => self.polys_px.push(copy.clone()),
                None => self.polys_px.push(project(0.0)),
            }
        }
    }

    /// Whether coverage rasterized from all copies can stand in for the union: no part had more
    /// than one copy. (A part whose only copy is shifted puts its unshifted copy outside the
    /// window, which [`polygon_union_area_px`] already checks.)
    pub fn coverage_matches(&self) -> bool {
        !self.shifted
    }
}

/// A [`PolygonMask`] projected into pixel space, with its clamped raster window
/// `[c0, c1) × [r0, r1)`. Returned by [`project_mask_to_grid`] / [`project_mask_to_grid_with`].
#[derive(Debug)]
pub struct ProjectedMaskWindow {
    /// Pixel-space polygons, including antimeridian-shifted copies.
    pub polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    /// One unshifted copy per polygon part, for [`polygon_union_area_px`].
    pub planar: PlanarParts,
    /// Exact total area of the polygon parts in squared pixels (one copy per part).
    pub poly_area_px: f64,
    /// Pixel-space polylines, including antimeridian-shifted copies.
    pub lines_px: Vec<Vec<(f64, f64)>>,
    /// Pixel-space points (`NaN` for points that failed to project).
    pub pts_px: Vec<(f64, f64)>,
    /// First column of the clamped window.
    pub c0: usize,
    /// One past the last column of the clamped window.
    pub c1: usize,
    /// First row of the clamped window.
    pub r0: usize,
    /// One past the last row of the clamped window.
    pub r1: usize,
    /// Whether the geometry extends beyond the raster and was clamped.
    pub clipped_outside: bool,
}

impl ProjectedMaskWindow {
    /// Whether the clamped window contains no pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.c1 <= self.c0 || self.r1 <= self.r0
    }

    /// Larger of the window's width and height in pixels.
    #[inline]
    pub fn max_dim(&self) -> usize {
        self.c1
            .saturating_sub(self.c0)
            .max(self.r1.saturating_sub(self.r0))
    }
}

/// Highest-dimension geometry kind present in `pm`: polygons, else lines, else points.
#[inline]
pub fn geom_kind_for_mask(pm: &PolygonMask) -> ZonalGeomKind {
    if !pm.polygons.is_empty() {
        ZonalGeomKind::Polygon
    } else if !pm.lines.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    }
}

#[cfg(feature = "json")]
/// Insert the geometry-measure fields (`area` / `length` / `count`) a zonal result carries for an
/// empty intersection of a zone of kind `geom_kind`.
#[inline]
pub fn insert_empty_geom_fields(
    geom_kind: ZonalGeomKind,
    o: &mut serde_json::Map<String, serde_json::Value>,
) {
    match geom_kind {
        ZonalGeomKind::Polygon => {
            o.insert("area".into(), serde_json::json!(0.0));
        }
        ZonalGeomKind::Line => {
            o.insert("area".into(), serde_json::Value::Null);
            o.insert("length".into(), serde_json::json!(0.0));
        }
        ZonalGeomKind::Point => {
            o.insert("area".into(), serde_json::Value::Null);
        }
    }
}
/// Minimal georeferencing view of a raster grid: size and affine transform
/// (`pixel (col, row)` → grid coordinates).
#[derive(Debug, Clone, Copy)]
pub struct GridDesc {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Pixel-to-coordinate transform.
    pub pixel_to_crs: Affine2D,
}

/// Optional source-to-grid coordinate transform; `None` return marks an unprojectable vertex.
pub(crate) type GridFn<'a> = &'a dyn Fn(f64, f64) -> Option<(f64, f64)>;

/// Optional [`GridFn`].
pub(crate) type ToGrid<'a> = Option<GridFn<'a>>;

type Pt = (f64, f64);

/// Shared source-to-pixel projector unifying mask projection, all-touched masks, burning, and
/// exact-grid statistics. Source coordinates optionally pass through a caller-supplied transform
/// into the grid's coordinate system, then through the inverse affine into pixel space.
#[derive(Clone, Copy)]
pub(crate) struct GridProjector<'a> {
    crs_to_pixel: Affine2D,
    to_grid: ToGrid<'a>,
    /// Read by the zonal reducers (`json` feature).
    #[cfg_attr(not(feature = "json"), allow(dead_code))]
    pub(crate) is_geo: bool,
    lon_span: Option<(f64, f64)>,
    lon_span_eps: f64,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

fn affine_lon_span(affine: &Affine2D, width: usize, height: usize) -> (f64, f64) {
    let (w, h) = (width as f64, height as f64);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .into_iter()
        .map(|(c, r)| affine.forward(c, r).0)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        })
}

impl<'a> GridProjector<'a> {
    pub(crate) fn from_grid(
        grid: &GridDesc,
        is_geo: bool,
        to_grid: ToGrid<'a>,
    ) -> Result<Self, Error> {
        let crs_to_pixel = grid.pixel_to_crs.invert().ok_or(Error::SingularTransform)?;
        let lon_span = is_geo.then(|| {
            affine_lon_span(
                &grid.pixel_to_crs,
                grid.width as usize,
                grid.height as usize,
            )
        });
        Ok(Self {
            crs_to_pixel,
            to_grid,
            is_geo,
            lon_span,
            lon_span_eps: 0.0,
            width: grid.width as usize,
            height: grid.height as usize,
        })
    }

    pub(crate) fn from_bbox(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        is_geo: bool,
        to_grid: ToGrid<'a>,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let dlx = (bbox[2] - bbox[0]) / (width as f64);
        let dly = (bbox[3] - bbox[1]) / (height as f64);
        if !dlx.is_finite() || !dly.is_finite() || dlx <= 0.0 || dly <= 0.0 {
            return None;
        }
        let crs_to_pixel = Affine2D {
            a: 1.0 / dlx,
            b: 0.0,
            c: -bbox[0] / dlx,
            d: 0.0,
            e: -1.0 / dly,
            f: bbox[3] / dly,
        };
        Some(Self {
            crs_to_pixel,
            to_grid,
            is_geo,
            lon_span: is_geo.then_some((bbox[0], bbox[2])),
            lon_span_eps: 0.0,
            width,
            height,
        })
    }

    pub(crate) fn from_affine(
        target_affine: Affine2D,
        width: usize,
        height: usize,
        is_geo: bool,
        to_grid: ToGrid<'a>,
    ) -> Result<Self, Error> {
        let crs_to_pixel = target_affine.invert().ok_or(Error::SingularTransform)?;
        let lon_span = is_geo.then(|| affine_lon_span(&target_affine, width, height));
        Ok(Self {
            crs_to_pixel,
            to_grid,
            is_geo,
            lon_span,
            lon_span_eps: 1e-9,
            width,
            height,
        })
    }

    /// Whether a source-to-grid transform is installed.
    #[inline]
    pub(crate) fn has_transform(&self) -> bool {
        self.to_grid.is_some()
    }

    /// Map grid-CRS `(x, y)` to pixel `(col, row)`.
    #[inline]
    pub(crate) fn target_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        self.crs_to_pixel.forward(x, y)
    }

    /// Source coordinate to grid-CRS coordinate; `None` if the transform fails or is non-finite.
    #[inline]
    fn map_to_target(&self, x: f64, y: f64) -> Option<Pt> {
        let (tx, ty) = match self.to_grid {
            Some(f) => f(x, y)?,
            None => (x, y),
        };
        (tx.is_finite() && ty.is_finite()).then_some((tx, ty))
    }

    /// Antimeridian shifts for a ring or line given in **grid** coordinates.
    #[inline]
    pub(crate) fn lon_shifts(&self, target_coords: &[Pt]) -> Vec<f64> {
        self.lon_span
            .map(|span| ring_lon_shifts_tol(target_coords, span, self.lon_span_eps))
            .unwrap_or_else(|| vec![0.0])
    }

    /// Project one point to pixel space, wrapping its longitude into the grid span when geographic.
    pub(crate) fn point_to_pixel(&self, x: f64, y: f64) -> Option<Pt> {
        let (tx, ty) = self.map_to_target(x, y)?;
        let tx = self.lon_span.map_or(tx, |span| point_lon_shift(tx, span));
        Some(self.target_to_pixel(tx, ty))
    }

    /// Transform a source path into grid coordinates. With a transform present, straight source
    /// edges are adaptively subdivided until their projected midpoint lies within a tight pixel
    /// tolerance of the chord (probing both halves to catch inflections). Vertices that fail to
    /// transform are dropped. A closed path repeats its first vertex at the end.
    pub(crate) fn densify_target(&self, path: &[Pt], closed: bool) -> Vec<Pt> {
        let verts: Vec<(Pt, Pt)> = path
            .iter()
            .filter_map(|&(x, y)| self.map_to_target(x, y).map(|t| ((x, y), t)))
            .collect();
        let Some(f) = self.to_grid else {
            return verts.into_iter().map(|(_, t)| t).collect();
        };
        let Some(&(first_src, first_t)) = verts.first() else {
            return Vec::new();
        };
        let mut out = vec![first_t];
        let closing = (closed && verts.last().map(|v| v.0) != Some(first_src))
            .then_some((first_src, first_t));
        let mut prev = (first_src, first_t);
        for &cur in verts[1..].iter().chain(closing.iter()) {
            self.subdivide(prev, cur, 0, f, &mut out);
            prev = cur;
        }
        out
    }

    fn subdivide(
        &self,
        (a, ta): (Pt, Pt),
        (b, tb): (Pt, Pt),
        depth: u32,
        f: &dyn Fn(f64, f64) -> Option<Pt>,
        out: &mut Vec<Pt>,
    ) {
        let m = (a.0.midpoint(b.0), a.1.midpoint(b.1));
        if let Some(tm) = f(m.0, m.1).filter(|t| t.0.is_finite() && t.1.is_finite()) {
            let pa = self.target_to_pixel(ta.0, ta.1);
            let pb = self.target_to_pixel(tb.0, tb.1);
            let pm = self.target_to_pixel(tm.0, tm.1);
            let (dx, dy) = (pb.0 - pa.0, pb.1 - pa.1);
            let length = dx.hypot(dy);
            let (x, y) = (pm.0 - pa.0, pm.1 - pa.1);
            let error = if length > 0.0 {
                let (ux, uy) = (dx / length, dy / length);
                let along = (x * ux + y * uy).clamp(0.0, length);
                (x - along * ux).hypot(y - along * uy)
            } else {
                x.hypot(y)
            };
            let tolerance = (length * 1e-6).clamp(1e-6, 0.01);
            if depth < 16 && error.is_finite() && (depth == 0 || error > tolerance) {
                self.subdivide((a, ta), (m, tm), depth + 1, f, out);
                self.subdivide((m, tm), (b, tb), depth + 1, f, out);
                return;
            }
        }
        out.push(tb);
    }

    /// Convert a grid-coordinate path to pixels, applying a longitude `shift` (degrees) and
    /// optionally snapping near-integer coordinates onto the grid.
    pub(crate) fn project_to_pixels(&self, target_path: &[Pt], shift: f64, snap: bool) -> Vec<Pt> {
        target_path
            .iter()
            .map(|&(x, y)| {
                let (c, r) = self.target_to_pixel(x + shift, y);
                if snap {
                    (snap_near_int(c), snap_near_int(r))
                } else {
                    (c, r)
                }
            })
            .collect()
    }

    /// Project a ring or line into pixel space for every antimeridian shift, snapped.
    pub(crate) fn project_shifted(&self, path: &[Pt], closed: bool) -> Vec<Vec<Pt>> {
        let t = self.densify_target(path, closed);
        self.lon_shifts(&t)
            .into_iter()
            .map(|s| self.project_to_pixels(&t, s, true))
            .collect()
    }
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
    /// `burn` discrete `all_touched` semantics: positive exact coverage + ring-edge DDA for
    /// polygons and strict `[0, width) × [0, height)` point acceptance.
    Burn,
}

pub(crate) struct TouchedRasterizer<F> {
    window: RasterWindow,
    policy: TouchedPolicy,
    emit: F,
}

impl<F: FnMut(usize, usize)> TouchedRasterizer<F> {
    #[inline]
    pub(crate) fn new(window: RasterWindow, policy: TouchedPolicy, emit: F) -> Self {
        Self {
            window,
            policy,
            emit,
        }
    }

    pub(crate) fn polygons(&mut self, polys_px: &[Vec<Vec<(f64, f64)>>]) {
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
        let _ = for_each_polygon_coverage_tile(
            polys_px,
            (c0, r0, win_w, win_h),
            MAX_COVERAGE_WINDOW_CELLS,
            |tc0, tr0, tw, _th, cov| {
                for (lr, cov_row) in cov.chunks_exact(tw).enumerate() {
                    for (lc, &c) in cov_row.iter().enumerate() {
                        if c > COV_EPS {
                            emit(tc0 + lc, tr0 + lr);
                        }
                    }
                }
            },
        );
        if matches!(self.policy, TouchedPolicy::Burn) {
            for poly in polys_px {
                for ring in poly {
                    let n = ring.len();
                    for i in 0..n {
                        self.segment(ring[i], ring[(i + 1) % n]);
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn segment(&mut self, from: (f64, f64), to: (f64, f64)) {
        visit_segment_cells(
            (0..self.window.width, 0..self.window.height),
            from,
            to,
            SegmentBoundary::FloorEndpoints,
            |col, row, _, _| (self.emit)(col, row),
        );
    }

    #[inline]
    pub(crate) fn line(&mut self, line_px: &[(f64, f64)]) {
        for seg in line_px.windows(2) {
            self.segment(seg[0], seg[1]);
        }
    }

    #[inline]
    pub(crate) fn point(&mut self, (fx, fy): (f64, f64)) -> bool {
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
                    (self.emit)(ix as usize, iy as usize);
                    true
                } else {
                    false
                }
            }
            TouchedPolicy::Burn => {
                let col = fx.floor() as isize;
                let row = fy.floor() as isize;
                if col >= 0 && col < w as isize && row >= 0 && row < h as isize {
                    (self.emit)(col as usize, row as usize);
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Pixel-space bounding-box accumulator shared by mask projection (`project_mask_to_grid`)
/// and vector label burning (`burn_zones_to_grid`).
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
    out: &mut Vec<Vec<Vec<(f64, f64)>>>,
    mut on_ring: impl FnMut(&[(f64, f64)]),
    mut project_ring: impl FnMut(usize, f64) -> Vec<(f64, f64)>,
) {
    for &shift in shifts {
        let mut rings_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(ring_count);
        let mut outer_ok = true;
        for ring_idx in 0..ring_count {
            let rpx = project_ring(ring_idx, shift);
            let degenerate = rpx.len() < 3 || (require_positive_area && ring_area_px(&rpx) <= 0.0);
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
/// Project a [`PolygonMask`] onto `grid`'s pixel grid and return the clamped `[c0, c1) × [r0, r1)`
/// pixel window. Mask coordinates pass through `to_grid` (when given) into the grid's coordinate
/// system; set `is_geo` for a geographic grid so rings crossing the antimeridian are replicated
/// at `±360°` shifts.
pub fn project_mask_to_grid_with(
    pm: &PolygonMask,
    grid: &GridDesc,
    is_geo: bool,
    to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Result<ProjectedMaskWindow, Error> {
    project_mask_impl(pm, grid, is_geo, Some(&to_grid))
}

/// [`project_mask_to_grid_with`] for a mask already in the grid's coordinate system.
pub fn project_mask_to_grid(
    pm: &PolygonMask,
    grid: &GridDesc,
    is_geo: bool,
) -> Result<ProjectedMaskWindow, Error> {
    project_mask_impl(pm, grid, is_geo, None)
}

fn project_mask_impl(
    pm: &PolygonMask,
    grid: &GridDesc,
    is_geo: bool,
    to_grid: ToGrid<'_>,
) -> Result<ProjectedMaskWindow, Error> {
    let proj = GridProjector::from_grid(grid, is_geo, to_grid)?;
    let mut bounds = PixelBoundsAcc::default();

    let mut polys_px = Vec::with_capacity(pm.polygons.len());
    let mut poly_area_px = 0.0_f64;
    let mut planar = PlanarParts::new(pm.polygons.len(), lon_period_px(&grid.pixel_to_crs, is_geo));
    for poly in &pm.polygons {
        let targets: Vec<Vec<Pt>> = poly
            .iter()
            .map(|ring| proj.densify_target(ring, true))
            .collect();
        let shifts = targets
            .first()
            .map(|outer| proj.lon_shifts(outer))
            .unwrap_or_else(|| vec![0.0]);
        let project_poly = |shift: f64| -> Vec<Vec<Pt>> {
            targets
                .iter()
                .map(|t| proj.project_to_pixels(t, shift, true))
                .collect()
        };
        let copies: Vec<_> = shifts.iter().map(|&shift| project_poly(shift)).collect();
        for &(c, r) in copies.iter().flatten().flatten() {
            bounds.include_pt(c, r);
        }
        if let Some(first) = copies.first() {
            poly_area_px += polygon_total_area_px(std::slice::from_ref(first));
        }
        planar.add(&shifts, &copies, project_poly);
        polys_px.extend(copies);
    }

    let mut lines_px = Vec::with_capacity(pm.lines.len());
    for line in &pm.lines {
        for lp in proj.project_shifted(line, false) {
            for &(c, r) in &lp {
                bounds.include_cell_pt(c, r);
            }
            lines_px.push(lp);
        }
    }

    let mut pts_px = Vec::with_capacity(pm.points.len());
    for &(x, y) in &pm.points {
        if let Some((c, r)) = proj.point_to_pixel(x, y)
            && bounds.include_padded(c, r, 1.0)
        {
            pts_px.push((c, r));
        }
    }

    let (c0, c1, r0, r1, clipped_outside) = bounds
        .clamped_bounds(proj.width, proj.height)
        .unwrap_or((0, 0, 0, 0, false));
    Ok(ProjectedMaskWindow {
        polys_px,
        planar,
        poly_area_px,
        lines_px,
        pts_px,
        c0,
        c1,
        r0,
        r1,
        clipped_outside,
    })
}

impl PolygonMask {
    /// Rasterize onto a `(w, h)` grid covering `bbox` with GDAL's `ALL_TOUCHED=TRUE` semantics: a
    /// pixel is `true` if its centre is inside the polygon OR any ring edge intersects its cell.
    /// Mask coordinates are taken to already be in the grid's coordinate system; set `is_geo`
    /// for a geographic (degrees) grid so geometry wraps across the antimeridian.
    pub fn rasterize_all_touched(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        is_geo: bool,
    ) -> Vec<bool> {
        self.touched_impl(w, h, bbox, is_geo, None)
    }

    /// [`Self::rasterize_all_touched`] with a source-to-grid coordinate transform; edges are
    /// adaptively densified so curved images of straight edges are honoured.
    pub fn rasterize_all_touched_with(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        is_geo: bool,
        to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Vec<bool> {
        self.touched_impl(w, h, bbox, is_geo, Some(&to_grid))
    }

    fn touched_impl(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        is_geo: bool,
        to_grid: ToGrid<'_>,
    ) -> Vec<bool> {
        let Some(n) = w.checked_mul(h) else {
            return Vec::new();
        };
        let mut mask = vec![false; n];
        let Some(proj) = GridProjector::from_bbox(bbox, w, h, is_geo, to_grid) else {
            return mask;
        };
        let mut rast =
            TouchedRasterizer::new(RasterWindow::full(w, h), TouchedPolicy::Mask, |col, row| {
                mask[row * w + col] = true
            });

        if !self.polygons.is_empty() {
            let mut polys_px: Vec<Vec<Vec<Pt>>> = Vec::with_capacity(self.polygons.len());
            for poly in &self.polygons {
                let targets: Vec<Vec<Pt>> =
                    poly.iter().map(|r| proj.densify_target(r, true)).collect();
                let shifts = targets
                    .first()
                    .map(|outer| proj.lon_shifts(outer))
                    .unwrap_or_else(|| vec![0.0]);
                collect_shifted_polygon_rings(
                    &shifts,
                    targets.len(),
                    false,
                    &mut polys_px,
                    |_| {},
                    |ring_idx, shift| {
                        proj.project_to_pixels(&targets[ring_idx], shift, true)
                            .into_iter()
                            .filter(|&(x, y)| x.is_finite() && y.is_finite())
                            .collect()
                    },
                );
            }
            rast.polygons(&polys_px);
        }

        for line in &self.lines {
            let t = proj.densify_target(line, false);
            for shift in proj.lon_shifts(&t) {
                let px = proj.project_to_pixels(&t, shift, false);
                rast.line(&px);
            }
        }

        for &(x, y) in &self.points {
            if let Some(p) = proj.point_to_pixel(x, y) {
                rast.point(p);
            }
        }

        mask
    }

    /// Rasterize the polygon into a compact 1-bit-per-pixel `Vec<u32>` mask (64× smaller than
    /// `Exact2D` `f32` coords) and return `(mask_bits, covered_pixel_count)`.
    pub fn rasterize_all_touched_bits(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        is_geo: bool,
    ) -> (Vec<u32>, usize) {
        let bools = self.rasterize_all_touched(w, h, bbox, is_geo);
        let n = bools.len();
        let n_words = n.div_ceil(32);
        let mut words = vec![0u32; n_words];
        let pack_chunk = |word_start: usize, dst: &mut [u32]| -> usize {
            let mut covered = 0usize;
            for (i, w_out) in dst.iter_mut().enumerate() {
                let base = (word_start + i) * 32;
                let end = (base + 32).min(n);
                let mut acc = 0u32;
                for (bit, &b) in bools[base..end].iter().enumerate() {
                    if b {
                        acc |= 1u32 << bit;
                    }
                }
                *w_out = acc;
                covered += acc.count_ones() as usize;
            }
            covered
        };
        #[cfg(not(target_arch = "wasm32"))]
        let covered = if n_words >= 4096 {
            let threads = std::thread::available_parallelism()
                .map(|p| p.get().clamp(2, 8))
                .unwrap_or(4);
            let words_per = n_words.div_ceil(threads);
            std::thread::scope(|s| {
                let handles: Vec<_> = words
                    .chunks_mut(words_per)
                    .enumerate()
                    .map(|(ci, chunk)| {
                        let w0 = ci * words_per;
                        s.spawn(move || pack_chunk(w0, chunk))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
            })
        } else {
            pack_chunk(0, &mut words)
        };
        #[cfg(target_arch = "wasm32")]
        let covered = pack_chunk(0, &mut words);
        (words, covered)
    }
}
/// Which cells own contacts at grid boundaries during a segment traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentBoundary {
    /// Emit only positive-length spans. Grid-aligned spans belong to their floor cell.
    PositiveLength,
    /// Also emit the floor cells of both clipped endpoints. The zonal burner assigns
    /// contacts along the outer right and bottom boundaries to the last column and row.
    FloorEndpoints,
    /// Tiler all-touched burn. Within one row or column both endpoint floors count.
    /// Otherwise the smaller-x endpoint and interior grid corners own their floor cell,
    /// and a cell touched only at the larger-x endpoint is excluded.
    AllTouched,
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

/// Walk a segment through the given column and row ranges in input order.
/// The callback receives absolute pixel indices and entry and exit points in the
/// input pixel coordinate system. A point-only contact has equal entry and exit.
/// Empty windows, non-finite coordinates and segments outside the window emit nothing.
pub fn visit_segment_cells(
    (cols, rows): (Range<usize>, Range<usize>),
    mut from: (f64, f64),
    mut to: (f64, f64),
    boundary: SegmentBoundary,
    mut emit: impl FnMut(usize, usize, (f64, f64), (f64, f64)),
) {
    if cols.is_empty()
        || rows.is_empty()
        || ![from.0, from.1, to.0, to.1].into_iter().all(f64::is_finite)
    {
        return;
    }
    let single_strip = from.0.floor() == to.0.floor() || from.1.floor() == to.1.floor();
    let increasing_x = from.0 <= to.0;
    let descending = increasing_x != (from.1 <= to.1);

    // Keep the same line equation for clipping and for grid crossings. Deriving a
    // new slope from rounded clip points can move an exact corner into a side cell.
    // Scale the axes independently by powers of two to keep the determinant finite.
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(from.0, to.0);
    let sy = axis_scale(from.1, to.1);
    let dx = to.0 / sx - from.0 / sx;
    let dy = to.1 / sy - from.1 / sy;
    let near = if from.0.abs().max(from.1.abs()) <= to.0.abs().max(to.1.abs()) {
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
    let x0 = origin(near.0, &cols) / sx;
    let y0 = origin(near.1, &rows) / sy;
    // Compensate the rounded product when testing which side of an exact corner we cross.
    let cross = |x: f64, y: f64| {
        let product = dy * x;
        dx.mul_add(y, -product) - dy.mul_add(x, -product)
    };
    let offset = cross(near.0 / sx - x0, near.1 / sy - y0);
    let y_at = |x| (y0 + dy.mul_add(x / sx - x0, offset) / dx) * sy;
    let x_at = |y| (x0 + dx.mul_add(y / sy - y0, -offset) / dy) * sx;

    if !clip_axis(
        &cols,
        (&mut from.0, &mut from.1),
        (&mut to.0, &mut to.1),
        y_at,
    ) || !clip_axis(
        &rows,
        (&mut from.1, &mut from.0),
        (&mut to.1, &mut to.0),
        x_at,
    ) {
        return;
    }

    let cell = |(x, y): (f64, f64)| {
        let (col, row) = (x as usize, y as usize);
        if boundary == SegmentBoundary::FloorEndpoints {
            (col.min(cols.end - 1), row.min(rows.end - 1))
        } else {
            (col, row)
        }
    };
    let (mut col, mut row) = cell(from);
    let (end_col, end_row) = cell(to);
    let left = if increasing_x { from } else { to };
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
        let exit = if done || (step_x && x == to.0) || (step_y && y == to.1) {
            to
        } else if (step_x && x == from.0) || (step_y && y == from.1) {
            from
        } else if step_x && step_y {
            (x, y)
        } else if step_x {
            (x, y_at(x))
        } else {
            (x_at(y), y)
        };
        let owns_contact = match boundary {
            SegmentBoundary::PositiveLength => false,
            SegmentBoundary::FloorEndpoints => true,
            SegmentBoundary::AllTouched => single_strip || (from != to && entry == left),
        };
        if (entry != exit || owns_contact) && cols.contains(&col) && rows.contains(&row) {
            emit(col, row, entry, exit);
        }
        if done {
            break;
        }
        if boundary == SegmentBoundary::AllTouched && step_x && step_y && descending {
            // At a descending corner the floor cell is neither adjacent positive span.
            let (cx, cy) = cell(exit);
            if cols.contains(&cx) && rows.contains(&cy) {
                emit(cx, cy, exit, exit);
            }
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
