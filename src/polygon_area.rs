//! Physical area of polygon interiors clipped to pixel cells.

use std::ops::Range;

use crate::coverage::{AreaModel, COV_EPS, ring_signed_area, wgs84_authalic_q_diff};
use crate::error::{Error, Result};
use crate::even_odd::RasterPolygon;
use pure_proj_core::geodesic::WGS84_B;

type Pt = [f64; 2];

/// Reusable scratch buffers for zero-allocation Sutherland-Hodgman polygon clipping during
/// exact per-cell area integration.
#[derive(Debug, Clone, Default)]
pub(crate) struct AreaClipScratch {
    /// Stack of clipped ring fragments across the `visit_boundary` recursion tree.
    pool: Vec<Pt>,
    /// Ping-pong buffer A for 4-edge Sutherland-Hodgman clipping.
    tmp_a: Vec<Pt>,
    /// Ping-pong buffer B for 4-edge Sutherland-Hodgman clipping.
    tmp_b: Vec<Pt>,
}

impl AreaClipScratch {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            pool: Vec::new(),
            tmp_a: Vec::new(),
            tmp_b: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.pool.clear();
        self.tmp_a.clear();
        self.tmp_b.clear();
    }

    pub(crate) fn shrink_to(&mut self, min_verts: usize) {
        self.clear();
        self.pool.shrink_to(min_verts);
        self.tmp_a.shrink_to(min_verts);
        self.tmp_b.shrink_to(min_verts);
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.pool.shrink_to_fit();
        self.tmp_a.shrink_to_fit();
        self.tmp_b.shrink_to_fit();
    }
}

/// One half-plane of an axis-aligned clip rectangle.
#[derive(Clone, Copy)]
enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    fn inside(self, p: Pt) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    fn intersect(self, a: Pt, b: Pt) -> Pt {
        match self {
            Self::Left(x) | Self::Right(x) => [x, intersect_axis(a[0], a[1], b[0], b[1], x)],
            Self::Top(y) | Self::Bottom(y) => [intersect_axis(a[1], a[0], b[1], b[0], y), y],
        }
    }
}

/// Error-free transformation: `a + b == s + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// Error-free transformation: `a * b == p + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Double-double addition `(a.0 + a.1) + (b.0 + b.1)`.
#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = two_sum(s, e + t);
    two_sum(s, e + f)
}

/// Exact power-of-two scaling factor (and its exact inverse) preventing overflow/underflow.
#[inline]
fn axis_scale(max_abs: f64) -> (f64, f64) {
    const SCALE_UP: f64 = f64::from_bits((1023u64 + 600) << 52);
    const SCALE_DOWN: f64 = f64::from_bits((1023u64 - 600) << 52);
    if max_abs > 1e100 {
        (SCALE_DOWN, SCALE_UP)
    } else if max_abs > 0.0 && max_abs < 1e-100 {
        (SCALE_UP, SCALE_DOWN)
    } else {
        (1.0, 1.0)
    }
}

/// Intersect the segment `(ax, ay) -> (bx, by)` with the line `X = x`, returning `y(x)`.
#[inline]
fn intersect_axis(ax: f64, ay: f64, bx: f64, by: f64, x: f64) -> f64 {
    if ax == x {
        return ay;
    }
    if bx == x {
        return by;
    }
    if ay == by {
        return ay;
    }
    if ax == bx {
        return 0.5 * ay + 0.5 * by;
    }

    let (sx, _) = axis_scale(ax.abs().max(bx.abs()).max(x.abs()));
    let (sy, inv_sy) = axis_scale(ay.abs().max(by.abs()));

    let ax_s = ax * sx;
    let bx_s = bx * sx;
    let x_s = x * sx;
    let ay_s = ay * sy;
    let by_s = by * sy;

    let d1 = dd_add(two_prod(ay_s, bx_s), two_prod(-by_s, ax_s));
    let d2 = dd_add(two_prod(x_s, by_s), two_prod(-x_s, ay_s));
    let num = dd_add(d1, d2);
    let den = two_sum(bx_s, -ax_s);

    let q1 = num.0 / den.0;
    let p = two_prod(q1, den.0);
    let r = dd_add(num, (-p.0, -p.1));
    let r = dd_add(r, (-q1 * den.1, 0.0));
    let y = (q1 + (r.0 + r.1) / den.0) * inv_sy;

    y.clamp(ay.min(by), ay.max(by))
}

/// Zero-allocation Sutherland-Hodgman clip of `ring` against `rect = [min_x, min_y, max_x, max_y]`.
/// Accepts open or closed rings, skips non-finite vertices, and writes the clipped open ring into
/// `input` (empty when clipped away).
fn clip_ring_into(ring: &[Pt], rect: [f64; 4], input: &mut Vec<Pt>, output: &mut Vec<Pt>) {
    input.clear();
    input.extend(
        ring.iter()
            .copied()
            .filter(|p| p[0].is_finite() && p[1].is_finite()),
    );
    if input.len() >= 2 && input.first() == input.last() {
        input.pop();
    }
    if input.len() < 3 {
        input.clear();
        return;
    }
    for edge in [
        ClipEdge::Left(rect[0]),
        ClipEdge::Right(rect[2]),
        ClipEdge::Top(rect[1]),
        ClipEdge::Bottom(rect[3]),
    ] {
        if input.len() < 3 {
            input.clear();
            return;
        }
        output.clear();
        let Some(&last) = input.last() else {
            input.clear();
            return;
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in input.iter() {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
        std::mem::swap(input, output);
    }
    if input.len() < 3 {
        input.clear();
    }
}

#[inline]
fn shoelace_2x_f64(ring: &[Pt]) -> f64 {
    2.0 * ring_signed_area(ring)
}

#[inline]
fn wrap_dlon(x: f64, y: f64) -> f64 {
    let d = y - x;
    if d.abs() > 180.0 {
        (d + 180.0).rem_euclid(360.0) - 180.0
    } else {
        d
    }
}

/// Determine which pole (`+1.0` = North, `-1.0` = South) is enclosed by a pixel-space ring whose
/// longitude winding is `|turn| > 180°`.
///
/// By Green's theorem on the ellipsoid, a positively oriented boundary (interior on the left in
/// `(lon, lat)`) winds eastward (`turn > 0`) around the North Pole and westward (`turn < 0`)
/// around the South Pole. Comparing the ring's pixel-space winding with the local orientation sign
/// of `to_lonlat` identifies the enclosed pole regardless of vertex order or whether any vertices
/// cross the equator.
fn enclosed_pole_sign(
    ring: &[Pt],
    turn: f64,
    to_lonlat: &impl Fn(f64, f64) -> (f64, f64),
    fallback_lat: f64,
) -> f64 {
    let px_area2 = shoelace_2x_f64(ring);
    if !px_area2.is_finite() || px_area2 == 0.0 {
        return fallback_lat.signum();
    }
    // Sample the local Jacobian at the ring vertex furthest from the poles to avoid the polar
    // longitude singularity.
    let mut best_pt = ring[0];
    let mut best_abs_lat = f64::INFINITY;
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in ring {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
        let (_, lat) = to_lonlat(p[0], p[1]);
        let abs_lat = lat.abs();
        if abs_lat < best_abs_lat {
            best_abs_lat = abs_lat;
            best_pt = p;
        }
    }
    let span = (max_x - min_x).max(max_y - min_y);
    let h = (span * 1e-4).clamp(1e-7, 1e-3);
    let (lon0, lat0) = to_lonlat(best_pt[0], best_pt[1]);
    let (lon_x, lat_x) = to_lonlat(best_pt[0] + h, best_pt[1]);
    let (lon_y, lat_y) = to_lonlat(best_pt[0], best_pt[1] + h);
    let dlon_dx = wrap_dlon(lon0, lon_x);
    let dlat_dx = lat_x - lat0;
    let dlon_dy = wrap_dlon(lon0, lon_y);
    let dlat_dy = lat_y - lat0;
    let jac_det = dlon_dx * dlat_dy - dlon_dy * dlat_dx;
    if jac_det.is_finite() && jac_det != 0.0 {
        let geo_orient = (px_area2 * jac_det).signum();
        (turn * geo_orient).signum()
    } else {
        fallback_lat.signum()
    }
}

/// Integrate -q(latitude) d(longitude) around the clipped ring. Subdivide curved
/// edges in pixel space and compare the one- and two-chord trapezoid integrals.
fn ground_area(ring: &[Pt], to_lonlat: &impl Fn(f64, f64) -> (f64, f64)) -> f64 {
    let Some(&start) = ring.first() else {
        return 0.0;
    };
    let (_, lat0) = to_lonlat(start[0], start[1]);
    let project = |[x, y]: Pt| {
        let (lon, lat) = to_lonlat(x, y);
        [lon, wgs84_authalic_q_diff(lat0, lat)]
    };
    fn edge(a: Pt, b: Pt, pa: Pt, pb: Pt, depth: u32, project: &impl Fn(Pt) -> Pt) -> (f64, f64) {
        let m = [a[0].midpoint(b[0]), a[1].midpoint(b[1])];
        let pm = project(m);
        let l = wrap_dlon(pa[0], pm[0]);
        let r = wrap_dlon(pm[0], pb[0]);
        let coarse = (l + r) * pa[1].midpoint(pb[1]);
        let fine = l * pa[1].midpoint(pm[1]) + r * pm[1].midpoint(pb[1]);
        if depth < 14 && (depth == 0 || (fine - coarse).abs() > 1e-7 * fine.abs()) {
            let (al, dl) = edge(a, m, pa, pm, depth + 1, project);
            let (ar, dr) = edge(m, b, pm, pb, depth + 1, project);
            (al + ar, dl + dr)
        } else {
            (fine + (fine - coarse) / 3.0, l + r)
        }
    }
    let mut prev = start;
    let mut pp = project(start);
    let (mut integral, mut turn) = (0.0, 0.0);
    for &p in ring[1..].iter().chain([&start]) {
        let next = project(p);
        let (area, lon) = edge(prev, p, pp, next, 0, &project);
        integral += area;
        turn += lon;
        prev = p;
        pp = next;
    }
    // A ring enclosing a pole winds once around longitude. Close its integral at that pole.
    if turn.abs() > 180.0 {
        let pole_sign = enclosed_pole_sign(ring, turn, to_lonlat, lat0);
        integral -= turn * wgs84_authalic_q_diff(lat0, pole_sign * 90.0);
    }
    0.5 * WGS84_B.powi(2) * integral.to_radians().abs()
}

/// Ground area of the polygon interior inside each cell, from polygon-only `coverage` over a
/// row-major window of `width` columns whose upper-left pixel is `origin`. Full cells reuse
/// `model`'s area; only partly covered cells are clipped and integrated through `to_lonlat`
/// (pixel coordinates to `(lon, lat)` degrees).
///
/// Returns `(values, has_boundary)` where `values` is `None` when no cell is partly covered and
/// `mixed` is unset (so full-cell areas times coverage are already exact), and `has_boundary`
/// reports whether any cell had partial coverage (`COV_EPS < c < 1.0`).
pub(crate) fn covered_areas<F>(
    model: &AreaModel,
    polygons: &[impl RasterPolygon],
    coverage: &[f64],
    origin: [usize; 2],
    width: usize,
    mixed: bool,
    to_lonlat: F,
) -> Result<(Option<Vec<f64>>, bool)>
where
    F: Fn(f64, f64) -> (f64, f64),
{
    if coverage.is_empty() {
        return Ok((Some(Vec::new()), false));
    }
    if width == 0 || !coverage.len().is_multiple_of(width) {
        return Err(Error::invalid("invalid polygon coverage window width"));
    }
    let has_boundary = coverage.iter().any(|&c| c > COV_EPS && c < 1.0);
    if !mixed && !has_boundary {
        return Ok((None, false));
    }
    let mut vals = Vec::with_capacity(coverage.len());
    let mut scratch = AreaClipScratch::new();
    covered_areas_into(
        |dx, dy| model.area_at(dx, dy),
        polygons,
        coverage,
        origin,
        width,
        has_boundary,
        to_lonlat,
        &mut vals,
        &mut scratch,
    )?;
    Ok((Some(vals), has_boundary))
}

/// Zero-allocation version of [`covered_areas`] that writes exact per-cell covered ground areas
/// (m²) into `out` using `scratch` for recursive Sutherland-Hodgman polygon clipping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covered_areas_into<F, A>(
    cell_area: A,
    polygons: &[impl RasterPolygon],
    coverage: &[f64],
    origin: [usize; 2],
    width: usize,
    has_boundary: bool,
    to_lonlat: F,
    out: &mut Vec<f64>,
    scratch: &mut AreaClipScratch,
) -> Result<()>
where
    F: Fn(f64, f64) -> (f64, f64),
    A: Fn(usize, usize) -> f64,
{
    out.clear();
    if coverage.is_empty() {
        return Ok(());
    }
    if width == 0 || !coverage.len().is_multiple_of(width) {
        return Err(Error::invalid("invalid polygon coverage window width"));
    }
    let height = coverage.len() / width;
    out.resize(coverage.len(), 0.0);
    for dy in 0..height {
        let row_off = dy * width;
        for dx in 0..width {
            let idx = row_off + dx;
            out[idx] = if coverage[idx] == 1.0 {
                cell_area(dx, dy)
            } else {
                0.0
            };
        }
    }
    let partial = |c: f64| c > COV_EPS && c < 1.0;
    if has_boundary {
        let [x, y] = origin;
        let bounds = [x, y, x + width, y + height];
        for poly in polygons {
            for (i, ring) in poly.as_ref().iter().enumerate() {
                visit_boundary_ring(
                    ring,
                    bounds,
                    scratch,
                    &|x0, y0, x1, y1| {
                        (y0..y1).any(|r| {
                            let off = (r - y) * width;
                            coverage[off + x0 - x..off + x1 - x]
                                .iter()
                                .any(|&c| partial(c))
                        })
                    },
                    &mut |c, r, clipped| {
                        let area = ground_area(clipped, &to_lonlat);
                        out[(r - y) * width + c - x] += if poly.is_hole(i) { -area } else { area };
                    },
                );
            }
        }
    }
    for area in out.iter_mut() {
        if !area.is_finite() {
            return Err(Error::geometry("non-finite covered polygon area"));
        }
        *area = area.max(0.0);
    }
    Ok(())
}

// Partition the window along grid lines, passing only the surviving ring fragments
// to each child via `scratch.pool`. This avoids re-clipping a long ring from scratch
// at every boundary cell and performs zero heap allocations once `scratch` is warmed up.
fn visit_boundary_ring(
    ring: &[Pt],
    [x, y, end_x, end_y]: [usize; 4],
    scratch: &mut AreaClipScratch,
    needed: &impl Fn(usize, usize, usize, usize) -> bool,
    visit: &mut impl FnMut(usize, usize, &[Pt]),
) {
    if !needed(x, y, end_x, end_y) {
        return;
    }
    clip_ring_into(
        ring,
        [x as f64, y as f64, end_x as f64, end_y as f64],
        &mut scratch.tmp_a,
        &mut scratch.tmp_b,
    );
    if scratch.tmp_a.len() < 3 {
        return;
    }
    let (w, h) = (end_x - x, end_y - y);
    if w == 1 && h == 1 {
        visit(x, y, &scratch.tmp_a);
        return;
    }
    let start = scratch.pool.len();
    scratch.pool.extend_from_slice(&scratch.tmp_a);
    let end = scratch.pool.len();
    if w >= h {
        let mid = x + w / 2;
        visit_boundary_from_pool(scratch, start..end, [x, y, mid, end_y], needed, visit);
        visit_boundary_from_pool(scratch, start..end, [mid, y, end_x, end_y], needed, visit);
    } else {
        let mid = y + h / 2;
        visit_boundary_from_pool(scratch, start..end, [x, y, end_x, mid], needed, visit);
        visit_boundary_from_pool(scratch, start..end, [x, mid, end_x, end_y], needed, visit);
    }
    scratch.pool.truncate(start);
}

fn visit_boundary_from_pool(
    scratch: &mut AreaClipScratch,
    range: Range<usize>,
    [x, y, end_x, end_y]: [usize; 4],
    needed: &impl Fn(usize, usize, usize, usize) -> bool,
    visit: &mut impl FnMut(usize, usize, &[Pt]),
) {
    if !needed(x, y, end_x, end_y) {
        return;
    }
    clip_ring_into(
        &scratch.pool[range],
        [x as f64, y as f64, end_x as f64, end_y as f64],
        &mut scratch.tmp_a,
        &mut scratch.tmp_b,
    );
    if scratch.tmp_a.len() < 3 {
        return;
    }
    let (w, h) = (end_x - x, end_y - y);
    if w == 1 && h == 1 {
        visit(x, y, &scratch.tmp_a);
        return;
    }
    let start = scratch.pool.len();
    scratch.pool.extend_from_slice(&scratch.tmp_a);
    let end = scratch.pool.len();
    if w >= h {
        let mid = x + w / 2;
        visit_boundary_from_pool(scratch, start..end, [x, y, mid, end_y], needed, visit);
        visit_boundary_from_pool(scratch, start..end, [mid, y, end_x, end_y], needed, visit);
    } else {
        let mid = y + h / 2;
        visit_boundary_from_pool(scratch, start..end, [x, y, end_x, mid], needed, visit);
        visit_boundary_from_pool(scratch, start..end, [x, mid, end_x, end_y], needed, visit);
    }
    scratch.pool.truncate(start);
}

#[cfg(test)]
fn visit_boundary(
    ring: &[Pt],
    bounds: [usize; 4],
    needed: &impl Fn(usize, usize, usize, usize) -> bool,
    visit: &mut impl FnMut(usize, usize, &[Pt]),
) {
    let mut scratch = AreaClipScratch::new();
    visit_boundary_ring(ring, bounds, &mut scratch, needed, visit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_cells_clip_open_and_closed_rings() {
        let mut ring = vec![[-1., -1.], [1.5, -1.], [1.5, 2.], [-1., 2.]];
        for _ in 0..2 {
            let mut areas = [0.; 3];
            visit_boundary(
                &ring,
                [0, 0, 3, 1],
                &|_, _, _, _| true,
                &mut |x, y, points| {
                    assert_eq!(y, 0);
                    areas[x] = ground_area(points, &|x, y| (x, y));
                },
            );
            let full = crate::wgs84::geographic_cell_area_m2([0., 0.], [1., 1.]);
            assert!((areas[0] / full - 1.).abs() < 1e-12);
            assert!((areas[1] / full - 0.5).abs() < 1e-12);
            assert_eq!(areas[2], 0.);
            ring.push(ring[0]);
        }
    }

    #[test]
    fn touching_and_outside_rings_contribute_no_area() {
        for left in [1., 5.] {
            let ring = [[left, 0.], [left + 1., 0.], [left + 1., 1.], [left, 1.]];
            let mut area = 0.;
            visit_boundary(
                &ring,
                [0, 0, 1, 1],
                &|_, _, _, _| true,
                &mut |_, _, points| {
                    area += ground_area(points, &|x, y| (x, y));
                },
            );
            assert_eq!(area, 0.);
        }
    }

    #[test]
    fn polar_cap_and_quarter_cap_match_geographic_area() {
        let cap = crate::wgs84::geographic_cell_area_m2([0., 89.99], [360., 90.]);
        // Map the square perimeter to a parallel enclosing the pole.
        let ring = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
        let area = ground_area(&ring, &|x, y| {
            (y.atan2(x).to_degrees(), 90. - 0.01 * x.abs().max(y.abs()))
        });
        assert!((area / cap - 1.).abs() < 1e-12);

        let sector = [[0., 89.99], [90., 89.99], [90., 90.], [0., 90.]];
        let area = ground_area(&sector, &|lon, lat| (lon, lat));
        assert!((area / cap - 0.25).abs() < 1e-12);
    }

    #[test]
    fn polar_ring_area_is_invariant_to_starting_vertex_across_equator() {
        // Synthetic polar projection centered at the South Pole: radius r maps linearly to
        // latitude (-90° + r * 90°), so r = 1.0 is the equator and r = 1.1 is +9°N.
        let to_lonlat = |x: f64, y: f64| {
            let r = x.hypot(y);
            let lon = x.atan2(y).to_degrees();
            let lat = (-90.0 + r * 90.0).min(89.9);
            (lon, lat)
        };
        // Vertex 0 is north of the equator (lat = +9°), while vertices 1..3 are near -72°S.
        let ring = [[1.1, 0.0], [0.0, 0.2], [-0.2, 0.0], [0.0, -0.2]];
        let a0 = ground_area(&ring, &to_lonlat);
        for rot in 1..ring.len() {
            let rotated: Vec<Pt> = (0..ring.len())
                .map(|i| ring[(i + rot) % ring.len()])
                .collect();
            let ar = ground_area(&rotated, &to_lonlat);
            assert!(
                (a0 - ar).abs() / a0 < 1e-6,
                "rotation {rot} changed polar ring area: a0={a0}, ar={ar}"
            );
        }
        let mut reversed = ring.to_vec();
        reversed.reverse();
        let arev = ground_area(&reversed, &to_lonlat);
        assert!((a0 - arev).abs() / a0 < 1e-6);
    }

    #[test]
    fn polar_ground_area_does_not_cancel_near_poles() {
        // Issue #115: lon [0°, 1°], lat [89.9999995°, 90°] has true area ~2.722e-5 m².
        // Direct `wgs84_authalic_q(lat) - q0` cancels to 0.0 because both sines round to 1.0.
        let north_ring = [
            [0.0, 89.999_999_5],
            [1.0, 89.999_999_5],
            [1.0, 90.0],
            [0.0, 90.0],
        ];
        let north_area = ground_area(&north_ring, &|lon, lat| (lon, lat));
        let expected_north =
            crate::wgs84::geographic_cell_area_m2([0.0, 89.999_999_5], [1.0, 90.0]);
        assert!(
            north_area > 2.7e-5 && north_area < 2.75e-5,
            "expected ~2.722e-5 m², got {north_area:e}"
        );
        assert!(
            (north_area - expected_north).abs() / expected_north < 1e-12,
            "north polar area mismatch: got {north_area:e}, expected {expected_north:e}"
        );

        // Symmetric check at the South Pole: lat [-90°, -89.9999995°].
        let south_ring = [
            [0.0, -90.0],
            [1.0, -90.0],
            [1.0, -89.999_999_5],
            [0.0, -89.999_999_5],
        ];
        let south_area = ground_area(&south_ring, &|lon, lat| (lon, lat));
        assert!(
            (south_area - expected_north).abs() / expected_north < 1e-12,
            "south polar area mismatch: got {south_area:e}, expected {expected_north:e}"
        );
    }
}
