//! Physical area of polygon interiors clipped to pixel cells.

use crate::coverage::{AreaModel, COV_EPS, wgs84_authalic_q};
use crate::error::{Error, Result};
use crate::polygon::Polygon;
use isoline::geom::sutherland_hodgman_clip_ring;
use pure_proj::geodesic::WGS84_B;

type Pt = [f64; 2];

/// Integrate -q(latitude) d(longitude) around the clipped ring. Subdivide curved
/// edges in pixel space and compare the one- and two-chord trapezoid integrals.
fn ground_area(ring: &[Pt], to_lonlat: &impl Fn(f64, f64) -> (f64, f64)) -> f64 {
    let Some(&start) = ring.first() else {
        return 0.0;
    };
    let (_, lat) = to_lonlat(start[0], start[1]);
    let q0 = wgs84_authalic_q(lat.to_radians());
    let project = |[x, y]: Pt| {
        let (lon, lat) = to_lonlat(x, y);
        [lon, wgs84_authalic_q(lat.to_radians()) - q0]
    };
    fn edge(a: Pt, b: Pt, pa: Pt, pb: Pt, depth: u32, project: &impl Fn(Pt) -> Pt) -> (f64, f64) {
        let m = [a[0].midpoint(b[0]), a[1].midpoint(b[1])];
        let pm = project(m);
        let dlon = |x: f64, y: f64| {
            let d = y - x;
            if d.abs() > 180.0 {
                (d + 180.0).rem_euclid(360.0) - 180.0
            } else {
                d
            }
        };
        let l = dlon(pa[0], pm[0]);
        let r = dlon(pm[0], pb[0]);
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
        integral -= turn * (wgs84_authalic_q(lat.signum() * std::f64::consts::FRAC_PI_2) - q0);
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
    polygons: &[Polygon],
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
    let partial = |c: f64| c > COV_EPS && c < 1.0;
    let has_boundary = coverage.iter().any(|&c| partial(c));
    if !mixed && !has_boundary {
        return Ok((None, false));
    }
    let mut vals: Vec<_> = coverage
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            if c == 1.0 {
                model.area_at(i % width, i / width)
            } else {
                0.0
            }
        })
        .collect();
    if has_boundary {
        let [x, y] = origin;
        let bounds = [x, y, x + width, y + coverage.len() / width];
        for poly in polygons {
            for (i, ring) in poly.iter().enumerate() {
                let finite_ring: Vec<Pt>;
                let eff_ring: &[Pt] = if ring
                    .iter()
                    .all(|&[rx, ry]| rx.is_finite() && ry.is_finite())
                {
                    ring
                } else {
                    finite_ring = ring
                        .iter()
                        .copied()
                        .filter(|&[rx, ry]| rx.is_finite() && ry.is_finite())
                        .collect();
                    &finite_ring
                };
                visit_boundary(
                    eff_ring,
                    bounds,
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
                        vals[(r - y) * width + c - x] += if i == 0 { area } else { -area };
                    },
                );
            }
        }
    }
    for area in &mut vals {
        if !area.is_finite() {
            return Err(Error::geometry("non-finite covered polygon area"));
        }
        *area = area.max(0.0);
    }
    Ok((Some(vals), has_boundary))
}

// Partition the window along grid lines, passing only the surviving ring fragments
// to each child. This avoids re-clipping a long ring from scratch at every boundary cell.
fn visit_boundary(
    ring: &[Pt],
    [x, y, end_x, end_y]: [usize; 4],
    needed: &impl Fn(usize, usize, usize, usize) -> bool,
    visit: &mut impl FnMut(usize, usize, &[Pt]),
) {
    if !needed(x, y, end_x, end_y) {
        return;
    }
    let clipped =
        sutherland_hodgman_clip_ring(ring, x as f64, y as f64, end_x as f64, end_y as f64);
    if clipped.len() < 3 {
        return;
    }
    let (w, h) = (end_x - x, end_y - y);
    if w == 1 && h == 1 {
        visit(x, y, &clipped);
    } else if w >= h {
        let mid = x + w / 2;
        visit_boundary(&clipped, [x, y, mid, end_y], needed, visit);
        visit_boundary(&clipped, [mid, y, end_x, end_y], needed, visit);
    } else {
        let mid = y + h / 2;
        visit_boundary(&clipped, [x, y, end_x, mid], needed, visit);
        visit_boundary(&clipped, [x, mid, end_x, end_y], needed, visit);
    }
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
}
