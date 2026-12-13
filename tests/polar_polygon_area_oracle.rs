//! Differential and invariance oracle for polar-enclosing polygon area integration
//! (`Zone::integrate_area_with` / `polygon_area::ground_area`).
//!
//! Independent references:
//! - Exact equal-area invariant of Polar Lambert Azimuthal Equal-Area (`EPSG:6931` North,
//!   `EPSG:6932` South): `ground_area_m2 == projected_area_m2` globally (including rings
//!   enclosing a pole with vertices crossing the equator or lying wholly in the opposite
//!   hemisphere).
//! - Pinned `PROJ 9.8.1` (`pyproj 3.8.0`, `Geod(ellps="WGS84")`) reference areas for
//!   `EPSG:3031` (Antarctic Polar Stereographic) and `EPSG:3413` (NSIDC Sea Ice Polar
//!   Stereographic North).
//! - Vertex-rotation and winding-reversal invariance.
//! - Deterministic `SplitMix64` sweep (`seed = 2026_1213_1552`).

use exactcover::{Affine2D, CellAreas, Grid, GridKind, PolygonMask, ZoneGeometry};
use pure_proj::{CrsModel, Transformer};

fn shoelace_area(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

fn integrate_ring(epsg: u32, px_scale: f64, open_ring: &[[f64; 2]]) -> f64 {
    let crs = CrsModel::from_epsg(epsg).unwrap();
    let wgs84 = CrsModel::from_epsg(4326).unwrap();
    let inv = Transformer::new(crs, wgs84);
    let aff = Affine2D {
        a: px_scale,
        b: 0.0,
        c: -2.5 * px_scale,
        d: 0.0,
        e: -px_scale,
        f: 2.5 * px_scale,
    };
    let grid = Grid::new(aff, 5, 5, GridKind::Planar).unwrap();
    let mut closed = open_ring.to_vec();
    closed.push(open_ring[0]);
    let geom = ZoneGeometry::Polygon(vec![closed]);
    let mask = PolygonMask::from_geometry(&geom).unwrap();
    let zone = mask.project(&grid);
    let win = zone.window().unwrap();
    // Follow exactcover's crs_to_lonlat contract: return NaN for out-of-domain points
    // (e.g., half-pixel polar stencil points beyond the LAEA antipodal disk).
    let to_ll = |x: f64, y: f64| inv.point(x, y).unwrap_or((f64::NAN, f64::NAN));
    let cells = CellAreas::from_mapping(&grid, win, to_ll);
    zone.integrate_area_with(&cells, to_ll).unwrap().total()
}

#[test]
fn polar_stereographic_teardrop_rotation_and_reversal_match_proj_9_8_1() {
    // Teardrop enclosing the pole with vertex 0 just across the equator (~1.07° into the
    // opposite hemisphere) and vertices 1..3 near ±72°.
    let pts = [
        [12_600_000.0, 0.0],
        [0.0, 2_000_000.0],
        [-2_000_000.0, 0.0],
        [0.0, -2_000_000.0],
    ];
    // Pinned PROJ 9.8.1 Geod(ellps="WGS84") densified polygon areas (m²).
    let expected = [
        (3031u32, 24_776_788_533_840.53_f64),
        (3413u32, 24_901_111_171_385.00_f64),
    ];

    for (epsg, ref_area) in expected {
        for rev in [false, true] {
            for rot in 0..pts.len() {
                let mut ring: Vec<[f64; 2]> =
                    (0..pts.len()).map(|i| pts[(i + rot) % pts.len()]).collect();
                if rev {
                    ring.reverse();
                }
                let got = integrate_ring(epsg, 40_000_000.0, &ring);
                let rel = (got - ref_area).abs() / ref_area;
                assert!(
                    rel < 1e-4,
                    "EPSG:{epsg} rev={rev} rot={rot}: got={got:.2} ref={ref_area:.2} rel_err={rel:.3e}"
                );
            }
        }
    }
}

#[test]
fn polar_laea_equal_area_invariant_across_equator_and_super_hemisphere_caps() {
    // In Polar LAEA (EPSG:6931 North, EPSG:6932 South), the equator sits at radius
    // r_eq = sqrt(2) * R_q ≈ 9_010_018 m, and the antipode at 2 * R_q ≈ 12_742_018 m.
    // Every polygon inside the projection disk must satisfy ground_area == projected_area,
    // even when one vertex or ALL vertices cross into the opposite hemisphere (>50% of Earth).
    let shapes: &[(&str, &[[f64; 2]])] = &[
        (
            "teardrop_one_vertex_past_equator",
            &[
                [9_400_000.0, 0.0],
                [0.0, 2_000_000.0],
                [-2_000_000.0, 0.0],
                [0.0, -2_000_000.0],
            ],
        ),
        (
            "diamond_vertex_on_equator",
            &[
                [9_010_018.0, 0.0],
                [0.0, 3_000_000.0],
                [-3_000_000.0, 0.0],
                [0.0, -3_000_000.0],
            ],
        ),
        (
            "super_hemisphere_all_vertices_opposite_hemisphere",
            &[
                [9_500_000.0, 0.0],
                [0.0, 9_500_000.0],
                [-9_500_000.0, 0.0],
                [0.0, -9_500_000.0],
            ],
        ),
    ];

    for epsg in [6931u32, 6932u32] {
        for &(name, pts) in shapes {
            let expected = shoelace_area(pts);
            for rev in [false, true] {
                for rot in 0..pts.len() {
                    let mut ring: Vec<[f64; 2]> =
                        (0..pts.len()).map(|i| pts[(i + rot) % pts.len()]).collect();
                    if rev {
                        ring.reverse();
                    }
                    let got = integrate_ring(epsg, 30_000_000.0, &ring);
                    let rel = (got - expected).abs() / expected;
                    assert!(
                        rel < 1e-4,
                        "EPSG:{epsg} {name} rev={rev} rot={rot}: got={got:.2} expected={expected:.2} rel_err={rel:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn seeded_polar_laea_cross_equator_equal_area_sweep() {
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }
    }
    let mut rng = Rng(2026_1213_1552);

    let mut failures = 0usize;
    let mut worst_rel = 0.0_f64;
    let total_cases = 100usize;

    for i in 0..total_cases {
        let epsg = if i % 2 == 0 { 6931u32 } else { 6932u32 };
        let n_verts = 3 + ((rng.next_u64() as usize) % 6); // 3..=8 vertices
        let base_angle = rng.next_f64() * std::f64::consts::TAU;
        let mut pts = Vec::with_capacity(n_verts);
        for k in 0..n_verts {
            let theta = base_angle
                + (k as f64) * std::f64::consts::TAU / (n_verts as f64)
                + (rng.next_f64() - 0.5) * 0.25;
            // Radius in [1.5e6, 10.2e6]: crosses the equator (r_eq ≈ 9.01e6) frequently while
            // staying well inside the antipodal disk (2*R_q ≈ 12.74e6).
            let r = if k == 0 && i % 3 == 0 {
                9_200_000.0 + rng.next_f64() * 800_000.0
            } else {
                1_500_000.0 + rng.next_f64() * 8_500_000.0
            };
            pts.push([r * theta.cos(), r * theta.sin()]);
        }
        if (rng.next_u64() & 1) == 1 {
            pts.reverse();
        }
        let expected = shoelace_area(&pts);
        let got = integrate_ring(epsg, 30_000_000.0, &pts);
        let rel = (got - expected).abs() / expected;
        worst_rel = worst_rel.max(rel);
        if !rel.is_finite() || rel > 1e-4 {
            failures += 1;
        }
    }

    assert_eq!(
        failures, 0,
        "{failures}/{total_cases} seeded polar LAEA cross-equator polygons failed (worst rel_err={worst_rel:.3e})"
    );
}
