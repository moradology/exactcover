//! Differential oracle for `CellAreas::axis_aligned` on rotated/sheared grids and
//! antimeridian-wrapping separable projections (e.g. Web Mercator `EPSG:3857` and Equirectangular).
//!
//! Compares `CellAreas::axis_aligned` against:
//! 1. `CellAreas::from_mapping` (general WGS84 Jacobian lattice) for rotated/sheared grids.
//! 2. Closed-form WGS84 authalic ellipsoidal cell area for antimeridian-crossing and global cells.
//! 3. A 50-case deterministic `SplitMix64` sweep (`seed = 2026_1213_1632`).

use exactcover::{Affine2D, CellAreas, Grid, GridKind, Window};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
const WGS84_B2: f64 = WGS84_A * WGS84_A * (1.0 - WGS84_E2);

fn web_mercator_x_to_lon_wrapped(x: f64) -> f64 {
    let raw = (x / WGS84_A).to_degrees();
    // Wrap into [-180, 180], matching typical CRS inverse projections.
    (raw + 180.0).rem_euclid(360.0) - 180.0
}

fn web_mercator_y_to_lat(y: f64) -> f64 {
    (2.0 * (y / WGS84_A).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
}

fn wgs84_authalic_q(phi_rad: f64) -> f64 {
    let e = WGS84_E2.sqrt();
    let s = phi_rad.sin();
    let es = e * s;
    s / (1.0 - es * es) + es.atanh() / e
}

fn exact_authalic_area_m2(dlon_deg: f64, lat0_deg: f64, lat1_deg: f64) -> f64 {
    let dlam = dlon_deg.abs().to_radians();
    let phi0 = lat0_deg.clamp(-90.0, 90.0).to_radians();
    let phi1 = lat1_deg.clamp(-90.0, 90.0).to_radians();
    0.5 * WGS84_B2 * dlam * (wgs84_authalic_q(phi1) - wgs84_authalic_q(phi0)).abs()
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[test]
fn rotated_and_sheared_web_mercator_axis_aligned_matches_from_mapping() {
    let win = Window::new(0, 0, 16, 16);
    let step_m = 1_000.0;
    let origin_x = 1_000_000.0;
    let origin_y = 5_000_000.0;

    let mut failures = Vec::new();
    for &angle_deg in &[0.0_f64, 15.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0, 270.0] {
        let th = angle_deg.to_radians();
        let (s, c) = th.sin_cos();
        let affine = Affine2D::from_matrix([
            step_m * c,
            step_m * s,
            origin_x,
            step_m * s,
            -step_m * c,
            origin_y,
        ]);
        let grid = Grid::new(affine, 16, 16, GridKind::Planar).unwrap();
        let got = CellAreas::axis_aligned(
            &grid,
            win,
            web_mercator_x_to_lon_wrapped,
            web_mercator_y_to_lat,
        );
        let exp = CellAreas::from_mapping(&grid, win, |x, y| {
            (web_mercator_x_to_lon_wrapped(x), web_mercator_y_to_lat(y))
        });

        for row in 0..16 {
            for col in 0..16 {
                let g = got.at(col, row);
                let e = exp.at(col, row);
                let rel = (g - e).abs() / e.max(1.0);
                if rel > 1e-4 {
                    failures.push(format!(
                        "rot={angle_deg}° ({col},{row}): got={g:.2} m² vs exp={e:.2} m² (rel={rel:.4})"
                    ));
                    break;
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "rotated Web Mercator CellAreas::axis_aligned failed ({} cases):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn antimeridian_wrapped_and_global_cells_match_exact_authalic_area() {
    // 1. Axis-aligned geographic grid whose column 0 straddles the antimeridian:
    //    col 0 spans x in [179.5, 180.5], where wrapped x_to_lon maps 179.5 -> +179.5 and 180.5 -> -179.5.
    let wrap_lon = |x: f64| (x + 180.0).rem_euclid(360.0) - 180.0;
    let grid = Grid::new(
        Affine2D::from_matrix([1.0, 0.0, 179.5, 0.0, -1.0, 10.0]),
        4,
        4,
        GridKind::Geographic,
    )
    .unwrap();
    let win = Window::new(0, 0, 4, 4);
    let areas = CellAreas::axis_aligned(&grid, win, wrap_lon, |y| y);
    for row in 0..4 {
        let got = areas.at(0, row);
        let exp = exact_authalic_area_m2(1.0, 10.0 - row as f64, 9.0 - row as f64);
        let rel = (got - exp).abs() / exp;
        assert!(
            rel < 1e-12,
            "antimeridian row {row}: got={got:.2} m² vs exact={exp:.2} m² (rel={rel:.3e})"
        );
    }

    // 2. Axis-aligned Web Mercator grid straddling ±180° (x = ±20_037_508.34 m).
    let half_circ = std::f64::consts::PI * WGS84_A;
    let step_m = 50_000.0;
    let wm_grid = Grid::new(
        Affine2D::from_matrix([
            step_m,
            0.0,
            half_circ - 0.5 * step_m,
            0.0,
            -step_m,
            1_000_000.0,
        ]),
        4,
        4,
        GridKind::Planar,
    )
    .unwrap();
    let wm_areas = CellAreas::axis_aligned(
        &wm_grid,
        win,
        web_mercator_x_to_lon_wrapped,
        web_mercator_y_to_lat,
    );
    let wm_ref = CellAreas::from_mapping(&wm_grid, win, |x, y| {
        (web_mercator_x_to_lon_wrapped(x), web_mercator_y_to_lat(y))
    });
    for row in 0..4 {
        let got = wm_areas.at(0, row);
        let exp = wm_ref.at(0, row);
        let rel = (got - exp).abs() / exp;
        assert!(
            rel < 1e-4,
            "antimeridian Web Mercator row {row}: got={got:.2} m² vs ref={exp:.2} m² (rel={rel:.3e})"
        );
    }

    // 3. 1-column global 360° geographic cell must NOT collapse to 0.0 m².
    let global_grid = Grid::new(
        Affine2D::from_matrix([360.0, 0.0, -180.0, 0.0, -90.0, 90.0]),
        1,
        2,
        GridKind::Geographic,
    )
    .unwrap();
    let global_win = Window::new(0, 0, 1, 2);
    let global_areas = CellAreas::axis_aligned(&global_grid, global_win, |x| x, |y| y);
    let north_hemi = global_areas.at(0, 0);
    let exp_hemi = exact_authalic_area_m2(360.0, 0.0, 90.0);
    assert!(
        (north_hemi - exp_hemi).abs() / exp_hemi < 1e-12,
        "1-col 360° hemisphere: got={north_hemi:.2} vs exact={exp_hemi:.2}"
    );
}

#[test]
fn seeded_rotated_sheared_and_antimeridian_sweep() {
    let mut rng = SplitMix64(2026_1213_1632);
    let win = Window::new(0, 0, 8, 8);
    let mut failures = 0usize;
    let mut worst_rel = 0.0_f64;

    for case in 0..50 {
        let angle = rng.next_f64() * std::f64::consts::TAU;
        let shear = (rng.next_f64() - 0.5) * 0.6;
        let step_m = 500.0 + rng.next_f64() * 9_500.0;
        let cx = (rng.next_f64() - 0.5) * 2.0 * std::f64::consts::PI * WGS84_A;
        let cy = (rng.next_f64() - 0.5) * 1.4e7;
        let (s, c) = angle.sin_cos();
        let affine = Affine2D::from_matrix([
            step_m * c,
            step_m * (s + shear * c),
            cx,
            step_m * s,
            step_m * (-c + shear * s),
            cy,
        ]);
        let grid = Grid::new(affine, 8, 8, GridKind::Planar).unwrap();
        let got = CellAreas::axis_aligned(
            &grid,
            win,
            web_mercator_x_to_lon_wrapped,
            web_mercator_y_to_lat,
        );
        let exp = CellAreas::from_mapping(&grid, win, |x, y| {
            (web_mercator_x_to_lon_wrapped(x), web_mercator_y_to_lat(y))
        });

        let g = got.at(4, 4);
        let e = exp.at(4, 4);
        let rel = (g - e).abs() / e.max(1.0);
        if rel > worst_rel {
            worst_rel = rel;
        }
        if rel > 1e-4 {
            failures += 1;
            if failures <= 5 {
                eprintln!("case {case}: got={g:.2} m² vs exp={e:.2} m² (rel={rel:.4})");
            }
        }
    }

    assert_eq!(
        failures, 0,
        "{failures}/50 seeded rotated/sheared cases failed (worst rel={worst_rel:.4})"
    );
}
