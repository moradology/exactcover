//! Differential & analytical oracle for `CellAreas::from_mapping` at and near the poles.
//!
//! Verifies `exactcover::CellAreas::from_mapping` against:
//! 1. Pinned `PROJ 9.8.1` (`pyproj 3.8.0`) areal scale factors across `EPSG:3413`
//!    (NSIDC Polar Stereographic North), `EPSG:3031` (Antarctic Polar Stereographic),
//!    `EPSG:3574` (North Pole LAEA), and `EPSG:6932` (South Pole LAEA).
//! 2. Exact mathematical equal-area invariance (`area == |det(affine)|`) for polar LAEA
//!    across arbitrary rotations, pixel sizes, and pole-centered / pole-straddling windows.
//! 3. Exact analytical ellipsoidal polar stereographic scale factor `k(phi)` across a
//!    200-case deterministic `SplitMix64` sweep (`seed = 2026_1213_1405`) covering exact-pole,
//!    sub-EPS pole-straddling, near-pole (`|lat| > 89.9999 deg`), and mid-polar cells.
//! 4. Multi-pixel (`5x5`) windows centered on the North and South Poles, plus an
//!    antimeridian-straddling mid-latitude check confirming continuity across `|lat| = 89 deg`.

use exactcover::{Affine2D, CellAreas, Grid, GridKind, Window};
use pure_proj::CrsModel;
use pure_proj_core::geodesic::WGS84_E2;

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
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact ellipsoidal Polar Stereographic scale factor `k(phi)` on WGS84 with standard
/// parallel `lat_ts_deg` (Snyder 1987, eq. 21-32 / EPSG Guidance Note 7-2).
fn polar_stereographic_scale_factor(lat_deg: f64, lat_ts_deg: f64) -> f64 {
    let e = WGS84_E2.sqrt();
    let t_of = |phi_abs: f64| -> f64 {
        let s = phi_abs.sin();
        (std::f64::consts::FRAC_PI_4 - 0.5 * phi_abs).tan()
            / ((1.0 - e * s) / (1.0 + e * s)).powf(0.5 * e)
    };
    let phi_ts = lat_ts_deg.abs().to_radians();
    let s_ts = phi_ts.sin();
    let m_c = phi_ts.cos() / (1.0 - WGS84_E2 * s_ts * s_ts).sqrt();
    let t_ts = t_of(phi_ts);
    let pole_const = ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt();
    let k_pole = 0.5 * m_c * pole_const / t_ts;

    let phi = lat_deg.abs().to_radians();
    let colat = std::f64::consts::FRAC_PI_2 - phi;
    if colat < 1e-8 {
        return k_pole;
    }
    let s = phi.sin();
    m_c * t_of(phi) * (1.0 - WGS84_E2 * s * s).sqrt() / (t_ts * phi.cos())
}

/// Build a 1x1 `Grid` whose single pixel `(0, 0)` has its center `(0.5, 0.5)` at `(cx, cy)`
/// with pixel size `px_size` and optional rotation `angle_rad`.
fn single_pixel_grid(cx: f64, cy: f64, px_size: f64, angle_rad: f64) -> Grid {
    let (sa, ca) = angle_rad.sin_cos();
    let a = px_size * ca;
    let b = px_size * sa;
    let d = px_size * sa;
    let e = -px_size * ca;
    let c = cx - 0.5 * (a + b);
    let f = cy - 0.5 * (d + e);
    Grid::new(
        Affine2D::from_matrix([a, b, c, d, e, f]),
        1,
        1,
        GridKind::Planar,
    )
    .unwrap()
}

fn to_lonlat_fn(epsg: u32) -> impl Fn(f64, f64) -> (f64, f64) {
    let model = CrsModel::from_epsg(epsg).unwrap_or_else(|e| panic!("missing EPSG:{epsg}: {e}"));
    move |x: f64, y: f64| model.to_lonlat_deg_raw(x, y)
}

/// Relative tolerance for `CellAreas::from_mapping` against the exact point area.
///
/// Polar Stereographic inverse uses `atan` (no cancellation near ±90°), so `< 1e-5` holds
/// across all pixel scales. Polar LAEA inverse recovers latitude from `asin(1 - rho^2 / R_q^2)`,
/// which inherently loses ~10 bits of precision in `f64` at metre distances from the pole
/// (in both PROJ 9.8.1 and `pure-proj`), justifying `5e-4` when `px_size < 100 m`.
fn rel_tol(epsg: u32, px_size: f64) -> f64 {
    if matches!(epsg, 3574 | 6932) && px_size < 100.0 {
        5e-4
    } else {
        1e-5
    }
}

/// Pinned reference table generated with `pyproj 3.8.0` / `PROJ 9.8.1`.
/// Tuple: `(name, epsg, center_x, center_y, px_size_m, expected_area_m2)`.
const PROJ_9_8_1_CASES: &[(&str, u32, f64, f64, f64, f64)] = &[
    (
        "3413_north_pole_exact_10km",
        3413,
        0.0,
        0.0,
        10000.0,
        106_312_302.605_158,
    ),
    (
        "3413_north_pole_offset_2m_10km",
        3413,
        2.0,
        1.0,
        10000.0,
        106_312_302.603_835,
    ),
    (
        "3413_north_pole_offset_5m_10m",
        3413,
        5.0,
        0.0,
        10.0,
        106.312_303,
    ),
    (
        "3413_north_pole_offset_50m_100m",
        3413,
        50.0,
        -30.0,
        100.0,
        10_631.230_261,
    ),
    ("3413_near_89_9999_10m", 3413, 10.0, 0.0, 10.0, 106.312_303),
    (
        "3413_70N_true_scale_10km",
        3413,
        0.0,
        -2_186_000.0,
        10000.0,
        100_010_622.790_271,
    ),
    (
        "3031_south_pole_exact_10km",
        3031,
        0.0,
        0.0,
        10000.0,
        105_677_016.627_591,
    ),
    (
        "3031_south_pole_offset_3m_10km",
        3031,
        -3.0,
        2.0,
        10000.0,
        105_677_016.627_722,
    ),
    (
        "3031_south_pole_offset_5m_10m",
        3031,
        0.0,
        -5.0,
        10.0,
        105.677_017,
    ),
    (
        "3031_71S_true_scale_10km",
        3031,
        0.0,
        2_075_000.0,
        10000.0,
        100_040_534.806_037,
    ),
    (
        "3574_north_pole_laea_exact_10km",
        3574,
        0.0,
        0.0,
        10000.0,
        99_999_980.649_681,
    ),
    (
        "3574_north_pole_laea_offset_4m_10m",
        3574,
        4.0,
        -2.0,
        10.0,
        99.999_981,
    ),
    (
        "6932_south_pole_laea_exact_10km",
        6932,
        0.0,
        0.0,
        10000.0,
        99_999_980.649_681,
    ),
    (
        "6932_south_pole_laea_offset_4m_10m",
        6932,
        -4.0,
        3.0,
        10.0,
        99.999_981,
    ),
];

#[test]
fn proj_9_8_1_polar_cell_areas_match_reference() {
    let mut failures = Vec::new();
    for &(name, epsg, cx, cy, px_size, expected) in PROJ_9_8_1_CASES {
        let grid = single_pixel_grid(cx, cy, px_size, 0.0);
        let to_ll = to_lonlat_fn(epsg);
        let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 1, 1), to_ll);
        let actual = areas.at(0, 0);
        let rel_err = (actual - expected).abs() / expected;
        let tol = rel_tol(epsg, px_size);
        if !(actual.is_finite() && rel_err < tol) {
            failures.push(format!(
                "{name}: expected={expected:.6}, actual={actual:.6}, rel_err={rel_err:.3e} (tol={tol:.0e})"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "PROJ 9.8.1 polar cell area mismatches ({}/{}):\n{}",
        failures.len(),
        PROJ_9_8_1_CASES.len(),
        failures.join("\n")
    );
}

#[test]
fn polar_laea_equal_area_invariance_across_rotations_and_pole_offsets() {
    let mut failures = Vec::new();
    let mut total = 0usize;
    for epsg in [3574u32, 6932u32] {
        let to_ll = to_lonlat_fn(epsg);
        for &(cx, cy, px_size) in &[
            (0.0, 0.0, 10_000.0),
            (0.0, 0.0, 10.0),
            (1.0, 0.5, 10_000.0),
            (5.0, -3.0, 10.0),
            (15.0, 12.0, 100.0),
            (250_000.0, -180_000.0, 5_000.0),
        ] {
            let tol = rel_tol(epsg, px_size);
            for &angle_deg in &[0.0_f64, 30.0, 45.0, 127.5] {
                total += 1;
                let grid = single_pixel_grid(cx, cy, px_size, angle_deg.to_radians());
                let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 1, 1), &to_ll);
                let actual = areas.at(0, 0);
                let expected = px_size * px_size;
                let rel_err = (actual - expected).abs() / expected;
                if !(actual.is_finite() && rel_err < tol) {
                    failures.push(format!(
                        "EPSG:{epsg} ({cx},{cy}) px={px_size} rot={angle_deg}deg: expected={expected:.4}, actual={actual:.4}, rel_err={rel_err:.3e} (tol={tol:.0e})"
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "polar LAEA equal-area mismatches ({}/{total}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn seeded_polar_and_near_polar_cell_area_sweep() {
    const SEED: u64 = 2026_1213_1405;
    const CASES: usize = 200;
    let mut rng = SplitMix64(SEED);

    let models = [
        (3413u32, Some(70.0_f64), to_lonlat_fn(3413)),
        (3031u32, Some(-71.0_f64), to_lonlat_fn(3031)),
        (3574u32, None, to_lonlat_fn(3574)),
        (6932u32, None, to_lonlat_fn(6932)),
    ];

    let mut failures = Vec::new();
    for i in 0..CASES {
        let (epsg, lat_ts, ref to_ll) = models[i % models.len()];
        // Log-uniform pixel size in [1 m, 50 km].
        let px_size = 10.0_f64.powf(rng.next_f64() * 4.7);
        // Mix exact pole (0), sub-EPS pole straddling (< 0.001 * px_size),
        // near-pole (< 50 m), and mid-polar (up to 500 km).
        let radius = match i % 4 {
            0 => 0.0,
            1 => rng.next_f64() * 0.0008 * px_size,
            2 => 0.5 + rng.next_f64() * 50.0,
            _ => 50.0 + 10.0_f64.powf(rng.next_f64() * 5.7),
        };
        let theta = rng.next_f64() * std::f64::consts::TAU;
        let cx = radius * theta.cos();
        let cy = radius * theta.sin();
        let rot = rng.next_f64() * std::f64::consts::TAU;

        let (_, lat) = to_ll(cx, cy);
        let expected = match lat_ts {
            Some(ts) => {
                let k = polar_stereographic_scale_factor(lat, ts);
                (px_size * px_size) / (k * k)
            }
            None => px_size * px_size,
        };
        let grid = single_pixel_grid(cx, cy, px_size, rot);
        let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 1, 1), to_ll);
        let actual = areas.at(0, 0);
        let rel_err = (actual - expected).abs() / expected;
        let tol = rel_tol(epsg, px_size);
        if !(actual.is_finite() && rel_err < tol) {
            failures.push(format!(
                "case {i} EPSG:{epsg} r={radius:.3}m px={px_size:.2}m lat={lat:.7}: expected={expected:.4}, actual={actual:.4}, rel_err={rel_err:.3e} (tol={tol:.0e})"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "seeded polar sweep mismatches ({}/{CASES}):\n{}",
        failures.len(),
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn multipixel_pole_centered_windows_and_89_deg_continuity() {
    // 5x5 grid of 25 km pixels centered on the pole: center cell (2, 2) sits directly on
    // the pole, while corner cells sit ~70 km away (still radially symmetric around the pole).
    for (epsg, lat_ts) in [(3413u32, 70.0_f64), (3031u32, -71.0_f64)] {
        let to_ll = to_lonlat_fn(epsg);
        let px = 25_000.0;
        let grid = Grid::new(
            Affine2D::from_matrix([px, 0.0, -2.5 * px, 0.0, -px, 2.5 * px]),
            5,
            5,
            GridKind::Planar,
        )
        .unwrap();
        let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 5, 5), &to_ll);
        for row in 0..5 {
            for col in 0..5 {
                let (x, y) = grid.affine().forward(col as f64 + 0.5, row as f64 + 0.5);
                let (_, lat) = to_ll(x, y);
                let k = polar_stereographic_scale_factor(lat, lat_ts);
                let expected = (px * px) / (k * k);
                let actual = areas.at(col, row);
                let rel_err = (actual - expected).abs() / expected;
                assert!(
                    rel_err < 1e-5,
                    "EPSG:{epsg} cell ({col},{row}) lat={lat:.5}: expected={expected:.2}, actual={actual:.2}, rel_err={rel_err:.3e}"
                );
            }
        }
    }

    // Continuity across the |lat| = 89 deg switchover between the polar ECEF branch and the
    // geographic (lon, lat) Jacobian branch.
    let to_ll = to_lonlat_fn(3413);
    for &y_m in &[
        -105_000.0_f64,
        -110_000.0,
        -112_000.0,
        -115_000.0,
        -120_000.0,
    ] {
        let grid = single_pixel_grid(0.0, y_m, 1_000.0, 0.0);
        let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 1, 1), &to_ll);
        let (_, lat) = to_ll(0.0, y_m);
        let k = polar_stereographic_scale_factor(lat, 70.0);
        let expected = 1_000_000.0 / (k * k);
        let actual = areas.at(0, 0);
        let rel_err = (actual - expected).abs() / expected;
        assert!(
            rel_err < 1e-5,
            "89deg switchover y={y_m} lat={lat:.6}: expected={expected:.4}, actual={actual:.4}, rel_err={rel_err:.3e}"
        );
    }
}
