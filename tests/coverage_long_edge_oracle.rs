//! Differential oracle for `Coverage::rasterize_polygon` on long polygon edges that start
//! and/or end far outside the rasterization window (e.g., continental/global polygons
//! rasterized onto a local tile window).
//!
//! References:
//! - Exact analytical Green's-theorem cell areas across edge scales `L ∈ [10, 1e150]`,
//!   both CCW and CW orientations, vertical/diagonal/sloped lines, and offset windows.
//! - Pinned Shapely 2.2.0 / GEOS 3.14.1 exact polygon-box intersection areas.
//!
//! Replay:
//! ```text
//! cargo test --test coverage_long_edge_oracle
//! ```

use exactcover::{Coverage, Window};

#[test]
fn long_edge_rasterize_matches_exact_analytical_areas() {
    let win = Window::new(0, 0, 4, 4);
    let offset_win = Window::new(1000, 2000, 4, 4);
    let scales = [
        10.0_f64, 1e4, 1e8, 1e12, 1e14, 1e15, 1e16, 1e20, 1e100, 1e150,
    ];

    let diag_expected = |c: usize, r: usize| -> f64 {
        if c < r {
            1.0
        } else if c == r {
            0.5
        } else {
            0.0
        }
    };
    let vert_expected = |c: usize, _r: usize| -> f64 {
        if c == 0 {
            1.0
        } else if c == 1 {
            0.5
        } else {
            0.0
        }
    };
    // Exact cell areas for the half-plane `x <= (y + 1) / 2` (line `y = 2x - 1`) over [0..4] x [0..4].
    let sloped_expected: [[f64; 4]; 4] = [
        [0.75, 0.0, 0.0, 0.0],
        [1.0, 0.25, 0.0, 0.0],
        [1.0, 0.75, 0.0, 0.0],
        [1.0, 1.0, 0.25, 0.0],
    ];

    let mut failures = Vec::new();
    let mut total = 0usize;

    type AnalyticalCase = (
        &'static str,
        Window,
        Vec<Vec<[f64; 2]>>,
        Box<dyn Fn(usize, usize) -> f64>,
    );

    for &l in &scales {
        let mut diag_sym_ccw = vec![[-l, -l], [l, l], [-l, l], [-l, -l]];
        let mut diag_sym_cw = diag_sym_ccw.clone();
        diag_sym_cw.reverse();

        let diag_asym_ccw = vec![[-l, -l], [2.0 * l, 2.0 * l], [-l, 2.0 * l], [-l, -l]];
        let mut diag_asym_cw = diag_asym_ccw.clone();
        diag_asym_cw.reverse();

        let vert_ccw = vec![[-l, -l], [1.5, -l], [1.5, l], [-l, l], [-l, -l]];
        let mut vert_cw = vert_ccw.clone();
        vert_cw.reverse();

        // Line y = 2x - 1: passes through (-L, -2L - 1) and (L, 2L - 1) -> x = (y + 1) / 2.
        let sloped_ccw = vec![
            [-l, -2.0 * l - 1.0],
            [l, 2.0 * l - 1.0],
            [-l, 2.0 * l - 1.0],
            [-l, -2.0 * l - 1.0],
        ];

        let offset_diag = vec![
            [1000.0 - l, 2000.0 - l],
            [1000.0 + l, 2000.0 + l],
            [1000.0 - l, 2000.0 + l],
            [1000.0 - l, 2000.0 - l],
        ];

        // Also ensure closed/open parity for diag_sym_ccw
        diag_sym_ccw.pop();

        let mut cases: Vec<AnalyticalCase> = vec![
            (
                "diag_sym_ccw",
                win,
                vec![diag_sym_ccw],
                Box::new(diag_expected),
            ),
            (
                "diag_sym_cw",
                win,
                vec![diag_sym_cw],
                Box::new(diag_expected),
            ),
            (
                "diag_asym_ccw",
                win,
                vec![diag_asym_ccw],
                Box::new(diag_expected),
            ),
            (
                "diag_asym_cw",
                win,
                vec![diag_asym_cw],
                Box::new(diag_expected),
            ),
            (
                "vert_x1.5_ccw",
                win,
                vec![vert_ccw],
                Box::new(vert_expected),
            ),
            ("vert_x1.5_cw", win, vec![vert_cw], Box::new(vert_expected)),
        ];
        // Only include shifted lines when the offset is still representable in f64 at scale L.
        if (2.0 * l - 1.0) != 2.0 * l {
            cases.push((
                "sloped_2x_minus_1",
                win,
                vec![sloped_ccw],
                Box::new(move |c, r| sloped_expected[r][c]),
            ));
        }
        if (2000.0 + l) != l && (1000.0 + l) != l {
            cases.push((
                "offset_window_diag",
                offset_win,
                vec![offset_diag],
                Box::new(diag_expected),
            ));
        }

        for (label, w, poly, expected_fn) in cases {
            total += 1;
            let cov = Coverage::rasterize_polygon(&poly, w).unwrap();
            let mut max_err = 0.0_f64;
            let mut worst = String::new();
            for r in 0..4 {
                for c in 0..4 {
                    let got = cov.at(c, r);
                    let want = expected_fn(c, r);
                    let err = (got - want).abs();
                    if !got.is_finite() || err > max_err {
                        max_err = if got.is_finite() { err } else { f64::INFINITY };
                        worst = format!("({c},{r}) got={got} want={want}");
                    }
                }
            }
            if max_err > 1e-9 {
                failures.push(format!(
                    "{label} L={l:.0e}: max_err={max_err:.3e} ({worst})"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "Long-edge coverage oracle failed {}/{total} cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn long_edge_polygons_match_shapely_2_2_0_geos_3_14_1() {
    // Reference cell areas pinned to Shapely 2.2.0 / GEOS 3.14.1 (`poly.intersection(box(c, r, c+1, r+1)).area`).
    type ShapelyCase = (&'static str, Window, Vec<Vec<[f64; 2]>>, [f64; 16]);
    let cases: [ShapelyCase; 3] = [
        (
            "long_tilted_with_hole_1e12",
            Window::new(0, 0, 4, 4),
            vec![
                vec![[-1e12, -5e11 + 0.25], [1e12, 5e11 + 0.25], [-1e12, 1e12]],
                vec![[0.5, 1.5], [1.5, 1.5], [1.5, 2.5], [0.5, 2.5]],
            ],
            [
                0.5, 0.0625, 0.0, 0.0, 0.75, 0.6875, 0.5, 0.0625, 0.75, 0.75, 1.0, 0.9375, 1.0,
                1.0, 1.0, 1.0,
            ],
        ),
        (
            "long_steep_sliver_1e14",
            Window::new(0, 0, 4, 4),
            vec![vec![
                [-1e14, -3e14 + 1.0],
                [1e14, 3e14 + 1.0],
                [1e14 + 0.5, 3e14 + 1.0],
                [-1e14 + 0.5, -3e14 + 1.0],
            ]],
            [
                1.0 / 3.0,
                0.0,
                0.0,
                0.0,
                0.5,
                0.0,
                0.0,
                0.0,
                11.0 / 24.0,
                1.0 / 24.0,
                0.0,
                0.0,
                1.0 / 6.0,
                1.0 / 3.0,
                0.0,
                0.0,
            ],
        ),
        (
            "offset_window_long_diag_1e12",
            Window::new(1000, 2000, 4, 4),
            vec![vec![
                [1000.0 - 1e12, 2000.0 - 1e12],
                [1000.0 + 1e12, 2000.0 + 1e12],
                [1000.0 - 1e12, 2000.0 + 1e12],
            ]],
            [
                0.5, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0, 0.5,
            ],
        ),
    ];

    let mut failures = Vec::new();
    for (name, win, poly, expected) in cases {
        let cov = Coverage::rasterize_polygon(&poly, win).unwrap();
        for (idx, &want) in expected.iter().enumerate() {
            let got = cov.as_slice()[idx];
            if !got.is_finite() || (got - want).abs() > 1e-9 {
                failures.push(format!("{name} cell {idx}: got={got} want={want}"));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "Shapely differential oracle failed {} cells:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
