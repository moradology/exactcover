//! Differential oracle for [`Burner`] discrete center-point rasterization
//! (`all_touched = false`) on long polygon edges that start and/or end far outside
//! the rasterization window (e.g., continental/global polygons burned onto a local
//! tile window).
//!
//! References:
//! - Exact analytical center-in-polygon membership `(c + 0.5, r + 0.5)` across
//!   edge scales `L ∈ [10, 1e308]`, CCW & CW orientations, sloped edges
//!   (`x = y / 2`, `x = 2y`), vertical edges (`x = 1.75`), polygons with long-edge
//!   holes, offset grids, strictly-off-boundary diagonal checks, and both
//!   `BurnMode::Constant` and `BurnMode::InstanceId`.
//! - Pinned Shapely 2.2.0 / GEOS 3.14.1 `Polygon.contains(Point(c + 0.5, r + 0.5))`
//!   center-point masks.
//!
//! Replay:
//! ```text
//! cargo test --test burn_long_edge_oracle
//! ```

use exactcover::{
    Affine2D, BurnMerge, BurnMode, Burner, Grid, GridKind, LabelData, ZoneFeature, ZoneGeometry,
};

fn identity_grid(w: u32, h: u32) -> Grid {
    Grid::new(
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        },
        w,
        h,
        GridKind::Planar,
    )
    .unwrap()
}

fn offset_grid(c0: f64, r0: f64, w: u32, h: u32) -> Grid {
    Grid::new(
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: c0,
            d: 0.0,
            e: 1.0,
            f: r0,
        },
        w,
        h,
        GridKind::Planar,
    )
    .unwrap()
}

fn burn_constant_mask(grid: &Grid, rings: Vec<Vec<[f64; 2]>>) -> Vec<i32> {
    let mut burner = Burner::new(
        grid,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    )
    .unwrap();
    burner
        .push(&ZoneFeature::new(ZoneGeometry::Polygon(rings)))
        .unwrap();
    match burner.finish().unwrap().data {
        LabelData::I32(v) => v,
        other => panic!("expected LabelData::I32, got {other:?}"),
    }
}

fn burn_instance_mask(grid: &Grid, rings: Vec<Vec<[f64; 2]>>) -> Vec<u32> {
    let mut burner = Burner::new(
        grid,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap();
    burner
        .push(&ZoneFeature::new(ZoneGeometry::Polygon(rings)))
        .unwrap();
    match burner.finish().unwrap().data {
        LabelData::U32(v) => v,
        other => panic!("expected LabelData::U32, got {other:?}"),
    }
}

#[test]
fn burn_discrete_long_edge_matches_exact_analytical_centers() {
    let grid = identity_grid(4, 4);
    let offset = offset_grid(1000.0, 2000.0, 4, 4);

    // Scales span normal coordinates, f64 cancellation onset (1e14..1e16),
    // extreme far-outside vertices (1e20..1e150), and f64::MAX difference overflow (1e308).
    let scales = [
        10.0_f64, 1e4, 1e8, 1e12, 1e14, 1e15, 1e16, 1e20, 1e100, 1e150, 1e308,
    ];

    // Half-plane x <= y / 2 (every pixel center is >= 0.25 away from the boundary).
    let half_slope_expected: [i32; 16] = [
        0, 0, 0, 0, // r=0: x_hi=0.25
        1, 0, 0, 0, // r=1: x_hi=0.75
        1, 0, 0, 0, // r=2: x_hi=1.25
        1, 1, 0, 0, // r=3: x_hi=1.75
    ];

    // Half-plane x <= 2y (every pixel center is >= 0.5 away from the boundary).
    let double_slope_expected: [i32; 16] = [
        1, 0, 0, 0, // r=0: x_hi=1.0
        1, 1, 1, 0, // r=1: x_hi=3.0
        1, 1, 1, 1, // r=2: x_hi=5.0
        1, 1, 1, 1, // r=3: x_hi=7.0
    ];

    // Half-plane x <= 1.75 (every pixel center is >= 0.25 away from the boundary).
    let vert_expected: [i32; 16] = [
        1, 1, 0, 0, //
        1, 1, 0, 0, //
        1, 1, 0, 0, //
        1, 1, 0, 0, //
    ];

    // Outer box [-3L, 3L]^2 with hole x <= y / 2 (complement of half_slope_expected).
    let hole_expected: [i32; 16] = half_slope_expected.map(|v| 1 - v);

    let mut total = 0usize;
    let mut failures = Vec::new();

    for &l in &scales {
        let vert_ccw = vec![[-l, -l], [1.75, -l], [1.75, l], [-l, l], [-l, -l]];
        let mut vert_cw = vert_ccw.clone();
        vert_cw.reverse();

        type BurnCase<'a> = (&'static str, &'a Grid, Vec<Vec<[f64; 2]>>, [i32; 16]);
        let mut cases: Vec<BurnCase<'_>> = vec![
            ("vert_x1.75_ccw", &grid, vec![vert_ccw], vert_expected),
            ("vert_x1.75_cw", &grid, vec![vert_cw], vert_expected),
        ];

        // Cases with 2*L or 3*L stay finite for L <= 1e150.
        if l <= 1e150 {
            let half_slope_ccw = vec![[-l, -2.0 * l], [l, 2.0 * l], [-l, 2.0 * l], [-l, -2.0 * l]];
            let mut half_slope_cw = half_slope_ccw.clone();
            half_slope_cw.reverse();

            let double_slope_ccw =
                vec![[-2.0 * l, -l], [2.0 * l, l], [-2.0 * l, l], [-2.0 * l, -l]];
            let mut double_slope_cw = double_slope_ccw.clone();
            double_slope_cw.reverse();

            let outer_with_hole = vec![
                vec![
                    [-3.0 * l, -3.0 * l],
                    [3.0 * l, -3.0 * l],
                    [3.0 * l, 3.0 * l],
                    [-3.0 * l, 3.0 * l],
                    [-3.0 * l, -3.0 * l],
                ],
                half_slope_ccw.clone(),
            ];

            cases.push((
                "half_slope_ccw",
                &grid,
                vec![half_slope_ccw],
                half_slope_expected,
            ));
            cases.push((
                "half_slope_cw",
                &grid,
                vec![half_slope_cw],
                half_slope_expected,
            ));
            cases.push((
                "double_slope_ccw",
                &grid,
                vec![double_slope_ccw],
                double_slope_expected,
            ));
            cases.push((
                "double_slope_cw",
                &grid,
                vec![double_slope_cw],
                double_slope_expected,
            ));
            cases.push(("outer_with_hole", &grid, outer_with_hole, hole_expected));
        }

        // Offset grid test (1000 + l != l in f64 for L <= 1e15).
        if l <= 1e15 {
            let offset_half_slope = vec![
                [1000.0 - l, 2000.0 - 2.0 * l],
                [1000.0 + l, 2000.0 + 2.0 * l],
                [1000.0 - l, 2000.0 + 2.0 * l],
                [1000.0 - l, 2000.0 - 2.0 * l],
            ];
            cases.push((
                "offset_half_slope",
                &offset,
                vec![offset_half_slope],
                half_slope_expected,
            ));
        }

        for (name, g, rings, expected) in cases {
            total += 1;
            let got_const = burn_constant_mask(g, rings.clone());
            let got_inst: Vec<i32> = burn_instance_mask(g, rings)
                .into_iter()
                .map(|v| v as i32)
                .collect();
            if got_const != expected || got_inst != expected {
                failures.push(format!(
                    "{name} L={l:e}: expected {expected:?}, got_const={got_const:?}, got_inst={got_inst:?}"
                ));
            }
        }

        // Diagonal x <= y checked on strictly off-boundary pixel centers (c != r),
        // including L = 1e308 where y1 - y0 overflows f64::MAX.
        let diag_sym = vec![[-l, -l], [l, l], [-l, l], [-l, -l]];
        let mut diag_cases = vec![("diag_sym_ccw", diag_sym)];
        if l <= 1e150 {
            let mut diag_asym_cw = vec![[-l, -l], [2.0 * l, 2.0 * l], [-l, 2.0 * l], [-l, -l]];
            diag_asym_cw.reverse();
            diag_cases.push(("diag_asym_cw", diag_asym_cw));
        }
        for (name, ring) in diag_cases {
            total += 1;
            let got = burn_constant_mask(&grid, vec![ring]);
            let mut bad = false;
            for r in 0..4usize {
                for c in 0..4usize {
                    if c == r {
                        continue;
                    }
                    let exp = i32::from(c < r);
                    if got[r * 4 + c] != exp {
                        bad = true;
                    }
                }
            }
            if bad {
                failures.push(format!("{name} L={l:e} off-diagonal mismatch: got={got:?}"));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "burn_discrete_long_edge_matches_exact_analytical_centers: {}/{total} cases failed:\n{}",
        failures.len(),
        failures
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn burn_discrete_long_edge_matches_shapely_2_2_0_reference() {
    // Ground truth verified with Shapely 2.2.0 / GEOS 3.14.1:
    //   Polygon.contains(Point(c + 0.5, r + 0.5))
    // for 4x4 identity grid over [0, 4) x [0, 4).
    let grid = identity_grid(4, 4);

    // 1. Sloped half-plane y >= 2x - 1 (i.e. x <= (y + 1) / 2). No pixel center lies on edge.
    let expected_sloped: [i32; 16] = [
        1, 0, 0, 0, // r=0: x <= 0.75
        1, 0, 0, 0, // r=1: x <= 1.25
        1, 1, 0, 0, // r=2: x <= 1.75
        1, 1, 0, 0, // r=3: x <= 2.25
    ];

    // 2. Outer [-3L, 3L]^2 with sloped hole y >= 2x - 1.
    let expected_hole: [i32; 16] = [
        0, 1, 1, 1, //
        0, 1, 1, 1, //
        0, 0, 1, 1, //
        0, 0, 1, 1, //
    ];

    // 3. Diagonal strip 0.25 <= y - x <= 2.25. No pixel center lies on edge.
    let expected_strip: [i32; 16] = [
        0, 0, 0, 0, //
        1, 0, 0, 0, //
        1, 1, 0, 0, //
        0, 1, 1, 0, //
    ];

    let mut total = 0usize;
    let mut failures = Vec::new();

    // 2*L - 1 and L + 0.25 are exact in f64 up to L = 1e15.
    for &l in &[100.0_f64, 1e8, 1e12, 1e14, 1e15] {
        let sloped = vec![
            [-l, -2.0 * l - 1.0],
            [l, 2.0 * l - 1.0],
            [-l, 2.0 * l - 1.0],
            [-l, -2.0 * l - 1.0],
        ];
        let hole = vec![
            vec![
                [-3.0 * l, -3.0 * l],
                [3.0 * l, -3.0 * l],
                [3.0 * l, 3.0 * l],
                [-3.0 * l, 3.0 * l],
                [-3.0 * l, -3.0 * l],
            ],
            sloped.clone(),
        ];
        let strip = vec![
            [-l, -l + 0.25],
            [l, l + 0.25],
            [l, l + 2.25],
            [-l, -l + 2.25],
            [-l, -l + 0.25],
        ];

        for (name, rings, expected) in [
            ("shapely_sloped", vec![sloped], expected_sloped),
            ("shapely_hole", hole, expected_hole),
            ("shapely_strip", vec![strip], expected_strip),
        ] {
            let got = burn_constant_mask(&grid, rings);
            for idx in 0..16 {
                total += 1;
                if got[idx] != expected[idx] {
                    failures.push(format!(
                        "{name} L={l:e} cell ({}, {}): expected {}, got {}",
                        idx % 4,
                        idx / 4,
                        expected[idx],
                        got[idx]
                    ));
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "burn_discrete_long_edge_matches_shapely_2_2_0_reference: {}/{total} cells failed:\n{}",
        failures.len(),
        failures
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Regression oracle for #79: asymmetric long-edge crossing where `dxs = x1s - x0s`
/// loses low-order bits before the FMA determinant and produces orientation-dependent
/// intersections (`A->B = 0.0` vs `B->A = 0.6667`, exact `x = 1/12 = 0.08333...`).
#[test]
#[ignore = "tracks #79: edge_x_at_y orientation-dependent precision loss"]
fn burn_discrete_asymmetric_long_edge_orientation_invariant_79() {
    let grid = identity_grid(2, 2);
    let a = [-10_000_000_000_000_000.0_f64, -0.375];
    let b = [7_142_857_142_857_143.0_f64, 1.125];
    let c = [-10_000_000_000_000_000.0_f64, 1.125];

    let ccw = burn_constant_mask(&grid, vec![vec![a, b, c, a]]);
    let cw = burn_constant_mask(&grid, vec![vec![a, c, b, a]]);

    // Exact crossing at y = 0.5 is x = 1/12 < 0.5, so cell (0, 0) center (0.5, 0.5) is outside.
    assert_eq!(
        ccw, cw,
        "reversed ring orientation flipped pixel classification"
    );
    assert_eq!(
        ccw[0], 0,
        "cell (0, 0) center (0.5, 0.5) is strictly outside x = 1/12"
    );
}
