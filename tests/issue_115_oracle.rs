//! Recompute the reference values with `python3 oracle/issue_115.py` (Decimal and Fraction).

use exactcover::{
    Affine2D, BurnMode, Burner, CellAreas, Coverage, CoverageScratch, Grid, GridKind, LabelData,
    PolygonMask, StatsOptions, Window, ZoneFeature, ZoneGeometry, support::ring_signed_area,
    weighted_step_stats,
};

fn grid(origin: f64, step: f64, size: u32) -> Grid {
    Grid::new(
        Affine2D::from_gdal([origin, step, 0., origin, 0., step]),
        size,
        size,
        GridKind::Planar,
    )
    .unwrap()
}

fn variants<const N: usize>(mut ring: [[f64; 2]; N], mut check: impl FnMut(&[[f64; 2]], f64)) {
    for sign in [1., -1.] {
        for _ in 0..N {
            check(&ring, sign);
            ring.rotate_left(1);
        }
        ring.reverse();
    }
}

// The square covers 1/4 pixel, forcing boundary integration instead of full-cell reuse.
fn check_area(to_ll: impl Fn(f64, f64) -> (f64, f64), expected: f64) {
    let grid = grid(0., 1., 1);
    let cells = CellAreas::from_mapping(&grid, grid.window(), &to_ll);
    variants(
        [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        |ring, _| {
            let mask =
                PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring.to_vec()])).unwrap();
            let got = mask
                .project(&grid)
                .integrate_area_with(&cells, &to_ll)
                .unwrap()
                .total();
            assert!(
                (got / expected - 1.).abs() < 2e-14,
                "{ring:?}: got {got:e}, expected {expected:e}"
            );
        },
    );
}

const CAP_PER_DEGREE: f64 = 2.72174170435861e-5;

#[test]
fn polar_wedges_and_cross_equator_band() {
    for (lo, hi, width, per_degree) in [
        (89.9999995, 90., 1., CAP_PER_DEGREE),
        (89.9999996, 89.9999998, 0.001, 1.3064360552232781e-5),
        (90.0_f64.next_down(), 90., 0.125, 2.1986054507722778e-20),
        (-30., 45., 1., 852831777205.6544),
    ] {
        for sign in [-1., 1.] {
            check_area(
                |x, y| {
                    (
                        (x - 0.25) * 2. * width,
                        sign * (lo + (y - 0.25) * 2. * (hi - lo)),
                    )
                },
                width * per_degree,
            );
        }
    }
}

#[test]
fn tiny_pole_enclosing_caps() {
    for sign in [-1., 1.] {
        // Map the square boundary to a parallel, winding once around the pole.
        check_area(
            |x, y| {
                let (x, y) = (x - 0.5, y - 0.5);
                (
                    y.atan2(x).to_degrees(),
                    sign * (90. - x.abs().max(y.abs()) * 2e-6),
                )
            },
            360. * CAP_PER_DEGREE,
        );
    }
}

fn check_stats(values: &[f64], weights: &[f32], sum: f64, mean: f64, std: f64) {
    let stats = weighted_step_stats(values, weights, &StatsOptions::new()).unwrap();
    assert_eq!(stats.sum, sum, "{values:?} {weights:?}");
    assert_eq!(stats.mean, Some(mean), "{values:?} {weights:?}");
    let got = stats.std.unwrap();
    assert!(
        got == std || (got / std - 1.).abs() < 2e-15,
        "{values:?} {weights:?}: got {got:e}, expected {std:e}"
    );
}

#[test]
fn weighted_overflow_and_centering() {
    let m = f64::MAX;
    check_stats(&[1e308, 1e308], &[1.; 2], f64::INFINITY, 1e308, 0.);
    check_stats(&[-1e200, 1e200], &[1.; 2], 0., 0., 1e200);
    check_stats(&[-m, m], &[1.; 2], 0., 0., m);
    check_stats(
        &[-m, m],
        &[1., 3.],
        f64::INFINITY,
        m / 2.,
        1.5568479229996504e308,
    );
    check_stats(
        &[-m, m],
        &[f32::from_bits(1), f32::MAX],
        f64::INFINITY,
        m,
        7.296106573491637e266,
    );
    let base = 9007199254740992.;
    check_stats(
        &[base, base + 2.],
        &[1., 3.],
        3.6028797018963976e16,
        base + 2.,
        0.8660254037844386,
    );
}

#[test]
fn weighted_cancellation_all_permutations() {
    let mut v = [-1e16, 1., 1e16];
    for _ in 0..2 {
        for _ in 0..3 {
            check_stats(&v, &[1.; 3], 1., 1. / 3., 8164965809277260.);
            v.rotate_left(1);
        }
        v.reverse();
    }
}

#[test]
fn weighted_subnormals_and_extreme_ranges() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    check_stats(
        &[tiny, 3. * tiny],
        &[f32::from_bits(1); 2],
        0.,
        2. * tiny,
        tiny,
    );
    check_stats(
        &[-m, 3. * tiny, m],
        &[1.; 3],
        3. * tiny,
        tiny,
        1.4678102981723262e308,
    );
    check_stats(
        &[-m, 1., m],
        &[2., 3., 2.],
        3.,
        3. / 7.,
        1.3589282767010817e308,
    );
    check_stats(&[-1e308, -1e308, 1e308, 1e308], &[1.; 4], 0., 0., 1e308);
}

const BIG: f64 = 18014398509481984.;
const MIXED: [[f64; 2]; 3] = [[BIG, BIG], [0., 0.], [1., 0.]];
const OFFSET: [[f64; 2]; 3] = [[1e12, 1e12], [1e12 + 1., 1e12], [1e12, 1e12 + 1.]];

#[test]
fn signed_area_rotations() {
    for (triangle, area) in [(MIXED, BIG / 2.), (OFFSET, 0.5)] {
        variants(triangle, |ring, sign| {
            assert_eq!(ring_signed_area(ring), sign * area, "{ring:?}");
            let mut closed = ring.to_vec();
            closed.push(ring[0]);
            assert_eq!(ring_signed_area(&closed), sign * area);
        });
    }
}

#[test]
fn mixed_scale_and_offset_coverage() {
    // For 0 <= y <= 2 the mixed triangle spans y <= x <= y + 1 - y/2^54.
    let expected = [0.5, 0.5, 0., 0.5];
    variants(MIXED, |ring, _| {
        let poly = vec![ring.to_vec()];
        let grid = grid(0., 1., 2);
        let cov = Coverage::rasterize_polygon(&poly, grid.window()).unwrap();
        let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(poly)).unwrap();
        let mut scratch = CoverageScratch::for_window(2, 2);
        let view = mask
            .project(&grid)
            .coverage_into(grid.window(), &mut scratch)
            .unwrap();
        for cells in [cov.as_slice(), view.as_slice()] {
            for (got, want) in cells.iter().zip(expected) {
                assert!((got - want).abs() < 1e-15, "{ring:?}: {cells:?}");
            }
        }
    });
    #[cfg(target_pointer_width = "64")]
    variants(OFFSET, |ring, _| {
        let w = Window::new(1_000_000_000_000, 1_000_000_000_000, 1, 1);
        assert_eq!(
            Coverage::rasterize_polygon(&[ring.to_vec()], w)
                .unwrap()
                .sum(),
            0.5
        );
    });
}

#[test]
fn mixed_scale_and_offset_burn() {
    // Center fill uses a left-inclusive, right-exclusive scanline.
    for (triangle, grid, expected) in [
        (MIXED, grid(0., 1., 2), [1, 0, 0, 1]),
        (OFFSET, grid(1e12, 0.5, 2), [1, 0, 0, 0]),
    ] {
        variants(triangle, |ring, _| {
            let mut burner = Burner::new(
                &grid,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap();
            burner
                .push(&ZoneFeature::new(ZoneGeometry::Polygon(vec![
                    ring.to_vec(),
                ])))
                .unwrap();
            let LabelData::I32(data) = burner.finish().unwrap().data else {
                unreachable!()
            };
            assert_eq!(data, expected, "{ring:?}");
        });
    }
}

#[test]
fn rounding_after_cancellation_and_halving() {
    let tiny = f64::from_bits(1);
    // The closing division by two must precede overflow and round subnormal ties to even.
    for (height, width, area) in [
        (f64::MAX, 2., f64::MAX),
        (tiny, 3., 2. * tiny),
        (tiny, 5., 2. * tiny),
        (tiny, 5.0_f64.next_up(), 3. * tiny),
    ] {
        variants([[0., 0.], [width, 0.], [0., height]], |ring, sign| {
            assert_eq!(ring_signed_area(ring), sign * area);
        });
    }
    // 2^53 + 1 is a tie. The last term breaks the tie from far below the leading bits.
    let base = 9007199254740992.;
    let stats = weighted_step_stats(&[base, 1., tiny], &[1.; 3], &StatsOptions::default()).unwrap();
    assert_eq!(stats.sum, base + 2.);
}

#[test]
fn overflowing_area_still_orients_finite_edges() {
    // The whole ring's area overflows, but clipping to the pixel yields an exact half.
    let grid = grid(0., 1., 1);
    variants([[0., 0.], [1e200, 0.], [1e200, 1e200]], |ring, sign| {
        assert_eq!(ring_signed_area(ring), sign * f64::INFINITY);
        let poly = vec![ring.to_vec()];
        assert_eq!(
            Coverage::rasterize_polygon(&poly, grid.window())
                .unwrap()
                .sum(),
            0.5
        );
        let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(poly)).unwrap();
        let mut scratch = CoverageScratch::for_window(1, 1);
        assert_eq!(
            mask.project(&grid)
                .coverage_into(grid.window(), &mut scratch)
                .unwrap()
                .sum(),
            0.5
        );
    });
}

#[test]
fn infinite_latitudes_are_unmappable() {
    let grid = grid(0., 1., 1);
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0., 0.],
        [1., 0.],
        [0., 1.],
    ]]))
    .unwrap();
    let to_ll = |x: f64, y: f64| (x, if y == 1. { f64::INFINITY } else { y });
    let cells = CellAreas::from_mapping(&grid, grid.window(), to_ll);
    assert!(
        mask.project(&grid)
            .integrate_area_with(&cells, to_ll)
            .is_err()
    );
}
