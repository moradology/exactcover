use super::*;
use crate::error::ErrorKind;
use crate::grid::GridKind;
use crate::zone::ZoneGeometry;

fn sq(x0: f64, y0: f64, x1: f64, y1: f64) -> Polygon {
    vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
}

/// Exact coverage over `[c0, c0 + w) × [r0, r0 + h)` for pixel-space geometry.
fn rasterize(
    polys: &[Polygon],
    lines: &[Ring],
    pts: &[[f64; 2]],
    (c0, r0, w, h): (usize, usize, usize, usize),
) -> Vec<f64> {
    try_rasterize_exact_coverage(polys, lines, pts, c0, r0, w, h).unwrap()
}

fn polys_only(polys: &[Polygon], window: (usize, usize, usize, usize)) -> Vec<f64> {
    rasterize(polys, &[], &[], window)
}

fn zone_square(x0: f64, y0: f64, x1: f64, y1: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]])
}

fn mask(geom: &ZoneGeometry) -> PolygonMask {
    PolygonMask::from_geometry(geom).unwrap()
}

#[test]
fn dda_stops_at_floor_cell_of_terminal_corner_in_both_directions() {
    for (a, b) in [([0.5, 3.5], [2.0, 2.0]), ([2.0, 2.0], [0.5, 3.5])] {
        let mut cells = Vec::new();
        TouchedRasterizer::new(RasterWindow::full(5, 5), TouchedPolicy::Burn, |x, y| {
            cells.push((x, y));
        })
        .segment(a, b);
        cells.sort_unstable();
        assert_eq!(cells, [(0, 3), (1, 2), (2, 2)]);
    }
}

#[test]
fn far_line_endpoints_preserve_whole_pixel_lengths() {
    let a = [0.0, 0.5];
    let b = [2.0_f64.powi(50), 0.5];
    for line in [vec![a, b], vec![b, a]] {
        assert_eq!(rasterize(&[], &[line], &[], (0, 0, 4, 1)), [1.0; 4]);
    }
}

#[test]
fn clipping_keeps_exact_diagonal_on_grid_corners() {
    let line = vec![[-2.0, -2.0], [2.5, 2.5]];
    let cov = rasterize(&[], &[line], &[], (0, 0, 2, 2));
    assert_eq!(cov, [2.0_f64.sqrt(), 0.0, 0.0, 2.0_f64.sqrt()]);
}

#[test]
fn short_crossing_emits_ordered_spans_in_offset_window() {
    let a = [10.0_f64.next_down(), 7.5];
    let b = [10.0_f64.next_up(), 7.5];
    let edge = [10.0, 7.5];
    for (from, to, first, last) in [(a, b, 9, 10), (b, a, 10, 9)] {
        let mut spans = Vec::new();
        traverse_segment(
            (9..11, 7..8),
            from,
            to,
            SegmentBoundary::PositiveLength,
            |col, row, entry, exit| spans.push((col, row, entry, exit)),
        );
        assert_eq!(spans, [(first, 7, from, edge), (last, 7, edge, to)]);
    }
}

#[test]
fn translated_unit_cell_keeps_its_orientation_and_coverage() {
    for origin in [0, 100_000_000] {
        let a = origin as f64;
        let poly = sq(a, a, a + 1.0, a + 1.0);
        assert_eq!(ring_area_px(&poly[0]), 1.0);
        assert_eq!(polys_only(&[poly], (origin, origin, 1, 1)), [1.0]);
    }
}

#[test]
fn coverage_rasterize_public_api_matches_internal_rasterizer() {
    // Square [0.5, 2.5] x [1, 3] with a hole [1, 2] x [1.5, 2.5], a line and a point.
    let outer = vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0]];
    let hole = vec![[1.0, 1.5], [2.0, 1.5], [2.0, 2.5], [1.0, 2.5]];
    let window = Window::new(0, 0, 4, 4);
    let cov = Coverage::rasterize(&[vec![outer.clone(), hole.clone()]], &[], &[], window).unwrap();
    assert_eq!(cov.window(), window);
    assert_eq!(cov.at(0, 1), 0.5);
    assert!((cov.sum() - 3.0).abs() < 1e-12, "{}", cov.sum());
    let single = Coverage::rasterize_polygon(&[outer.clone(), hole.clone()], window).unwrap();
    assert_eq!(cov, single);
    let internal = polys_only(&[vec![outer, hole]], (0, 0, 4, 4));
    assert_eq!(cov.as_slice(), &internal[..]);

    // Lines alone accumulate length; points alone count.
    let lp = Coverage::rasterize(
        &[],
        &[vec![[0.0, 0.5], [4.0, 0.5]]],
        &[],
        Window::new(0, 0, 4, 1),
    )
    .unwrap();
    assert_eq!(lp.into_vec(), [1.0; 4]);
    let pts = Coverage::rasterize(
        &[],
        &[],
        &[[1.5, 0.5], [1.25, 0.75]],
        Window::new(0, 0, 4, 1),
    )
    .unwrap();
    assert_eq!(pts.as_slice(), [0.0, 2.0, 0.0, 0.0]);

    // Externally computed coverage is validated.
    assert!(Coverage::new(Window::new(0, 0, 2, 1), vec![0.5, 1.0]).is_ok());
    assert!(matches!(
        Coverage::new(Window::new(0, 0, 2, 1), vec![0.5]),
        Err(Error::LengthMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        Coverage::new(Window::new(0, 0, 2, 1), vec![0.5, f64::NAN]),
        Err(Error::InvalidMeasure { .. })
    ));
}

#[test]
fn rotated_grid_longitude_wrap_reaches_bottom_row() {
    // Longitude spans [178, 182.2] over the rotated grid's corners; -178.95° wraps to 181.05°.
    let grid = Grid::new(
        Affine2D::from_gdal([178.0, 0.1, 2.0, 2.0, 0.0, -1.0]),
        2,
        2,
        GridKind::Geographic,
    )
    .unwrap();
    let pm = mask(&ZoneGeometry::Point([-178.95, 0.5])).project(&grid);
    let [x, y] = pm.pts_px[0];
    assert!((x - 0.5).abs() < 1e-10 && (y - 1.5).abs() < 1e-10);
    assert_eq!(pm.window(), Some(Window::new(0, 1, 2, 1)));
    assert_eq!(pm.kind(), Some(GeomKind::Point));
}

#[test]
fn union_area_counts_overlap_once_inside_the_window() {
    let polys = vec![sq(1.0, 1.0, 6.0, 6.0), sq(4.0, 4.0, 9.0, 9.0)];
    let cov = polys_only(&polys, (0, 0, 10, 10));
    let parts = polygon_total_area_px(&polys);
    assert_eq!(parts, 50.0);
    let union = polygon_union_area_px(&polys, parts, None, Some(&cov), 0, 0, 10, 10);
    assert!((union - 46.0).abs() < 1e-9, "{union}");
    // Without the window coverage it rasterizes the extent itself and agrees.
    let union = polygon_union_area_px(&polys, parts, None, None, 0, 0, 10, 10);
    assert!((union - 46.0).abs() < 1e-9, "{union}");
}

#[test]
fn union_area_counts_overlap_once_outside_the_window() {
    // Two identical 20x10 parts over a 10x10 window: the union is 200, not 400 or 300.
    let polys = vec![sq(0.0, 0.0, 20.0, 10.0), sq(0.0, 0.0, 20.0, 10.0)];
    let cov = polys_only(&polys, (0, 0, 10, 10));
    let union = polygon_union_area_px(
        &polys,
        polygon_total_area_px(&polys),
        None,
        Some(&cov),
        0,
        0,
        10,
        10,
    );
    assert!((union - 200.0).abs() < 1e-9, "{union}");
}

#[test]
fn bounded_union_burn_matches_full_grid_at_fractional_edges() {
    for (w, h) in [(311, 257), (35001, 2)] {
        let polys = vec![
            vec![vec![[0.25, 0.5], [w as f64 - 0.75, 1.25], [3.75, h as f64]]],
            sq(1.25, 0.25, w as f64 - 1.5, 1.75),
        ];
        let full = polys_only(&polys, (0, 0, w, h));
        let expected: f64 = full.iter().sum();
        assert!((sum_union_coverage(&polys, w, h) - expected).abs() < 1e-9);
    }
}

#[test]
fn union_area_on_a_coarsened_extent() {
    // 6000x3000 extent exceeds the 2048² grid, so it is measured on 3x3-pixel cells; edges
    // on multiples of 3 keep the cells whole and the result exact.
    let polys = vec![
        sq(0.0, 0.0, 3000.0, 3000.0),
        sq(1500.0, 0.0, 6000.0, 3000.0),
    ];
    let union = polygon_union_area_px(
        &polys,
        polygon_total_area_px(&polys),
        None,
        None,
        0,
        0,
        10,
        10,
    );
    assert!((union - 6000.0 * 3000.0).abs() < 1e-3, "{union}");
}

#[test]
fn union_area_single_part_uses_the_parts_area() {
    let one = vec![sq(0.0, 0.0, 30.0, 10.0)];
    assert_eq!(
        polygon_union_area_px(&one, 300.0, None, None, 0, 0, 10, 10),
        300.0
    );
    assert_eq!(
        polygon_union_area_px(&[], 300.0, None, None, 0, 0, 10, 10),
        300.0
    );
}

#[test]
fn union_area_grid_stays_bounded_for_extreme_aspect_ratios() {
    // A 1e9 x 1 extent: the square-root scale alone would leave a 62.5M-cell grid. The strip is
    // thinner than one coarse cell, so the overlap is below clamped-coverage precision and the
    // result only has to stay within one part's area and the parts' sum.
    let polys = vec![sq(0.0, 0.0, 1e9, 1.0), sq(0.0, 0.5, 1e9, 1.0)];
    let union = polygon_union_area_px(&polys, 1.5e9, None, None, 0, 0, 10, 10);
    assert!((1e9 - 1.0..=1.5e9 + 1.0).contains(&union), "{union}");
}

#[test]
fn union_area_folds_parts_a_turn_apart_on_a_periodic_grid() {
    // One pixel per degree: a turn is 360 columns.
    let p = Some(360.0);
    // [-20, -10] and [340, 350] are the same ground: 100 px, not 200.
    let same = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(340.0, 10.0, 350.0, 20.0)];
    let union = polygon_union_area_px(&same, 200.0, p, None, 0, 0, 360, 30);
    assert!((union - 100.0).abs() < 1e-9, "{union}");
    // [-10, 10] and [350, 355] overlap on [-10, -5]: 200 px.
    let straddle = vec![sq(-10.0, 10.0, 10.0, 20.0), sq(350.0, 10.0, 355.0, 20.0)];
    let union = polygon_union_area_px(&straddle, 250.0, p, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // Disjoint parts more than a turn apart in total extent stay disjoint: 200 px.
    let apart = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(300.0, 10.0, 310.0, 20.0)];
    let union = polygon_union_area_px(&apart, 200.0, p, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // Without a period the parts are measured as written.
    let union = polygon_union_area_px(&same, 200.0, None, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // A fractional period is not folded.
    let union = polygon_union_area_px(&same, 200.0, Some(359.5), None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
}

#[test]
fn union_area_folds_on_a_coarsened_turn() {
    // 0.01° pixels: a turn is 36,000 columns and the 36,000 x 200 grid is coarsened by a
    // divisor of 36,000. Parts [-20, -10]° and [340, 350]° are the same ground.
    let p = Some(36_000.0);
    let same = vec![
        sq(-2000.0, 0.0, -1000.0, 200.0),
        sq(34_000.0, 0.0, 35_000.0, 200.0),
    ];
    let union = polygon_union_area_px(&same, 400_000.0, p, None, 0, 0, 36_000, 200);
    assert!((union - 200_000.0).abs() < 1e-3, "{union}");
}

#[test]
fn one_column_turn_folds_a_tall_extent() {
    let height = 2.0 * UNION_AREA_MAX_CELLS;
    let polys = vec![sq(0.0, 0.0, 1.0, height), sq(1.0, 0.0, 2.0, height)];
    let union = polygon_union_area_px(&polys, 2.0 * height, Some(1.0), None, 0, 0, 1, 1);
    assert_eq!(union, height);
}

#[test]
fn union_area_bounds_copies_for_a_multi_turn_part() {
    let polys = vec![sq(0.0, 0.0, 1e12, 1.0), sq(0.0, 1.0, 1.0, 2.0)];
    let union = polygon_union_area_px(&polys, 1e12 + 1.0, Some(1.0), None, 0, 0, 1, 1);
    assert_eq!(union, 2.0);
}

#[test]
fn projected_mask_area_px_folds_parts_a_turn_apart() {
    // The same ground written as [-20, -10]° and [340, 350]° on a 0..360° grid: the union is
    // one part's area, and both parts land on the same columns.
    let grid = Grid::from_bbox([0.0, -90.0, 360.0, 90.0], 360, 180, GridKind::Geographic).unwrap();
    let geom = ZoneGeometry::MultiPolygon(vec![
        vec![vec![
            [-20.0, 10.0],
            [-10.0, 10.0],
            [-10.0, 20.0],
            [-20.0, 20.0],
        ]],
        vec![vec![
            [340.0, 10.0],
            [350.0, 10.0],
            [350.0, 20.0],
            [340.0, 20.0],
        ]],
    ]);
    let pm = mask(&geom).project(&grid);
    assert_eq!(pm.window(), Some(Window::new(340, 70, 10, 10)));
    assert!((pm.area_px() - 100.0).abs() < 1e-9, "{}", pm.area_px());
    // Coverage combines the two copies by capped addition.
    let cov = pm.coverage().unwrap();
    assert!(cov.as_slice().iter().all(|&v| v == 1.0));
    assert!(!pm.clipped_outside());

    // The same geometry on a planar grid is measured as written.
    let planar = Grid::from_bbox([0.0, -90.0, 360.0, 90.0], 360, 180, GridKind::Planar).unwrap();
    let pm = mask(&geom).project(&planar);
    assert!((pm.area_px() - 200.0).abs() < 1e-9, "{}", pm.area_px());
    assert!(pm.clipped_outside());
}

#[test]
fn lon_period_px_needs_a_geographic_unrotated_grid() {
    let grid = |a: f64, b: f64, kind: GridKind| {
        let affine = Affine2D {
            a,
            b,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        };
        Grid::new(affine, 4, 4, kind).unwrap()
    };
    assert_eq!(
        grid(0.5, 0.0, GridKind::Geographic).lon_period_px(),
        Some(720.0)
    );
    assert_eq!(
        grid(-0.5, 0.0, GridKind::Geographic).lon_period_px(),
        Some(720.0)
    );
    assert_eq!(grid(0.5, 0.0, GridKind::Planar).lon_period_px(), None);
    assert_eq!(grid(0.5, 0.1, GridKind::Geographic).lon_period_px(), None);
}

#[test]
fn planar_parts_keep_one_unshifted_copy_per_part() {
    let a = sq(-10.0, 0.0, 10.0, 10.0);
    let a360 = sq(350.0, 0.0, 370.0, 10.0);
    let w360 = sq(340.0, 0.0, 350.0, 10.0);
    let mut planar = PlanarParts::new(3, None);
    // Straddling part: shifts [0, 360]; the unshifted copy is reused.
    planar.add(
        &[(0.0, a.clone()), (360.0, a360.clone())],
        |_| unreachable!(),
    );
    // Same part again: an identical copy, so the union counts it once.
    planar.add(&[(0.0, a.clone()), (360.0, a360)], |_| unreachable!());
    // Part only reachable shifted: its single copy is already in the raster's longitude frame
    // and is kept as is.
    planar.add(&[(360.0, w360.clone())], |_| unreachable!());
    assert_eq!(planar.polys_px.len(), 3);
    assert_eq!(planar.polys_px[2], w360);
    assert!(!planar.coverage_matches());
    let union = polygon_union_area_px(&planar.polys_px, 500.0, None, None, 0, 0, 10, 10);
    assert!((union - 300.0).abs() < 1e-9, "{union}");

    let mut single = PlanarParts::new(1, None);
    single.add(&[(0.0, a)], |_| unreachable!());
    assert!(single.polys_px.is_empty());
    assert!(single.coverage_matches());
}

#[test]
fn planar_parts_align_mixed_periodic_longitude_frames() {
    // On a 0..360° raster, [-20,-10]x[10,20] (shifted +360 -> [340,350]x[10,20]) and
    // [340,350]x[10,20] (unshifted) represent the exact same footprint. Their union must be
    // 100 px², not 200 px².
    let footprint = sq(340.0, 10.0, 350.0, 20.0);
    let mut planar = PlanarParts::new(2, None);
    planar.add(&[(360.0, footprint.clone())], |_| {
        sq(-20.0, 10.0, -10.0, 20.0)
    });
    planar.add(&[(0.0, footprint)], |_| unreachable!());
    assert_eq!(planar.polys_px.len(), 2);
    let union = polygon_union_area_px(&planar.polys_px, 200.0, None, None, 340, 10, 350, 20);
    assert!((union - 100.0).abs() < 1e-9, "expected 100.0, got {union}");
}

#[test]
fn planar_parts_without_an_unshifted_copy_project_one() {
    let a = sq(0.0, 0.0, 10.0, 10.0);
    let b = sq(360.0, 0.0, 370.0, 10.0);
    // Several copies, none unshifted: the part is projected without a shift.
    let mut planar = PlanarParts::new(2, None);
    planar.add(&[(360.0, b.clone()), (720.0, b)], |s| {
        assert_eq!(s, 0.0);
        a.clone()
    });
    assert_eq!(planar.polys_px, std::slice::from_ref(&a));
    // No copies at all: also projected.
    planar.add(&[], |s| {
        assert_eq!(s, 0.0);
        a.clone()
    });
    assert_eq!(planar.polys_px.len(), 2);
    assert!(!planar.coverage_matches());
}

fn web_mercator_xy(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0;
    (
        R * lon_deg.to_radians(),
        R * (std::f64::consts::FRAC_PI_4 + lat_deg.to_radians() / 2.0)
            .tan()
            .ln(),
    )
}

#[test]
fn lon_shifts_match_cog_grids() {
    // 0..360 geographic raster (1° pixels)
    let p2c_0_360 = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let grid_0_360 = Grid::new(p2c_0_360, 360, 180, GridKind::Geographic).unwrap();
    let proj_0_360 = GridProjector::identity(&grid_0_360);

    let west_ring = [
        [-120.0, 30.0],
        [-110.0, 30.0],
        [-110.0, 40.0],
        [-120.0, 40.0],
        [-120.0, 30.0],
    ];
    assert_eq!(
        ring_lon_shifts_tol(&west_ring, (0.0, 360.0), 0.0).as_slice(),
        &[360.0]
    );
    assert_eq!(proj_0_360.lon_shifts(&west_ring).as_slice(), &[360.0]);

    let prime_meridian_ring = [
        [-10.0, 10.0],
        [10.0, 10.0],
        [10.0, 20.0],
        [-10.0, 20.0],
        [-10.0, 10.0],
    ];
    assert_eq!(
        ring_lon_shifts_tol(&prime_meridian_ring, (0.0, 360.0), 0.0).as_slice(),
        &[0.0, 360.0]
    );
    assert_eq!(
        proj_0_360.lon_shifts(&prime_meridian_ring).as_slice(),
        &[0.0, 360.0]
    );

    // Projected CRS (EPSG:3857) always returns [0.0]
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: -100_000.0,
        d: 0.0,
        e: -1000.0,
        f: 100_000.0,
    };
    let grid_merc = Grid::new(p2c_merc, 200, 200, GridKind::Planar).unwrap();
    assert_eq!(
        GridProjector::identity(&grid_merc)
            .lon_shifts(&west_ring)
            .as_slice(),
        &[0.0]
    );
}

#[test]
fn antimeridian_rule_uses_a_half_pixel_tolerance() {
    // A pixel-centred global grid spanning [-180.125, 179.875] with 0.25° pixels.
    let grid = Grid::from_bbox(
        [-180.125, -90.0, 179.875, 90.0],
        1440,
        720,
        GridKind::Geographic,
    )
    .unwrap();
    let proj = GridProjector::identity(&grid);
    // A ring touching the seam at +180 is within half a pixel of the grid's east edge and is
    // also replicated at -360, where it reaches the west edge.
    let east = [[179.9, 0.0], [180.0, 0.0], [180.0, 1.0], [179.9, 1.0]];
    assert_eq!(proj.lon_shifts(&east).as_slice(), &[0.0, -360.0]);
    // Strict overlap alone (no tolerance) drops the unshifted copy, which only touches the
    // grid's east edge within the tolerance.
    assert_eq!(
        ring_lon_shifts_tol(&east, grid.lon_span().unwrap(), 0.0).as_slice(),
        &[-360.0]
    );
    // Points wrap into the span.
    let [c, _] = proj.point_to_pixel(-179.0 + 360.0, 0.5).unwrap();
    assert!((c - 4.5).abs() < 1e-9, "{c}");
    // Planar grids never shift.
    let planar = Grid::from_bbox(
        [-180.125, -90.0, 179.875, 90.0],
        1440,
        720,
        GridKind::Planar,
    )
    .unwrap();
    let pp = GridProjector::identity(&planar);
    assert_eq!(pp.lon_shifts(&east).as_slice(), &[0.0]);
    let [c, _] = pp.point_to_pixel(181.0, 0.5).unwrap();
    assert!((c - 1444.5).abs() < 1e-9, "{c}");
}

/// A mask refines edges only near its grid, and matches the coverage of the projection that
/// refines them everywhere, wherever a small grid lies on a large polygon.
#[test]
fn masks_refine_edges_near_the_grid_only() {
    let star = |t: f64, i: usize| {
        let (sin, cos) = (std::f64::consts::TAU * t).sin_cos();
        [
            10.0 + [20.0, 5.0][i % 2] * cos,
            45.0 + [20.0, 5.0][i % 2] * sin,
        ]
    };
    // A coast and the long edge that closes it. They part at so small an angle that pieces of the
    // edge left unrefined would cross the coast, and get refined for that.
    let coast = |t: f64, _| {
        let away = 0.3 * (std::f64::consts::PI * t).sin().powi(2);
        [20.0 * t - away, 40.0 + 20.0 * t + away]
    };
    const N: usize = 14;
    let ring = |at: &dyn Fn(f64, usize) -> Pt| -> Ring {
        (0..N).map(|i| at(i as f64 / N as f64, i)).collect()
    };
    for (ring, fewer) in [(ring(&star), 100), (ring(&coast), 2)] {
        let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring.clone()])).unwrap();
        let (mut near, mut full, mut partial) = (0, 0, 0);
        for i in 0..N {
            // A grid of 32 pixels a side, about 3 km each, around the middle of an edge.
            let [a, b] = [ring[i], ring[(i + 1) % N]];
            let (x, y) = web_mercator_xy(a[0].midpoint(b[0]), a[1].midpoint(b[1]));
            let bbox = [x - 5e4, y - 5e4, x + 5e4, y + 5e4];
            let grid = Grid::from_bbox(bbox, 32, 32, GridKind::Planar).unwrap();
            let merc = |lon: f64, lat: f64| Some(web_mercator_xy(lon, lat));
            let proj = GridProjector::with_transform(&grid, merc);
            let some = proj.densify_near_grid(&ring, true, true).0;
            let all = proj.densify_target(&ring, true);
            let mut rest = all.iter();
            assert!(some.iter().all(|p| rest.any(|q| p == q)), "edge {i}");
            (near, full) = (near + some.len(), full + all.len());
            let cells = mask.rasterize_all_touched_with(&grid, merc).unwrap();
            let whole = Window::new(0, 0, 32, 32);
            let cov = mask.project_with(&grid, merc).coverage_in(whole).unwrap();
            let same = cells
                .iter()
                .zip(cov.as_slice())
                .all(|(&t, &c)| t == (c > COV_EPS));
            assert!(same, "edge {i}");
            partial += usize::from(cells.contains(&true) && cells.contains(&false));
        }
        assert!(near * fewer < full, "{near} of {full} points");
        assert_eq!(partial, N, "grids that hold an edge");
    }
}

#[test]
fn densify_target_with_transform_matches_cog_grids() {
    // 1. Projected Web Mercator grid: straight lon/lat edges are densified in grid space.
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1000.0,
        f: 6_000_000.0,
    };
    let grid = Grid::new(p2c_merc, 200, 200, GridKind::Planar).unwrap();
    let merc = |lon: f64, lat: f64| Some(web_mercator_xy(lon, lat));
    let proj = GridProjector::with_transform(&grid, merc);
    assert!(proj.has_transform());
    let ring = [
        [0.5, 45.0],
        [1.0, 45.0],
        [1.0, 45.5],
        [0.5, 45.5],
        [0.5, 45.0],
    ];
    let densified = proj.densify_target(&ring, true);
    assert!(
        densified.len() > ring.len(),
        "projected ring should be densified"
    );
    let (fx, fy) = web_mercator_xy(0.5, 45.0);
    let first = [fx, fy];
    assert_eq!(densified.first(), Some(&first));
    assert_eq!(densified.last(), Some(&first));

    // Without a transform the path is passed through unchanged.
    let plain = GridProjector::identity(&grid).densify_target(&ring, true);
    assert_eq!(plain.len(), ring.len());
    assert_eq!(plain[1], [1.0, 45.0]);

    // An open ring is closed by the densified walk; a line is not.
    let open = &ring[..4];
    let closed = proj.densify_target(open, true);
    assert_eq!(closed.last(), Some(&first));
    let line = proj.densify_target(open, false);
    let (lx, ly) = web_mercator_xy(0.5, 45.5);
    assert_eq!(line.last(), Some(&[lx, ly]));

    // 2. Vertices the transform rejects are dropped rather than emitted as NaN.
    let half = |lon: f64, lat: f64| (lon <= 0.5).then_some((lon, lat));
    let out =
        GridProjector::with_transform(&grid, half).densify_target(&[[0.0, 0.0], [1.0, 0.0]], false);
    assert_eq!(out, [[0.0, 0.0]]);

    // 3. Snapping moves near-integer pixel coordinates onto the grid.
    let unit = Grid::new(
        Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        4,
        4,
        GridKind::Planar,
    )
    .unwrap();
    let up = GridProjector::identity(&unit);
    let pts = [[1.0 + 1e-9, 2.0 - 1e-9], [1.25, 2.5]];
    assert_eq!(
        up.project_to_pixels(&pts, 0.0, true, false),
        [[1.0, 2.0], [1.25, 2.5]]
    );
    assert_eq!(up.project_to_pixels(&pts, 0.0, false, false), pts);
}

#[test]
fn rasterize_all_touched_empty_oob_hole_and_bitset_parity() {
    let bbox = [0.0, 0.0, 10.0, 10.0];
    let grid = |w, h| Grid::from_bbox(bbox, w, h, GridKind::Geographic).unwrap();

    // 1. Empty mask; zero-sized grids cannot be built.
    let empty = PolygonMask::empty();
    assert_eq!(
        empty.rasterize_all_touched(&grid(4, 4)).unwrap(),
        vec![false; 16]
    );
    assert_eq!(
        empty
            .rasterize_all_touched_bits(&grid(4, 4))
            .unwrap()
            .covered,
        0
    );
    assert!(Grid::from_bbox(bbox, 0, 4, GridKind::Geographic).is_err());
    assert!(Grid::from_bbox(bbox, 4, 0, GridKind::Geographic).is_err());

    // 2. Out-of-bounds polygon leaves mask all false
    let oob = mask(&zone_square(20.0, 20.0, 25.0, 25.0));
    assert!(
        oob.rasterize_all_touched(&grid(10, 10))
            .unwrap()
            .iter()
            .all(|&b| !b)
    );
    assert_eq!(
        oob.rasterize_all_touched_bits(&grid(10, 10))
            .unwrap()
            .covered,
        0
    );

    // 3. Multi-ring polygon with hole: hole center is false, bitset matches bool mask bit-for-bit
    let donut = mask(&ZoneGeometry::Polygon(vec![
        vec![[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
        vec![[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]],
    ]));
    let bools = donut.rasterize_all_touched(&grid(10, 10)).unwrap();
    let BitMask {
        words: bits,
        covered,
    } = donut.rasterize_all_touched_bits(&grid(10, 10)).unwrap();
    // Center pixel (5, 5) is strictly inside the hole [3..7]x[3..7]
    assert!(!bools[5 * 10 + 5]);
    // Outer ring pixel (2, 2) is inside the donut
    assert!(bools[2 * 10 + 2]);
    assert_eq!(covered, bools.iter().filter(|&&b| b).count());
    for (i, &b) in bools.iter().enumerate() {
        let bit_set = (bits[i / 32] & (1u32 << (i % 32))) != 0;
        assert_eq!(bit_set, b, "bitset mismatch at pixel {i}");
    }
}

fn touched_cells(mask: &[bool], width: usize) -> Vec<(usize, usize)> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some((i % width, i / width)))
        .collect()
}

#[test]
fn rasterize_all_touched_wraps_antimeridian_lines_and_points() {
    // [0, 360] geographic grid covering longitudes 200..260 (equivalent to -160..-100).
    let grid_360 =
        Grid::from_bbox([200.0, 20.0, 260.0, 50.0], 60, 30, GridKind::Geographic).unwrap();
    let pt = mask(&ZoneGeometry::Point([-120.0, 35.0]));
    let pt_mask = pt.rasterize_all_touched(&grid_360).unwrap();
    // lon=-120 + 360 = 240 => col 40; lat=35 => row 15
    assert!(
        pt_mask[15 * 60 + 40],
        "point at -120° must wrap onto 240° in [200, 260]"
    );
    assert_eq!(pt_mask.iter().filter(|&&b| b).count(), 1);

    // Full-period [0, 360] grid: point at 0° must burn only col 0 (not both col 0 and col 359).
    let prime_pt = mask(&ZoneGeometry::Point([0.0, 0.0]));
    let full = Grid::from_bbox([0.0, -90.0, 360.0, 90.0], 360, 180, GridKind::Geographic).unwrap();
    let full_mask = prime_pt.rasterize_all_touched(&full).unwrap();
    assert_eq!(touched_cells(&full_mask, 360), vec![(0, 90)]);

    // Horizontal line at lat=35.5° (row 14) from -150° to -110° => cols 10..=50.
    let line = mask(&ZoneGeometry::LineString(vec![
        [-150.0, 35.5],
        [-110.0, 35.5],
    ]));
    let line_mask = line.rasterize_all_touched(&grid_360).unwrap();
    let expected: Vec<(usize, usize)> = (10..=50).map(|c| (c, 14)).collect();
    assert_eq!(touched_cells(&line_mask, 60), expected);

    // The same line on a planar grid is not wrapped and misses it.
    let planar = Grid::from_bbox([200.0, 20.0, 260.0, 50.0], 60, 30, GridKind::Planar).unwrap();
    assert!(touched_cells(&line.rasterize_all_touched(&planar).unwrap(), 60).is_empty());
}

#[test]
fn rasterize_all_touched_densifies_curved_crs_lines() {
    // Constant-latitude parallel (lat=70°, lon=-30..30) in a spherical north polar stereographic
    // projection curves strongly; its projected midpoint (0°, 70°) must be touched.
    const R: f64 = 6_378_137.0;
    let polar = |lon: f64, lat: f64| -> Option<(f64, f64)> {
        let rho = 2.0 * R * (std::f64::consts::FRAC_PI_4 - lat.to_radians() / 2.0).tan();
        Some((rho * lon.to_radians().sin(), -rho * lon.to_radians().cos()))
    };
    let (x0, y0) = polar(-30.0, 70.0).unwrap();
    let (x1, y1) = polar(30.0, 70.0).unwrap();
    let (xm, ym) = polar(0.0, 70.0).unwrap();
    let min_x = x0.min(x1).min(xm) - 50_000.0;
    let max_x = x0.max(x1).max(xm) + 50_000.0;
    let min_y = y0.min(y1).min(ym) - 50_000.0;
    let max_y = y0.max(y1).max(ym) + 50_000.0;
    let w = 128;
    let grid = Grid::from_bbox([min_x, min_y, max_x, max_y], 128, 128, GridKind::Planar).unwrap();
    let arc = mask(&ZoneGeometry::LineString(vec![[-30.0, 70.0], [30.0, 70.0]]));
    let arc_mask = arc.rasterize_all_touched_with(&grid, polar).unwrap();
    let BitMask {
        words: arc_bits,
        covered: arc_count,
    } = arc.rasterize_all_touched_bits_with(&grid, polar).unwrap();
    assert_eq!(arc_count, arc_mask.iter().filter(|&&b| b).count());
    for (i, &b) in arc_mask.iter().enumerate() {
        assert_eq!((arc_bits[i / 32] & (1u32 << (i % 32))) != 0, b);
    }
    let proj = GridProjector::identity(&grid);
    let [mc, mr] = proj.target_to_pixel(xm, ym);
    let (cc, cr) = (mc.floor() as usize, mr.floor() as usize);
    assert!(
        arc_mask[cr * w + cc],
        "densified curved-CRS line must touch projected midpoint pixel ({cc}, {cr})"
    );
}

// ---- Issue #1 regressions: window allocation guard ----

#[test]
fn hostile_window_is_rejected_before_allocation() {
    let poly = vec![sq(0.0, 0.0, 1.0, 1.0)];
    let huge = u32::MAX as usize;
    let err = try_rasterize_exact_coverage(&poly, &[], &[], 0, 0, huge, huge).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);

    // `usize` overflow of `win_w * win_h` is an error, not a wrap or a panic.
    let err = try_rasterize_exact_coverage(&poly, &[], &[], 0, 0, usize::MAX, 2).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");

    // The public entry point rejects the window the same way instead of allocating.
    let square = vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]];
    let err = Coverage::rasterize(&[square], &[], &[], Window::new(0, 0, huge, huge)).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
    let err = Coverage::new(Window::new(0, 0, usize::MAX, 2), Vec::new()).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
}

#[test]
fn window_origin_overflow_is_rejected() {
    let poly = vec![sq(0.0, 0.0, 1.0, 1.0)];
    for (c0, r0) in [(usize::MAX, 0), (0, usize::MAX), (usize::MAX - 2, 0)] {
        let err = try_rasterize_exact_coverage(&poly, &[], &[], c0, r0, 4, 4).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
    // Lines/points into a caller buffer: a hostile window is a no-op, not a panic.
    let mut cov = vec![0.0; 16];
    rasterize_lines_and_points_into(
        &[vec![[0.0, 0.5], [4.0, 0.5]]],
        &[[1.5, 1.5]],
        false,
        None,
        usize::MAX,
        0,
        4,
        4,
        &mut cov,
    );
    assert_eq!(cov, [0.0; 16]);
}

#[test]
fn custom_cell_limit_is_honoured() {
    let poly = vec![sq(0.0, 0.0, 1.0, 1.0)];
    assert!(try_rasterize_exact_coverage_with_limit(&poly, &[], &[], 0, 0, 4, 4, 16).is_ok());
    let err = try_rasterize_exact_coverage_with_limit(&poly, &[], &[], 0, 0, 4, 5, 16).unwrap_err();
    assert!(matches!(
        err,
        Error::WindowTooLarge {
            width: 4,
            height: 5,
            max_cells: 16
        }
    ));

    // The same cap through the public API and a projected mask.
    let square = vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]];
    assert!(
        Coverage::rasterize_with_limit(
            std::slice::from_ref(&square),
            &[],
            &[],
            Window::new(0, 0, 4, 4),
            16
        )
        .is_ok()
    );
    assert!(matches!(
        Coverage::rasterize_with_limit(&[square], &[], &[], Window::new(0, 0, 4, 5), 16),
        Err(Error::WindowTooLarge { max_cells: 16, .. })
    ));
    let grid = Grid::from_bbox([0.0, 0.0, 8.0, 8.0], 8, 8, GridKind::Planar).unwrap();
    let pm = mask(&zone_square(0.0, 0.0, 5.0, 4.0)).project(&grid);
    assert_eq!(pm.window(), Some(Window::new(0, 4, 5, 4)));
    assert!(matches!(
        pm.coverage_with_limit(16),
        Err(Error::WindowTooLarge {
            width: 5,
            height: 4,
            max_cells: 16
        })
    ));
    assert_eq!(pm.coverage_with_limit(20).unwrap().sum(), 20.0);
}

#[test]
fn geodesic_line_lengths_reject_hostile_window() {
    let huge = u32::MAX as usize;
    let res = rasterize_line_geodesic_lengths_m_with(
        &[vec![[0.0, 0.5], [1.0, 0.5]]],
        0,
        0,
        huge,
        huge,
        MAX_COVERAGE_WINDOW_CELLS,
        |x, y| (x, y),
    );
    assert!(matches!(res, Err(Error::WindowTooLarge { .. })));
}

#[test]
fn empty_geometry_skips_scratch_planes() {
    ZONAL_SCRATCH.with(|c| *c.borrow_mut() = ZonalScratch::default());
    let cov = try_rasterize_exact_coverage::<Polygon>(&[], &[], &[], 0, 0, 300, 300).unwrap();
    assert_eq!(cov.len(), 300 * 300);
    assert!(cov.iter().all(|&v| v == 0.0));
    // Degenerate polygons (rings with < 3 vertices) also never touch the scratch planes.
    let degenerate = vec![vec![vec![[0.0, 0.0], [1.0, 1.0]]]];
    try_rasterize_exact_coverage(&degenerate, &[], &[], 0, 0, 300, 300).unwrap();
    ZONAL_SCRATCH.with(|c| {
        let st = c.borrow();
        assert_eq!(st.area.capacity(), 0);
        assert_eq!(st.run_delta.capacity(), 0);
    });
}

#[test]
fn tiled_coverage_matches_whole_window() {
    let poly = vec![vec![
        [1.3, 0.7],
        [37.9, 4.2],
        [30.1, 29.8],
        [6.4, 21.5],
        [1.3, 0.7],
    ]];
    let polys = vec![poly];
    let (c0, r0, w, h) = (1, 0, 37, 31);
    let whole = polys_only(&polys, (c0, r0, w, h));
    let mut stitched = vec![f64::NAN; w * h];
    for_each_polygon_coverage_tile(&polys, (c0, r0, w, h), 50, |tc0, tr0, tw, th, cov| {
        assert!(tw * th <= 50);
        for (lr, row) in cov.chunks_exact(tw).enumerate() {
            let dst = (tr0 - r0 + lr) * w + (tc0 - c0);
            stitched[dst..dst + tw].copy_from_slice(row);
        }
    })
    .unwrap();
    assert_eq!(whole, stitched);
}

// ---- Issue #1 regressions: no small-coverage cutoff; small window == large window ----

#[test]
fn tiny_polygon_keeps_exact_coverage_in_small_and_large_windows() {
    let side = 2.0_f64.powi(-20);
    let expected = side * side; // 2^-40 ≈ 9.09e-13
    let poly = vec![sq(2.25, 3.5, 2.25 + side, 3.5 + side)];

    let small = polys_only(&poly, (0, 0, 8, 8));
    let (w, h) = (256, 256);
    let large = polys_only(&poly, (0, 0, w, h));

    let s = small[3 * 8 + 2];
    let t = large[3 * w + 2];
    assert!((s - expected).abs() <= expected * 1e-9, "small {s:e}");
    assert!((t - expected).abs() <= expected * 1e-9, "large {t:e}");
    assert_eq!(s.to_bits(), t.to_bits());
    assert!((small.iter().sum::<f64>() - expected).abs() <= expected * 1e-9);
    assert!((large.iter().sum::<f64>() - expected).abs() <= expected * 1e-9);
}

#[test]
fn small_windows_match_the_whole_window() {
    let quad = vec![
        vec![
            [3.3, 2.1],
            [250.7, 17.9],
            [201.2, 240.4],
            [12.6, 199.5],
            [3.3, 2.1],
        ],
        vec![[60.5, 50.2], [170.1, 70.9], [80.7, 180.3], [60.5, 50.2]],
    ];
    // Slanted teeth across every row: the whole window takes several bands of plane rows, the
    // small windows one.
    let mut comb: Ring = (0..=40)
        .map(|i| [300.37 + 30.0 * i as f64, [-1.5, 257.5][i % 2]])
        .collect();
    comb.extend([[1510.0, -3.0], [290.0, -3.0]]);
    let polys = vec![quad, vec![comb]];
    let (w, h) = (2047, 256);
    // Small windows first, in shapes that make the reused planes grow in turn.
    let mut windows: Vec<_> = [0usize, 1, 17, 100, 199, 240, 255]
        .iter()
        .flat_map(|&row| [5, 60, w].map(|cols| (row, cols, 1)))
        .collect();
    windows.extend([(0, 3, 40), (30, 70, 200), (17, 400, 40), (100, 640, 56)]);
    let parts: Vec<_> = windows
        .iter()
        .map(|&(row, cols, rows)| polys_only(&polys, (0, row, cols, rows)))
        .collect();
    let whole = polys_only(&polys, (0, 0, w, h));
    for (&(row, cols, rows), part) in windows.iter().zip(&parts) {
        for r in 0..rows {
            let got = &part[r * cols..][..cols];
            assert_eq!(&whole[(row + r) * w..][..cols], got, "row {}", row + r);
        }
    }
}

/// However often rings cross the bands, each lists a bounded number of runs, which visit every
/// edge that reaches the band, in order, and none of a ring that is left out.
#[test]
fn band_runs_are_bounded_and_hold_every_edge() {
    let (n, base, height, bands) = (100_000, 7.0, 10, 4);
    // Every `period`-th vertex lies in the last band and the others in the first.
    for period in [2, 3, 14, 15, 16] {
        let ring = |from: usize, len: usize| -> Ring {
            (from..from + len)
                .map(|i| [i as f64, if i % period == 0 { 45.5 } else { 8.5 }])
                .collect()
        };
        // The ring left out is short enough for a run to bridge it.
        let polygon = DirectedRings {
            rings: &[ring(0, n / 2), ring(n / 2, 10), ring(n / 2 + 10, n / 2)],
            backwards: vec![Some(false), None, Some(false)],
        };
        for (band, runs) in polygon.band_runs(base, height, bands).iter().enumerate() {
            assert!(runs.len() <= MAX_BAND_RUNS, "{period}: {}", runs.len());
            assert!(runs.windows(2).all(|r| r[0].end < r[1].start));
            let low = base + (band * height) as f64;
            let reaches = |a: [f64; 2], b: [f64; 2]| {
                a[1].max(b[1]) > low && a[1].min(b[1]) < low + height as f64
            };
            let mut visited = Vec::new();
            for run in runs {
                polygon.visit_edges(run, |a, b| visited.extend(reaches(a, b).then_some((a, b))));
            }
            let expected: Vec<_> = [&polygon.rings[0], &polygon.rings[2]]
                .into_iter()
                .flat_map(|ring| ring.iter().zip(ring.iter().cycle().skip(1)))
                .map(|(&a, &b)| (a, b))
                .filter(|&(a, b)| reaches(a, b))
                .collect();
            assert!(visited == expected, "period {period}, band {band}");
        }
    }
}

/// Rows wider than a band of planes, filled in two parts, match narrower windows (which sum
/// each row from the same left edge) across the seam.
#[test]
fn wide_rows_match_narrower_windows() {
    let w = BAND_CELLS + 1000;
    // Teeth through the rows around the seam, and long edges across all of them.
    let mut ring: Ring = (0..400)
        .map(|i| [w as f64 / 2.0 - 1000.3 + 5.0 * i as f64, [-0.5, 2.5][i % 2]])
        .collect();
    ring.extend([[w as f64 + 7.0, 3.0], [-9.0, 0.25], [-9.0, -2.0]]);
    let polys = vec![vec![ring]];
    let whole = polys_only(&polys, (0, 0, w, 2));
    for (row, cols, rows) in [(0, BAND_CELLS - 1, 2), (1, w / 2 + 3, 1)] {
        let part = polys_only(&polys, (0, row, cols, rows));
        for r in 0..rows {
            let got = &part[r * cols..][..cols];
            assert_eq!(&whole[(row + r) * w..][..cols], got, "row {}", row + r);
        }
    }
}

/// An edge visited in a band of rows makes the pieces it makes there in the whole window, even
/// where its x at the band's row line rounds past a column whose crossing lies just inside the
/// band (such edges are searched for near the crossings of row and column lines).
#[test]
fn edge_pieces_in_a_band_are_the_whole_windows() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: i64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as i64
    };
    let window = EdgeGridWindow {
        c0: 3,
        r0: 5,
        win_w: 60,
        win_h: 50,
    };
    let pieces = |a, b, rows: Range<usize>| {
        let mut out = vec![];
        edge_pieces(a, b, window, rows, |row, slot, area: f64, delta: f64| {
            out.push((row, slot, area.to_bits(), delta.to_bits()))
        });
        out
    };
    let nudge = |v: f64, k: i64| f64::from_bits(v.to_bits().wrapping_add_signed(k));
    let mut slivers = 0;
    for _ in 0..20_000 {
        // Through a column line `cx` near a row line `b`, its ends moved by a few ulps.
        let (b, cx) = (10 + next(40), 5 + next(56));
        let (p, q) = (next(19) - 9, 1 + next(9));
        let (t0, t1) = (1 + next(20), 1 + next(20));
        let mut ends = [
            [(cx - p * t0) as f64, (b - q * t0) as f64],
            [(cx + p * t1) as f64, (b + q * t1) as f64],
        ];
        for v in ends.as_flattened_mut() {
            *v = nudge(*v, next(7) - 3);
        }
        if next(2) == 0 {
            ends.reverse();
        }
        let [a, e] = ends;
        let whole = pieces(a, e, 0..50);
        let line = (b - 5) as usize;
        for rows in [line..50, line.saturating_sub(7)..line, line - 1..line + 1] {
            let expected: Vec<_> = whole
                .iter()
                .filter(|p| rows.contains(&p.0))
                .copied()
                .collect();
            assert_eq!(pieces(a, e, rows), expected, "{a:?} {e:?}");
        }
        // Count the edges with a sliver piece (a column crossing within ulps of `b`) next to
        // the row line.
        let sliver = |p: &&(usize, usize, u64, u64)| f64::from_bits(p.3).abs() < 1e-9;
        if whole
            .iter()
            .filter(|p| p.0 + 1 == line || p.0 == line)
            .any(|p| sliver(&p))
        {
            slivers += 1;
        }
    }
    assert!(slivers > 500, "{slivers}");
}

// ---- Issue #1 regressions: overlapping polygons use capped addition ----

fn cell00(polys: &[Polygon]) -> f64 {
    polys_only(polys, (0, 0, 2, 2))[0]
}

#[test]
fn identical_overlapping_polygons_add_with_cap() {
    let quarter = sq(0.0, 0.0, 0.5, 0.5);
    assert!((cell00(std::slice::from_ref(&quarter)) - 0.25).abs() < 1e-15);
    // Documented capped-additive semantics: 0.25 + 0.25, not the 0.25 union.
    assert!((cell00(&[quarter.clone(), quarter.clone()]) - 0.5).abs() < 1e-15);
    // Saturates at 1.0.
    let five = vec![quarter; 5];
    assert_eq!(cell00(&five), 1.0);
}

#[test]
fn partially_overlapping_polygons_add_with_cap() {
    // Strips x ∈ [0, 0.4] and [0.2, 0.6]: union 0.6, capped sum 0.8.
    let a = sq(0.0, 0.0, 0.4, 1.0);
    let b = sq(0.2, 0.0, 0.6, 1.0);
    assert!((cell00(&[a.clone(), b.clone()]) - 0.8).abs() < 1e-12);
    // Order-independent.
    assert!((cell00(&[b, a]) - 0.8).abs() < 1e-12);
}

#[test]
fn nested_polygons_add_with_cap() {
    let outer_half = sq(0.0, 0.0, 1.0, 0.5);
    let inner_quarter = sq(0.25, 0.0, 0.75, 0.5);
    // Inner (0.25) nested in outer (0.5): capped sum 0.75 (union would be 0.5).
    assert!((cell00(&[outer_half, inner_quarter.clone()]) - 0.75).abs() < 1e-12);
    // Nested inside a full cell saturates at 1.0.
    assert_eq!(cell00(&[sq(0.0, 0.0, 1.0, 1.0), inner_quarter]), 1.0);
    // A hole is not an overlap: it subtracts from its own polygon.
    let with_hole = vec![vec![
        sq(0.0, 0.0, 1.0, 1.0).remove(0),
        sq(0.25, 0.25, 0.75, 0.75).remove(0),
    ]];
    assert!((cell00(&with_hole) - 0.75).abs() < 1e-12);
}

#[test]
fn one_cell_window_at_2_pow_52_rows_keeps_full_coverage() {
    let r0 = (1u64 << 52) + 1;
    let r = r0 as f64;
    let cov =
        try_rasterize_exact_coverage(&[sq(0.0, r, 1.0, r + 1.0)], &[], &[], 0, r0 as usize, 1, 1)
            .unwrap();
    assert_eq!(cov, vec![1.0]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn triangle_at_2_pow_52_covers_half_a_cell() {
    // Both tie directions round the absolute midpoint to a cell edge.
    for c in [1usize << 52, (1usize << 52) + 1] {
        let x = c as f64;
        let triangle = vec![vec![[x, 0.], [x + 1., 0.], [x, 1.], [x, 0.]]];
        assert_eq!(polys_only(&[triangle], (c, 0, 1, 1)), vec![0.5]);
    }
}

#[test]
fn tall_rectangle_first_cell_is_not_erased_by_edge_cutoff() {
    let h = (1u64 << 51) as f64;
    let cov = try_rasterize_exact_coverage(&[sq(0.0, 0.0, 1.0, h)], &[], &[], 0, 0, 1, 1).unwrap();
    assert_eq!(cov, vec![1.0]);
}

#[test]
fn mask_missing_the_grid_has_no_window() {
    let grid = Grid::from_bbox([0.0, 0.0, 10.0, 10.0], 10, 10, GridKind::Planar).unwrap();
    let pm = mask(&zone_square(20.0, 20.0, 25.0, 25.0)).project(&grid);
    assert_eq!(pm.window(), None);
    assert!(pm.clipped_outside());
    // The area still counts the part outside the grid; coverage is empty.
    assert_eq!(pm.area_px(), 25.0);
    let cov = pm.coverage().unwrap();
    assert_eq!(cov.window(), Window::default());
    assert!(cov.as_slice().is_empty());
    assert!(pm.line_lengths_m().unwrap().is_empty());

    // An empty mask projects to nothing.
    let pm = PolygonMask::empty().project(&grid);
    assert_eq!(pm.window(), None);
    assert_eq!(pm.kind(), None);
    assert!(!pm.clipped_outside());
    assert_eq!(pm.area_px(), 0.0);
}

// ---- Cell areas and projected-mask measures ----

#[test]
fn integrate_area_on_a_geographic_grid_uses_authalic_cell_areas() {
    // 1° cells; a polygon covering [1, 3] x [1, 3] exactly.
    let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
    let pm = mask(&zone_square(1.0, 1.0, 3.0, 3.0)).project(&grid);
    let w = pm.window().unwrap();
    assert_eq!(w, Window::new(1, 1, 2, 2));
    assert_eq!(pm.area_px(), 4.0);
    let cov = pm.coverage().unwrap();
    assert_eq!(pm.union_area_px_for(&cov), 4.0);
    let cells = CellAreas::geographic(&grid, w);
    assert_eq!(cells.window(), Some(w));
    assert!(!cells.is_constant(), "row areas vary with latitude");
    match cells.view() {
        CellAreasView::PerRow(rows) => assert_eq!(rows.len(), 2),
        other => panic!("expected per-row areas, got {other:?}"),
    }
    // Row 1 spans latitudes [2, 3].
    let row1 = wgs84_geographic_cell_area_m2(1.0, 2.0, 2.0, 3.0);
    assert!((cells.at(0, 0) - row1).abs() <= row1 * 1e-12);

    let covered = pm.integrate_area(&cells).unwrap();
    assert!(
        covered.matches_cell_product(),
        "all-full cells match c * area"
    );
    let covered_for = pm.integrate_area_for(&cells, &cov).unwrap();
    assert_eq!(covered, covered_for);
    assert_eq!(covered.window(), w);
    let expected = wgs84_geographic_cell_area_m2(1.0, 3.0, 1.0, 3.0);
    assert!(
        (covered.total() - expected).abs() <= expected * 1e-9,
        "{} vs {expected}",
        covered.total()
    );
    for dy in 0..2 {
        for dx in 0..2 {
            let a = cells.at(dx, dy);
            assert!((covered.at(dx, dy) - a).abs() <= a * 1e-9);
        }
    }

    // Areas built for another window are rejected.
    let err = pm
        .integrate_area(&CellAreas::geographic(&grid, grid.window()))
        .unwrap_err();
    assert!(matches!(err, Error::WindowMismatch { .. }), "{err:?}");
    // Areas from a caller mapping need the mapping again.
    let mapped = CellAreas::from_mapping(&grid, w, |x, y| (x, y));
    assert!(matches!(
        pm.integrate_area(&mapped),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        pm.integrate_area_for(&mapped, &cov),
        Err(Error::InvalidInput(_))
    ));
    let via_mapping = pm.integrate_area_with(&mapped, |x, y| (x, y)).unwrap();
    let via_mapping_for = pm
        .integrate_area_for_with(&mapped, &cov, |x, y| (x, y))
        .unwrap();
    assert_eq!(via_mapping, via_mapping_for);
    assert!((via_mapping.total() - expected).abs() <= expected * 1e-3);

    // Partial cells on a geographic grid report matches_cell_product() == false.
    let partial = mask(&zone_square(1.25, 1.25, 2.75, 2.75)).project(&grid);
    let pw = partial.window().unwrap();
    let pcells = CellAreas::geographic(&grid, pw);
    let pcov = partial.coverage().unwrap();
    let pcovered = partial.integrate_area_for(&pcells, &pcov).unwrap();
    assert!(!pcovered.matches_cell_product());
}

#[test]
fn equal_area_cells_scale_coverage() {
    // One grid unit is 100 m.
    let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
    let cells = CellAreas::equal_area(&grid, 100.0).unwrap();
    assert!(cells.is_constant());
    assert_eq!(cells.window(), None);
    assert_eq!(cells.view(), CellAreasView::Constant(10_000.0));
    assert!(matches!(
        CellAreas::equal_area(&grid, 0.0),
        Err(Error::InvalidMeasure { .. })
    ));
    // Half of the cell at column 0 and the whole cell at column 1 of row 0.
    let pm = mask(&zone_square(0.5, 3.0, 2.0, 4.0)).project(&grid);
    let covered = pm.integrate_area(&cells).unwrap();
    assert!(covered.matches_cell_product());
    assert_eq!(covered.window(), Window::new(0, 0, 2, 1));
    assert_eq!(covered.as_slice(), [5_000.0, 10_000.0]);
}

#[test]
fn line_lengths_on_planar_and_geographic_grids() {
    let line = mask(&ZoneGeometry::LineString(vec![[0.5, 0.5], [3.5, 0.5]]));

    // Planar grid: lengths in grid units.
    let planar = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
    let pm = line.project(&planar);
    assert_eq!(pm.kind(), Some(GeomKind::Line));
    assert_eq!(pm.window(), Some(Window::new(0, 3, 4, 1)));
    assert_eq!(pm.line_lengths_m().unwrap(), [0.5, 1.0, 1.0, 0.5]);
    assert_eq!(pm.coverage().unwrap().as_slice(), [0.5, 1.0, 1.0, 0.5]);
    assert_eq!(pm.area_px(), 0.0);

    // Geographic grid: geodesic metres per clipped span.
    let geo = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
    let pm = line.project(&geo);
    let lengths = pm.line_lengths_m().unwrap();
    let span = |a: f64, b: f64| wgs84_lonlat_segment_length_m(a, 0.5, b, 0.5).unwrap();
    let expected = [
        span(0.5, 1.0),
        span(1.0, 2.0),
        span(2.0, 3.0),
        span(3.0, 3.5),
    ];
    for (got, want) in lengths.iter().zip(expected) {
        assert!((got - want).abs() <= want * 1e-12, "{got} vs {want}");
    }
    // An explicit mapping replaces the identity; a non-finite one is rejected.
    let doubled = pm.line_lengths_m_with(|x, y| (2.0 * x, y)).unwrap();
    assert!((doubled[1] - span(2.0, 4.0)).abs() <= span(2.0, 4.0) * 1e-12);
    assert!(matches!(
        pm.line_lengths_m_with(|_, _| (f64::NAN, 0.0)),
        Err(Error::InvalidGeometry(_))
    ));
}

#[test]
fn clipped_high_latitude_lengths_match_proj_across_antimeridian() {
    // Independent references from pyproj 3.8.0, Geod(ellps="WGS84")
    // .inv(lon0, 80.5, lon1, 80.5)[2] for each clipped span in degrees.
    let grid = Grid::from_bbox([178., 80., 182., 81.], 4, 1, GridKind::Geographic).unwrap();
    let line = mask(&ZoneGeometry::LineString(vec![
        [178.25, 80.5],
        [181.75, 80.5],
    ]));
    let pm = line.project(&grid);
    let expected = [
        13_824.752_938_507_954,
        18_432.904_349_016_83,
        18_432.904_349_016_83,
        13_824.752_938_507_954,
    ];
    let lengths = pm.line_lengths_m().unwrap();
    assert_eq!(lengths.len(), expected.len());
    for (length, reference) in lengths.iter().zip(expected) {
        assert!((length - reference).abs() < 1e-6, "{length} vs {reference}");
    }
}

#[test]
fn containing_cell_saturates_at_extreme_magnitudes() {
    // Regression (fuzz): `ceil(-huge) as i64` saturates to `i64::MIN`; subtracting one overflowed.
    assert_eq!(containing_cell(-1e300, -1e300), i64::MIN);
    assert_eq!(containing_cell(f64::MIN, f64::MIN), i64::MIN);
    assert_eq!(containing_cell(1e300, 1e300), i64::MAX);
    assert_eq!(containing_cell(2.25, 2.75), 2);
}

#[test]
fn coverage_with_huge_negative_coordinates_does_not_panic() {
    let poly = vec![vec![
        [-1e300, -1e300],
        [1.0, -1e300],
        [1.0, 1.0],
        [-1e300, 1.0],
    ]];
    let cov = Coverage::rasterize(&[poly], &[], &[], Window::new(0, 0, 2, 2)).unwrap();
    assert!(cov.as_slice().iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn all_touched_rejects_oversized_grid_before_allocation() {
    let grid = Grid::from_bbox([0.0, 0.0, 1.0, 1.0], u32::MAX, u32::MAX, GridKind::Planar).unwrap();
    let empty = PolygonMask::empty();
    let err = empty.rasterize_all_touched(&grid).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
    let err = empty.rasterize_all_touched_bits(&grid).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
}

#[test]
fn unbounded_cell_limit_is_clamped_to_allocatable_size() {
    let side = 1usize << 30;
    let err =
        Coverage::rasterize_with_limit(&[], &[], &[], Window::new(0, 0, side, side), usize::MAX)
            .unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
}

#[test]
#[should_panic(expected = "outside coverage window")]
fn coverage_at_panics_on_row_out_of_window() {
    let cov = Coverage::new(Window::new(0, 0, 2, 2), vec![0.0; 4]).unwrap();
    cov.at(0, 2);
}

#[test]
#[should_panic(expected = "outside area window")]
fn covered_areas_at_panics_on_column_out_of_window() {
    let areas = CoveredAreas {
        window: Window::new(0, 0, 2, 2),
        values: vec![0.0; 4],
        matches_cell_product: true,
    };
    areas.at(2, 0);
}

#[test]
fn coverage_and_covered_areas_as_ref_index_and_iter() {
    let cov = Coverage::new(Window::new(0, 0, 2, 2), vec![0.1, 0.2, 0.3, 0.4]).unwrap();
    assert_eq!(cov.len(), 4);
    assert!(!cov.is_empty());
    assert_eq!(cov.as_ref(), &[0.1, 0.2, 0.3, 0.4]);
    assert_eq!(cov[(1, 0)], 0.2);
    assert_eq!(cov[(0, 1)], 0.3);
    assert_eq!(
        cov.iter().copied().collect::<Vec<_>>(),
        vec![0.1, 0.2, 0.3, 0.4]
    );

    let areas = CoveredAreas {
        window: Window::new(1, 2, 2, 2),
        values: vec![10.0, 20.0, 30.0, 40.0],
        matches_cell_product: false,
    };
    assert_eq!(areas.len(), 4);
    assert!(!areas.is_empty());
    assert_eq!(areas.as_ref(), &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(areas[(1, 0)], 20.0);
    assert_eq!(areas[(0, 1)], 30.0);
    assert_eq!(
        areas.iter().copied().collect::<Vec<_>>(),
        vec![10.0, 20.0, 30.0, 40.0]
    );
}

fn assert_indexed_matches_direct_bits(projected: &ProjectedMask, windows: &[Window]) {
    let mut scratch = CoverageScratch::new();
    for &w in windows {
        let direct = try_rasterize_exact_coverage(
            &projected.polys_px,
            &projected.lines_px,
            &projected.pts_px,
            w.col0,
            w.row0,
            w.width,
            w.height,
        )
        .unwrap();
        let view = projected.coverage_into(w, &mut scratch).unwrap();
        assert_eq!(view.window(), w);
        assert_eq!(view.len(), direct.len());
        for (i, (&got, &exp)) in view.as_slice().iter().zip(&direct).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "bit mismatch at linear index {i} in {w:?}: got {got}, expected {exp}"
            );
        }
        let owned = projected.coverage_in(w).unwrap();
        assert_eq!(owned.as_slice(), view.as_slice());
    }
}

#[test]
fn coverage_into_bit_identical_antimeridian_slivers_tall_and_out_of_bounds() {
    use std::f64::consts::TAU;

    // 1. Antimeridian-crossing polygon on a geographic grid (creates ±360° shifted copies).
    let geo_grid =
        Grid::from_bbox([-180.0, -90.0, 180.0, 90.0], 360, 180, GridKind::Geographic).unwrap();
    let mut am_ring = Vec::with_capacity(200);
    for i in 0..200 {
        let t = TAU * (i as f64) / 200.0;
        let r = if i % 2 == 0 { 22.0 } else { 11.0 };
        am_ring.push([175.0 + r * t.cos(), 5.0 + r * t.sin()]);
    }
    let am_mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![am_ring])).unwrap();
    let am_proj = am_mask.project(&geo_grid);
    let am_windows = vec![
        Window::new(0, 64, 360, 16),
        Window::new(0, 80, 360, 16),
        Window::new(340, 72, 20, 16), // right edge (c0 >> left of shifted copy)
        Window::new(0, 72, 30, 16),   // left edge (antimeridian wrap copy)
        Window::new(0, 0, 360, 180),  // full grid (wide-query fast path)
    ];
    assert_indexed_matches_direct_bits(&am_proj, &am_windows);

    // 2. Thin slivers + tall edges (> 100 rows) + vertices outside [0, grid_height)
    //    (exercises `tall` bucket list, two-pointer merge, and multi-bucket dedup).
    let grid = Grid::from_bbox([0.0, 0.0, 256.0, 256.0], 256, 256, GridKind::Planar).unwrap();
    let mut tall_and_detailed = Vec::with_capacity(160);
    // Start above the grid (y = -20) and drop straight down to y = 270 (tall edge!).
    tall_and_detailed.push([20.25, -20.0]);
    tall_and_detailed.push([20.75, 270.0]);
    // Return up the right side with 150 zigzag vertices spanning 20..240.
    for i in 0..150 {
        let y = 240.0 - (i as f64) * (220.0 / 150.0);
        let x = if i % 2 == 0 { 180.3 } else { 95.7 };
        tall_and_detailed.push([x, y]);
    }
    // Add a thin sub-pixel sliver polygon (1e-5 px wide) as a second part.
    let sliver = vec![
        [100.1, 50.2],
        [100.10001, 50.2],
        [100.10001, 90.8],
        [100.1, 90.8],
    ];
    let geom = ZoneGeometry::MultiPolygon(vec![vec![tall_and_detailed], vec![sliver]]);
    let proj = PolygonMask::from_geometry(&geom).unwrap().project(&grid);
    let windows = vec![
        Window::new(0, 0, 256, 16),     // aligned bucket 0 + tall edge
        Window::new(0, 16, 256, 16),    // aligned bucket 1 + tall edge
        Window::new(0, 7, 256, 16),     // unaligned 2-bucket + tall edge
        Window::new(50, 48, 128, 32),   // right-shifted c0 > 20.75 (tall edge to left of c0!)
        Window::new(150, 100, 100, 16), // right-shifted c0 inside zigzag
        Window::new(0, 240, 256, 16),   // bottom strip
        Window::new(0, 260, 256, 16),   // beyond grid_height (only tall/out-of-range edge!)
        Window::new(0, 0, 256, 256),    // full grid
    ];
    assert_indexed_matches_direct_bits(&proj, &windows);
}

#[test]
fn coverage_scratch_and_view_api_and_limits() {
    let grid = Grid::from_bbox([0.0, 0.0, 16.0, 16.0], 16, 16, GridKind::Planar).unwrap();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [2.5, 2.0],
        [10.5, 2.0],
        [10.5, 10.0],
        [2.5, 10.0],
    ]]);
    let proj = PolygonMask::from_geometry(&poly).unwrap().project(&grid);

    let mut scratch = CoverageScratch::default();
    assert_eq!(scratch.capacity(), 0);

    // Empty window succeeds with empty view.
    let empty_w = Window::new(0, 0, 16, 0);
    let empty_view = proj.coverage_into(empty_w, &mut scratch).unwrap();
    assert!(empty_view.is_empty());
    assert_eq!(empty_view.len(), 0);
    assert_eq!(empty_view.get(0, 0), None);

    // Limit check fails before allocating.
    let err = proj
        .coverage_into_with_limit(Window::new(0, 0, 16, 4), 32, &mut scratch)
        .unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
    assert_eq!(scratch.capacity(), 0);

    // Normal strip + CoverageView methods (north-up grid: y in [2, 10] maps to rows [6, 14)).
    let w = Window::new(0, 6, 16, 4);
    let view = proj.coverage_into(w, &mut scratch).unwrap();
    assert_eq!(view.window(), w);
    assert_eq!(view.len(), 64);
    assert!(!view.is_empty());
    assert_eq!(view.get(2, 0), Some(0.5));
    assert_eq!(view.at(3, 0), 1.0);
    assert_eq!(view[(3, 0)], 1.0);
    assert_eq!(view.get(16, 0), None);
    assert_eq!(view.get(0, 4), None);
    assert_eq!(view.as_ref().len(), 64);
    assert_eq!(view.iter().count(), 64);
    assert!((view.sum() - 32.0).abs() < 1e-12);
    let owned = view.to_coverage();
    assert_eq!(owned.view(), view);
    assert_eq!(owned.get(2, 0), Some(0.5));
    assert_eq!(owned.get(99, 0), None);

    // clear retains capacity; shrink_to(0) releases it.
    let cap = scratch.capacity();
    assert!(cap >= 64);
    scratch.clear();
    assert_eq!(scratch.capacity(), cap);
    scratch.shrink_to(0);
    assert_eq!(scratch.capacity(), 0);

    let pre = CoverageScratch::with_capacity(128);
    assert!(pre.capacity() >= 128);
    let mut pre_win = CoverageScratch::for_window(16, 4);
    assert!(pre_win.capacity() >= 64);
    pre_win.shrink_to_fit();
    assert_eq!(pre_win.capacity(), 0);
}

#[test]
fn rasterize_polygon_long_edge_avoids_global_t_cancellation() {
    let win = Window::new(0, 0, 4, 4);
    for l in [1e8_f64, 1e15, 1e20, 1e100] {
        let diag = vec![vec![[-l, -l], [l, l], [-l, l]]];
        let cov = Coverage::rasterize_polygon(&diag, win).unwrap();
        assert!((cov.at(0, 0) - 0.5).abs() < 1e-12, "L={l}");
        assert!((cov.at(0, 1) - 1.0).abs() < 1e-12, "L={l}");
        assert!((cov.at(1, 0) - 0.0).abs() < 1e-12, "L={l}");
        assert!((cov.sum() - 8.0).abs() < 1e-12, "L={l}");
    }
}

#[test]
fn cell_areas_from_mapping_handles_polar_singularity() {
    // EPSG:3413 (NSIDC Polar Stereographic North) and EPSG:3031 (Antarctic Polar Stereographic)
    // 10 km x 10 km pixel centered directly on each pole.
    for (epsg, expected_m2) in [
        (3413u32, 106_312_302.605_158_f64),
        (3031u32, 105_677_016.627_591_f64),
    ] {
        let model = pure_proj::CrsModel::from_epsg(epsg).unwrap();
        let grid = Grid::new(
            Affine2D::from_matrix([10_000.0, 0.0, -5_000.0, 0.0, -10_000.0, 5_000.0]),
            1,
            1,
            GridKind::Planar,
        )
        .unwrap();
        let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, 1, 1), |x, y| {
            model.to_lonlat_deg_raw(x, y)
        });
        let got = areas.at(0, 0);
        assert!(
            (got - expected_m2).abs() / expected_m2 < 1e-5,
            "EPSG:{epsg} pole cell area: got={got}, expected={expected_m2}"
        );
    }
}

#[test]
fn cell_areas_axis_aligned_handles_rotation_and_antimeridian_wrap() {
    let win = Window::new(0, 0, 4, 4);
    // 90°-rotated grid must fall back to from_mapping instead of returning 0.0 m².
    let rot90 = Grid::new(
        Affine2D::from_matrix([0.0, 1.0, 10.0, 1.0, 0.0, 20.0]),
        4,
        4,
        crate::grid::GridKind::Geographic,
    )
    .unwrap();
    let got = CellAreas::axis_aligned(&rot90, win, |x| x, |y| y);
    let exp = CellAreas::from_mapping(&rot90, win, |x, y| (x, y));
    assert!((got.at(1, 1) - exp.at(1, 1)).abs() < 1e-6);
    assert!(got.at(1, 1) > 1e9);

    // Wrapped antimeridian cell (179.5 -> -179.5) must measure 1°, not 359°.
    let wrap = |x: f64| (x + 180.0).rem_euclid(360.0) - 180.0;
    let am = Grid::new(
        Affine2D::from_matrix([1.0, 0.0, 179.5, 0.0, -1.0, 10.0]),
        4,
        4,
        crate::grid::GridKind::Geographic,
    )
    .unwrap();
    let got_am = CellAreas::axis_aligned(&am, win, wrap, |y| y);
    let exp_am = CellAreas::geographic(&am, win);
    assert!((got_am.at(0, 0) - exp_am.at(0, 0)).abs() / exp_am.at(0, 0) < 1e-12);
}

#[test]
fn tiled_point_coverage_is_partition_invariant_across_seams_and_outer_edges() {
    let grid = Grid::from_bbox([0.0, 0.0, 2.0, 2.0], 2, 2, GridKind::Planar).unwrap();
    // Includes 4-tile interior corner (1, 1), internal seams (1, 0.5) & (0.5, 1),
    // and outer right/bottom/corner grid boundaries (2, 1.5), (0.5, 0), (2, 0).
    let pts = ZoneGeometry::MultiPoint(vec![
        [1.0, 1.0],
        [1.0, 0.5],
        [0.5, 1.0],
        [2.0, 1.5],
        [0.5, 0.0],
        [2.0, 0.0],
    ]);
    let projected = PolygonMask::from_geometry(&pts).unwrap().project(&grid);
    let whole = projected.coverage_in(Window::new(0, 0, 2, 2)).unwrap();

    for r in 0..2 {
        for c in 0..2 {
            let tile = projected.coverage_in(Window::new(c, r, 1, 1)).unwrap();
            assert_eq!(
                tile.at(0, 0),
                whole.at(c, r),
                "tile ({c}, {r}) disagreed with whole window"
            );
        }
    }
    assert_eq!(whole.sum(), 6.0);
}

#[test]
fn mixed_line_and_multiple_points_accumulate_without_polygons_and_cap_with_polygons() {
    let win = Window::new(0, 0, 1, 1);
    let line = vec![[0.0, 0.0], [1.0, 1.0]];
    let pts = [[0.5, 0.5], [0.25, 0.75]];

    let no_poly = Coverage::rasterize(&[], std::slice::from_ref(&line), &pts, win).unwrap();
    assert!((no_poly.at(0, 0) - (std::f64::consts::SQRT_2 + 2.0)).abs() < 1e-12);

    let with_poly = Coverage::rasterize(&[sq(0.0, 0.0, 0.5, 0.5)], &[line], &pts, win).unwrap();
    assert_eq!(with_poly.at(0, 0), 1.0);
}

#[test]
fn cell_areas_from_mapping_web_mercator_adaptive_lattice() {
    // ±20° lon, 0..70° lat Web Mercator window on a 512² grid. A fixed 5×5 lattice biased the
    // area-weighted mean latitude by ~0.44°.
    const R: f64 = 6_378_137.0;
    let n = 512usize;
    let x_max = 20.0_f64.to_radians() * R;
    let y_max = (70.0_f64.to_radians().tan() + 1.0 / 70.0_f64.to_radians().cos()).ln() * R;
    let px = 2.0 * x_max / n as f64;
    let py = y_max / n as f64;
    let grid = Grid::new(
        Affine2D::from_matrix([px, 0.0, -x_max, 0.0, -py, y_max]),
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let to_lonlat = |x: f64, y: f64| ((x / R).to_degrees(), (y / R).sinh().atan().to_degrees());
    let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, n, n), to_lonlat);
    let t = grid.affine();
    let (mut tot_est, mut tot_true, mut wl_est, mut wl_true) = (0.0, 0.0, 0.0, 0.0);
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let lat = to_lonlat(0.0, t.forward(0.0, r as f64 + 0.5).1).1;
        for c in 0..n {
            let exact = wgs84_projected_pixel_area_m2(&to_lonlat, &t, c as f64, r as f64);
            let est = areas.at(c, r);
            max_rel = max_rel.max((est - exact).abs() / exact);
            tot_est += est;
            tot_true += exact;
            wl_est += est * lat;
            wl_true += exact * lat;
        }
    }
    let mean_err = (wl_est / tot_est - wl_true / tot_true).abs();
    assert!(mean_err < 1e-4, "area-weighted mean lat error {mean_err}");
    assert!(max_rel < 1e-4, "max per-cell relative area error {max_rel}");
}

#[test]
fn multipolygon_row_span_parity_and_speed() {
    // Parity: multi-part MultiPolygon equals the sum of each part rasterized alone.
    let parts: Vec<Polygon> = vec![
        sq(2.3, 1.7, 9.1, 4.2),
        sq(3.0, 20.5, 30.25, 28.75),
        sq(0.5, 40.0, 3.5, 47.9),
    ];
    let win = (0, 0, 40, 48);
    let all = polys_only(&parts, win);
    let mut sum = vec![0.0; all.len()];
    for p in &parts {
        for (s, v) in sum.iter_mut().zip(polys_only(std::slice::from_ref(p), win)) {
            *s += v;
        }
    }
    for (a, b) in all.iter().zip(&sum) {
        assert!((a - b).abs() < 1e-12);
    }
    // A window that clips parts vertically still matches per-part sums.
    let win2 = (1, 5, 20, 40);
    let clipped = polys_only(&parts, win2);
    let mut sum2 = vec![0.0; clipped.len()];
    for p in &parts {
        for (s, v) in sum2
            .iter_mut()
            .zip(polys_only(std::slice::from_ref(p), win2))
        {
            *s += v;
        }
    }
    for (a, b) in clipped.iter().zip(&sum2) {
        assert!((a - b).abs() < 1e-12);
    }

    // Speed: 500 small parts over a 1024² window.
    let many: Vec<Polygon> = (0..500)
        .map(|i| {
            let x = (i % 25) as f64 * 40.0 + 1.5;
            let y = (i / 25) as f64 * 50.0 + 2.5;
            sq(x, y, x + 20.0, y + 30.0)
        })
        .collect();
    let t = std::time::Instant::now();
    let cov = polys_only(&many, (0, 0, 1024, 1024));
    let el = t.elapsed();
    assert!((cov.iter().sum::<f64>() - 500.0 * 600.0).abs() < 1e-6);
    assert!(el.as_secs_f64() < 5.0, "500-part MultiPolygon took {el:?}");
}

#[test]
fn cell_areas_from_mapping_rotated_mercator_64x64_has_no_lattice_overshoot() {
    // A 64×64 window must never get a lattice denser than one node per pixel (65 nodes sampled
    // beyond the last pixel centre and distorted interpolation by up to 3e-3).
    const R: f64 = 6_378_137.0;
    let n = 64usize;
    let (sin, cos) = std::f64::consts::FRAC_PI_4.sin_cos();
    let px = 150_000.0;
    // 45°-rotated pixel basis, origin placed so the window spans mid-latitudes.
    let grid = Grid::new(
        Affine2D::from_matrix([px * cos, px * sin, 0.0, px * sin, -px * cos, 4_000_000.0]),
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let to_lonlat = |x: f64, y: f64| ((x / R).to_degrees(), (y / R).sinh().atan().to_degrees());
    let areas = CellAreas::from_mapping(&grid, Window::new(0, 0, n, n), to_lonlat);
    let t = grid.affine();
    for r in 0..n {
        for c in 0..n {
            let exact = wgs84_projected_pixel_area_m2(&to_lonlat, &t, c as f64, r as f64);
            let est = areas.at(c, r);
            assert!(
                (est - exact).abs() <= 1e-9 * exact,
                "cell ({c},{r}): est {est}, exact {exact}"
            );
        }
    }
}

#[test]
fn ring_signed_area_handles_large_coordinate_outliers_and_offsets() {
    // Issue #115: subtracting ring[0] = (2^54, 2^54) rounds 0 - 2^54 and 1 - 2^54 identically,
    // collapsing the triangle area to 0.
    let big = 2.0_f64.powi(54);
    let expected = 2.0_f64.powi(53);
    let tri = [[big, big], [0.0, 0.0], [1.0, 0.0]];
    assert_eq!(ring_signed_area(&tri), expected);

    // Rotation invariance and reversal negation.
    for rot in 1..tri.len() {
        let rotated = [tri[rot], tri[(rot + 1) % 3], tri[(rot + 2) % 3]];
        assert_eq!(ring_signed_area(&rotated), expected);
    }
    let reversed = [tri[2], tri[1], tri[0]];
    assert_eq!(ring_signed_area(&reversed), -expected);

    // Negative outlier vertex must also not cancel.
    let neg_tri = [[-big, -big], [0.0, 0.0], [1.0, 0.0]];
    assert_eq!(ring_signed_area(&neg_tri), -expected);

    // Tightly clustered large-offset ring must still preserve sub-unit area.
    let off = 1e16;
    let clustered = [[off, off], [off + 2.0, off], [off, off + 2.0]];
    assert_eq!(ring_signed_area(&clustered), 2.0);

    // End-to-end rasterization on [0, 0, 2, 2] must not silently discard the ring.
    let cov = polys_only(&[vec![tri.to_vec()]], (0, 0, 2, 2));
    assert!(
        cov[0] > 0.0,
        "large-coord triangle should cover pixel (0, 0), got {cov:?}"
    );
}

#[test]
fn sliver_polygons_are_not_dropped_by_unconditional_snapping() {
    // Issue #120: 1×1 planar grid [0, 0, 1, 1], triangle [(0, 0), (2^-21, 0), (0, 1)], pixel value 7.
    let w = 2.0_f64.powi(-21);
    let expected_cov = 0.5 * w; // 2.384185791015625e-7
    let tri = vec![vec![[0.0, 0.0], [w, 0.0], [0.0, 1.0], [0.0, 0.0]]];
    let mask = PolygonMask::from_polygons(vec![tri]).unwrap();

    let planar_grid = Grid::from_bbox([0.0, 0.0, 1.0, 1.0], 1, 1, GridKind::Planar).unwrap();
    let proj_planar = mask.project(&planar_grid);
    let cov_planar = proj_planar.coverage().unwrap();
    assert!(
        (cov_planar.at(0, 0) - expected_cov).abs() < 1e-15,
        "planar sliver coverage mismatch: got {}, expected {expected_cov}",
        cov_planar.at(0, 0)
    );
    let band = [7.0_f64];
    let st_planar = &crate::zonal_stats(
        &planar_grid,
        &mask,
        &[&band[..]],
        &crate::StatsOptions::default(),
    )
    .unwrap()[0];
    assert_eq!(st_planar.mean, Some(7.0));

    // WGS84 geographic 1×1° grid [0, 0, 1, 1]: triangle [(0, 0), (2^-21, 0), (0, 1)]
    // has true ellipsoidal area ~2934.638966 m² (must not collapse to 0 m²).
    let geo_grid = Grid::from_bbox([0.0, 0.0, 1.0, 1.0], 1, 1, GridKind::Geographic).unwrap();
    let st_geo = &crate::zonal_stats(
        &geo_grid,
        &mask,
        &[&band[..]],
        &crate::StatsOptions::default(),
    )
    .unwrap()[0];
    assert_eq!(st_geo.mean, Some(7.0));
    let area_m2 = match st_geo.measure {
        crate::GeomMeasure::Polygon { area_m2: Some(a) } => a,
        other => panic!("expected Polygon area_m2, got {other:?}"),
    };
    assert!(
        (area_m2 - 2_934.638_966).abs() < 1.0,
        "geographic sliver area mismatch: got {area_m2} m², expected ~2934.64 m²"
    );
}

#[test]
fn pinched_staircases_share_one_scan() {
    // Two raster-derived staircases meet at (256, 256).
    let mut left = vec![[256., 256.], [0., 256.], [0., 0.]];
    for y in 0..256 {
        let y = f64::from(y);
        left.extend([[y + 1., y], [y + 1., y + 1.]]);
    }
    let mut right: Ring = left.iter().map(|[x, y]| [512. - x, 512. - y]).collect();
    left.pop();
    let w = Window::new(0, 0, 512, 512);
    for (reverse, hole) in [(false, false), (true, false), (false, true)] {
        if reverse {
            right.reverse();
        }
        let mut rings = vec![left.iter().chain(&right).copied().collect()];
        if hole {
            rings.push(sq(1., 10., 3., 12.).remove(0));
        }
        let cov = Coverage::rasterize_polygon(&rings, w).unwrap();
        // Both staircases and the optional hole share one scan in each rasterizer.
        let normalized = crate::even_odd::polygons(std::slice::from_ref(&rings));
        assert_eq!(normalized.len(), 1);
        assert_eq!(normalized[0].as_ref().len(), 2 + usize::from(hole));
        let index = EdgeIndex::build(&normalized, 512);
        assert_eq!(index.polygons().len(), 1);
        let mut indexed = vec![0.; 512 * 512];
        let mut scratch = CoverageScratch::new();
        assert!(rasterize_indexed_polygons_into(
            &index,
            0,
            0,
            512,
            512,
            &mut indexed,
            &mut scratch.area,
            &mut scratch.run_delta,
            &mut scratch.active_edges,
        ));
        assert_eq!(indexed, cov.as_slice());
        for y in 0..512 {
            for x in 0..512 {
                let inside = if y < 256 { x <= y } else { x >= y };
                let cut = hole && (1..3).contains(&x) && (10..12).contains(&y);
                assert_eq!(cov.at(x, y), f64::from(inside && !cut), "{x},{y}");
            }
        }
        if reverse {
            right.reverse();
        }
    }
}

#[test]
fn bends_matches_direct_deviation() {
    let direct = |pa: Pt, pb: Pt, pm: Pt, first: bool| {
        let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
        let length = dx.hypot(dy);
        let (x, y) = (pm[0] - pa[0], pm[1] - pa[1]);
        let error = if length > 0.0 {
            let (ux, uy) = (dx / length, dy / length);
            let along = (x * ux + y * uy).clamp(0.0, length);
            (x - along * ux).hypot(y - along * uy)
        } else {
            x.hypot(y)
        };
        let tolerance = (length * 1e-6).clamp(1e-6, 0.01);
        error.is_finite() && (first || error > tolerance)
    };
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for i in 0..20_000u64 {
        let scale = [1e-9, 1e-3, 1.0, 1e2, 1e5, 1e6, 1e12, 1e200][(i % 8) as usize];
        let origin = [1.0, 1e6][(i / 8 % 2) as usize] * (random() - 0.5);
        let pa = [origin + random() * scale, origin + random() * scale];
        let pb = match i % 13 {
            0 => [pa[0] + (random() - 0.5) * scale, pa[1]],
            1 => pa,
            _ => [
                pa[0] + (random() - 0.5) * scale,
                pa[1] + (random() - 0.5) * scale,
            ],
        };
        let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
        let length = dx.hypot(dy);
        let tolerance = (length * 1e-6).clamp(1e-6, 0.01);
        let t = [
            0.0,
            1.0,
            -1e-7,
            1.0 + 1e-7,
            -random(),
            1.0 + random(),
            random(),
        ][(i % 7) as usize];
        let near = [1e-5, 1e-6, 1e-7, 1e-9, 1e-15, 0.0][(i % 6) as usize];
        let offset =
            tolerance * (1.0 + (random() - 0.5) * near) * [1.0, 0.5, 2.0][(i % 3) as usize];
        let (nx, ny) = if length > 0.0 {
            (-dy / length, dx / length)
        } else {
            (1.0, 0.0)
        };
        let pm = [pa[0] + dx * t + nx * offset, pa[1] + dy * t + ny * offset];
        let first = i % 5 == 0;
        assert_eq!(
            bends(pa, pb, pm, first),
            direct(pa, pb, pm, first),
            "{pa:?} {pb:?} {pm:?}"
        );
    }
}

#[test]
fn covered_runs_of_several_polygons_match_the_coverage_plane() {
    // Slivers below COV_EPS that add up across polygons (or stay below), and overlaps.
    let sliver = |x: f64, y: f64, t: f64| {
        vec![vec![
            [x, y],
            [x + 3.0, y],
            [x + 3.0, y + t],
            [x, y + t],
            [x, y],
        ]]
    };
    let polys: Vec<Polygon> = vec![
        sliver(41.0, 7.25, 0.6e-12),
        sliver(41.5, 7.25, 0.6e-12),
        sliver(41.0, 20.5, 0.4e-12),
        sliver(41.0, 20.5, 0.4e-12),
        vec![vec![
            [1.3, 0.7],
            [37.9, 4.2],
            [30.1, 29.8],
            [6.4, 21.5],
            [1.3, 0.7],
        ]],
        vec![vec![[10.0, 10.0], [25.0, 12.0], [18.0, 26.0], [10.0, 10.0]]],
    ];
    let (w, h) = (50, 30);
    let cov = try_rasterize_exact_coverage(&polys, &[], &[], 0, 0, w, h).unwrap();
    let expected: Vec<bool> = cov.iter().map(|&v| v > COV_EPS).collect();
    let mut marked = vec![false; w * h];
    for_each_covered_run(&polys, (0, 0, w, h), |row, cols| {
        marked[row * w + cols.start..row * w + cols.end].fill(true);
    });
    assert_eq!(marked, expected);
    // The slivers' cells: marked only where two of them add up past COV_EPS.
    assert!(marked[7 * w + 42] && !marked[7 * w + 41] && !marked[20 * w + 42]);
}
