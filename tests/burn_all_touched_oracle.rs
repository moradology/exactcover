//! Issue #117. Analytical unit-cell checks and Rasterio 1.5.2 / GDAL 3.12.2 masks from
//! rasterize([geometry], out_shape=(8, 8), transform=from_bounds(0, 0, 8, 8, 8, 8),
//!           all_touched=True). Expectations use world-space unit cells, north up.

use exactcover::{
    BurnMerge, BurnMode, Grid, GridKind, LabelData, PolygonMask, Ring, ZoneFeature, ZoneGeometry,
    burn_features,
};

fn grid() -> Grid {
    Grid::from_bbox([0., 0., 8., 8.], 8, 8, GridKind::Planar).unwrap()
}

fn rect(x: f64, y: f64, u: f64, v: f64) -> Ring {
    vec![[x, y], [u, y], [u, v], [x, v], [x, y]]
}

// (x, y) is the lower-left corner of the cell.
fn cells(inside: impl Fn(i32, i32) -> bool) -> [bool; 64] {
    std::array::from_fn(|i| inside(i as i32 % 8, 7 - i as i32 / 8))
}

fn burn(geom: &ZoneGeometry, mode: BurnMode<'_>) -> LabelData {
    let feature = ZoneFeature::new(geom.clone()).with_property("class", 7);
    burn_features(&grid(), [&feature], mode).unwrap().data
}

fn constant(geom: &ZoneGeometry) -> Vec<i32> {
    burn(
        geom,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: true,
        },
    )
    .into_i32()
    .unwrap()
}

#[track_caller]
fn check(geom: &ZoneGeometry, expected: [bool; 64]) {
    assert_eq!(constant(geom), expected.map(i32::from), "{geom:?}");
    let mask = PolygonMask::from_geometry(geom).unwrap();
    assert_eq!(
        mask.rasterize_all_touched(&grid()).unwrap(),
        expected,
        "{geom:?}"
    );
}

#[test]
fn issue_117_six_pixels_in_every_discrete_mode() {
    let geom = ZoneGeometry::Polygon(vec![rect(1., 1., 4., 3.)]);
    // Rasterio rows 5 and 6 are ".###....", all others are empty.
    let expected = cells(|x, y| (1..4).contains(&x) && (1..3).contains(&y));
    check(&geom, expected);
    let class = burn(
        &geom,
        BurnMode::ClassId {
            attribute: "class",
            class_map: None,
            background: -1,
            all_touched: true,
            merge: BurnMerge::First,
        },
    );
    assert_eq!(
        class.into_i32().unwrap(),
        expected.map(|b| if b { 7 } else { -1 })
    );
    let instance = burn(
        &geom,
        BurnMode::InstanceId {
            all_touched: true,
            merge: BurnMerge::Last,
        },
    );
    assert_eq!(instance.into_u32().unwrap(), expected.map(u32::from));
    let (fractions, _) = burn(&geom, BurnMode::FractionalForeground)
        .into_fractions()
        .unwrap();
    assert_eq!(fractions, expected.map(|b| f32::from(u8::from(b))));
    let (planes, _) = burn(
        &geom,
        BurnMode::FractionalClasses {
            attribute: "class",
            num_classes: 8.try_into().unwrap(),
            class_map: None,
        },
    )
    .into_fractions()
    .unwrap();
    assert_eq!(&planes[7 * 64..], fractions);
    assert!(planes[..7 * 64].iter().all(|&v| v == 0.0));

    let mask = PolygonMask::from_geometry(&geom).unwrap();
    let packed = mask
        .rasterize_all_touched_bits_with(&grid(), |x, y| Some((x, y)))
        .unwrap();
    assert_eq!(packed, (vec![0, 0x000e_0e00], 6));
}

#[test]
fn aligned_hole_and_outer_grid_edges() {
    let donut = ZoneGeometry::Polygon(vec![rect(0., 0., 8., 8.), rect(2., 2., 6., 6.)]);
    check(
        &donut,
        cells(|x, y| !(2..6).contains(&x) || !(2..6).contains(&y)),
    );

    // Four exterior members touch only a grid border. Other members keep the
    // feature window nonempty, so a clamped edge walk would paint those borders.
    let multi = ZoneGeometry::MultiPolygon(vec![
        vec![rect(0., 6., 2., 8.)],
        vec![rect(5., 0., 8., 2.)],
        vec![rect(-2., 1., 0., 3.)],
        vec![rect(8., 4., 9., 6.)],
        vec![rect(4., 8., 6., 9.)],
        vec![rect(2., -1., 4., 0.)],
    ]);
    check(&multi, cells(|x, y| (x < 2 && y >= 6) || (x >= 5 && y < 2)));
}

#[test]
fn concave_l_is_invariant_under_grid_reflections_and_translation() {
    // Union of two aligned rectangles, implicitly closed.
    let ring = [[1, 1], [5, 1], [5, 2], [3, 2], [3, 5], [1, 5]];
    for (sx, sy, dx, dy) in [(1, 1, 0, 0), (-1, 1, 8, 0), (1, -1, 0, 8), (1, 1, 2, 1)] {
        let transformed = ring.map(|[x, y]| [f64::from(sx * x + dx), f64::from(sy * y + dy)]);
        let expected = cells(|x, y| {
            // Invert the transform on the cell's lower-left corner.
            let x = sx * (x - dx) - i32::from(sx < 0);
            let y = sy * (y - dy) - i32::from(sy < 0);
            (1..5).contains(&x) && (1..5).contains(&y) && (x < 3 || y < 2)
        });
        check(&ZoneGeometry::Polygon(vec![transformed.to_vec()]), expected);
    }
}

#[test]
fn diagonal_corner_contacts_vs_interior_crossings() {
    for top in [5., 5.25] {
        let mut ring = vec![[1., 1.], [5., 1.], [1., top], [1., 1.]];
        // x + y = 6 touches only the lower-left corner until the apex moves up.
        let expected =
            cells(|x, y| (1..5).contains(&x) && y >= 1 && (x + y < 6 || (top > 5. && x + y == 6)));
        check(&ZoneGeometry::Polygon(vec![ring.clone()]), expected);
        ring.reverse();
        check(&ZoneGeometry::Polygon(vec![ring]), expected);
    }
}

#[test]
fn splitting_a_diagonal_at_a_corner_cannot_add_a_cell() {
    // Above y = x, cell (3, 2) touches only at (3, 3). That vertex's floor
    // cell is inside the feature window, so clipping alone cannot exclude it.
    let expected = cells(|x, y| x >= 1 && y < 5 && x <= y);
    let mut ring = vec![[1., 1.], [5., 5.], [1., 5.], [1., 1.]];
    check(&ZoneGeometry::Polygon(vec![ring.clone()]), expected);
    ring.insert(1, [3., 3.]);
    check(&ZoneGeometry::Polygon(vec![ring]), expected);
}

#[test]
fn slivers_reach_cell_interiors_but_exclude_terminal_grid_lines() {
    let horizontal = cells(|x, y| (1..5).contains(&x) && y == 2);
    check(
        &ZoneGeometry::Polygon(vec![rect(1., 2.25, 5., 2.26)]),
        horizontal,
    );

    // Even below the coverage pass's 1e-12 cutoff, the burn edge walk must
    // retain every interior span. Rasterio selects four cells in each case.
    let end = 2.25 + 2f64.powi(-44);
    let vertical = cells(|x, y| x == 2 && (1..5).contains(&y));
    for (ring, expected) in [
        (rect(1., 2.25, 5., end), horizontal),
        (rect(2.25, 1., end, 5.), vertical),
    ] {
        assert_eq!(
            constant(&ZoneGeometry::Polygon(vec![ring])),
            expected.map(i32::from)
        );
    }
}

#[test]
fn spike_inside_cells_vs_on_grid_line_and_collapsed_rings() {
    for y in [2., 2.25] {
        let ring = vec![
            [1., 1.],
            [3., 1.],
            [3., y],
            [6., y],
            [3., y],
            [3., 4.],
            [1., 4.],
        ];
        let expected = cells(|x, v| {
            ((1..3).contains(&x) && (1..4).contains(&v))
                || (y == 2.25 && v == 2 && (3..6).contains(&x))
        });
        assert_eq!(
            constant(&ZoneGeometry::Polygon(vec![ring])),
            expected.map(i32::from)
        );
        // Burner discards a wholly zero-area exterior before walking its edges.
        let collapsed = ZoneGeometry::Polygon(vec![rect(1., y, 5., y)]);
        assert_eq!(constant(&collapsed), [0; 64]);
    }
}

#[test]
fn lines_and_points_keep_floor_ownership() {
    // Existing exactcover contract, including the line's integer endpoint.
    let line = ZoneGeometry::LineString(vec![[1., 2.], [4., 2.]]);
    check(&line, cells(|x, y| (1..=4).contains(&x) && y == 1));
    let point = ZoneGeometry::Point([4., 2.]);
    check(&point, cells(|x, y| x == 4 && y == 1));
    let border = ZoneGeometry::Point([8., 0.]);
    assert_eq!(constant(&border), [0; 64]);
    let mask = PolygonMask::from_geometry(&border).unwrap();
    assert_eq!(
        mask.rasterize_all_touched(&grid()).unwrap(),
        cells(|x, y| x == 7 && y == 0)
    );
}
