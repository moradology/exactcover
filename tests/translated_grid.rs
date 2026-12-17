//! Regression tests for #144. All world coordinates are exactly representable.
use exactcover::{
    Affine2D, BurnMode, Burner, CellWeight, CoverageScratch, GeomKind, Grid, GridKind, LabelData,
    PolygonMask, StatsOptions, StreamingZonalAcc, ZoneGeometry, zonal_stats,
};

const UNIT: f64 = 1.0 / 32768.0;

fn third(c: f64) -> (Grid, ZoneGeometry) {
    let grid = Grid::new(
        Affine2D::from_matrix([3.0 * UNIT, 0.0, c, 0.0, -100.0, 100.0]),
        1,
        1,
        GridKind::Planar,
    )
    .unwrap();
    let rect = ZoneGeometry::Polygon(vec![vec![
        [c, 0.0],
        [c + UNIT, 0.0],
        [c + UNIT, 100.0],
        [c, 100.0],
        [c, 0.0],
    ]]);
    (grid, rect)
}

#[test]
fn translated_third() {
    let fraction = |c| {
        let (grid, rect) = third(c);
        PolygonMask::from_geometry(&rect)
            .unwrap()
            .project(&grid)
            .coverage()
            .unwrap()
            .at(0, 0)
    };
    let translated = fraction(10_000_000.0);
    assert!((translated - 1.0 / 3.0).abs() < 1e-12, "{translated}");
    assert_eq!(translated, fraction(0.0));
}

#[test]
fn translated_shear() {
    let fraction = |c, f| {
        let t = Affine2D::from_matrix([3.0 * UNIT, UNIT, c, UNIT, -2.0 * UNIT, f]);
        let grid = Grid::new(t, 1, 1, GridKind::Planar).unwrap();
        let triangle = ZoneGeometry::Polygon(vec![vec![
            [c, f],
            [c + 3.0 * UNIT, f + UNIT],
            [c + UNIT, f - 2.0 * UNIT],
            [c, f],
        ]]);
        PolygonMask::from_geometry(&triangle)
            .unwrap()
            .project(&grid)
            .coverage()
            .unwrap()
            .at(0, 0)
    };
    let translated = fraction(500_000.0, 5_000_000.0);
    assert!((translated - 0.5).abs() < 1e-12, "{translated}");
    assert_eq!(translated, fraction(0.0, 0.0));
}

#[test]
fn translated_burn() {
    let (grid, rect) = third(10_000_000.0);
    let mut burner = Burner::new(&grid, BurnMode::FractionalForeground).unwrap();
    burner.push_geometry(&rect, &Default::default()).unwrap();
    let LabelData::Fractions { data, .. } = burner.finish().unwrap().data else {
        panic!("expected fractions")
    };
    assert_eq!(data, [1.0_f32 / 3.0]);
}

#[test]
fn translated_streaming_zonal() {
    let (grid, rect) = third(10_000_000.0);
    let mask = PolygonMask::from_geometry(&rect).unwrap();
    let projected = mask.project_with(&grid, |x, y| Some((x, y)));
    let mut scratch = CoverageScratch::default();
    let strip = projected
        .coverage_into(grid.window(), &mut scratch)
        .unwrap();
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    acc.push_coverage(3.0, CellWeight::new(strip.at(0, 0), 1.0))
        .unwrap();
    let sum = acc.finish(None).sum;
    assert!((sum - 1.0).abs() < 1e-12, "{sum}");
    let stats = zonal_stats(&grid, &mask, &[&[3.0]], &StatsOptions::default(), None).unwrap();
    assert!((stats[0].sum - 1.0).abs() < 1e-12);
}

#[test]
fn scaled_shear_avoids_determinant_overflow_and_underflow() {
    for s in [1e-200, 1e200] {
        let t = Affine2D::from_matrix([3.0 * s, s, 10.0 * s, s, -2.0 * s, -5.0 * s]);
        let grid = Grid::new(t, 4, 4, GridKind::Planar).unwrap();
        let (x, y) = t.forward(1.25, 2.5);
        let (col, row) = grid.world_to_pixel(x, y);
        assert!(
            (col - 1.25).abs() < 1e-12 && (row - 2.5).abs() < 1e-12,
            "{s}: ({col}, {row})"
        );
    }
}
