//! Regression tests for #141.
use exactcover::{
    Affine2D, BurnMode, Burner, CellWeight, CoverageScratch, GeomKind, Grid, GridKind, PolygonMask,
    StreamingZonalAcc, ZoneGeometry,
};

fn rectangle(x: f64, y: f64, w: f64, h: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
        [x, y],
    ]])
}

#[test]
fn translated_slivers_match_direct_coverage_and_stats() {
    let grid = Grid::new(Affine2D::IDENTITY, 1, 1, GridKind::Planar).unwrap();
    for power in [21, 20, 25, 30] {
        let width = 2_f64.powi(-power);
        for (x, y, w, h) in [(1., 0., width, 1.), (0., 1., 1., width)] {
            let source = rectangle(x, y, w, h);
            let translate = |a: f64, b: f64| Some((a - x, b - y));
            let projected = PolygonMask::from_geometry(&source)
                .unwrap()
                .project_with(&grid, translate);
            let direct = PolygonMask::from_geometry(&rectangle(0., 0., w, h))
                .unwrap()
                .project(&grid);
            for mask in [direct, projected] {
                assert_eq!(mask.coverage().unwrap().sum(), width);
                let mut scratch = CoverageScratch::default();
                let strip = mask.coverage_into(grid.window(), &mut scratch).unwrap();
                let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
                acc.push_coverage(7., CellWeight::new(strip.at(0, 0), 1.))
                    .unwrap();
                let stats = acc.finish(None);
                assert_eq!(stats.sum, 7. * width);
                assert_eq!(stats.mean, Some(7.));
            }
            let mut burner = Burner::new(&grid, BurnMode::FractionalForeground)
                .unwrap()
                .reproject(translate);
            burner.push_geometry(&source, &Default::default()).unwrap();
            assert_eq!(
                burner.finish().unwrap().data.into_fractions().unwrap().0,
                [width as f32]
            );
        }
    }
}

#[test]
fn transformed_edges_snap_roundoff_but_keep_real_overlap() {
    let grid = Grid::new(Affine2D::IDENTITY, 2, 1, GridKind::Planar).unwrap();
    let mask = PolygonMask::from_geometry(&rectangle(0., 0., 1., 1.)).unwrap();
    for (offset, expected) in [(1e-12, 0.), (1e-9, 0.), (2_f64.powi(-21), 2_f64.powi(-21))] {
        let projected = mask.project_with(&grid, |x, y| Some((x * (1. + offset), y)));
        let coverage = projected.coverage_in(grid.window()).unwrap();
        assert_eq!(coverage.at(0, 0), 1.);
        assert_eq!(coverage.at(1, 0), expected);
    }
}

#[test]
fn noisy_boundary_line_snaps_to_the_right_cell() {
    let grid = Grid::new(Affine2D::IDENTITY, 2, 1, GridKind::Planar).unwrap();
    let line = ZoneGeometry::LineString(vec![[1., 0.], [1., 1.]]);
    let projected = PolygonMask::from_geometry(&line)
        .unwrap()
        .project_with(&grid, |x, y| Some((x + (2. * y - 1.) * 1e-12, y)));
    let coverage = projected.coverage_in(grid.window()).unwrap();
    assert_eq!(coverage.at(0, 0), 0.);
    assert_eq!(coverage.at(1, 0), 1.);
}

#[test]
fn noisy_transform_snaps_aligned_edges_and_preserves_slivers() {
    let grid = Grid::new(Affine2D::IDENTITY, 2, 1, GridKind::Planar).unwrap();
    let square = PolygonMask::from_geometry(&rectangle(0., 0., 1., 1.)).unwrap();
    for noise in [1e-10, 1e-9, 5e-9] {
        let projected = square.project_with(&grid, |x, y| Some((x + noise * (1. + y), y)));
        let coverage = projected.coverage_in(grid.window()).unwrap();
        assert_eq!(coverage.at(0, 0), 1.);
        assert_eq!(coverage.at(1, 0), 0.);
    }

    let width = 2_f64.powi(-21);
    let thin = PolygonMask::from_geometry(&rectangle(0., 0., width, 1.)).unwrap();
    let projected = thin.project_with(&grid, |x, y| Some((x + (2. * y - 1.) * 1e-12, y)));
    assert!((projected.coverage().unwrap().sum() - width).abs() < 1e-15);
}

#[test]
fn transformed_protrusion_and_diagonal_keep_their_area() {
    let grid = Grid::new(Affine2D::IDENTITY, 2, 1, GridKind::Planar).unwrap();
    let d = 2_f64.powi(-21);
    let diagonal = ZoneGeometry::Polygon(vec![vec![[0., 0.], [1., 1.], [1. + d, 1.], [0., 0.]]]);
    // The diagonal meets x = 1 at y = 1/(1+d), leaving a small triangle on the right.
    for (geom, area, right) in [
        (rectangle(0., 0., 1. + d, 1.), 1. + d, d),
        (diagonal, d / 2., d * d / (2. * (1. + d))),
    ] {
        let mask = PolygonMask::from_geometry(&geom).unwrap();
        let projected = mask.project_with(&grid, |x, y| Some((x, y)));
        let coverage = projected.coverage_in(grid.window()).unwrap();
        assert!(
            (coverage.at(1, 0) - right).abs() < 1e-15,
            "{}",
            coverage.at(1, 0)
        );
        assert!((coverage.sum() - area).abs() < 1e-15, "{}", coverage.sum());
    }
}
