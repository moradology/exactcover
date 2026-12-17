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
