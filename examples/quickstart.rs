//! Minimal end-to-end quickstart for `exactcover`:
//! 1. Exact analytical sub-pixel coverage over a pixel window.
//! 2. Single-band zonal statistics over a planar grid.
//! 3. Vector-to-raster label burning with inline closure reprojection.

use exactcover::{
    BurnMerge, BurnMode, Burner, Coverage, Grid, GridKind, LabelData, PolygonMask, StatsOptions,
    Window, ZoneFeature, ZoneGeometry, zonal_stats_band,
};

fn main() {
    // 1. Sub-pixel analytical coverage for a single polygon in pixel space.
    let ring = vec![[0.5, 1.0], [2.5, 1.0], [2.5, 3.0], [0.5, 3.0], [0.5, 1.0]];
    let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 4, 4))
        .expect("valid coverage window");
    println!(
        "Coverage: cell (0,1) = {:.2}, cell (1,1) = {:.2}, sum = {:.2}",
        cov.at(0, 1),
        cov[(1, 1)],
        cov.sum()
    );

    // 2. Zonal statistics on a planar grid (works with arbitrary planar coordinates, e.g. UTM).
    let grid = Grid::from_bbox(
        [500_000.0, 4_200_000.0, 500_040.0, 4_200_040.0],
        4,
        4,
        GridKind::Planar,
    )
    .expect("valid grid");
    let zone = ZoneGeometry::Polygon(vec![vec![
        [500_000.0, 4_200_020.0],
        [500_020.0, 4_200_020.0],
        [500_020.0, 4_200_040.0],
        [500_000.0, 4_200_040.0],
    ]]);
    let mask = PolygonMask::from_planar_geometry(&zone).expect("valid planar polygon");
    let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let stats =
        zonal_stats_band(&grid, &mask, &band, &StatsOptions::default(), None).expect("zonal stats");
    println!(
        "Zonal stats: count = {}, mean = {:?}, valid_percent = {:.1}%",
        stats.count, stats.mean, stats.valid_percent
    );

    // 3. Label burning with inline reprojection and ergonomic property conversions.
    let unit_grid =
        Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).expect("valid unit grid");
    let feature = ZoneFeature::new(ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [0.0, 2.0],
    ]]))
    .with_property("class", 7);
    let mode = BurnMode::ClassId {
        attribute: "class",
        class_map: None,
        background: 0,
        all_touched: false,
        merge: BurnMerge::Last,
    };
    let mut burner = Burner::new(&unit_grid, mode)
        .expect("valid burner")
        .reproject(|x, y| Some((x + 1.0, y + 1.0)));
    burner.push(&feature).expect("push feature");
    let labels = burner.finish().expect("finish burn");
    if let LabelData::I32(vals) = labels.data {
        let burned = vals.iter().filter(|&&v| v == 7).count();
        println!(
            "Burned {burned} pixels with class 7 on {}x{} grid",
            labels.width, labels.height
        );
    }
}
