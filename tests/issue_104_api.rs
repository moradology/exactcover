//! #104 API semantics: minimal `StatsOptions` defaults with opt-in percentiles / histograms,
//! dropped-vertex reporting for CRS projection and burning, and validated `Affine2D::from_bbox`.

use exactcover::{
    Affine2D, BurnMode, Burner, Coverage, CrsMapping, Error, Grid, GridKind, Histogram,
    HistogramSpec, PolygonMask, StatsOptions, Weighting, ZoneFeature, ZoneGeometry, dense_stats,
    zonal_stats_band, zonal_stats_band_with,
};

fn unit_grid(n: u32) -> Grid {
    Grid::from_bbox(
        [0.0, 0.0, f64::from(n), f64::from(n)],
        n,
        n,
        GridKind::Planar,
    )
    .unwrap()
}

fn square(x0: f64, y0: f64, side: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![
        [x0, y0],
        [x0 + side, y0],
        [x0 + side, y0 + side],
        [x0, y0 + side],
    ]])
}

// ---------------------------------------------------------------------------------------------
// StatsOptions
// ---------------------------------------------------------------------------------------------

#[test]
fn default_stats_options_are_minimal() {
    let d = StatsOptions::default();
    assert!(d.percentiles.is_empty());
    assert_eq!(d.histogram, None);
    assert_eq!(d.weighting, Weighting::Area);
    assert_eq!(d.max_cells, Coverage::DEFAULT_MAX_CELLS);
    assert_eq!(StatsOptions::new(), d);

    let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
    let st = dense_stats(&data, &d).unwrap();
    assert!(st.percentiles.is_empty());
    assert_eq!(st.histogram, None);
    assert_eq!(st.percentile(2.0), None);
    // Core statistics are always computed.
    assert_eq!(st.min.unwrap().as_f64(), 1.0);
    assert_eq!(st.max.unwrap().as_f64(), 100.0);
    assert_eq!(st.mean, Some(50.5));
    assert!(st.median.is_some() && st.std.is_some());

    let grid = unit_grid(4);
    let mask = PolygonMask::from_geometry(&square(0.0, 0.0, 2.0)).unwrap();
    let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let zst = zonal_stats_band(&grid, &mask, &band, &d).unwrap();
    assert!(zst.percentiles.is_empty());
    assert_eq!(zst.histogram, None);
    assert_eq!(zst.count.as_f64(), 4.0);
}

#[test]
fn quantiles_and_histograms_are_opt_in() {
    let rio = StatsOptions::rio_tiler();
    assert_eq!(rio.percentiles, vec![2.0, 98.0]);
    assert_eq!(rio.histogram, Some(HistogramSpec::bins(10)));
    assert_eq!(
        rio,
        StatsOptions::default()
            .with_percentiles([2.0, 98.0])
            .with_histogram(HistogramSpec::default())
    );

    let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
    let minimal = dense_stats(&data, &StatsOptions::default()).unwrap();
    let full = dense_stats(&data, &rio).unwrap();
    // quantile_rank(100, 0.02) = 1 -> 2.0; quantile_rank(100, 0.98) = 97 -> 98.0.
    assert_eq!(full.percentile(2.0), Some(2.0));
    assert_eq!(full.percentile(98.0), Some(98.0));
    let Some(Histogram::Numeric { counts, edges }) = &full.histogram else {
        panic!("expected numeric histogram, got {:?}", full.histogram)
    };
    assert_eq!(edges.len(), 11);
    assert_eq!(counts.iter().sum::<f64>(), 100.0);
    // Opting in never changes the core statistics.
    assert_eq!(
        (minimal.min, minimal.max, minimal.mean, minimal.std),
        (full.min, full.max, full.mean, full.std)
    );
    assert_eq!((minimal.median, minimal.sum), (full.median, full.sum));

    // Each extra can be requested independently.
    let pct_only = dense_stats(&data, &StatsOptions::default().with_percentiles([50.0])).unwrap();
    assert_eq!(pct_only.percentile(50.0), Some(50.0));
    assert_eq!(pct_only.histogram, None);
    let cat =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    let cat_only = dense_stats(&[1.0_f32, 1.0, 2.0], &cat).unwrap();
    assert!(cat_only.percentiles.is_empty());
    assert_eq!(
        cat_only.histogram,
        Some(Histogram::Categorical(vec![
            (1.0.into(), 2.0),
            (2.0.into(), 1.0)
        ]))
    );

    // Invalid histogram requests are still rejected when opted in.
    let bad = StatsOptions::default().with_histogram(HistogramSpec::Edges(vec![1.0]));
    assert!(dense_stats(&data, &bad).is_err());
}

// ---------------------------------------------------------------------------------------------
// Dropped vertices
// ---------------------------------------------------------------------------------------------

/// Transform that cannot map points with `x < 0` (e.g. outside a projection's domain), returns
/// `NaN` for `x > 100`, and is the identity elsewhere.
fn partial(x: f64, y: f64) -> Option<(f64, f64)> {
    if x < 0.0 {
        None
    } else if x > 100.0 {
        Some((f64::NAN, y))
    } else {
        Some((x, y))
    }
}

#[test]
fn projection_reports_dropped_vertices() {
    let grid = unit_grid(8);
    let sq = PolygonMask::from_geometry(&square(1.0, 1.0, 4.0)).unwrap();
    assert_eq!(sq.project(&grid).dropped_vertices(), 0);
    assert_eq!(sq.project_with(&grid, partial).dropped_vertices(), 0);
    assert_eq!(
        sq.project_with(&grid, |x, y| Some((x, y)))
            .dropped_vertices(),
        0
    );

    // One vertex outside the transform's domain: dropped, counted, and the zone shrinks.
    let kite = ZoneGeometry::Polygon(vec![vec![[-1.0, 3.0], [3.0, 0.5], [7.0, 3.0], [3.0, 7.5]]]);
    let kite = PolygonMask::from_geometry(&kite).unwrap();
    let projected = kite.project_with(&grid, partial);
    assert_eq!(projected.dropped_vertices(), 1);
    assert!(projected.area_px() < kite.project(&grid).area_px());

    // `None` and non-finite outputs both count; points and line vertices too.
    let mixed = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::LineString(vec![[-2.0, 1.0], [2.0, 2.0], [200.0, 3.0], [5.0, 4.0]]),
        ZoneGeometry::MultiPoint(vec![[1.5, 1.5], [-1.0, 1.0], [150.0, 2.0]]),
    ]);
    let mixed = PolygonMask::from_geometry(&mixed).unwrap();
    assert_eq!(mixed.project_with(&grid, partial).dropped_vertices(), 4);

    // Densification midpoints the transform fails on are not vertices and are not counted.
    let hole_in_domain = |x: f64, y: f64| (!(2.9..3.1).contains(&x)).then_some((x, y));
    assert_eq!(sq.project_with(&grid, hole_in_domain).dropped_vertices(), 0);
}

#[test]
fn burner_reports_dropped_vertices() {
    let grid = unit_grid(8);
    let mode = BurnMode::Constant {
        fill_value: 1,
        background: 0,
        all_touched: false,
    };
    let mut plain = Burner::new(&grid, mode).unwrap();
    plain
        .push(&ZoneFeature::new(square(-1.0, 1.0, 3.0)))
        .unwrap();
    assert_eq!(plain.dropped_vertices(), 0);

    let mut burner = Burner::new(&grid, mode).unwrap().reproject(partial);
    burner
        .push(&ZoneFeature::new(square(1.0, 1.0, 3.0)))
        .unwrap();
    assert_eq!(burner.dropped_vertices(), 0);
    // Two vertices at x = -1 are dropped; burning still succeeds.
    burner
        .push(&ZoneFeature::new(square(-1.0, 1.0, 3.0)))
        .unwrap();
    assert_eq!(burner.dropped_vertices(), 2);
    burner
        .push(&ZoneFeature::new(ZoneGeometry::Point([-3.0, 1.0])))
        .unwrap();
    assert_eq!(burner.dropped_vertices(), 3);
    burner.finish().unwrap();
}

#[test]
fn zonal_stats_reject_crs_mappings_that_drop_vertices() {
    let grid = unit_grid(8);
    let band = vec![1.0_f32; 64];
    let to_lonlat = |x: f64, y: f64| (x * 1e-5, y * 1e-5);
    let opts = StatsOptions::default();

    let ok_map = |x: f64, y: f64| Some((x, y));
    let crs = CrsMapping {
        lonlat_to_grid: &ok_map,
        grid_to_lonlat: &to_lonlat,
    };
    let inside = PolygonMask::from_geometry(&square(1.0, 1.0, 3.0)).unwrap();
    assert_eq!(
        zonal_stats_band_with(&grid, &inside, &band, &opts, Some(crs))
            .unwrap()
            .count
            .as_f64(),
        9.0
    );

    let partial_ref = &partial;
    let crs = CrsMapping {
        lonlat_to_grid: partial_ref,
        grid_to_lonlat: &to_lonlat,
    };
    // Unaffected zones still succeed through a partial mapping.
    assert!(zonal_stats_band_with(&grid, &inside, &band, &opts, Some(crs)).is_ok());
    // A zone with an unmappable vertex fails instead of reducing over a distorted polygon.
    let straddling = PolygonMask::from_geometry(&square(-1.0, 1.0, 3.0)).unwrap();
    let err = zonal_stats_band_with(&grid, &straddling, &band, &opts, Some(crs)).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidGeometry(msg) if msg.contains("2 mask vertex")),
        "{err:?}"
    );
    // Without a mapping the same zone is simply clipped to the grid.
    assert_eq!(
        zonal_stats_band(&grid, &straddling, &band, &opts)
            .unwrap()
            .count
            .as_f64(),
        6.0
    );
}

// ---------------------------------------------------------------------------------------------
// Affine2D::from_bbox
// ---------------------------------------------------------------------------------------------

#[test]
fn affine_from_bbox_validates_like_grid_from_bbox() {
    let t = Affine2D::from_bbox([10.0, -5.0, 30.0, 35.0], 4, 8).unwrap();
    assert_eq!(t.to_gdal(), [10.0, 5.0, 0.0, 35.0, 0.0, -5.0]);
    assert_eq!(t.forward(4.0, 8.0), (30.0, -5.0));
    assert_eq!(
        Grid::from_bbox([10.0, -5.0, 30.0, 35.0], 4, 8, GridKind::Planar)
            .unwrap()
            .affine(),
        t
    );

    let bad: [([f64; 4], usize, usize); 7] = [
        ([0.0, 0.0, 1.0, 1.0], 0, 1),
        ([0.0, 0.0, 1.0, 1.0], 1, 0),
        ([0.0, 0.0, 0.0, 1.0], 1, 1),
        ([0.0, 0.0, 1.0, -1.0], 1, 1),
        ([0.0, f64::NAN, 1.0, 1.0], 1, 1),
        ([0.0, 0.0, f64::INFINITY, 1.0], 1, 1),
        ([-f64::MAX, 0.0, f64::MAX, 1.0], 1, 1),
    ];
    for (bbox, w, h) in bad {
        let affine = Affine2D::from_bbox(bbox, w, h);
        assert!(
            matches!(affine, Err(Error::InvalidInput(_))),
            "{bbox:?} {w}x{h}: {affine:?}"
        );
        let grid = Grid::from_bbox(bbox, w as u32, h as u32, GridKind::Planar);
        assert!(
            grid.is_err(),
            "{bbox:?} {w}x{h}: Grid::from_bbox must agree"
        );
    }
}

#[test]
fn burner_reproject_keeps_cumulative_dropped_vertices() {
    let grid = unit_grid(8);
    let mode = BurnMode::Constant {
        fill_value: 1,
        background: 0,
        all_touched: false,
    };
    let mut burner = Burner::new(&grid, mode).unwrap().reproject(partial);
    burner
        .push(&ZoneFeature::new(square(-1.0, 1.0, 3.0)))
        .unwrap();
    assert_eq!(burner.dropped_vertices(), 2);
    // Swapping the transform must not reset the documented cumulative count.
    let mut burner = burner.reproject(partial);
    assert_eq!(burner.dropped_vertices(), 2);
    burner
        .push(&ZoneFeature::new(ZoneGeometry::Point([-3.0, 1.0])))
        .unwrap();
    assert_eq!(burner.dropped_vertices(), 3);
    burner.finish().unwrap();
}
