//! Regression tests for #104: zonal reducers rasterize only the mask's clamped footprint window,
//! never the whole grid.

use exactcover::{
    AreaWeights, BandData, BandStats, CellAreas, Coverage, Error, GeomMeasure, Grid, GridKind,
    Histogram, HistogramSpec, PolygonMask, StatScalar, StatsOptions, Weighting, ZonalWeights,
    ZoneGeometry, weighted_stats, zonal_band_stats, zonal_stats, zonal_stats_band,
};

/// Axis-aligned rectangle in pixel coordinates (row 0 at the top), as a planar zone for a grid of
/// height `h` whose bbox is `[0, 0, w, h]`.
fn rect(c0: f64, r0: f64, c1: f64, r1: f64, h: usize) -> Vec<Vec<[f64; 2]>> {
    let (y0, y1) = (h as f64 - r1, h as f64 - r0);
    vec![vec![[c0, y0], [c1, y0], [c1, y1], [c0, y1]]]
}

fn value(c: usize, r: usize) -> f32 {
    (c * 7 + r * 131 % 97) as f32 + 1.0
}

/// Brute-force full-grid reference: `(sum of w*v, sum of w)` over every cell of the grid.
fn reference(w: usize, h: usize, rects: &[[f64; 4]]) -> (f64, f64) {
    let (mut s, mut a) = (0.0, 0.0);
    for r in 0..h {
        for c in 0..w {
            let mut cov = 0.0;
            for &[c0, r0, c1, r1] in rects {
                let dx = (c1.min(c as f64 + 1.0) - c0.max(c as f64)).max(0.0);
                let dy = (r1.min(r as f64 + 1.0) - r0.max(r as f64)).max(0.0);
                cov += dx * dy;
            }
            s += cov * f64::from(value(c, r));
            a += cov;
        }
    }
    (s, a)
}

fn mask(rects: &[[f64; 4]], h: usize) -> PolygonMask {
    let polys = rects
        .iter()
        .map(|&[c0, r0, c1, r1]| rect(c0, r0, c1, r1, h))
        .collect::<Vec<_>>();
    let geom = if polys.len() == 1 {
        ZoneGeometry::Polygon(polys[0].clone())
    } else {
        ZoneGeometry::MultiPolygon(polys)
    };
    PolygonMask::from_geometry(&geom).unwrap()
}

#[test]
fn footprint_window_matches_full_grid_reference() {
    let (w, h) = (48, 40);
    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();
    let band: Vec<f32> = (0..h)
        .flat_map(|r| (0..w).map(move |c| value(c, r)))
        .collect();
    let opts = StatsOptions::default().with_weighting(Weighting::Coverage);
    let cases: Vec<(&str, Vec<[f64; 4]>)> = vec![
        ("interior", vec![[10.25, 12.5, 20.75, 25.0]]),
        ("edge-clip", vec![[40.5, 30.25, 60.0, 55.0]]),
        ("corner-clip", vec![[-5.0, -5.0, 3.5, 2.5]]),
        (
            "multi-polygon",
            vec![[2.0, 3.0, 6.5, 9.5], [30.0, 20.5, 41.0, 33.75]],
        ),
        (
            "multi-polygon-with-outside",
            vec![[2.0, 3.0, 6.5, 9.5], [100.0, 100.0, 110.0, 110.0]],
        ),
    ];
    for (name, rects) in cases {
        let stats = zonal_stats_band(&grid, &mask(&rects, h), &band, &opts, None).unwrap();
        let (s, a) = reference(w, h, &rects);
        assert!(
            (stats.sum - s).abs() <= 1e-9 * s.abs().max(1.0),
            "{name}: sum {} vs {s}",
            stats.sum
        );
        let mean = stats.mean.unwrap();
        assert!(
            (mean - s / a).abs() <= 1e-9 * (s / a).abs(),
            "{name}: mean {mean} vs {}",
            s / a
        );
        // The typed-band entry point agrees exactly with the generic one.
        let typed = zonal_band_stats(
            &grid,
            &mask(&rects, h),
            &[BandData::from(&band[..])],
            &opts,
            None,
        );
        assert_eq!(typed.unwrap()[0].sum, stats.sum, "{name}: typed sum");
        let multi = zonal_stats(&grid, &mask(&rects, h), &[&band, &band], &opts, None).unwrap();
        assert_eq!(multi[0].sum, stats.sum, "{name}: multi-band sum");
    }
}

#[test]
fn mask_outside_grid_yields_empty_stats() {
    let grid = Grid::from_bbox([0.0, 0.0, 8.0, 8.0], 8, 8, GridKind::Planar).unwrap();
    let band = vec![1.0_f32; 64];
    let m = mask(&[[20.0, 20.0, 30.0, 30.0]], 8);
    let stats = zonal_stats_band(&grid, &m, &band, &StatsOptions::default(), None).unwrap();
    assert_eq!(stats.count.as_f64(), 0.0);
    assert_eq!(stats.mean, None);
}

#[test]
fn small_polygon_on_huge_grid_succeeds() {
    let n = 10_000;
    assert!(n * n > Coverage::DEFAULT_MAX_CELLS);
    let grid = Grid::from_bbox(
        [0.0, 0.0, n as f64, n as f64],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    // Zero pages are lazily mapped, so the caller's band costs nothing until touched.
    let mut band = vec![0.0_f32; n * n];
    for r in 4000..4004 {
        for c in 6000..6004 {
            band[r * n + c] = 2.0;
        }
    }
    let m = mask(&[[6000.0, 4000.0, 6004.0, 4004.0]], n);
    let start = std::time::Instant::now();
    let stats = zonal_stats_band(&grid, &m, &band, &StatsOptions::default(), None).unwrap();
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
    assert_eq!(stats.count.as_f64(), 16.0);
    assert_eq!(stats.mean, Some(2.0));
}

// ---------------------------------------------------------------------------------------------
// Windowed vs full-grid oracle
// ---------------------------------------------------------------------------------------------

/// Full-grid reference: rasterize coverage over the *whole* grid and reduce the whole band with
/// the public weighted reducer. The windowed zonal path must agree with it in every statistic.
fn full_grid_reference(
    grid: &Grid,
    mask: &PolygonMask,
    band: &[f32],
    opts: &StatsOptions,
) -> BandStats {
    let projected = mask.project(grid);
    let full = grid.window();
    let cov = projected
        .coverage_in_with_limit(full, usize::MAX)
        .expect("full-grid coverage");
    let total_area_px = Some(projected.union_area_px_for(&cov));
    if grid.is_geographic() {
        let cells = CellAreas::geographic(grid, full);
        let covered = projected.integrate_area_for(&cells, &cov).unwrap();
        let weights = ZonalWeights::Polygon {
            areas: AreaWeights::Covered(&covered),
            total_area_px,
        };
        weighted_stats(band, &cov, weights, opts).unwrap()
    } else {
        let cells = CellAreas::equal_area(grid, 1.0).unwrap();
        let weights = ZonalWeights::Polygon {
            areas: AreaWeights::Cells(&cells),
            total_area_px,
        };
        weighted_stats(band, &cov, weights, opts).unwrap()
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    a == b || (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn scalar(v: Option<StatScalar>) -> Option<f64> {
    v.map(StatScalar::as_f64)
}

fn assert_stats_match(name: &str, got: &BandStats, want: &BandStats) {
    const REL: f64 = 1e-9;
    assert!(
        close(got.count.as_f64(), want.count.as_f64(), REL),
        "{name}: count {:?} vs {:?}",
        got.count,
        want.count
    );
    assert!(
        close(got.sum, want.sum, REL),
        "{name}: sum {} vs {}",
        got.sum,
        want.sum
    );
    for (what, g, w) in [("mean", got.mean, want.mean), ("std", got.std, want.std)] {
        match (g, w) {
            (Some(g), Some(w)) => assert!(close(g, w, 1e-7), "{name}: {what} {g} vs {w}"),
            (g, w) => assert_eq!(g, w, "{name}: {what}"),
        }
    }
    // Order statistics are sample values: they must agree exactly.
    assert_eq!(scalar(got.min), scalar(want.min), "{name}: min");
    assert_eq!(scalar(got.max), scalar(want.max), "{name}: max");
    assert_eq!(scalar(got.median), scalar(want.median), "{name}: median");
    assert_eq!(
        scalar(got.majority),
        scalar(want.majority),
        "{name}: majority"
    );
    assert_eq!(
        scalar(got.minority),
        scalar(want.minority),
        "{name}: minority"
    );
    assert_eq!(got.unique, want.unique, "{name}: unique");
    assert_eq!(got.percentiles, want.percentiles, "{name}: percentiles");
    match (&got.histogram, &want.histogram) {
        (
            Some(Histogram::Numeric {
                counts: gc,
                edges: ge,
            }),
            Some(Histogram::Numeric {
                counts: wc,
                edges: we,
            }),
        ) => {
            assert_eq!(ge, we, "{name}: histogram edges");
            assert_eq!(gc.len(), wc.len(), "{name}: histogram bins");
            for (g, w) in gc.iter().zip(wc) {
                assert!(close(*g, *w, REL), "{name}: histogram {gc:?} vs {wc:?}");
            }
        }
        (g, w) => assert_eq!(g, w, "{name}: histogram"),
    }
    assert!(
        close(got.valid_percent, want.valid_percent, 1e-9),
        "{name}: valid% {} vs {}",
        got.valid_percent,
        want.valid_percent
    );
    assert!(
        close(
            got.masked_pixels.as_f64(),
            want.masked_pixels.as_f64(),
            1e-9
        ),
        "{name}: masked {:?} vs {:?}",
        got.masked_pixels,
        want.masked_pixels
    );
    assert!(
        close(got.valid_pixels.as_f64(), want.valid_pixels.as_f64(), REL),
        "{name}: valid px"
    );
    match (got.measure, want.measure) {
        (GeomMeasure::Polygon { area_m2: Some(g) }, GeomMeasure::Polygon { area_m2: Some(w) }) => {
            assert!(close(g, w, 1e-9), "{name}: area {g} vs {w}")
        }
        (GeomMeasure::Line { length_m: g }, GeomMeasure::Line { length_m: w }) => {
            assert!(close(g, w, 1e-9), "{name}: length {g} vs {w}");
        }
        (g, w) => assert_eq!(g, w, "{name}: measure"),
    }
    assert_eq!(
        got.residual_pixel_set, want.residual_pixel_set,
        "{name}: residual_pixel_set"
    );
    match (&got.categories, &want.categories) {
        (Some(g), Some(w)) => {
            assert_eq!(g.len(), w.len(), "{name}: categories");
            for (g, w) in g.iter().zip(w) {
                assert_eq!(g.value, w.value, "{name}: category value");
                assert!(
                    close(g.count, w.count, REL),
                    "{name}: category {g:?} vs {w:?}"
                );
            }
        }
        (g, w) => assert_eq!(g, w, "{name}: categories"),
    }
}

/// Non-rectangular zones (in grid coordinates) at shifted, edge-touching, partially outside,
/// disjoint and widely separated multi-part positions, so footprint windows start well away
/// from `(0, 0)`, touch every grid edge, or are empty.
fn oracle_cases(x0: f64, y0: f64, w: f64, h: f64) -> Vec<(&'static str, ZoneGeometry)> {
    let tri = |pts: [[f64; 2]; 3]| {
        let p = |[u, v]: [f64; 2]| [x0 + u * w, y0 + v * h];
        vec![vec![p(pts[0]), p(pts[1]), p(pts[2])]]
    };
    vec![
        (
            "interior-triangle",
            ZoneGeometry::Polygon(tri([[0.31, 0.27], [0.58, 0.33], [0.42, 0.61]])),
        ),
        (
            "touches-left-edge",
            ZoneGeometry::Polygon(tri([[0.0, 0.1], [0.23, 0.2], [0.05, 0.47]])),
        ),
        (
            "touches-right-edge",
            ZoneGeometry::Polygon(tri([[0.71, 0.53], [1.0, 0.62], [0.9, 0.97]])),
        ),
        (
            "clipped-top-right",
            ZoneGeometry::Polygon(tri([[0.83, 0.77], [1.31, 0.91], [0.95, 1.4]])),
        ),
        (
            "clipped-bottom-left",
            ZoneGeometry::Polygon(tri([[-0.3, -0.2], [0.17, 0.04], [0.02, 0.21]])),
        ),
        (
            "spans-whole-grid",
            ZoneGeometry::Polygon(tri([[-0.5, -0.5], [1.7, -0.3], [0.2, 1.8]])),
        ),
        (
            "sub-pixel-sliver",
            ZoneGeometry::Polygon(tri([[0.5013, 0.4021], [0.5071, 0.4033], [0.5032, 0.4069]])),
        ),
        (
            "disjoint",
            ZoneGeometry::Polygon(tri([[1.2, 1.2], [1.5, 1.25], [1.3, 1.6]])),
        ),
        (
            "far-apart-multipart",
            ZoneGeometry::MultiPolygon(vec![
                tri([[0.02, 0.03], [0.11, 0.05], [0.04, 0.13]]),
                tri([[0.87, 0.85], [0.97, 0.9], [0.9, 0.98]]),
            ]),
        ),
        (
            "multipart-one-outside",
            ZoneGeometry::MultiPolygon(vec![
                tri([[0.61, 0.12], [0.77, 0.19], [0.66, 0.31]]),
                tri([[-0.9, -0.9], [-0.7, -0.85], [-0.8, -0.6]]),
            ]),
        ),
    ]
}

fn oracle_band(w: usize, h: usize) -> Vec<f32> {
    // Distinct, unordered values so a wrong row stride or window offset changes the result.
    (0..h)
        .flat_map(|r| (0..w).map(move |c| ((c * 37 + r * 101) % 251) as f32 * 0.5 - 17.0))
        .collect()
}

#[test]
fn windowed_zonal_matches_full_grid_oracle() {
    let opts_base = StatsOptions::rio_tiler()
        .with_percentiles([0.0, 10.0, 50.0, 90.0, 100.0])
        .with_histogram(HistogramSpec::bins(7));
    // Planar grids with offset origins and non-square pixels, and a geographic grid.
    let grids = [
        (
            "planar-37x23",
            Grid::from_bbox([100.0, -50.0, 137.0, -27.0], 37, 23, GridKind::Planar).unwrap(),
        ),
        (
            "planar-anisotropic",
            Grid::from_bbox([0.0, 0.0, 10.0, 40.0], 29, 41, GridKind::Planar).unwrap(),
        ),
        (
            "geographic",
            Grid::from_bbox([10.0, 40.0, 18.0, 46.0], 32, 24, GridKind::Geographic).unwrap(),
        ),
    ];
    let opts_cat =
        StatsOptions::rio_tiler().with_histogram(HistogramSpec::Categorical { categories: None });
    for (gname, grid) in &grids {
        let [x0, y0, x1, y1] = grid.bbox();
        let (w, h) = (grid.width() as usize, grid.height() as usize);
        let band = oracle_band(w, h);
        for (cname, geom) in oracle_cases(x0, y0, x1 - x0, y1 - y0) {
            let mask = PolygonMask::from_geometry(&geom).unwrap();
            for (weighting, hist, base) in [
                (Weighting::Area, "bins", &opts_base),
                (Weighting::Coverage, "bins", &opts_base),
                (Weighting::Coverage, "categorical", &opts_cat),
            ] {
                let opts = base.clone().with_weighting(weighting);
                let name = format!("{gname}/{cname}/{weighting:?}/{hist}");
                let want = full_grid_reference(grid, &mask, &band, &opts);
                let got = zonal_stats_band(grid, &mask, &band, &opts, None).unwrap();
                assert_stats_match(&name, &got, &want);
                let typed =
                    zonal_band_stats(grid, &mask, &[BandData::from(&band[..])], &opts, None)
                        .unwrap();
                assert_stats_match(&format!("{name}/typed"), &typed[0], &want);
                if cname == "disjoint" {
                    assert_eq!(got.count.as_f64(), 0.0, "{name}");
                    assert_eq!(got.mean, None, "{name}");
                } else {
                    assert!(got.count.as_f64() > 0.0, "{name}: zone should hit the grid");
                }
            }
        }
    }
}

#[test]
fn footprint_window_respects_max_cells() {
    let n = 64;
    let grid = Grid::from_bbox(
        [0.0, 0.0, n as f64, n as f64],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let band = vec![3.0_f32; n * n];
    // A 4x4-pixel zone: its footprint fits a 16-cell cap but not a 15-cell one.
    let m = mask(&[[10.0, 20.0, 14.0, 24.0]], n);
    let opts = StatsOptions::default().with_max_cells(16);
    let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
    assert_eq!(stats.count.as_f64(), 16.0);
    let err =
        zonal_stats_band(&grid, &m, &band, &opts.clone().with_max_cells(15), None).unwrap_err();
    assert!(
        matches!(
            err,
            Error::WindowTooLarge {
                width: 4,
                height: 4,
                max_cells: 15
            }
        ),
        "{err:?}"
    );
    // The cap bounds the footprint, not the grid: a zone that misses the grid needs no cells.
    let outside = mask(&[[100.0, 100.0, 120.0, 120.0]], n);
    let stats = zonal_stats_band(&grid, &outside, &band, &opts.with_max_cells(0), None).unwrap();
    assert_eq!(stats.count.as_f64(), 0.0);
}

#[test]
fn small_polygon_on_8192_grid_uses_footprint_not_grid() {
    let n = 8192;
    let grid = Grid::from_bbox(
        [0.0, 0.0, n as f64, n as f64],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let mut band = vec![0.0_f32; n * n];
    for r in 8100..8103 {
        for c in 8190..8192 {
            band[r * n + c] = (r + c) as f32;
        }
    }
    // A 2x3-pixel zone in the bottom-right corner: footprint window starts at (8190, 8100).
    let m = mask(&[[8190.0, 8100.0, 8192.0, 8103.0]], n);
    // A 6-cell cap proves only the footprint is rasterized (the grid has 2^26 cells).
    let opts = StatsOptions::default().with_max_cells(6);
    let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
    let want: f64 = (8100..8103)
        .flat_map(|r| (8190..8192).map(move |c| (r + c) as f64))
        .sum();
    assert_eq!(stats.count.as_f64(), 6.0);
    assert_eq!(stats.sum, want);
    assert_eq!(scalar(stats.min), Some(16290.0));
    assert_eq!(scalar(stats.max), Some(16293.0));
    // The whole-grid zone, by contrast, exceeds the cap without allocating anything.
    let whole = mask(&[[0.0, 0.0, n as f64, n as f64]], n);
    let err = zonal_stats_band(&grid, &whole, &band, &opts, None).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
}

// ---------------------------------------------------------------------------------------------
// Lines and points
// ---------------------------------------------------------------------------------------------

fn planar(w: usize, h: usize) -> Grid {
    Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap()
}

#[test]
fn line_footprint_respects_max_cells() {
    let n = 64;
    let grid = planar(n, n);
    let band = vec![2.0_f32; n * n];
    // A 4-pixel horizontal line through row 40 (y = 23.5): a small (padded) footprint window.
    let line = ZoneGeometry::LineString(vec![[10.0, 23.5], [14.0, 23.5]]);
    let m = PolygonMask::from_geometry(&line).unwrap();
    let probe = StatsOptions::default().with_max_cells(1);
    let Error::WindowTooLarge { width, height, .. } =
        zonal_stats_band(&grid, &m, &band, &probe, None).unwrap_err()
    else {
        panic!("expected WindowTooLarge");
    };
    let cells = width * height;
    assert!(cells < 16, "footprint {width}x{height} should stay local");
    let opts = StatsOptions::default().with_max_cells(cells);
    let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
    assert_eq!(stats.mean, Some(2.0));
    assert!(
        matches!(stats.measure, GeomMeasure::Line { length_m } if close(length_m, 4.0, 1e-12)),
        "{:?}",
        stats.measure
    );
    let err =
        zonal_stats_band(&grid, &m, &band, &opts.with_max_cells(cells - 1), None).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
}

/// A raised `max_cells` must reach the line-length rasterizers too, not only coverage.
#[test]
fn line_footprint_honours_raised_max_cells() {
    let w = Coverage::DEFAULT_MAX_CELLS + 1;
    let grid = planar(w, 1);
    let band = vec![0.0_f32; w];
    // Two 1-pixel segments at opposite ends give a footprint of `w` cells (> DEFAULT_MAX_CELLS)
    // while touching only 2 covered pixels (avoiding a multi-GiB weighted sample allocation).
    let line = ZoneGeometry::MultiLineString(vec![
        vec![[0.0, 0.5], [1.0, 0.5]],
        vec![[(w - 1) as f64, 0.5], [w as f64, 0.5]],
    ]);
    let m = PolygonMask::from_geometry(&line).unwrap();
    let err = zonal_stats_band(&grid, &m, &band, &StatsOptions::default(), None).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");
    let opts = StatsOptions::default().with_max_cells(w);
    let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
    assert!(
        matches!(stats.measure, GeomMeasure::Line { length_m } if close(length_m, 2.0, 1e-9)),
        "{:?}",
        stats.measure
    );
}

#[test]
fn disjoint_points_need_no_cells() {
    let n = 64;
    let grid = planar(n, n);
    let band = vec![1.0_f32; n * n];
    let opts = StatsOptions::default().with_max_cells(0);
    for geom in [
        ZoneGeometry::Point([-5.0, 10.0]),
        ZoneGeometry::Point([10.0, 100.0]),
        // Opposite sides of the grid: padded bounds would span the whole grid.
        ZoneGeometry::MultiPoint(vec![[-5.0, -5.0], [n as f64 + 5.0, n as f64 + 5.0]]),
    ] {
        let m = PolygonMask::from_geometry(&geom).unwrap();
        let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
        assert_eq!(stats.count.as_f64(), 0.0, "{geom:?}");
        assert_eq!(stats.mean, None, "{geom:?}");
    }
}

#[test]
fn multipoint_with_disjoint_member_uses_inside_footprint() {
    let n = 64;
    let grid = planar(n, n);
    let band: Vec<f32> = (0..n * n).map(|i| i as f32).collect();
    // One point in cell (col 3, row 60), one far outside on the opposite side.
    let geom = ZoneGeometry::MultiPoint(vec![[3.5, 3.5], [n as f64 + 50.0, n as f64 + 50.0]]);
    let m = PolygonMask::from_geometry(&geom).unwrap();
    let opts = StatsOptions::default().with_max_cells(9);
    let stats = zonal_stats_band(&grid, &m, &band, &opts, None).unwrap();
    assert_eq!(stats.count.as_f64(), 1.0);
    assert_eq!(stats.mean, Some((60 * n + 3) as f64));
}
