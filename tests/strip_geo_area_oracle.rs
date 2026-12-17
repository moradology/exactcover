//! Oracle tests for exact clipped geographic cell areas on strip `CoverageView`
//! (`ProjectedMask::coverage_and_area_into` / `coverage_and_area_into_with`), proving exact
//! parity with whole-raster `zonal_stats_band` on fractional high-latitude cells, 16-row
//! in-order and shuffled strips, planar grids, mixed geometries, and custom CRS mappings.

use std::f64::consts::{PI, TAU};

const COV_EPS: f64 = 1e-12;

use exactcover::{
    CellAreas, CellWeight, CoverageScratch, CrsMapping, GeomKind, GeomMeasure, Grid, GridKind,
    PIXEL_SET_EPS, PolygonMask, StatsOptions, StreamingZonalAcc, Weighting, Window, ZoneGeometry,
    wgs84, zonal_stats_band, zonal_stats_band_with,
};

fn assert_rel_close(label: &str, got: f64, expected: f64, rel_tol: f64) {
    let tol = rel_tol * expected.abs().max(1.0);
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got:.15e}, expected {expected:.15e} (diff={:.3e}, tol={tol:.3e})",
        (got - expected).abs()
    );
}

fn assert_opt_rel_close(label: &str, got: Option<f64>, expected: Option<f64>, rel_tol: f64) {
    match (got, expected) {
        (Some(g), Some(e)) => assert_rel_close(label, g, e, rel_tol),
        (None, None) => {}
        _ => panic!("{label}: got {got:?}, expected {expected:?}"),
    }
}

fn polygon_area_m2(measure: GeomMeasure) -> f64 {
    match measure {
        GeomMeasure::Polygon { area_m2: Some(a) } => a,
        other => panic!("expected GeomMeasure::Polygon {{ area_m2: Some(..) }}, got {other:?}"),
    }
}

/// Accumulate a raster in `strips` order using `ProjectedMask::coverage_and_area_into` +
/// `StreamingZonalAcc` and return finalized `BandStats`.
fn accumulate_strips_geo(
    grid: &Grid,
    mask: &PolygonMask,
    band: &[f64],
    strips: &[Window],
) -> exactcover::BandStats {
    let projected = mask.project(grid);
    let mut scratch = CoverageScratch::for_window(grid.width() as usize, 16);
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    let gw = grid.width() as usize;

    for &win in strips {
        let view = projected.coverage_and_area_into(win, &mut scratch).unwrap();
        assert!(view.has_areas());
        let mut masked_all = 0usize;
        let mut masked_in_set = 0usize;
        for dy in 0..win.height {
            let gy = win.row0 + dy;
            let row_off = gy * gw;
            for dx in 0..win.width {
                let gx = win.col0 + dx;
                let cov = view.at(dx, dy);
                if cov <= COV_EPS {
                    continue;
                }
                let in_set = cov > PIXEL_SET_EPS;
                let val = band[row_off + gx];
                if !val.is_finite() {
                    masked_all += 1;
                    if in_set {
                        masked_in_set += 1;
                    }
                    continue;
                }
                let area = view.area_at(dx, dy).unwrap();
                acc.push(val, CellWeight::new(cov, area).with_area_m2(area), in_set)
                    .unwrap();
            }
        }
        acc.push_masked(masked_all, masked_in_set);
    }

    acc.finish(Some(projected.area_px()))
}

fn assert_stats_parity(
    label: &str,
    got: &exactcover::BandStats,
    expected: &exactcover::BandStats,
    rel_tol: f64,
) {
    assert_rel_close(
        &format!("{label} area_m2"),
        polygon_area_m2(got.measure),
        polygon_area_m2(expected.measure),
        rel_tol,
    );
    assert_opt_rel_close(&format!("{label} mean"), got.mean, expected.mean, rel_tol);
    assert_opt_rel_close(&format!("{label} std"), got.std, expected.std, rel_tol);
    assert_rel_close(&format!("{label} sum"), got.sum, expected.sum, rel_tol);
    assert_rel_close(
        &format!("{label} count"),
        got.count.as_f64(),
        expected.count.as_f64(),
        rel_tol,
    );
    assert_opt_rel_close(
        &format!("{label} min"),
        got.min.map(|v| v.as_f64()),
        expected.min.map(|v| v.as_f64()),
        rel_tol,
    );
    assert_opt_rel_close(
        &format!("{label} max"),
        got.max.map(|v| v.as_f64()),
        expected.max.map(|v| v.as_f64()),
        rel_tol,
    );
    assert_rel_close(
        &format!("{label} valid_pixels"),
        got.valid_pixels.as_f64(),
        expected.valid_pixels.as_f64(),
        rel_tol,
    );
    assert_rel_close(
        &format!("{label} masked_pixels"),
        got.masked_pixels.as_f64(),
        expected.masked_pixels.as_f64(),
        rel_tol,
    );
    assert_rel_close(
        &format!("{label} valid_percent"),
        got.valid_percent,
        expected.valid_percent,
        rel_tol,
    );
}

#[test]
fn high_latitude_northern_half_70_to_80_cell_exact_area_not_naive_half() {
    // Single 10° × 10° geographic cell spanning [0°, 10°] × [70°N, 80°N], plus a second cell
    // [10°, 20°] × [70°N, 80°N] covered on its southern half [70°N, 75°N].
    let grid = Grid::from_bbox([0.0, 70.0, 20.0, 80.0], 2, 1, GridKind::Geographic).unwrap();

    // Polygon covering the northern half [75°N, 80°N] of cell (0, 0) and the southern half
    // [70°N, 75°N] of cell (1, 0). Both cells have exact planar coverage 0.5, yet their true
    // WGS84 ellipsoidal ground areas are ~42.3% (north) and ~57.7% (south)!
    let geom = ZoneGeometry::MultiPolygon(vec![
        vec![vec![[0.0, 75.0], [10.0, 75.0], [10.0, 80.0], [0.0, 80.0]]],
        vec![vec![[10.0, 70.0], [20.0, 70.0], [20.0, 75.0], [10.0, 75.0]]],
    ]);
    let mask = PolygonMask::from_geometry(&geom).unwrap();
    let projected = mask.project(&grid);

    let mut scratch = CoverageScratch::new();
    let view = projected
        .coverage_and_area_into(grid.window(), &mut scratch)
        .unwrap();

    assert!(view.has_areas());
    assert_eq!(view.at(0, 0), 0.5);
    assert_eq!(view.at(1, 0), 0.5);

    let full_cell = wgs84::geographic_cell_area_m2([0.0, 70.0], [10.0, 80.0]);
    let exact_north = wgs84::geographic_cell_area_m2([0.0, 75.0], [10.0, 80.0]);
    let exact_south = wgs84::geographic_cell_area_m2([10.0, 70.0], [20.0, 75.0]);

    let got_north = view.area_at(0, 0).unwrap();
    let got_south = view.area_at(1, 0).unwrap();
    let north_ratio = got_north / full_cell;
    let south_ratio = got_south / full_cell;

    // Physical sanity: northern half of 70°–80° cell is ~42.3%, NOT naive 50%!
    assert!(
        (0.41..0.44).contains(&north_ratio),
        "expected northern half ratio ~0.423, got {north_ratio}"
    );
    assert!(
        (0.56..0.59).contains(&south_ratio),
        "expected southern half ratio ~0.577, got {south_ratio}"
    );
    assert_rel_close("north_half_area", got_north, exact_north, 1e-12);
    assert_rel_close("south_half_area", got_south, exact_south, 1e-12);
    assert_rel_close(
        "area_sum",
        view.area_sum().unwrap(),
        exact_north + exact_south,
        1e-12,
    );

    // Compare StreamingZonalAcc + coverage_and_area_into against whole-raster zonal_stats_band.
    // Naive `frac * cell_area` would give mean = 55.0; exact geographic weighting gives ~65.4!
    let band = [10.0_f64, 100.0];
    let opts = StatsOptions::default().with_weighting(Weighting::Area);
    let ref_stats = zonal_stats_band(&grid, &mask, &band, &opts).unwrap();
    let strip_stats = accumulate_strips_geo(&grid, &mask, &band, &[grid.window()]);

    assert!(
        (ref_stats.mean.unwrap() - 55.0).abs() > 5.0,
        "test must clearly separate exact geographic weighting from naive 50/50 mean"
    );
    assert_stats_parity("70_80_fractional", &strip_stats, &ref_stats, 1e-12);
}

#[test]
fn high_latitude_16_row_strips_in_order_and_shuffled_match_zonal_stats_band() {
    // 32 × 48 geographic grid spanning [0°, 32°] × [56°N, 80°N] (0.5° cells) -> three 16-row strips.
    let w = 32usize;
    let h = 48usize;
    let grid = Grid::from_bbox(
        [0.0, 56.0, 32.0, 80.0],
        w as u32,
        h as u32,
        GridKind::Geographic,
    )
    .unwrap();

    // Concave star polygon with a hole + an explicit northern-half fractional strip at 79.75°N–80°N.
    let outer: Vec<[f64; 2]> = (0..120)
        .map(|i| {
            let theta = TAU * (i as f64) / 120.0;
            let r = if i % 2 == 0 { 11.3 } else { 6.7 };
            [16.15 + r * theta.cos(), 68.25 + (r * 0.95) * theta.sin()]
        })
        .collect();
    let hole: Vec<[f64; 2]> = (0..40)
        .map(|i| {
            let theta = TAU * (i as f64) / 40.0;
            [15.4 + 2.8 * theta.cos(), 69.1 + 2.4 * theta.sin()]
        })
        .collect();
    // Add a second polygon covering the northern half of the topmost 79.5°–80.0° row.
    let north_cap = vec![[2.25, 79.75], [29.75, 79.75], [29.75, 80.0], [2.25, 80.0]];
    let geom = ZoneGeometry::MultiPolygon(vec![vec![outer, hole], vec![north_cap]]);
    let mask = PolygonMask::from_geometry(&geom).unwrap();

    // Deterministic non-uniform band values with some NaN nodata pixels.
    let band: Vec<f64> = (0..w * h)
        .map(|i| {
            if i % 19 == 3 {
                f64::NAN
            } else {
                let r = i / w;
                let c = i % w;
                10.0 + (r as f64) * 3.7 + (c as f64) * 0.45 + ((i * 7) % 13) as f64
            }
        })
        .collect();

    let opts = StatsOptions::default().with_weighting(Weighting::Area);
    let ref_stats = zonal_stats_band(&grid, &mask, &band, &opts).unwrap();

    let strips_in_order: Vec<Window> = (0..h)
        .step_by(16)
        .map(|r| Window::new(0, r, w, (h - r).min(16)))
        .collect();
    let mut strips_shuffled = strips_in_order.clone();
    strips_shuffled.swap(0, 2);
    strips_shuffled.swap(0, 1);

    let stats_in_order = accumulate_strips_geo(&grid, &mask, &band, &strips_in_order);
    let stats_shuffled = accumulate_strips_geo(&grid, &mask, &band, &strips_shuffled);

    assert_stats_parity("16row_in_order", &stats_in_order, &ref_stats, 1e-11);
    assert_stats_parity("16row_shuffled", &stats_shuffled, &ref_stats, 1e-11);
}

#[test]
fn planar_mixed_and_custom_mapping_strip_areas_match_zonal_stats_band() {
    // 1. Planar grid: coverage_and_area_into matches zonal_stats_band and plain coverage_into
    //    leaves area queries returning None.
    let w = 24usize;
    let h = 32usize;
    let planar_grid =
        Grid::from_bbox([0.0, 0.0, 48.0, 64.0], w as u32, h as u32, GridKind::Planar).unwrap(); // 2m × 2m pixels -> 4 m² per cell
    let poly = ZoneGeometry::Polygon(vec![vec![
        [5.25, 7.5],
        [41.75, 11.25],
        [38.5, 57.75],
        [8.0, 52.0],
    ]]);
    let mask = PolygonMask::from_geometry(&poly).unwrap();
    let projected = mask.project(&planar_grid);

    let mut scratch = CoverageScratch::new();
    let plain_view = projected
        .coverage_into(Window::new(0, 0, w, 16), &mut scratch)
        .unwrap();
    assert!(!plain_view.has_areas());
    assert_eq!(plain_view.area_at(0, 0), None);
    assert_eq!(plain_view.get_area(0, 0), None);
    assert_eq!(plain_view.area_sum(), None);

    let band: Vec<f64> = (0..w * h).map(|i| 1.0 + (i as f64) * 0.25).collect();
    let opts = StatsOptions::default().with_weighting(Weighting::Area);
    let ref_planar = zonal_stats_band(&planar_grid, &mask, &band, &opts).unwrap();
    let strips = [Window::new(0, 16, w, 16), Window::new(0, 0, w, 16)];
    let strip_planar = accumulate_strips_geo(&planar_grid, &mask, &band, &strips);
    assert_stats_parity("planar_shuffled", &strip_planar, &ref_planar, 1e-12);

    // 2. Mixed geometry (polygon + line + point) on geographic grid: area_at reflects polygon
    //    area only, not line length or point count.
    let geo_grid = Grid::from_bbox([0.0, 70.0, 10.0, 80.0], 2, 2, GridKind::Geographic).unwrap();
    let mixed = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Polygon(vec![vec![
            [0.0, 75.0],
            [5.0, 75.0],
            [5.0, 80.0],
            [0.0, 80.0],
        ]]),
        ZoneGeometry::LineString(vec![[5.5, 70.5], [9.5, 74.5]]),
        ZoneGeometry::Point([7.5, 77.5]),
    ]);
    let mixed_mask = PolygonMask::from_geometry(&mixed).unwrap();
    let mixed_proj = mixed_mask.project(&geo_grid);
    let mixed_view = mixed_proj
        .coverage_and_area_into(geo_grid.window(), &mut scratch)
        .unwrap();
    let expected_nw = wgs84::geographic_cell_area_m2([0.0, 75.0], [5.0, 80.0]);
    assert_rel_close(
        "mixed_poly_cell",
        mixed_view.area_at(0, 0).unwrap(),
        expected_nw,
        1e-12,
    );
    // Point cell (1, 0) and line cell (1, 1) have positive coverage but zero polygon area.
    assert!(mixed_view.at(1, 0) > 0.0);
    assert_eq!(mixed_view.area_at(1, 0).unwrap(), 0.0);
    assert!(mixed_view.at(1, 1) > 0.0);
    assert_eq!(mixed_view.area_at(1, 1).unwrap(), 0.0);

    // 3. Custom `to_lonlat` via `coverage_and_area_into_with` (spherical Web Mercator) matches
    //    `zonal_stats_band` with `CrsMapping`.
    const R: f64 = 6_378_137.0;
    let lonlat_to_merc = |lon: f64, lat: f64| -> Option<(f64, f64)> {
        let x = R * lon.to_radians();
        let y = R * (PI / 4.0 + lat.to_radians() / 2.0).tan().ln();
        Some((x, y))
    };
    let merc_to_lonlat = |x: f64, y: f64| -> (f64, f64) {
        let lon = (x / R).to_degrees();
        let lat = (2.0 * (y / R).exp().atan() - PI / 2.0).to_degrees();
        (lon, lat)
    };
    let (xmin, ymin) = lonlat_to_merc(0.0, 60.0).unwrap();
    let (xmax, ymax) = lonlat_to_merc(10.0, 72.0).unwrap();
    let merc_grid = Grid::from_bbox([xmin, ymin, xmax, ymax], 16, 32, GridKind::Planar).unwrap();
    let merc_poly = ZoneGeometry::Polygon(vec![vec![
        [1.5, 62.0],
        [8.5, 62.0],
        [8.5, 70.5],
        [1.5, 70.5],
    ]]);
    let merc_mask = PolygonMask::from_geometry(&merc_poly).unwrap();
    let merc_band: Vec<f64> = (0..16 * 32).map(|i| 5.0 + (i as f64) * 0.3).collect();
    let crs = CrsMapping {
        lonlat_to_grid: &lonlat_to_merc,
        grid_to_lonlat: &merc_to_lonlat,
    };
    let ref_merc =
        zonal_stats_band_with(&merc_grid, &merc_mask, &merc_band, &opts, Some(crs)).unwrap();

    let merc_proj = merc_mask.project_with(&merc_grid, lonlat_to_merc);
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    for r0 in [16usize, 0] {
        let win = Window::new(0, r0, 16, 16);
        let view = merc_proj
            .coverage_and_area_into_with(win, merc_to_lonlat, &mut scratch)
            .unwrap();
        for dy in 0..win.height {
            let gy = win.row0 + dy;
            for dx in 0..win.width {
                let cov = view.at(dx, dy);
                if cov <= COV_EPS {
                    continue;
                }
                let area = view.area_at(dx, dy).unwrap();
                acc.push(
                    merc_band[gy * 16 + dx],
                    CellWeight::new(cov, area).with_area_m2(area),
                    cov > PIXEL_SET_EPS,
                )
                .unwrap();
            }
        }
    }
    let strip_merc = acc.finish(Some(merc_proj.area_px()));
    // Full cells use a 5×5 Jacobian lattice per 16-row strip vs one 5×5 lattice over the full
    // 32-row window; the finer per-strip lattice is even closer to the exact WGS84 area while
    // agreeing closely with `zonal_stats_band`.
    let exact_merc_area = wgs84::geographic_cell_area_m2([1.5, 62.0], [8.5, 70.5]);
    assert_rel_close(
        "mercator_with_vs_exact_wgs84",
        polygon_area_m2(strip_merc.measure),
        exact_merc_area,
        1e-3,
    );
    assert_stats_parity("mercator_with", &strip_merc, &ref_merc, 2e-3);
}

/// World-extent Web Mercator strip areas must follow the exact (adaptive-lattice) cell areas;
/// a fixed 5×5 lattice overestimated polar-row cell areas by well over 100%.
#[test]
fn strip_area_world_web_mercator_matches_cell_areas_from_mapping() {
    const R: f64 = 6_378_137.0;
    let lonlat_to_merc = |lon: f64, lat: f64| -> Option<(f64, f64)> {
        Some((
            R * lon.to_radians(),
            R * (PI / 4.0 + lat.to_radians() / 2.0).tan().ln(),
        ))
    };
    let merc_to_lonlat = |x: f64, y: f64| -> (f64, f64) {
        (
            (x / R).to_degrees(),
            (2.0 * (y / R).exp().atan() - PI / 2.0).to_degrees(),
        )
    };
    let (xmax, ymax) = lonlat_to_merc(180.0, 85.0).unwrap();
    let n = 64usize;
    let grid = Grid::from_bbox(
        [-xmax, -ymax, xmax, ymax],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [-170.0, -80.0],
        [170.0, -80.0],
        [170.0, 80.0],
        [-170.0, 80.0],
    ]]);
    let mask = PolygonMask::from_geometry(&poly)
        .unwrap()
        .project_with(&grid, lonlat_to_merc);
    let win = Window::new(0, 0, n, n);
    let cells = CellAreas::from_mapping(&grid, win, merc_to_lonlat);
    let mut scratch = CoverageScratch::new();
    let view = mask
        .coverage_and_area_into_with(win, merc_to_lonlat, &mut scratch)
        .unwrap();
    let mut full = 0usize;
    for dy in 0..n {
        for dx in 0..n {
            if view.at(dx, dy) >= 1.0 {
                full += 1;
                assert_rel_close(
                    &format!("cell ({dx},{dy})"),
                    view.area_at(dx, dy).unwrap(),
                    cells.at(dx, dy),
                    1e-9,
                );
            }
        }
    }
    assert!(full > n * n / 2, "expected mostly full cells, got {full}");
}
