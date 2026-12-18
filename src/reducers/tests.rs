use super::*;
use crate::affine::Affine2D;
use crate::band_stats::test_json::stats_json;
use crate::band_stats::{HistogramSpec, f32_to_sortable_u32, sortable_u32_to_f32};
use crate::coverage::{
    rasterize_line_geodesic_lengths_m_with, ring_area_px, wgs84_geographic_cell_area_m2,
    wgs84_radii_and_cos,
};
use crate::grid::{GridKind, Window};
use crate::polygon::{Polygon, Ring};
use crate::zone::ZoneGeometry;
use serde_json::Value;

/// Local tangent-plane `(x, y)` metres to `(lon, lat)` degrees about `(lon0, lat0)` at `(x0, y0)`.
fn local_tangent_lonlat(lat0: f64, lon0: f64, x0: f64, y0: f64) -> impl Fn(f64, f64) -> (f64, f64) {
    let (rm, rn, cos_phi) = wgs84_radii_and_cos(lat0);
    move |x, y| {
        (
            lon0 + ((x - x0) / (rn * cos_phi)).to_degrees(),
            lat0 + ((y - y0) / rm).to_degrees(),
        )
    }
}

/// Window-independent constant cell area of `area_m2` (an equal-area unit-pixel grid).
fn const_areas(area_m2: f64) -> CellAreas {
    let grid = Grid::new(
        Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]),
        1,
        1,
        GridKind::Planar,
    )
    .unwrap();
    let cells = CellAreas::equal_area(&grid, area_m2.sqrt()).unwrap();
    assert_eq!(cells.at(0, 0), area_m2);
    assert!(cells.is_constant() && cells.window().is_none());
    cells
}

fn poly_weights(areas: &CellAreas, total_area_px: Option<f64>) -> ZonalWeights<'_> {
    ZonalWeights::Polygon {
        areas: AreaWeights::Cells(areas),
        total_area_px,
    }
}

/// Coverage over `[0, w) × [0, h)`.
fn cov(w: usize, h: usize, values: &[f64]) -> Coverage {
    Coverage::new(Window::new(0, 0, w, h), values.to_vec()).unwrap()
}

fn raster(polys: &[Polygon], lines: &[Ring], pts: &[[f64; 2]], window: Window) -> Coverage {
    Coverage::rasterize(polys, lines, pts, window).unwrap()
}

/// [`weighted_stats`] as TiTiler-shaped JSON.
fn ws<T: Sample>(
    pixels: &[T],
    cov: &Coverage,
    weights: ZonalWeights<'_>,
    opts: &StatsOptions,
) -> Value {
    stats_json(&weighted_stats(pixels, cov, weights, opts).unwrap())
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Ring {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

#[test]
fn categorical_sliver_fractions_match_exactextract() {
    let grid = Grid::from_bbox([0., 0., 2., 1.], 2, 1, GridKind::Planar).unwrap();
    let small = 2_f64.powi(-20);
    let large = 2_f64.powi(-19);
    let zone = ZoneGeometry::Polygon(vec![rect(1. - large, 0., 1. + small, 1.)]);
    let mask = PolygonMask::from_geometry(&zone).unwrap();
    let opts =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    let stats = zonal_stats_band(&grid, &mask, &[1_f64, 3.], &opts).unwrap();
    let count = stats.count.as_f64();
    assert_eq!(count, 3. * small);
    assert_eq!(
        stats.histogram,
        Some(Histogram::Categorical(vec![
            (1.0.into(), large),
            (3.0.into(), small)
        ]))
    );
    let cats = stats.categories.unwrap();
    assert_eq!(cats.iter().map(|c| c.count).sum::<f64>(), count);
    let fractions: Vec<_> = cats
        .iter()
        .map(|c| (c.value.as_f64(), c.count / count))
        .collect();
    // exactextract 0.3.0 unique/frac pairs, sorted by value.
    assert_eq!(fractions, [(1., 2. / 3.), (3., 1. / 3.)]);
    assert_eq!(fractions.iter().map(|(_, f)| f).sum::<f64>(), 1.);
    assert_eq!(cats[0].area_m2, Some(large));
    assert_eq!(cats[1].area_m2, Some(small));
    assert_eq!(
        stats.measure,
        GeomMeasure::Polygon {
            area_m2: Some(cats.iter().filter_map(|c| c.area_m2).sum())
        }
    );

    // Pixel-set statistics still exclude the smaller intersection.
    assert!(!stats.residual_pixel_set);
    assert_eq!(stats.valid_pixels, 1.);
    assert_eq!(stats.unique.unwrap(), 1.);
    assert_eq!(stats.min.unwrap(), 1.);
    assert_eq!(stats.max.unwrap(), 1.);
    assert_eq!(stats.majority.unwrap(), 1.);
    assert_eq!(stats.minority.unwrap(), 1.);
}

#[test]
fn categorical_slivers_before_a_full_cell_retain_coverage_and_area() {
    let grid = Grid::from_bbox([0., 0., 1., 3.], 1, 3, GridKind::Geographic).unwrap();
    let areas = CellAreas::geographic(&grid, grid.window());
    let small = 2_f64.powi(-21);
    let coverage = cov(1, 3, &[small, small, 1.]);
    let band = BandData::from(&[3_u8, 1, 1]);
    for weighting in [Weighting::Coverage, Weighting::Area] {
        let weights = poly_weights(&areas, None);
        let opts = StatsOptions::default().with_weighting(weighting);
        let plain = weighted_stats_typed(&band, &coverage, weights, &opts).unwrap();
        let opts = opts.with_histogram(HistogramSpec::Categorical {
            categories: Some(vec![3.0.into(), 1.0.into()]),
        });
        let stats = weighted_stats_typed(&band, &coverage, weights, &opts).unwrap();
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![
                (3.0.into(), small),
                (1.0.into(), 1. + small)
            ]))
        );
        let cats = stats.categories.unwrap();
        assert_eq!(stats.count, 1. + 2. * small);
        assert_eq!(stats.count, plain.count);
        assert_eq!(
            cats.iter().map(|c| c.count).sum::<f64>(),
            stats.count.as_f64()
        );
        assert_eq!(cats[0].area_m2, Some(small * areas.at(0, 0)));
        assert_eq!(
            cats[1].area_m2,
            Some(small * areas.at(0, 1) + areas.at(0, 2))
        );
    }
}

#[test]
fn overlapping_geometry_collection_is_fully_valid_over_valid_data() {
    // 10x10 one-degree grid of valid data; two 5x5 squares sharing a 2x2 corner (union 46).
    let data = vec![1.0f32; 100];
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Polygon(vec![rect(1.0, 1.0, 6.0, 6.0)]),
        ZoneGeometry::Polygon(vec![rect(4.0, 4.0, 9.0, 9.0)]),
    ]);
    let pm = PolygonMask::from_geometry(&gc).unwrap();
    let grid = Grid::from_bbox([0.0, 0.0, 10.0, 10.0], 10, 10, GridKind::Geographic).unwrap();
    let out = zonal_stats(&grid, &pm, &[&data], &StatsOptions::default()).unwrap();
    let b1 = &out[0];
    assert!((b1.count.as_f64() - 46.0).abs() < 1e-6, "{b1:?}");
    assert_eq!(b1.valid_percent, 100.0, "{b1:?}");
    assert_eq!(b1.masked_pixels.as_f64(), 0.0, "{b1:?}");
    let single = zonal_stats_band(&grid, &pm, &data, &StatsOptions::default()).unwrap();
    assert_eq!(single, out[0]);
}

#[test]
fn exact_coverage_matches_analytic_area_to_1e_6_on_all_shapes() {
    let sum = |poly: Ring, w: usize, h: usize| {
        raster(&[vec![poly]], &[], &[], Window::new(0, 0, w, h)).sum()
    };
    // 1. 3x3 grid-aligned (true = 9.0)
    assert!((sum(rect(2.0, 2.0, 5.0, 5.0), 10, 10) - 9.0).abs() < 1e-12);
    // 2. 3x3 shifted half a pixel (true = 9.0)
    assert!((sum(rect(2.5, 2.5, 5.5, 5.5), 10, 10) - 9.0).abs() < 1e-12);
    // 3. 3x3 grown 0.1 px per side -> 3.2 x 3.2 (true = 10.24)
    assert!((sum(rect(1.9, 1.9, 5.1, 5.1), 10, 10) - 10.24).abs() < 1e-12);
    // 4. Sliver 0.2 px wide by 100 long (true = 20.0)
    assert!((sum(rect(5.3, 1.0, 5.5, 101.0), 10, 105) - 20.0).abs() < 1e-12);
    // 5. Right triangle 100x100 (true = 5000.0)
    let tri = vec![[1.3, 2.7], [101.3, 2.7], [101.3, 102.7], [1.3, 2.7]];
    assert!((sum(tri, 110, 110) - 5000.0).abs() < 1e-9);
    // 6. 50x50 square (true = 2500.0)
    assert!((sum(rect(3.7, 4.2, 53.7, 54.2), 60, 60) - 2500.0).abs() < 1e-10);
}

#[test]
fn adjacent_polygons_holes_multipolygon_and_subpixel() {
    let w10 = Window::new(0, 0, 10, 10);
    // Adjacent polygons split along a diagonal line inside cells -> sum equals union with no double count
    let left = vec![vec![[1.2, 1.3], [4.7, 1.3], [4.7, 6.8], [1.2, 1.3]]];
    let right = vec![vec![[1.2, 1.3], [4.7, 6.8], [1.2, 6.8], [1.2, 1.3]]];
    let union = vec![rect(1.2, 1.3, 4.7, 6.8)];
    let cl = raster(&[left], &[], &[], w10);
    let cr = raster(&[right], &[], &[], w10);
    let cu = raster(&[union], &[], &[], w10);
    for i in 0..cu.as_slice().len() {
        assert!(
            (cl.as_slice()[i] + cr.as_slice()[i] - cu.as_slice()[i]).abs() < 1e-12,
            "cell {i} double-count mismatch"
        );
    }

    // Polygon with hole: 6x6 outer (36) minus 2x2 hole (4) = 32.0
    let with_hole = vec![rect(1.0, 1.0, 7.0, 7.0), rect(3.0, 3.0, 5.0, 5.0)];
    assert!((raster(&[with_hole], &[], &[], w10).sum() - 32.0).abs() < 1e-12);

    // MultiPolygon: two disjoint 2x2 squares = 8.0
    let mp = vec![
        vec![rect(0.5, 0.5, 2.5, 2.5)],
        vec![rect(5.2, 5.2, 7.2, 7.2)],
    ];
    assert!((raster(&mp, &[], &[], w10).sum() - 8.0).abs() < 1e-12);

    // Sub-pixel polygon (0.2 x 0.3 = 0.06) inside pixel (4, 4) returns fractional weight & pixel value
    let tiny = vec![rect(4.2, 4.3, 4.4, 4.6)];
    let ct = raster(&[tiny], &[], &[], Window::new(4, 4, 1, 1));
    assert!((ct.at(0, 0) - 0.06).abs() < 1e-12);
    let areas = const_areas(900.0);
    let st = ws(
        &[42.5_f32],
        &ct,
        poly_weights(&areas, None),
        &StatsOptions::default(),
    );
    assert!((st["count"].as_f64().unwrap() - 0.06).abs() < 1e-12);
    assert!((st["mean"].as_f64().unwrap() - 42.5).abs() < 1e-6);
    assert!((st["area"].as_f64().unwrap() - 54.0).abs() < 1e-9);
}

#[test]
fn ellipsoidal_area_and_40n_60n_cos_weighted_mean() {
    // 1. 1° x 1° box at equator (0..1N) and at 60N (59.5..60.5N) on WGS84
    // Exact reference values verified against pyproj.Geod(ellps="WGS84"):
    // 0..1N = 12308.463926 km^2, 59.5..60.5N = 6216.722658 km^2
    let eq_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 0.0, 1.0) / 1e6;
    let hi_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 59.5, 60.5) / 1e6;
    assert!(
        (eq_km2 - 12_308.463_9).abs() < 1e-3,
        "equator 1x1 deg area expected 12308.4639 km2, got {eq_km2}"
    );
    assert!(
        (hi_km2 - 6_216.722_7).abs() < 1e-3,
        "60N 1x1 deg area expected 6216.7227 km2, got {hi_km2}"
    );

    // 2. Synthetic EPSG:4326 raster over 40N..60N (0.05° resolution -> 400 rows x 20 cols)
    // whose pixel value equals its center latitude.
    let win_w = 20usize;
    let win_h = 400usize;
    let step = 20.0 / win_h as f64;
    let p2c = Affine2D::from_gdal([0.0, step, 0.0, 60.0, 0.0, -step]);
    let grid = Grid::new(p2c, win_w as u32, win_h as u32, GridKind::Geographic).unwrap();
    let mut pixels = vec![0.0_f32; win_w * win_h];
    for r in 0..win_h {
        let lat_center = 60.0 - (r as f64 + 0.5) * step;
        for c in 0..win_w {
            pixels[r * win_w + c] = lat_center as f32;
        }
    }
    let full = cov(win_w, win_h, &vec![1.0_f64; win_w * win_h]);
    let areas = CellAreas::geographic(&grid, grid.window());
    assert!(!areas.is_constant());
    let area_opts = StatsOptions::default();
    let cov_opts = StatsOptions::default().with_weighting(Weighting::Coverage);
    let st_weighted =
        weighted_stats(&pixels, &full, poly_weights(&areas, None), &area_opts).unwrap();
    let st_unweighted =
        weighted_stats(&pixels, &full, poly_weights(&areas, None), &cov_opts).unwrap();

    // Exact analytic WGS84 ellipsoidal mean latitude over 40..60N:
    // Compare against exact sum(lat_center * band_area) / sum(band_area) (~49.306° vs 50.0° unweighted)
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for r in 0..win_h {
        let lat_top = 60.0 - r as f64 * step;
        let lat_bot = lat_top - step;
        let a = wgs84_geographic_cell_area_m2(0.0, step, lat_bot, lat_top);
        num += (0.5 * (lat_top + lat_bot)) * a;
        den += a;
    }
    let expected_weighted = num / den;
    let got_weighted = st_weighted.mean.unwrap();
    let got_unweighted = st_unweighted.mean.unwrap();
    assert!(
        ((got_weighted - expected_weighted) / expected_weighted).abs() < 1e-6,
        "weighted mean {got_weighted} vs analytic {expected_weighted}"
    );
    assert!(
        (got_unweighted - 50.0).abs() < 1e-5,
        "unweighted mean expected 50.0, got {got_unweighted}"
    );
    assert!(
        (got_weighted - 49.306).abs() < 0.02,
        "40N..60N ellipsoidal mean should be ~49.306°, got {got_weighted}"
    );

    // 3. Small UTM polygon: CellAreas short-circuits to a constant so area weighting == coverage
    let p2c_utm = Affine2D::from_gdal([500_000.0, 30.0, 0.0, 0.0, 0.0, -30.0]);
    let utm_grid = Grid::new(p2c_utm, 10, 10, GridKind::Planar).unwrap();
    let utm_areas = CellAreas::from_mapping(
        &utm_grid,
        utm_grid.window(),
        local_tangent_lonlat(0.0, -123.0, 500_000.0, 0.0),
    );
    assert!(
        utm_areas.is_constant(),
        "small UTM window must short-circuit to Constant"
    );
}

#[test]
fn q1_q2_q3_zero_cov_categorical_and_point_line_semantics() {
    // Q1: Grid-aligned 3x3 square surrounded by extreme outlier neighbors (-999, +999)
    // with floating-point edge-touch perturbation (1e-15).
    // valid_pixels must be 9 (not 15) and min/max must reflect only the 9 interior pixels.
    let win = 5usize;
    let mut pixels = vec![999.0f32; win * win];
    pixels[0] = -999.0;
    for r in 1..4 {
        for c in 1..4 {
            pixels[r * win + c] = (r * 10 + c) as f32; // 11..33
        }
    }
    let ring = vec![
        [1.0 - 1e-15, 1.0 - 1e-15],
        [4.0 + 1e-15, 1.0 - 1e-15],
        [4.0 + 1e-15, 4.0 + 1e-15],
        [1.0 - 1e-15, 4.0 + 1e-15],
        [1.0 - 1e-15, 1.0 - 1e-15],
    ];
    let c = raster(&[vec![ring]], &[], &[], Window::new(0, 0, win, win));
    let opts = StatsOptions::default();
    let a900 = const_areas(900.0);
    let st = ws(&pixels, &c, poly_weights(&a900, None), &opts);
    assert_eq!(st["valid_pixels"].as_f64().unwrap(), 9.0);
    assert_eq!(st["count"].as_f64().unwrap(), 9.0);
    assert_eq!(st["min"].as_f64().unwrap(), 11.0);
    assert_eq!(st["max"].as_f64().unwrap(), 33.0);

    // Q2: categorical returns [[counts], [values]] histogram + categories map
    let cat_px = vec![1.0f32; 1600];
    let cat_cov = cov(40, 40, &[1.0f64; 1600]);
    let cat_opts =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    let st_cat = ws(&cat_px, &cat_cov, poly_weights(&a900, None), &cat_opts);
    assert_eq!(st_cat["histogram"], serde_json::json!([[1600.0], [1.0]]));
    assert_eq!(st_cat["categories"]["1"], serde_json::json!(1600.0));

    let cat_opts2 = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: Some(vec![1.0.into(), 2.0.into()]),
    });
    let st_cat2 = weighted_stats(&cat_px, &cat_cov, poly_weights(&a900, None), &cat_opts2).unwrap();
    assert_eq!(
        st_cat2.histogram,
        Some(Histogram::Categorical(vec![
            (1.0.into(), 1600.0),
            (2.0.into(), 0.0)
        ]))
    );
    assert_eq!(
        stats_json(&st_cat2)["histogram"],
        serde_json::json!([[1600.0, 0.0], [1.0, 2.0]])
    );

    // Q3: Point -> count=1, area=null; 100-px diagonal LineString -> count=141.421..., area=null, length in m
    let p2c = Affine2D::from_gdal([500_000.0, 30.0, 0.0, 4_200_000.0, 0.0, -30.0]);
    let pt_cov = raster(&[], &[], &[[2.5, 2.5]], Window::new(0, 0, 5, 5));
    let st_pt = weighted_stats(&[42.0f32; 25], &pt_cov, ZonalWeights::Point, &opts).unwrap();
    assert_eq!(st_pt.count.as_f64(), 1.0);
    assert_eq!(st_pt.measure, GeomMeasure::Point, "Point must have no area");
    assert!(stats_json(&st_pt)["area"].is_null());

    let diag = vec![[0.0, 0.0], [100.0, 100.0]];
    let line_cov = raster(
        &[],
        std::slice::from_ref(&diag),
        &[],
        Window::new(0, 0, 100, 100),
    );
    let to_lonlat = local_tangent_lonlat(37.95, -123.0, 500_000.0, 4_200_000.0);
    let line_len_m = rasterize_line_geodesic_lengths_m_with(
        &[vec![[0.0, 0.0], [100.0, 100.0]]],
        0,
        0,
        100,
        100,
        crate::coverage::MAX_COVERAGE_WINDOW_CELLS,
        |px, py| {
            let (x, y) = p2c.forward(px, py);
            to_lonlat(x, y)
        },
    )
    .unwrap();
    let st_line = ws(
        &vec![5.0f32; 10_000],
        &line_cov,
        ZonalWeights::Line {
            length_m: &line_len_m,
        },
        &opts,
    );
    let expected_px = 100.0 * std::f64::consts::SQRT_2;
    assert!(
        (st_line["count"].as_f64().unwrap() - expected_px).abs() < 1e-6,
        "100-px diagonal count expected {expected_px}, got {}",
        st_line["count"]
    );
    assert!(st_line["area"].is_null(), "LineString must have area=null");
    let len_m = st_line["length"].as_f64().unwrap();
    let expected_m = expected_px * 30.0;
    assert!(
        (len_m - expected_m).abs() / expected_m < 2e-3,
        "100-px 30m UTM diagonal geodesic length expected ~{expected_m} m, got {len_m} m"
    );
}

/// Covered ground areas of `polys` on a `w × h` planar grid whose grid coordinates equal pixel
/// coordinates, at `cell_area_m2` per full cell, checked to equal `expected_cov * cell_area_m2`.
fn covered_plane(
    polys: Vec<Polygon>,
    w: u32,
    h: u32,
    cell_area_m2: f64,
    expected_cov: &[f64],
) -> CoveredAreas {
    let grid = Grid::new(
        Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        w,
        h,
        GridKind::Planar,
    )
    .unwrap();
    let mask = PolygonMask::from_geometry(&ZoneGeometry::MultiPolygon(polys)).unwrap();
    let projected = mask.project(&grid);
    let cells = CellAreas::equal_area(&grid, cell_area_m2.sqrt()).unwrap();
    let covered = projected.integrate_area(&cells).unwrap();
    assert_eq!(covered.window(), grid.window());
    for (i, (&got, &c)) in covered.as_slice().iter().zip(expected_cov).enumerate() {
        assert!(
            got == c * cell_area_m2,
            "cell {i}: covered {got} vs {}",
            c * cell_area_m2
        );
    }
    covered
}

#[test]
fn radix_sort_and_unit_fast_path_match_general_weighted_stats() {
    // Verify order-preserving f32 <-> u32 bijection across negative, -0.0, +0.0, subnormals, positive.
    let specials = [
        -1e20f32, -10.5, -1.0, -1e-40, -0.0, 0.0, 1e-40, 1.0, 10.5, 1e20,
    ];
    let keys: Vec<u32> = specials.iter().map(|&v| f32_to_sortable_u32(v)).collect();
    for w in keys.windows(2) {
        assert!(w[0] <= w[1], "sortable u32 order broken: {keys:?}");
    }
    assert_eq!(f32_to_sortable_u32(-0.0), f32_to_sortable_u32(0.0));
    for (&orig, &k) in specials.iter().zip(&keys) {
        let rt = sortable_u32_to_f32(k);
        assert_eq!(rt, orig);
    }

    // Verify radix sort on 2500 elements (> 1024 threshold) for u32 and (u32, f64).
    let n = 2500usize;
    let pixels: Vec<f32> = (0..n)
        .map(|i| (((i * 7919 + 104729) % 2000) as f32 - 1000.0) * 0.013)
        .collect();

    let opts = StatsOptions::rio_tiler();
    let a900 = const_areas(900.0);
    // Unit-weight fast path (all c == 1.0, constant area) vs the general variable-area path
    // (the same 900 m² per cell supplied as precomputed covered areas).
    let unit = vec![1.0f64; n];
    let cov_unit = cov(n, 1, &unit);
    let covered_unit = covered_plane(
        vec![vec![rect(0.0, 0.0, 2500.0, 1.0)]],
        2500,
        1,
        900.0,
        &unit,
    );
    let st_unit = ws(&pixels, &cov_unit, poly_weights(&a900, None), &opts);
    let covered_weights = |covered| ZonalWeights::Polygon {
        areas: AreaWeights::Covered(covered),
        total_area_px: None,
    };
    let st_general = ws(&pixels, &cov_unit, covered_weights(&covered_unit), &opts);
    for k in [
        "min",
        "max",
        "mean",
        "count",
        "sum",
        "std",
        "median",
        "majority",
        "minority",
        "unique",
        "percentile_2",
        "percentile_98",
        "area",
    ] {
        let a = st_unit[k].as_f64().unwrap();
        let b = st_general[k].as_f64().unwrap();
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(1.0),
            "mismatch on {k}: {a} vs {b}"
        );
    }
    assert_eq!(st_unit["histogram"], st_general["histogram"]);

    // Fractional coverage (0.25 in the first cell, 0.75 in the last): coverage-weighted path vs
    // general area-weighted path.
    let mut frac = vec![1.0f64; n];
    frac[0] = 0.25;
    frac[n - 1] = 0.75;
    let cov_frac = cov(n, 1, &frac);
    let covered_frac = covered_plane(
        vec![vec![rect(0.75, 0.0, 2499.75, 1.0)]],
        2500,
        1,
        900.0,
        &frac,
    );
    let st_cov = ws(&pixels, &cov_frac, poly_weights(&a900, None), &opts);
    let st_cov_gen = ws(&pixels, &cov_frac, covered_weights(&covered_frac), &opts);
    for k in [
        "mean",
        "std",
        "median",
        "percentile_2",
        "percentile_98",
        "unique",
    ] {
        let a = st_cov[k].as_f64().unwrap();
        let b = st_cov_gen[k].as_f64().unwrap();
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(1.0),
            "cov mismatch on {k}: {a} vs {b}"
        );
    }
    assert_eq!(st_cov["histogram"], st_cov_gen["histogram"]);

    // Verify histogram upper edge pinning never drops max_v due to float rounding (Fix #5)
    let a1 = const_areas(1.0);
    let opts_h = StatsOptions {
        histogram: Some(HistogramSpec::Bins {
            count: 3,
            range: Some((0.3, 1.0)),
            dtype: None,
        }),
        weighting: Weighting::Coverage,
        ..StatsOptions::default()
    };
    let hist_total = |st: &BandStats| match &st.histogram {
        Some(Histogram::Numeric { counts, .. }) => counts.iter().sum::<f64>(),
        other => panic!("expected a numeric histogram, got {other:?}"),
    };
    let st_h1 = weighted_stats(
        &[0.3f32, 0.5, 1.0, 1.0],
        &cov(4, 1, &[1.0; 4]),
        poly_weights(&a1, None),
        &opts_h,
    )
    .unwrap();
    assert_eq!(
        hist_total(&st_h1),
        4.0,
        "max_v=1.0 dropped from histogram: {:?}",
        st_h1.histogram
    );

    let st_h2 = weighted_stats(
        &[-4.440528e-8_f32, 27.136889_f32],
        &cov(2, 1, &[1.0; 2]),
        poly_weights(&a1, None),
        &StatsOptions::default()
            .with_histogram(HistogramSpec::bins(10))
            .with_weighting(Weighting::Coverage),
    )
    .unwrap();
    assert_eq!(
        hist_total(&st_h2),
        2.0,
        "max_v dropped on 10 auto bins: {:?}",
        st_h2.histogram
    );
}

#[test]
fn exact_coverage_ignores_non_finite_projected_ring_vertices_without_scanline_bleed() {
    // A 4x4 square [2..6, 2..6] with an injected (NaN, NaN) vertex (simulating a pole/out-of-domain vertex)
    let ring = vec![
        [2.0, 2.0],
        [f64::NAN, f64::NAN],
        [6.0, 2.0],
        [6.0, 6.0],
        [2.0, 6.0],
    ];
    assert!((ring_area_px(&ring) - 16.0).abs() < 1e-12);
    let cov = raster(&[vec![ring]], &[], &[], Window::new(0, 0, 10, 10));
    let sum = cov.sum();
    assert!(
        (sum - 16.0).abs() < 1e-9,
        "expected exact 16.0 coverage without bleed, got {sum}"
    );
    // Pixels to the right of col 6 must remain 0.0 (no unmatched run_delta bleed)
    assert_eq!(cov.at(8, 3), 0.0);
}

#[test]
fn multipoint_on_window_edges_is_not_dropped() {
    // MultiPoint whose extrema sit directly on the window corners (0, 10), (5, 5), (10, 0),
    // plus one strictly outside point (10.5, 5.0) that must still be excluded.
    let pts = [[0.0, 10.0], [5.0, 5.0], [10.0, 0.0], [10.5, 5.0]];
    let cov = raster(&[], &[], &pts, Window::new(0, 0, 10, 10));
    assert_eq!(cov.sum(), 3.0);
    assert_eq!(cov.at(0, 9), 1.0); // (0, 10) -> bottom-left cell (0, 9)
    assert_eq!(cov.at(5, 5), 1.0); // (5, 5) -> center cell (5, 5)
    assert_eq!(cov.at(9, 0), 1.0); // (10, 0) -> top-right cell (9, 0)
}

#[test]
fn weighted_reducers_all_nan_zero_weight_single_pixel_and_f64_precision() {
    let opts = StatsOptions::default().with_percentiles([0.0, 25.0, 50.0, 75.0, 100.0]);
    let a100 = const_areas(100.0);

    // 1. All-NaN pixels across Polygon and Line geometry kinds.
    let nan_px = [f32::NAN; 4];
    let full_cov = cov(2, 2, &[1.0; 4]);
    let poly_nan = ws(&nan_px, &full_cov, poly_weights(&a100, Some(4.0)), &opts);
    assert!(poly_nan["min"].is_null());
    assert!(poly_nan["mean"].is_null());
    assert_eq!(poly_nan["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(poly_nan["masked_pixels"].as_f64().unwrap(), 4.0);
    assert_eq!(poly_nan["area"].as_f64().unwrap(), 0.0);

    let line_nan = ws(
        &nan_px,
        &full_cov,
        ZonalWeights::Line {
            length_m: &[10.0; 4],
        },
        &opts,
    );
    assert!(line_nan["area"].is_null());
    assert_eq!(line_nan["length"].as_f64().unwrap(), 0.0);

    // 2. All-zero coverage weights -> empty stats even with finite pixels.
    let zero_cov = ws(
        &[10.0f32, 20.0, 30.0, 40.0],
        &cov(2, 2, &[0.0; 4]),
        poly_weights(&a100, None),
        &opts,
    );
    assert!(zero_cov["min"].is_null());
    assert_eq!(zero_cov["count"].as_f64().unwrap(), 0.0);
    assert_eq!(zero_cov["valid_pixels"].as_f64().unwrap(), 0.0);

    // 3. Single-pixel f64 raster with fractional coverage.
    let a400 = const_areas(400.0);
    let single_f64 = ws(
        &[1_000_000_000_001.0f64],
        &cov(1, 1, &[0.25]),
        poly_weights(&a400, Some(0.25)),
        &opts,
    );
    assert_eq!(single_f64["min"].as_f64().unwrap(), 1_000_000_000_001.0);
    assert_eq!(single_f64["mean"].as_f64().unwrap(), 1_000_000_000_001.0);
    assert_eq!(single_f64["std"].as_f64().unwrap(), 0.0);
    assert_eq!(single_f64["count"].as_f64().unwrap(), 0.25);
    assert_eq!(single_f64["area"].as_f64().unwrap(), 100.0);
    assert_eq!(single_f64["valid_percent"].as_f64().unwrap(), 100.0);

    // 4. f64 categorical stats with category_areas preserves >24-bit integer keys.
    let cat_opts =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    let cat_f64 = ws(
        &[1_000_000_000_001.0, 1_000_000_000_003.0],
        &cov(2, 1, &[0.5, 1.0]),
        poly_weights(&a100, Some(1.5)),
        &cat_opts,
    );
    assert_eq!(
        cat_f64["categories"]["1000000000001"].as_f64().unwrap(),
        0.5
    );
    assert_eq!(
        cat_f64["categories"]["1000000000003"].as_f64().unwrap(),
        1.0
    );
    assert_eq!(
        cat_f64["category_areas"]["1000000000001"].as_f64().unwrap(),
        50.0
    );
    assert_eq!(
        cat_f64["category_areas"]["1000000000003"].as_f64().unwrap(),
        100.0
    );
    assert_eq!(cat_f64["majority"].as_f64().unwrap(), 1_000_000_000_003.0);
    assert_eq!(cat_f64["minority"].as_f64().unwrap(), 1_000_000_000_001.0);
}

#[test]
fn streaming_zonal_acc_and_valid_percent_snapping_edge_cases() {
    // 1. Empty / all-NaN StreamingZonalAcc
    let push_nan = |acc: &mut StreamingZonalAcc| {
        acc.push(
            f64::NAN,
            CellWeight::new(1.0, 1.0).with_area_m2(100.0),
            true,
        )
        .unwrap();
        acc.push_masked(1, 1);
    };
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    push_nan(&mut acc);
    let empty = stats_json(&acc.finish(Some(2.0)));
    assert!(empty["min"].is_null());
    assert_eq!(empty["valid_pixels"], 0);
    assert_eq!(empty["masked_pixels"].as_f64().unwrap(), 2.0);
    assert_eq!(empty["area"].as_f64().unwrap(), 0.0);

    let mut acc_pt = StreamingZonalAcc::new(GeomKind::Point);
    push_nan(&mut acc_pt);
    assert_eq!(acc_pt.kind(), GeomKind::Point);
    assert!(stats_json(&acc_pt.finish(None))["area"].is_null());

    // 2. reset() clears state; weighted mean & std match exact weighted formula.
    acc.reset();
    assert_eq!(acc.kind(), GeomKind::Polygon);
    acc.push(10.0, CellWeight::new(0.25, 0.25).with_area_m2(25.0), true)
        .unwrap();
    acc.push(30.0, CellWeight::new(0.75, 0.75).with_area_m2(75.0), true)
        .unwrap();
    let res = stats_json(&acc.finish(Some(1.0)));
    // mean = 0.25*10 + 0.75*30 = 25.0; var = 0.25*(15^2) + 0.75*(5^2) = 75.0; std = sqrt(75)
    assert!((res["mean"].as_f64().unwrap() - 25.0).abs() < 1e-12);
    assert!((res["std"].as_f64().unwrap() - 75.0f64.sqrt()).abs() < 1e-12);
    assert_eq!(res["min"].as_f64().unwrap(), 10.0);
    assert_eq!(res["max"].as_f64().unwrap(), 30.0);
    assert_eq!(res["area"].as_f64().unwrap(), 100.0);
    assert_eq!(res["valid_percent"].as_f64().unwrap(), 100.0);

    // 3. Sub-pixel fallback when all pixels have in_pixel_set = false.
    acc.reset();
    acc.push(7.0, CellWeight::new(1e-8, 1e-8).with_area_m2(1e-6), false)
        .unwrap();
    let tiny_stats = acc.finish(None);
    assert!(tiny_stats.residual_pixel_set);
    let tiny = stats_json(&tiny_stats);
    assert_eq!(tiny["min"].as_f64().unwrap(), 7.0);
    assert_eq!(tiny["valid_pixels"].as_f64().unwrap(), 1.0);

    // 4. weighted_valid_percent_and_masked drift-snapping vs partial coverage vs None total_area.
    assert_eq!(
        weighted_valid_percent_and_masked(9.999_999, 10, 0, Some(10.0)),
        (100.0, 0.0)
    );
    let (vp, mp) = weighted_valid_percent_and_masked(5.0, 5, 5, Some(10.0));
    assert!((vp - 50.0).abs() < 1e-12 && (mp - 5.0).abs() < 1e-12);
    assert_eq!(
        weighted_valid_percent_and_masked(0.0, 0, 0, None),
        (0.0, 0.0)
    );
    assert_eq!(
        weighted_valid_percent_and_masked(3.0, 3, 1, None),
        (75.0, 1.0)
    );
}

#[test]
fn nonfinite_line_cell_edge_propagates_error() {
    let line = vec![[0.0, 0.5], [2.0, 0.5]];
    let err = rasterize_line_geodesic_lengths_m_with(&[line], 0, 0, 2, 1, usize::MAX, |px, py| {
        if (px - 1.0).abs() < 1e-9 {
            (f64::NAN, f64::NAN)
        } else {
            (px * 0.01, py * 0.01)
        }
    })
    .expect_err("non-finite cell-edge coordinate must propagate an error");
    assert!(
        matches!(err, Error::InvalidGeometry(_)),
        "expected InvalidGeometry, got {err:?}"
    );
}

#[test]
fn line_plus_disjoint_point_geometry_collection_gives_point_zero_length_weight() {
    // 4x1 grid in EPSG:4326 ([0..4] x [0..1]).
    // Line crosses cells 0 and 1 (value = 10.0), disjoint Point sits in cell 3 (value = 9999.0).
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::LineString(vec![[0.0, 0.5], [2.0, 0.5]]),
        ZoneGeometry::Point([3.5, 0.5]),
    ]);
    let pm = PolygonMask::from_geometry(&gc).unwrap();
    let pixels = [10.0_f32, 10.0, 50.0, 9999.0];
    let opts = StatsOptions::default()
        .with_weighting(Weighting::Area)
        .with_percentiles([0.0, 50.0, 100.0]);
    let grid = Grid::from_bbox([0.0, 0.0, 4.0, 1.0], 4, 1, GridKind::Geographic).unwrap();
    let out = zonal_stats(&grid, &pm, &[&pixels], &opts).unwrap();
    let b1 = stats_json(&out[0]);
    assert!(
        (b1["mean"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must have 0.0 length weight, got mean={}",
        b1["mean"]
    );
    assert!(
        b1["std"].as_f64().unwrap().abs() < 1e-9,
        "disjoint point must not affect length-weighted std, got std={}",
        b1["std"]
    );
    assert!(
        (b1["median"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must not affect length-weighted median, got median={}",
        b1["median"]
    );
    assert!(
        (b1["percentile_100"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must not affect length-weighted p100, got p100={}",
        b1["percentile_100"]
    );
}

#[test]
fn weighted_stats_f32_and_f64_samples_agree_and_line_weights_by_length() {
    let c = cov(2, 1, &[0.5_f64, 1.0]);
    let a100 = const_areas(100.0);
    let opts = StatsOptions::default();
    assert_eq!(
        weighted_stats(&[10.0_f32, 20.0], &c, poly_weights(&a100, Some(1.5)), &opts).unwrap(),
        weighted_stats(&[10.0_f64, 20.0], &c, poly_weights(&a100, Some(1.5)), &opts).unwrap(),
    );

    let line_len_m = [25.0_f64, 75.0];
    let line_stats = weighted_stats(
        &[10.0_f64, 50.0],
        &cov(2, 1, &[1.0, 1.0]),
        ZonalWeights::Line {
            length_m: &line_len_m,
        },
        &opts,
    )
    .unwrap();
    assert!((line_stats.mean.unwrap() - 40.0).abs() < 1e-9);
    assert_eq!(line_stats.measure, GeomMeasure::Line { length_m: 100.0 });
}

#[test]
fn weighted_stats_rejects_mismatched_inputs() {
    let c = cov(2, 1, &[1.0, 1.0]);
    let opts = StatsOptions::default();
    let a1 = const_areas(1.0);
    assert!(matches!(
        weighted_stats(&[1.0_f32], &c, poly_weights(&a1, None), &opts),
        Err(Error::LengthMismatch {
            what: "pixels",
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        weighted_stats(
            &[1.0_f32, 2.0],
            &c,
            ZonalWeights::Line { length_m: &[1.0] },
            &opts
        ),
        Err(Error::LengthMismatch {
            what: "line lengths",
            ..
        })
    ));
    let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Geographic).unwrap();
    let windowed = CellAreas::geographic(&grid, Window::new(0, 0, 4, 1));
    assert!(matches!(
        weighted_stats(&[1.0_f32, 2.0], &c, poly_weights(&windowed, None), &opts),
        Err(Error::WindowMismatch {
            what: "cell areas",
            ..
        })
    ));
    let bad_edges = StatsOptions::default().with_histogram(HistogramSpec::Edges(vec![1.0]));
    assert!(matches!(
        weighted_stats(&[1.0_f32, 2.0], &c, poly_weights(&a1, None), &bad_edges),
        Err(Error::InvalidInput(_))
    ));
    let mask =
        PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)])).unwrap();
    assert!(matches!(
        zonal_stats(&grid, &mask, &[&[1.0_f32; 15]], &opts),
        Err(Error::LengthMismatch {
            what: "band",
            expected: 16,
            actual: 15
        })
    ));
}

#[test]
fn exact_grid_line_stats_propagates_geodesic_measurement_error() {
    // The grid is invertible, but the second endpoint has an invalid geodetic latitude.
    let line = ZoneGeometry::LineString(vec![[1.0, 0.0], [1.0, 1e305]]);
    let pm = PolygonMask::from_geometry(&line).unwrap();
    let data = vec![10.0_f32; 4];
    let grid = Grid::from_bbox([0.0, 0.0, 2.0, 1e305], 2, 2, GridKind::Geographic).unwrap();
    let err = zonal_stats(&grid, &pm, &[&data], &StatsOptions::default()).unwrap_err();
    assert!(
        matches!(err, Error::InvalidGeometry(_)),
        "expected InvalidGeometry error, got {err:?}"
    );
}

#[test]
fn streaming_zonal_acc_is_order_independent_at_large_offset() {
    let a = (1u64 << 53) as f64;
    for order in [[a, a + 2.0], [a + 2.0, a]] {
        let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
        for v in order {
            acc.push(v, CellWeight::new(1.0, 1.0).with_area_m2(1.0), true)
                .unwrap();
        }
        let stats = acc.finish(None);
        assert_eq!(stats.mean, Some(a + 1.0));
        assert_eq!(stats.std, Some(1.0));
    }
}

#[test]
fn moment_scales_are_rounded_up_powers_of_two_with_exact_reciprocals() {
    // `push_weighted_moment` multiplies by `1 / scale` instead of dividing by `scale`: the same
    // single rounding only while the reciprocal is exact, as it is for every scale here.
    for exp in 1..=2046u64 {
        let scale = f64::from_bits(exp << 52);
        let above = f64::from_bits((exp + 1).min(2046) << 52);
        assert_eq!(normal_pow2_scale(-scale), scale);
        assert_eq!(normal_pow2_scale(scale.next_up()), above);
        assert_eq!(
            normal_pow2_scale(scale.next_down()),
            scale.max(f64::MIN_POSITIVE)
        );
        // 2^-1023 (for 2^1023) is subnormal but still exact.
        let inv = crate::coverage::ldexp_f64(1.0, 1023 - exp as i32);
        assert_eq!(1.0 / scale, inv);
        assert_eq!(pow2_inverse(scale), inv);
    }
    for tiny in [0.0, -0.0, f64::from_bits(1), f64::MIN_POSITIVE.next_down()] {
        assert_eq!(normal_pow2_scale(tiny), f64::MIN_POSITIVE);
    }
    for huge in [f64::MAX, f64::INFINITY, -f64::INFINITY] {
        assert_eq!(normal_pow2_scale(huge), 2f64.powi(1023));
    }
}

#[test]
fn streaming_sum_is_exact_in_any_push_or_merge_order() {
    // Naive f64 accumulation loses the 0.5 to cancellation in most orders; the batch reducer
    // (`zonal_stats_band`) sums exactly, so streaming must too for the two to agree. The
    // full-coverage `1.0` cannot join `1e16` in an exact f64 sum, in a push or in a merge.
    let cells = [
        (1e16, 1.0),
        (1.0, 0.5),
        (-1e16, 1.0),
        (3.0, 0.25),
        (1.0, 1.0),
    ];
    let push = |acc: &mut StreamingZonalAcc, (v, cov): (f64, f64)| {
        acc.push(v, CellWeight::new(cov, cov).with_area_m2(cov), true)
            .unwrap();
    };
    let orders = [
        [0, 1, 2, 3, 4],
        [2, 1, 0, 3, 4],
        [1, 3, 0, 2, 4],
        [0, 4, 2, 3, 1],
        [4, 0, 3, 2, 1],
    ];
    for order in orders {
        let mut whole = StreamingZonalAcc::new(GeomKind::Polygon);
        for &i in &order {
            push(&mut whole, cells[i]);
        }
        let sum = whole.finish(None).sum;
        assert_eq!(sum.to_bits(), 2.25f64.to_bits(), "order {order:?}");
        for split in 1..order.len() {
            let (mut left, mut right) = (
                StreamingZonalAcc::new(GeomKind::Polygon),
                StreamingZonalAcc::new(GeomKind::Polygon),
            );
            for &i in &order[..split] {
                push(&mut left, cells[i]);
            }
            for &i in &order[split..] {
                push(&mut right, cells[i]);
            }
            left.merge(&right).unwrap();
            assert_eq!(
                left.finish(None).sum.to_bits(),
                sum.to_bits(),
                "split {split}"
            );
        }
    }
}

#[test]
fn streaming_zonal_acc_non_finite_inputs_do_not_poison_state() {
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    let all = |cov, weight, area_m2, length_m| CellWeight {
        cov,
        weight,
        area_m2,
        length_m,
    };
    acc.push(1.0, all(1.0, 1.0, 1.0, 1.0), true).unwrap();
    // Every invalid weight is rejected without recording anything.
    for (w, what) in [
        (all(1.0, f64::INFINITY, 1.0, 1.0), "weight"),
        (all(1.0, f64::NAN, 1.0, 1.0), "weight"),
        (all(f64::INFINITY, 1.0, f64::NAN, -2.0), "coverage"),
        (all(-1.0, -1.0, f64::INFINITY, f64::INFINITY), "coverage"),
        (all(1.0, 1.0, f64::NAN, 1.0), "area"),
        (all(1.0, 1.0, 1.0, -2.0), "length"),
    ] {
        let err = acc.push(3.0, w, true).unwrap_err();
        assert!(
            matches!(err, Error::InvalidMeasure { what: got, .. } if got == what),
            "{w:?}: {err:?}"
        );
    }
    let stats = acc.finish(None);
    assert_eq!(stats.mean, Some(1.0));
    assert_eq!(stats.valid_pixels.as_f64(), 1.0);

    acc.push(3.0, all(1.0, 1.0, 1.0, 1.0), true).unwrap();
    let stats = acc.finish(None);
    let json = stats_json(&stats);
    for k in ["mean", "std", "sum", "count", "area"] {
        assert!(json[k].as_f64().is_some_and(f64::is_finite), "{k}: {json}");
    }
    assert_eq!(stats.mean, Some(2.0));
}

#[test]
fn weighted_stats_honors_empty_percentiles() {
    let opts = StatsOptions::default().with_percentiles([]);
    let c = cov(3, 1, &[1.0, 1.0, 1.0]);
    let st = weighted_stats(&[1.0_f32, 2.0, 3.0], &c, ZonalWeights::Point, &opts).unwrap();
    assert!(st.percentiles.is_empty(), "{:?}", st.percentiles);
}

#[test]
fn streaming_count_matches_weighted_stats_just_above_an_integer() {
    let sliver = 2_f64.powi(-20);
    // Keep both cells above PIXEL_SET_EPS to isolate rounding of the total.
    let fractions = [0.5, 0.5 + sliver];
    let values = [1.0, 2.0];
    let batch = weighted_stats(
        &values,
        &cov(2, 1, &fractions),
        poly_weights(&const_areas(1.0), None),
        &StatsOptions::default(),
    )
    .unwrap();
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    for (value, c) in values.into_iter().zip(fractions) {
        acc.push_coverage(value, CellWeight::new(c, c)).unwrap();
    }
    assert_eq!(batch.count, StatCount::Float(1.0 + sliver));
    assert_eq!(acc.finish(None).count, batch.count);
}

#[test]
fn streaming_zonal_acc_push_coverage_and_push_slice_fast_path() {
    let w1 = ValidCellWeight::new(CellWeight::new(0.25, 0.25).with_area_m2(25.0)).unwrap();
    let w2 = ValidCellWeight::new(CellWeight::new(0.75, 0.75).with_area_m2(75.0)).unwrap();
    let w_zero = ValidCellWeight::new(CellWeight::new(0.0, 0.0)).unwrap();

    let mut via_cov = StreamingZonalAcc::new(GeomKind::Polygon);
    via_cov.push_coverage(10.0, w1.get()).unwrap();
    via_cov.push_coverage(30.0, w2.get()).unwrap();

    let mut via_slice = StreamingZonalAcc::new(GeomKind::Polygon);
    via_slice
        .push_slice(&[10.0_f32, 999.0, 30.0], &[w1, w_zero, w2])
        .unwrap();

    assert_eq!(via_cov.finish(Some(1.0)), via_slice.finish(Some(1.0)));
    assert!(matches!(
        via_slice.push_slice(&[1.0_f32], &[w1, w2]),
        Err(Error::LengthMismatch {
            what: "weights",
            expected: 1,
            actual: 2
        })
    ));
}

#[test]
fn zonal_stats_restricts_work_to_projected_window_and_short_circuits_off_grid() {
    use std::cell::Cell;

    // 1000 x 1000 grid over [0..10, 0..10] deg (0.01 deg/px).
    let (w, h) = (1000usize, 1000usize);
    let grid =
        Grid::from_bbox([0.0, 0.0, 10.0, 10.0], w as u32, h as u32, GridKind::Planar).unwrap();
    let band_u8: Vec<u8> = (0..w * h).map(|i| ((i % 251) + 1) as u8).collect();
    let band_f32: Vec<f32> = band_u8.iter().map(|&v| f32::from(v)).collect();

    // Small 4x4-pixel polygon near the middle of the 1000x1000 grid: [5.00..5.04, 5.00..5.04].
    let small_poly = ZoneGeometry::Polygon(vec![vec![
        [5.00, 5.00],
        [5.04, 5.00],
        [5.04, 5.04],
        [5.00, 5.04],
    ]]);
    let mask = PolygonMask::from_geometry(&small_poly).unwrap();

    let calls = Cell::new(0usize);
    let lonlat_to_grid = |x: f64, y: f64| Some((x, y));
    let grid_to_lonlat = |x: f64, y: f64| {
        calls.set(calls.get() + 1);
        (x, y)
    };
    let crs = CrsMapping {
        lonlat_to_grid: &lonlat_to_grid,
        grid_to_lonlat: &grid_to_lonlat,
    };

    let opts = StatsOptions::default();
    let stats_f32 = zonal_stats_band_with(&grid, &mask, &band_f32, &opts, Some(crs)).unwrap();
    let poly_calls = calls.get();
    // 4x4 window has (4+1)*(4+1) = 25 lattice nodes (plus any fractional boundary points);
    // full-grid evaluation would call grid_to_lonlat > 1,000,000 times.
    assert!(
        poly_calls > 0 && poly_calls < 200,
        "expected grid_to_lonlat calls bounded by projected.window(), got {poly_calls}"
    );
    assert_eq!(stats_f32.count.as_f64(), 16.0);

    // Independently verify exact sample values at the nonzero-offset window (rows 496..500, cols 500..504).
    // Grid origin is top-left (x=0..10 -> col=0..1000, y=10..0 -> row=0..1000), so y in [5.00, 5.04]
    // maps to rows [496, 500) and x in [5.00, 5.04] maps to cols [500, 504).
    let mut expected_vals = Vec::with_capacity(16);
    for row in 496..500 {
        for col in 500..504 {
            expected_vals.push(f64::from(band_u8[row * w + col]));
        }
    }
    let expected_sum: f64 = expected_vals.iter().sum();
    let expected_min = expected_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let expected_max = expected_vals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((stats_f32.sum - expected_sum).abs() < 1e-6);
    assert_eq!(stats_f32.min.unwrap().as_f64(), expected_min);
    assert_eq!(stats_f32.max.unwrap().as_f64(), expected_max);

    let cov_opts = StatsOptions {
        weighting: Weighting::Coverage,
        ..StatsOptions::default()
    };
    let stats_cov = zonal_stats_band_with(&grid, &mask, &band_f32, &cov_opts, Some(crs)).unwrap();
    assert!((stats_cov.mean.unwrap() - expected_sum / 16.0).abs() < 1e-6);

    // Typed BandData path must agree exactly on the sub-window.
    let stats_u8 = zonal_stats_typed_with(
        &grid,
        &mask,
        &[BandData::U8 {
            data: std::borrow::Cow::Borrowed(&band_u8),
            nodata: None,
        }],
        &opts,
        Some(crs),
    )
    .unwrap();
    assert_eq!(stats_u8[0], stats_f32);

    // Off-grid polygon: projected.window() is None -> zero grid_to_lonlat calls, empty stats
    // with off-grid masked_pixels preserved.
    let off_grid = ZoneGeometry::Polygon(vec![vec![
        [20.0, 20.0],
        [20.02, 20.0],
        [20.02, 20.02],
        [20.0, 20.02],
    ]]);
    let off_mask = PolygonMask::from_geometry(&off_grid).unwrap();
    calls.set(0);
    let off_stats = zonal_stats_band_with(&grid, &off_mask, &band_f32, &opts, Some(crs)).unwrap();
    assert_eq!(calls.get(), 0, "off-grid mask must not call grid_to_lonlat");
    assert!(off_stats.mean.is_none());
    assert_eq!(off_stats.count.as_f64(), 0.0);
    assert!((off_stats.masked_pixels.as_f64() - 4.0).abs() < 1e-6);
}

#[test]
fn zonal_stats_preserves_points_on_right_and_bottom_grid_boundaries() {
    // 10x10 planar grid over [0..10, 0..10]; pixel (col, row) has unique value row * 10 + col.
    let grid = Grid::from_bbox([0.0, 0.0, 10.0, 10.0], 10, 10, GridKind::Planar).unwrap();
    let band: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let opts = StatsOptions::default();

    // Right edge: x = 10.0, y = 5.5 -> col = 9 (clamped from 10), row = 4 -> value 49.
    let right_mask = PolygonMask::from_geometry(&ZoneGeometry::Point([10.0, 5.5])).unwrap();
    let right_stats = zonal_stats_band(&grid, &right_mask, &band, &opts).unwrap();
    assert_eq!(right_stats.count.as_f64(), 1.0);
    assert_eq!(right_stats.mean, Some(49.0));

    // Bottom edge: x = 5.5, y = 0.0 -> col = 5, row = 9 (clamped from 10) -> value 95.
    let bottom_mask = PolygonMask::from_geometry(&ZoneGeometry::Point([5.5, 0.0])).unwrap();
    let bottom_stats = zonal_stats_band(&grid, &bottom_mask, &band, &opts).unwrap();
    assert_eq!(bottom_stats.count.as_f64(), 1.0);
    assert_eq!(bottom_stats.mean, Some(95.0));

    // Bottom-right corner: x = 10.0, y = 0.0 -> col = 9, row = 9 -> value 99.
    let corner_mask = PolygonMask::from_geometry(&ZoneGeometry::Point([10.0, 0.0])).unwrap();
    let corner_stats = zonal_stats_band(&grid, &corner_mask, &band, &opts).unwrap();
    assert_eq!(corner_stats.count.as_f64(), 1.0);
    assert_eq!(corner_stats.mean, Some(99.0));

    // MultiPoint combining interior + right/bottom boundary points.
    let multi_mask = PolygonMask::from_geometry(&ZoneGeometry::MultiPoint(vec![
        [1.5, 8.5],  // col=1, row=1 -> 11
        [10.0, 5.5], // col=9, row=4 -> 49
        [10.0, 0.0], // col=9, row=9 -> 99
    ]))
    .unwrap();
    let multi_stats = zonal_stats_band(&grid, &multi_mask, &band, &opts).unwrap();
    assert_eq!(multi_stats.count.as_f64(), 3.0);
    assert!((multi_stats.sum - (11.0 + 49.0 + 99.0)).abs() < 1e-6);
}

#[test]
fn streaming_zonal_acc_extreme_weight_ratios_and_permutations() {
    // Two-point cases where exact weighted std = 1.0 under extreme weight ratios.
    let cases = [
        (0.0, 1e-20, 1e10, 1.0),
        (0.0, 1e-100, 1e50, 1.0),
        (0.0, 1e-300, 1e150, 1.0),
        (1e6, 1e-20, 1e6 + 1e10, 1.0),
    ];
    for &(v0, w0, v1, w1) in &cases {
        for order in [[(v0, w0), (v1, w1)], [(v1, w1), (v0, w0)]] {
            let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
            for (v, w) in order {
                acc.push(v, CellWeight::new(1.0, w), true).unwrap();
            }
            let stats = acc.finish(None);
            let std = stats.std.expect("expected finite std");
            assert!(
                (std - 1.0).abs() < 1e-6,
                "order {order:?}: expected std ~1.0, got {std:e}"
            );
        }
    }

    // Three-point permutations with a tiny-weight outlier and a zero-weight cell:
    // (0, w=1), (1, w=1), (1e10, w=1e-20), (9e9, w=0).
    // Exact variance = (1*0.25 + 1*0.25 + 1e-20*1e20) / 2 = 0.75 => std = sqrt(0.75).
    let expected_std = 0.75_f64.sqrt();
    let items = [(0.0, 1.0), (1.0, 1.0), (1e10, 1e-20), (9e9, 0.0)];
    let perms = [
        [0, 1, 2, 3],
        [2, 0, 1, 3],
        [3, 2, 1, 0],
        [1, 3, 2, 0],
        [0, 2, 3, 1],
    ];
    for perm in perms {
        let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
        for idx in perm {
            let (v, w) = items[idx];
            acc.push(v, CellWeight::new(1.0, w), true).unwrap();
        }
        let stats = acc.finish(None);
        let std = stats.std.expect("expected finite std");
        assert!(
            (std - expected_std).abs() < 1e-6,
            "perm {perm:?}: expected std ~{expected_std}, got {std}"
        );
    }
}

#[test]
fn zonal_weights_line_validates_finite_non_negative_lengths() {
    let pixels = [10.0_f64, 20.0];
    let c = cov(2, 1, &[1.0, 1.0]);
    let opts = StatsOptions::default();

    for bad in [-5.0, -1e-300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let lengths = [1.0, bad];
        let err = weighted_stats(
            &pixels,
            &c,
            ZonalWeights::Line { length_m: &lengths },
            &opts,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidMeasure { what: "length", .. }),
            "weighted_stats must reject length {bad:?} with InvalidMeasure, got {err:?}"
        );

        let band = BandData::F64(std::borrow::Cow::Borrowed(&pixels));
        let err_band =
            weighted_stats_typed(&band, &c, ZonalWeights::Line { length_m: &lengths }, &opts)
                .unwrap_err();
        assert!(
            matches!(err_band, Error::InvalidMeasure { what: "length", .. }),
            "weighted_stats_typed must reject length {bad:?} with InvalidMeasure, got {err_band:?}"
        );
    }

    // Zero and negative zero lengths are valid (non-negative and finite).
    let zero_lengths = [0.0, -0.0];
    let ok = weighted_stats(
        &pixels,
        &c,
        ZonalWeights::Line {
            length_m: &zero_lengths,
        },
        &opts,
    )
    .unwrap();
    assert!(ok.mean.is_none());
    assert!(ok.std.is_none());
}

#[test]
fn weighted_percentile_endpoints_hold_under_extreme_ratios_and_zero_weights() {
    let opts = StatsOptions::new().with_percentiles(vec![-5.0, 0.0, 50.0, 100.0, 105.0]);

    // Extreme ratio at high end: p100 must return exact max (100.0), p0 exact min (0.0).
    let c2 = cov(2, 1, &[1.0, 1.0]);
    for (vals, lens) in [
        ([0.0_f64, 100.0], [1.0, 1e-20]),
        ([100.0_f64, 0.0], [1e-20, 1.0]),
        ([0.0_f64, 100.0], [1e-20, 1.0]),
        ([0.0_f64, 100.0], [1e308, 1e308]),
    ] {
        let st = weighted_stats(&vals, &c2, ZonalWeights::Line { length_m: &lens }, &opts).unwrap();
        let p = |idx: usize| st.percentiles[idx].1.expect("expected percentile").as_f64();
        assert_eq!(p(0), 0.0, "p(-5) for {vals:?}/{lens:?}");
        assert_eq!(p(1), 0.0, "p(0) for {vals:?}/{lens:?}");
        assert_eq!(p(3), 100.0, "p(100) for {vals:?}/{lens:?}");
        assert_eq!(p(4), 100.0, "p(105) for {vals:?}/{lens:?}");
    }

    // Zero-weight outliers outside the positive-weight range must be excluded from p0 and p100.
    let c4 = cov(4, 1, &[1.0, 1.0, 1.0, 1.0]);
    let st = weighted_stats(
        &[-999.0_f64, 10.0, 50.0, 999.0],
        &c4,
        ZonalWeights::Line {
            length_m: &[0.0, 1.0, 1e-20, 0.0],
        },
        &opts,
    )
    .unwrap();
    assert_eq!(st.percentiles[1].1.unwrap().as_f64(), 10.0);
    assert_eq!(st.percentiles[3].1.unwrap().as_f64(), 50.0);
}

#[test]
fn weighted_stats_fractional_coverage_and_extreme_weights_preserve_median_and_p50() {
    let opts = StatsOptions::new()
        .with_weighting(Weighting::Coverage)
        .with_percentiles([50.0]);
    let area_opts = StatsOptions::new()
        .with_weighting(Weighting::Area)
        .with_percentiles([50.0]);

    // 1. Issue #120 minimal reproducer: values [0, 1, 0, 1], weights [0.2, 0.2, 0.1, 0.1].
    let c4 = cov(4, 1, &[0.2, 0.2, 0.1, 0.1]);
    let a4 = CellAreas::equal_area(
        &Grid::from_bbox([0.0, 0.0, 4.0, 1.0], 4, 1, GridKind::Planar).unwrap(),
        1.0,
    )
    .unwrap();
    let st = weighted_stats(
        &[0.0_f64, 1.0, 0.0, 1.0],
        &c4,
        poly_weights(&a4, None),
        &opts,
    )
    .unwrap();
    assert_eq!(st.median, Some(StatScalar::F64(0.5)));
    assert_eq!(st.percentiles[0].1, Some(StatScalar::F64(0.5)));

    // 2. Issue #120 end-to-end raster reproducer: 6 alternating [0, 1] pixels each covered by 0.1.
    let grid6 = Grid::from_bbox([0.0, 0.0, 6.0, 1.0], 6, 1, GridKind::Planar).unwrap();
    let mask6 = PolygonMask::from_polygons(vec![vec![vec![
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 0.1],
        [0.0, 0.1],
        [0.0, 0.0],
    ]]])
    .unwrap();
    let band6 = [0.0_f64, 1.0, 0.0, 1.0, 0.0, 1.0];
    let st6 = &zonal_stats(&grid6, &mask6, &[&band6[..]], &opts).unwrap()[0];
    assert_eq!(st6.median, Some(StatScalar::F64(0.5)));
    assert_eq!(st6.percentiles[0].1, Some(StatScalar::F64(0.5)));

    // 3. Seeded randomized balanced fractional coverage cases (200 trials):
    // duplicating arbitrary fractional weights between 0 and 1 in shuffled order must always give 0.5.
    let mut state: u64 = 0xEC20_2601;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };
    for trial in 0..200 {
        let half = 2 + (next_u64() as usize % 12);
        let mut ws = Vec::with_capacity(half);
        for _ in 0..half {
            // Decimal tenths / hundredths / arbitrary fractions in (0.01, 1.0)
            let denom = match next_u64() % 3 {
                0 => 10.0,
                1 => 100.0,
                _ => 1000.0,
            };
            let w = ((next_u64() % (denom as u64 - 1)) + 1) as f64 / denom;
            ws.push(w);
        }
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(2 * half);
        for &w in &ws {
            pairs.push((0.0, w));
            pairs.push((1.0, w));
        }
        // Deterministic Fisher-Yates shuffle
        for i in (1..pairs.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            pairs.swap(i, j);
        }
        let vals: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let covs: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let c = cov(vals.len(), 1, &covs);
        let g = Grid::from_bbox(
            [0.0, 0.0, vals.len() as f64, 1.0],
            vals.len() as u32,
            1,
            GridKind::Planar,
        )
        .unwrap();
        let a = CellAreas::equal_area(&g, 1.0).unwrap();
        let st_t = weighted_stats(&vals, &c, poly_weights(&a, None), &opts).unwrap();
        assert_eq!(
            st_t.median,
            Some(StatScalar::F64(0.5)),
            "trial {trial} broke median: covs={covs:?}"
        );
        assert_eq!(
            st_t.percentiles[0].1,
            Some(StatScalar::F64(0.5)),
            "trial {trial} broke p50: covs={covs:?}"
        );
    }

    // 4. Extreme integer-weight cases must not produce false median ties when a small weight breaks symmetry.
    let c3 = cov(3, 1, &[1.0, 1.0, 1.0]);
    let st_int = weighted_stats(
        &[0.0_f64, 1.0, 2.0],
        &c3,
        ZonalWeights::Line {
            length_m: &[1e16, 1.0, 1e16],
        },
        &area_opts,
    )
    .unwrap();
    assert_eq!(st_int.median, Some(StatScalar::F64(1.0)));
    assert_eq!(st_int.percentiles[0].1, Some(StatScalar::F64(1.0)));

    let c2 = cov(2, 1, &[1.0, 1.0]);
    let st_asym = weighted_stats(
        &[0.0_f64, 1.0],
        &c2,
        ZonalWeights::Line {
            length_m: &[1e16, 1e16 + 2.0],
        },
        &area_opts,
    )
    .unwrap();
    assert_eq!(st_asym.median, Some(StatScalar::F64(1.0)));
    assert_eq!(st_asym.percentiles[0].1, Some(StatScalar::F64(1.0)));
}

#[test]
fn weighted_stats_finite_weights_do_not_overflow() {
    // Issue #120: values [0, 1], weights [1e308, 1e308] must give mean=0.5, std=0.5, median=0.5.
    let opts = StatsOptions::new()
        .with_weighting(Weighting::Area)
        .with_percentiles([50.0]);
    let c2 = cov(2, 1, &[1.0, 1.0]);
    let st_line = weighted_stats(
        &[0.0_f64, 1.0],
        &c2,
        ZonalWeights::Line {
            length_m: &[1e308, 1e308],
        },
        &opts,
    )
    .unwrap();
    assert_eq!(st_line.mean, Some(0.5));
    assert_eq!(st_line.std, Some(0.5));
    assert_eq!(st_line.median, Some(StatScalar::F64(0.5)));
    assert_eq!(st_line.percentiles[0].1, Some(StatScalar::F64(0.5)));

    // Subnormal weights must not underflow either.
    let st_sub = weighted_stats(
        &[0.0_f64, 1.0],
        &c2,
        ZonalWeights::Line {
            length_m: &[1e-320, 1e-320],
        },
        &opts,
    )
    .unwrap();
    assert_eq!(st_sub.mean, Some(0.5));
    assert_eq!(st_sub.std, Some(0.5));
    assert_eq!(st_sub.median, Some(StatScalar::F64(0.5)));
    assert_eq!(st_sub.percentiles[0].1, Some(StatScalar::F64(0.5)));
}

fn issue_133_line(values: &[f64], weights: &[f64]) -> BandStats {
    weighted_stats(
        values,
        &cov(values.len(), 1, &vec![1.0; values.len()]),
        ZonalWeights::Line { length_m: weights },
        &StatsOptions::new()
            .with_weighting(Weighting::Area)
            .with_percentiles([50.0]),
    )
    .unwrap()
}

#[test]
fn issue_133_weighted_moments() {
    for (values, weights) in [
        ([0., 1e200], [1e200, 1e-200]),
        ([1e200, 0.], [1e-200, 1e200]),
    ] {
        let st = issue_133_line(&values, &weights);
        assert_eq!((st.mean, st.std), (Some(1e-200), Some(1.)));
    }
    // #122: both products and the weight total overflow in ordinary arithmetic.
    let st = issue_133_line(&[-1e200, 1e200], &[1e308; 2]);
    assert_eq!((st.mean, st.std), (Some(0.), Some(1e200)));
}

#[test]
fn issue_133_coverage_sum() {
    for (values, expected) in [
        ([1e308, 1e308, -1e308], 1e308),
        ([1e16, 1., -1e16], 1.),
        ([f64::MAX, f64::from_bits(1), -f64::MAX], f64::from_bits(1)),
    ] {
        assert_eq!(issue_133_line(&values, &[1.; 3]).sum, expected);
    }
}

#[test]
fn issue_133_quantile_mass() {
    for (large, small) in [(1e200, 1e-200), (f64::MAX, f64::from_bits(1))] {
        for (middle, expected) in [(small, 1.), (0., 1.5)] {
            let st = issue_133_line(&[0., 1., 3.], &[large, middle, large]);
            assert_eq!(st.median, Some(StatScalar::F64(expected)));
            assert_eq!(st.percentiles[0].1, st.median);
        }
    }
    let st = issue_133_line(&[0., 1., 2.], &[1e200, 1e-200, 1e200]);
    assert_eq!(st.median, Some(StatScalar::F64(1.)));
    assert_eq!(st.percentiles[0].1, st.median);
}

#[test]
fn streaming_mixed_slivers_match_batch_across_partitions() {
    let q = 2_f64.powi(-20);
    let values = [1., 3., 5., 7., f64::NAN, f64::NAN];
    let fractions = [2. * q, q, PIXEL_SET_EPS, 4. * q, q, 2. * q];
    let weights =
        fractions.map(|c| ValidCellWeight::new(CellWeight::new(c, c).with_area_m2(c)).unwrap());
    for n in [2, 6] {
        let total = Some(fractions[..n].iter().sum());
        let batch = weighted_stats(
            &values[..n],
            &cov(n, 1, &fractions[..n]),
            poly_weights(&const_areas(1.), total),
            &StatsOptions::default(),
        )
        .unwrap();
        let check = |acc: &StreamingZonalAcc| {
            let s = acc.finish(total);
            assert_eq!(s.count, batch.count);
            assert_eq!(s.sum, batch.sum);
            assert_eq!(s.measure, batch.measure);
            assert_eq!((s.min, s.max), (batch.min, batch.max));
            assert_eq!(s.valid_pixels, batch.valid_pixels);
            assert_eq!(s.masked_pixels, batch.masked_pixels);
            assert_eq!(s.valid_percent, batch.valid_percent);
            assert!(!s.residual_pixel_set);
            assert!((s.mean.unwrap() - batch.mean.unwrap()).abs() < 1e-14);
            assert!((s.std.unwrap() - batch.std.unwrap()).abs() < 1e-14);
            if n == 2 {
                assert_eq!(s.count, 3. * q);
                assert_eq!(s.sum, 5. * q);
                assert_eq!(
                    s.measure,
                    GeomMeasure::Polygon {
                        area_m2: Some(3. * q)
                    }
                );
                assert_eq!(s.max.unwrap(), 1.);
                assert!((s.mean.unwrap() - 5. / 3.).abs() < 1e-14);
                assert!((s.std.unwrap() - 8_f64.sqrt() / 3.).abs() < 1e-14);
            }
        };
        for split in 0..=n {
            let mut left = StreamingZonalAcc::new(GeomKind::Polygon);
            let mut right = left.clone();
            for i in 0..split {
                left.push(values[i], weights[i].get(), weights[i].in_pixel_set())
                    .unwrap();
            }
            right
                .push_slice(&values[split..n], &weights[split..n])
                .unwrap();
            let mut merged = left.clone();
            merged.merge(&right).unwrap();
            check(&merged);
            right.merge(&left).unwrap();
            check(&right);
        }
    }
}

#[test]
fn streaming_cutoff_precedes_masking_on_every_push_path() {
    for c in [0., 2_f64.powi(-45), COV_EPS, COV_EPS.next_up()] {
        let w = ValidCellWeight::new(CellWeight::new(c, c).with_area_m2(c)).unwrap();
        for v in [3., f64::NAN] {
            let batch = weighted_stats(
                &[v],
                &cov(1, 1, &[c]),
                poly_weights(&const_areas(1.), None),
                &StatsOptions::default(),
            )
            .unwrap();
            let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
            acc.push_slice(&[v], &[w]).unwrap();
            let expected = acc.finish(None);
            assert_eq!(expected.count.as_f64(), batch.count.as_f64());
            assert_eq!(
                expected.masked_pixels.as_f64(),
                batch.masked_pixels.as_f64()
            );
            assert_eq!(expected.residual_pixel_set, c > COV_EPS && v.is_finite());
            for path in 0..4 {
                acc.reset();
                match path {
                    0 => acc.push_coverage(v, w.get()).unwrap(),
                    1 => acc.push_valid_coverage(v, w),
                    2 => acc.push(v, w.get(), false).unwrap(),
                    _ => acc.push_valid(v, w, false),
                }
                assert_eq!(acc.finish(None), expected);
            }
        }
    }
}

#[test]
fn empty_polygon_category_has_zero_area() {
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: Some(vec![3.0.into()]),
    });
    for (v, c) in [(3., 0.), (f64::NAN, 1.), (1., 1.)] {
        let stats = weighted_stats(
            &[v],
            &cov(1, 1, &[c]),
            poly_weights(&const_areas(1.), None),
            &opts,
        )
        .unwrap();
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![(3.0.into(), 0.)]))
        );
        assert_eq!(
            stats.categories.unwrap(),
            [CategoryStat {
                value: 3.0.into(),
                count: 0.,
                area_m2: Some(0.)
            }]
        );
    }
}

#[test]
fn wide_integer_categories_are_exact_across_reducers() {
    use StatScalar::{I64, U64};
    let n = 1_i64 << 53;
    let u = n as u64;
    let signed = |a, b| BandData::I64 {
        data: vec![b, a].into(),
        nodata: None,
        valid: None,
    };
    let unsigned = |a, b| BandData::U64 {
        data: vec![b, a].into(),
        nodata: None,
        valid: None,
    };
    let areas = const_areas(4.);
    let opts =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    for (band, lo, hi) in [
        (signed(n, n + 1), I64(n), I64(n + 1)),
        (unsigned(u, u + 1), U64(u), U64(u + 1)),
        (
            signed(i64::MIN, i64::MIN + 1),
            I64(i64::MIN),
            I64(i64::MIN + 1),
        ),
        (
            signed(i64::MAX - 1, i64::MAX),
            I64(i64::MAX - 1),
            I64(i64::MAX),
        ),
        (
            unsigned(u64::MAX - 1, u64::MAX),
            U64(u64::MAX - 1),
            U64(u64::MAX),
        ),
    ] {
        let weighted = |weights: &[f64], opts: &StatsOptions| {
            weighted_stats_typed(&band, &cov(2, 1, weights), poly_weights(&areas, None), opts)
                .unwrap()
        };
        let dense = crate::dense_stats_typed(&band, &opts).unwrap();
        assert_eq!((dense.min, dense.max), (Some(lo), Some(hi)));
        for stats in [dense, weighted(&[1., 1.], &opts)] {
            assert_eq!(stats.unique.unwrap(), 2.);
            assert_eq!((stats.majority, stats.minority), (Some(lo), Some(lo)));
            assert_eq!(
                stats.histogram,
                Some(Histogram::Categorical(vec![(lo, 1.), (hi, 1.)]))
            );
            let json = stats_json(&stats);
            for (i, key) in [lo, hi].into_iter().enumerate() {
                assert_eq!(json["histogram"][1][i].to_string(), key.to_string());
                assert_eq!(json["categories"][key.to_string()].as_f64(), Some(1.));
            }
        }
        for stats in [
            weighted(&[0.75, 0.25], &opts),
            weighted(&[0.75, 0.25], &StatsOptions::default()),
        ] {
            assert_eq!(stats.unique.unwrap(), 2.);
            assert_eq!((stats.majority, stats.minority), (Some(hi), Some(lo)));
            assert_eq!(stats_json(&stats)["majority"].to_string(), hi.to_string());
        }
        let filtered = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
            categories: Some(vec![hi, lo, hi]),
        });
        let stats = weighted(&[0.75, 0.25], &filtered);
        let cats = stats.categories.unwrap();
        assert_eq!(
            cats.iter()
                .map(|c| (c.value, c.count, c.area_m2))
                .collect::<Vec<_>>(),
            [
                (hi, 0.75, Some(3.)),
                (lo, 0.25, Some(1.)),
                (hi, 0.75, Some(3.))
            ]
        );
        assert_eq!(
            crate::dense_stats_typed(&band, &filtered)
                .unwrap()
                .histogram,
            Some(Histogram::Categorical(vec![(hi, 1.), (lo, 1.), (hi, 1.)]))
        );
    }
}

#[test]
fn wide_integer_nodata_and_validity_precede_grouping() {
    let band = BandData::U64 {
        data: vec![u64::MAX, u64::MAX - 1, 0].into(),
        nodata: Some(u64::MAX - 1),
        valid: Some(vec![1, 1, 0].into()),
    };
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: Some(vec![
            StatScalar::F64(u64::MAX as f64),
            StatScalar::U64(u64::MAX),
        ]),
    });
    for stats in [
        crate::dense_stats_typed(&band, &opts).unwrap(),
        weighted_stats_typed(&band, &cov(3, 1, &[1.; 3]), ZonalWeights::Point, &opts).unwrap(),
    ] {
        assert_eq!(stats.count, 1.);
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![
                (StatScalar::F64(u64::MAX as f64), 0.),
                (StatScalar::U64(u64::MAX), 1.)
            ]))
        );
    }
}

/// `Cells` keeps one extrema pair while every valid cell is in the pixel set, yet must match two
/// pairs kept apart throughout as 0.3.1 kept them (`f64::min` / `max` from the first value), bit
/// for bit, after every push and merge. The values tie at `±0` so the order of each call shows.
#[test]
fn cell_extrema_match_separate_pairs_in_any_push_and_merge_order() {
    type Pair = Option<(f64, f64)>;
    fn add(pair: &mut Pair, (lo, hi): (f64, f64)) {
        *pair = Some(pair.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
    }
    struct Model {
        cells: Cells,
        all: Pair,
        inside: Pair,
    }
    impl Model {
        fn check(&self, what: &str) {
            let bits = |(lo, hi): (f64, f64)| (lo.to_bits(), hi.to_bits());
            let want = |p: Pair| bits(p.unwrap_or((f64::INFINITY, f64::NEG_INFINITY)));
            let cells = &self.cells;
            assert_eq!(bits((cells.min, cells.max)), want(self.all), "{what}: all");
            assert_eq!(
                bits(cells.inside_extrema()),
                want(self.inside),
                "{what}: set"
            );
        }
        fn push(&mut self, cells: &[(f64, bool)], what: &str) {
            for (i, &(v, in_set)) in cells.iter().enumerate() {
                self.cells.push(v, in_set);
                add(&mut self.all, (v, v));
                if in_set {
                    add(&mut self.inside, (v, v));
                }
                self.check(&format!("{what}, push {i}"));
            }
        }
    }
    let built = |cells: &[(f64, bool)], what: &str| {
        let mut m = Model {
            cells: Cells::default(),
            all: None,
            inside: None,
        };
        m.push(cells, what);
        m
    };
    // Cells in (`i`) and out of (`o`) the pixel set.
    let (i, o) = (true, false);
    let orders: [(&str, &[(f64, bool)]); 6] = [
        ("empty", &[]),
        ("+0", &[(0., i)]),
        ("-0", &[(-0., i)]),
        ("inside", &[(0., i), (-0., i), (0., i), (-0., i), (3., i)]),
        (
            "outside first",
            &[(-1., o), (0., i), (-0., i), (1., o), (0., i)],
        ),
        (
            "inside, outside, inside",
            &[(-0., i), (0., i), (2., o), (-2., o), (0., i), (-0., i)],
        ),
    ];
    for (a, cells_a) in orders {
        for (b, cells_b) in orders {
            let what = format!("{a} + {b}");
            let mut m = built(cells_a, &what);
            let other = built(cells_b, &what);
            m.cells.merge(&other.cells);
            for (pair, theirs) in [(&mut m.all, other.all), (&mut m.inside, other.inside)] {
                if let Some(theirs) = theirs {
                    add(pair, theirs);
                }
            }
            m.check(&what);
            m.push(&[(-0., i), (0., o), (0., i)], &what);
        }
    }
}
