use super::*;

fn sq(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Vec<(f64, f64)>> {
    vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
}

#[test]
fn dda_stops_at_floor_cell_of_terminal_corner_in_both_directions() {
    for (a, b) in [((0.5, 3.5), (2.0, 2.0)), ((2.0, 2.0), (0.5, 3.5))] {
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
    let a = (0.0, 0.5);
    let b = (2.0_f64.powi(50), 0.5);
    for line in [vec![a, b], vec![b, a]] {
        assert_eq!(
            rasterize_exact_coverage(&[], &[line], &[], 0, 0, 4, 1),
            [1.0; 4]
        );
    }
}

#[test]
fn clipping_keeps_exact_diagonal_on_grid_corners() {
    let line = vec![(-2.0, -2.0), (2.5, 2.5)];
    let cov = rasterize_exact_coverage(&[], &[line], &[], 0, 0, 2, 2);
    assert_eq!(cov, [2.0_f64.sqrt(), 0.0, 0.0, 2.0_f64.sqrt()]);
}

#[test]
fn short_crossing_emits_ordered_spans_in_offset_window() {
    let a = (10.0_f64.next_down(), 7.5);
    let b = (10.0_f64.next_up(), 7.5);
    let edge = (10.0, 7.5);
    for (from, to, first, last) in [(a, b, 9, 10), (b, a, 10, 9)] {
        let mut spans = Vec::new();
        visit_segment_cells(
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
        assert_eq!(
            rasterize_exact_coverage(&[poly], &[], &[], origin, origin, 1, 1),
            [1.0]
        );
    }
}

#[cfg(feature = "json")]
#[test]
fn rotated_ifd_longitude_wrap_reaches_bottom_row() {
    let ifd = test_ifd(2, 2, Affine2D::from_gdal([178.0, 0.1, 2.0, 2.0, 0.0, -1.0]));
    let pm = mask_from_geom("Point", serde_json::json!([-178.95, 0.5]));
    let window = project_mask_to_grid(&pm, &ifd, true).unwrap();
    let (x, y) = window.pts_px[0];
    assert!((x - 0.5).abs() < 1e-10 && (y - 1.5).abs() < 1e-10);
    assert_eq!((window.c0, window.c1, window.r0, window.r1), (0, 2, 1, 2));
}

#[test]
fn union_area_counts_overlap_once_inside_the_window() {
    let polys = vec![sq(1.0, 1.0, 6.0, 6.0), sq(4.0, 4.0, 9.0, 9.0)];
    let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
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
    let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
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
            vec![vec![(0.25, 0.5), (w as f64 - 0.75, 1.25), (3.75, h as f64)]],
            sq(1.25, 0.25, w as f64 - 1.5, 1.75),
        ];
        let full = rasterize_exact_coverage(&polys, &[], &[], 0, 0, w, h);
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
fn lon_period_px_needs_a_geographic_unrotated_grid() {
    let aff = |a: f64, b: f64| Affine2D {
        a,
        b,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 0.0,
    };
    assert_eq!(lon_period_px(&aff(0.5, 0.0), true), Some(720.0));
    assert_eq!(lon_period_px(&aff(-0.5, 0.0), true), Some(720.0));
    assert_eq!(lon_period_px(&aff(0.5, 0.0), false), None);
    assert_eq!(lon_period_px(&aff(0.5, 0.1), true), None);
}

#[test]
fn planar_parts_keep_one_unshifted_copy_per_part() {
    let a = sq(-10.0, 0.0, 10.0, 10.0);
    let a360 = sq(350.0, 0.0, 370.0, 10.0);
    let w360 = sq(340.0, 0.0, 350.0, 10.0);
    let mut planar = PlanarParts::new(3, None);
    // Straddling part: shifts [0, 360]; the unshifted copy is reused.
    planar.add(
        &[0.0, 360.0],
        &[a.clone(), a360.clone()],
        |_| unreachable!(),
    );
    // Same part again: an identical copy, so the union counts it once.
    planar.add(&[0.0, 360.0], &[a.clone(), a360], |_| unreachable!());
    // Part only reachable shifted: projected again without the shift.
    planar.add(&[360.0], &[w360], |s| {
        assert_eq!(s, 0.0);
        sq(-20.0, 0.0, -10.0, 10.0)
    });
    assert_eq!(planar.polys_px.len(), 3);
    assert!(!planar.coverage_matches());
    let union = polygon_union_area_px(&planar.polys_px, 500.0, None, None, 0, 0, 10, 10);
    assert!((union - 300.0).abs() < 1e-9, "{union}");

    let mut single = PlanarParts::new(1, None);
    single.add(&[0.0], &[a], |_| unreachable!());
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
    planar.add(&[360.0], std::slice::from_ref(&footprint), |_| {
        sq(-20.0, 10.0, -10.0, 20.0)
    });
    planar.add(&[0.0], &[footprint], |_| unreachable!());
    assert_eq!(planar.polys_px.len(), 2);
    let union = polygon_union_area_px(&planar.polys_px, 200.0, None, None, 340, 10, 350, 20);
    assert!((union - 100.0).abs() < 1e-9, "expected 100.0, got {union}");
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

fn test_ifd(width: u32, height: u32, p2c: Affine2D) -> GridDesc {
    GridDesc {
        width,
        height,
        pixel_to_crs: p2c,
    }
}

#[test]
fn ring_lon_shifts_matches_cog_grids() {
    // 0..360 geographic raster (1° pixels)
    let p2c_0_360 = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let ifd_0_360 = test_ifd(360, 180, p2c_0_360);

    let west_ring = [
        (-120.0, 30.0),
        (-110.0, 30.0),
        (-110.0, 40.0),
        (-120.0, 40.0),
        (-120.0, 30.0),
    ];
    assert_eq!(ring_lon_shifts(&west_ring, (0.0, 360.0)), vec![360.0]);
    assert_eq!(
        geo_ring_lon_shifts(&west_ring, &ifd_0_360, true),
        vec![360.0]
    );

    let prime_meridian_ring = [
        (-10.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (-10.0, 20.0),
        (-10.0, 10.0),
    ];
    assert_eq!(
        ring_lon_shifts(&prime_meridian_ring, (0.0, 360.0)),
        vec![0.0, 360.0]
    );
    assert_eq!(
        geo_ring_lon_shifts(&prime_meridian_ring, &ifd_0_360, true),
        vec![0.0, 360.0]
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
    let ifd_merc = test_ifd(200, 200, p2c_merc);
    assert_eq!(geo_ring_lon_shifts(&west_ring, &ifd_merc, false), vec![0.0]);
}

#[test]
fn densify_ring_lonlat_with_matches_cog_grids() {
    // 1. Projected Web Mercator grid (densify_lonlat = true)
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1000.0,
        f: 6_000_000.0,
    };
    let c2p_merc = p2c_merc.invert().unwrap();
    let ring_merc = [
        (0.5, 45.0),
        (1.0, 45.0),
        (1.0, 45.5),
        (0.5, 45.5),
        (0.5, 45.0),
    ];
    let closure_pts = densify_ring_lonlat_with(&ring_merc, true, ring_merc.len(), |lon, lat| {
        let (sx, sy) = web_mercator_xy(lon, lat);
        Some(c2p_merc.forward(sx, sy))
    });
    assert!(
        closure_pts.len() > ring_merc.len(),
        "projected ring should be densified"
    );
    assert_eq!(
        closure_pts.len(),
        densify_ring_lonlat_with(&ring_merc, true, 2, |_, _| Some((0.0, 0.0))).len()
    );
    let undensified = densify_ring_lonlat_with(&ring_merc, false, ring_merc.len(), |lon, lat| {
        let (sx, sy) = web_mercator_xy(lon, lat);
        Some(c2p_merc.forward(sx, sy))
    });
    assert_eq!(undensified.len(), ring_merc.len());
    assert_eq!(closure_pts.first(), undensified.first());

    // 2. Returning None from project_lonlat emits (NaN, NaN)
    let out_none = densify_ring_lonlat_with(&[(0.0, 0.0), (1.0, 0.0)], false, 2, |lon, _| {
        if lon > 0.5 {
            None
        } else {
            Some((1.0 + 1e-9, 2.0 - 1e-9))
        }
    });
    assert_eq!(out_none[0], (1.0, 2.0));
    assert!(out_none[1].0.is_nan() && out_none[1].1.is_nan());
}

#[cfg(feature = "json")]
#[test]
fn rasterize_all_touched_empty_oob_hole_and_bitset_parity() {
    let bbox = [0.0, 0.0, 10.0, 10.0];

    // 1. Empty mask & zero dimensions
    let empty = PolygonMask::empty();
    assert_eq!(
        empty.rasterize_all_touched(4, 4, bbox, true),
        vec![false; 16]
    );
    assert_eq!(empty.rasterize_all_touched_bits(4, 4, bbox, true).1, 0);
    assert!(empty.rasterize_all_touched(0, 4, bbox, true).is_empty());
    assert!(empty.rasterize_all_touched(4, 0, bbox, true).is_empty());

    // 2. Out-of-bounds polygon leaves mask all false
    let (oob, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0], [20.0, 20.0]]]
    }))
    .unwrap();
    assert!(
        oob.rasterize_all_touched(10, 10, bbox, true)
            .iter()
            .all(|&b| !b)
    );
    assert_eq!(oob.rasterize_all_touched_bits(10, 10, bbox, true).1, 0);

    // 3. Multi-ring polygon with hole: hole center is false, bitset matches bool mask bit-for-bit
    let (donut, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [
            [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
            [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
        ]
    }))
    .unwrap();
    let bools = donut.rasterize_all_touched(10, 10, bbox, true);
    let (bits, covered) = donut.rasterize_all_touched_bits(10, 10, bbox, true);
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

#[cfg(feature = "json")]
fn mask_from_geom(gtype: &str, coords: serde_json::Value) -> PolygonMask {
    PolygonMask::from_geojson(&serde_json::json!({ "type": gtype, "coordinates": coords }))
        .unwrap()
        .0
}

#[cfg(feature = "json")]
fn touched_cells(mask: &[bool], width: usize) -> Vec<(usize, usize)> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some((i % width, i / width)))
        .collect()
}

#[cfg(feature = "json")]
#[test]
fn rasterize_all_touched_wraps_antimeridian_lines_and_points() {
    // [0, 360] geographic grid covering longitudes 200..260 (equivalent to -160..-100).
    let bbox_360 = [200.0, 20.0, 260.0, 50.0];
    let pt = mask_from_geom("Point", serde_json::json!([-120.0, 35.0]));
    let pt_mask = pt.rasterize_all_touched(60, 30, bbox_360, true);
    // lon=-120 + 360 = 240 => col 40; lat=35 => row 15
    assert!(
        pt_mask[15 * 60 + 40],
        "point at -120° must wrap onto 240° in [200, 260]"
    );
    assert_eq!(pt_mask.iter().filter(|&&b| b).count(), 1);

    // Full-period [0, 360] grid: point at 0° must burn only col 0 (not both col 0 and col 359).
    let prime_pt = mask_from_geom("Point", serde_json::json!([0.0, 0.0]));
    let full_mask = prime_pt.rasterize_all_touched(360, 180, [0.0, -90.0, 360.0, 90.0], true);
    assert_eq!(touched_cells(&full_mask, 360), vec![(0, 90)]);

    // Horizontal line at lat=35.5° (row 14) from -150° to -110° => cols 10..=50.
    let line = mask_from_geom(
        "LineString",
        serde_json::json!([[-150.0, 35.5], [-110.0, 35.5]]),
    );
    let line_mask = line.rasterize_all_touched(60, 30, bbox_360, true);
    let expected: Vec<(usize, usize)> = (10..=50).map(|c| (c, 14)).collect();
    assert_eq!(touched_cells(&line_mask, 60), expected);
}

#[cfg(feature = "json")]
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
    let (w, h) = (128, 128);
    let polar_bbox = [min_x, min_y, max_x, max_y];
    let arc = mask_from_geom(
        "LineString",
        serde_json::json!([[-30.0, 70.0], [30.0, 70.0]]),
    );
    let arc_mask = arc.rasterize_all_touched_with(w, h, polar_bbox, false, polar);
    let proj = GridProjector::from_bbox(polar_bbox, w, h, false, None).unwrap();
    let (mc, mr) = proj.target_to_pixel(xm, ym);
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
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);

    // `usize` overflow of `win_w * win_h` is an error, not a wrap or a panic.
    let err = try_rasterize_exact_coverage(&poly, &[], &[], 0, 0, usize::MAX, 2).unwrap_err();
    assert!(matches!(err, Error::WindowTooLarge { .. }), "{err:?}");

    // The infallible entry point returns an empty plane instead of allocating.
    assert!(rasterize_exact_coverage(&poly, &[], &[], 0, 0, huge, huge).is_empty());
}

#[test]
fn window_origin_overflow_is_rejected() {
    let poly = vec![sq(0.0, 0.0, 1.0, 1.0)];
    for (c0, r0) in [(usize::MAX, 0), (0, usize::MAX), (usize::MAX - 2, 0)] {
        let err = try_rasterize_exact_coverage(&poly, &[], &[], c0, r0, 4, 4).unwrap_err();
        assert!(matches!(err, Error::BadRequest(_)), "{err:?}");
    }
    // Lines/points into a caller buffer: a hostile window is a no-op, not a panic.
    let mut cov = vec![0.0; 16];
    rasterize_lines_and_points_into(
        &[vec![(0.0, 0.5), (4.0, 0.5)]],
        &[(1.5, 1.5)],
        false,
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
}

#[test]
fn geodesic_line_lengths_reject_hostile_window() {
    let huge = u32::MAX as usize;
    let res = rasterize_line_geodesic_lengths_m_with(
        &[vec![(0.0, 0.5), (1.0, 0.5)]],
        0,
        0,
        huge,
        huge,
        |x, y| (x, y),
    );
    assert!(matches!(res, Err(Error::WindowTooLarge { .. })));
}

#[test]
fn all_touched_mask_with_overflowing_dims_is_empty() {
    let geom =
        crate::ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]);
    let (pm, _) = PolygonMask::from_zone_geometry(&geom).unwrap();
    assert!(
        pm.rasterize_all_touched(usize::MAX, 2, [0.0, 0.0, 1.0, 1.0], false)
            .is_empty()
    );
}

#[test]
fn empty_geometry_skips_scratch_planes() {
    ZONAL_SCRATCH.with(|c| *c.borrow_mut() = ZonalScratch::new());
    let cov = try_rasterize_exact_coverage(&[], &[], &[], 0, 0, 300, 300).unwrap();
    assert_eq!(cov.len(), 300 * 300);
    assert!(cov.iter().all(|&v| v == 0.0));
    // Degenerate polygons (rings with < 3 vertices) also never touch the scratch planes.
    let degenerate = vec![vec![vec![(0.0, 0.0), (1.0, 1.0)]]];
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
        (1.3, 0.7),
        (37.9, 4.2),
        (30.1, 29.8),
        (6.4, 21.5),
        (1.3, 0.7),
    ]];
    let polys = vec![poly];
    let (c0, r0, w, h) = (1, 0, 37, 31);
    let whole = rasterize_exact_coverage(&polys, &[], &[], c0, r0, w, h);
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

// ---- Issue #1 regressions: no small-coverage cutoff; serial == threaded ----

#[test]
fn tiny_polygon_keeps_exact_coverage_in_serial_and_threaded_paths() {
    let side = 2.0_f64.powi(-20);
    let expected = side * side; // 2^-40 ≈ 9.09e-13
    let poly = vec![sq(2.25, 3.5, 2.25 + side, 3.5 + side)];

    // Serial: small window.
    let serial = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 8, 8);
    // Threaded: window large enough to take the multi-threaded scanline path.
    let (w, h) = (256, 256);
    assert!(w * h >= THREADED_SCAN_MIN_CELLS && h >= THREADED_SCAN_MIN_ROWS);
    let threaded = rasterize_exact_coverage(&poly, &[], &[], 0, 0, w, h);

    let s = serial[3 * 8 + 2];
    let t = threaded[3 * w + 2];
    assert!((s - expected).abs() <= expected * 1e-9, "serial {s:e}");
    assert!((t - expected).abs() <= expected * 1e-9, "threaded {t:e}");
    assert_eq!(s.to_bits(), t.to_bits());
    assert!((serial.iter().sum::<f64>() - expected).abs() <= expected * 1e-9);
    assert!((threaded.iter().sum::<f64>() - expected).abs() <= expected * 1e-9);
}

#[test]
fn serial_and_threaded_scans_agree_on_a_large_window() {
    let poly = vec![vec![
        (3.3, 2.1),
        (250.7, 17.9),
        (201.2, 240.4),
        (12.6, 199.5),
        (3.3, 2.1),
    ]];
    let polys = vec![poly];
    let (w, h) = (256, 256);
    let threaded = rasterize_exact_coverage(&polys, &[], &[], 0, 0, w, h);
    // Rows rasterized one at a time never take the threaded path.
    for row in [0usize, 1, 17, 100, 199, 240, 255] {
        let serial_row = rasterize_exact_coverage(&polys, &[], &[], 0, row, w, 1);
        assert_eq!(
            &threaded[row * w..(row + 1) * w],
            &serial_row[..],
            "row {row}"
        );
    }
}

// ---- Issue #1 regressions: overlapping polygons use capped addition ----

fn cell00(polys: &[Vec<Vec<(f64, f64)>>]) -> f64 {
    rasterize_exact_coverage(polys, &[], &[], 0, 0, 2, 2)[0]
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

#[test]
fn tall_rectangle_first_cell_is_not_erased_by_edge_cutoff() {
    let h = (1u64 << 51) as f64;
    let cov = try_rasterize_exact_coverage(&[sq(0.0, 0.0, 1.0, h)], &[], &[], 0, 0, 1, 1).unwrap();
    assert_eq!(cov, vec![1.0]);
}

#[test]
fn planar_parts_mismatched_shifts_and_copies_do_not_panic() {
    let a = sq(0.0, 0.0, 10.0, 10.0);
    let b = sq(360.0, 0.0, 370.0, 10.0);
    // Zero shift at index 2 but only two copies: falls back to projecting.
    let mut planar = PlanarParts::new(2, None);
    planar.add(&[360.0, 720.0, 0.0], &[b.clone(), b.clone()], |s| {
        assert_eq!(s, 0.0);
        a.clone()
    });
    assert_eq!(planar.polys_px.len(), 1);
    // Empty copies with non-empty shifts.
    planar.add(&[0.0, 360.0], &[], |_| a.clone());
    assert_eq!(planar.polys_px.len(), 2);
}

#[test]
fn projected_mask_window_max_dim_saturates_on_inverted_window() {
    let w = ProjectedMaskWindow {
        polys_px: Vec::new(),
        planar: PlanarParts::new(1, None),
        poly_area_px: 0.0,
        lines_px: Vec::new(),
        pts_px: Vec::new(),
        c0: 10,
        c1: 3,
        r0: 5,
        r1: 9,
        clipped_outside: false,
    };
    assert!(w.is_empty());
    assert_eq!(w.max_dim(), 4);
    let w2 = ProjectedMaskWindow { r0: 9, r1: 2, ..w };
    assert_eq!(w2.max_dim(), 0);
}
