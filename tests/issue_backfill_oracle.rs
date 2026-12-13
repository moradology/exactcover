//! Backfilled oracle repros for open `exactcover` issues
//! (#60, #61, #62, #63, #64, #65, #66, #67, #70, #73).
//!
//! Each test is `#[ignore = "tracks #<N>: ..."]` so default `cargo test` passes while
//! `cargo test --test issue_backfill_oracle -- --ignored` proves each bug reproduces on `main`.

use std::borrow::Cow;
use std::collections::HashMap;

use exactcover::histogram;
use exactcover::wgs84::geographic_cell_area_m2;
use exactcover::{
    Affine2D, BandData, BandStatsAcc, BurnMerge, BurnMode, Burner, CellAreas, CellWeight, Coverage,
    GeomKind, Grid, GridKind, LabelData, PolygonMask, SampleType, StatCount, StatsOptions,
    StreamingZonalAcc, TileRegion, ValueTransform, Window, ZonalWeights, ZoneFeature, ZoneGeometry,
    ZoneValue, dense_stats, weighted_stats,
};

#[test]
#[ignore = "tracks #60: tiled point rasterization double-counts internal tile boundaries"]
fn issue_60_tiled_point_rasterization_must_match_whole_window() {
    let grid = Grid::from_bbox([0.0, 0.0, 2.0, 1.0], 2, 1, GridKind::Planar).unwrap();
    let mask = PolygonMask::from_planar_geometry(&ZoneGeometry::Point([1.0, 0.5])).unwrap();
    let projected = mask.project(&grid);

    let whole = projected.coverage_in(Window::new(0, 0, 2, 1)).unwrap();
    let left = projected.coverage_in(Window::new(0, 0, 1, 1)).unwrap();
    let right = projected.coverage_in(Window::new(1, 0, 1, 1)).unwrap();

    let stitched = [left.at(0, 0), right.at(0, 0)];
    assert_eq!(
        stitched,
        [whole.at(0, 0), whole.at(1, 0)],
        "point on internal tile boundary must not be double-counted across tiles"
    );
}

#[test]
#[ignore = "tracks #60: mixing lines and points overwrites line coverage"]
fn issue_60_mixed_line_and_point_must_accumulate_not_overwrite() {
    let grid = Grid::from_bbox([0.0, 0.0, 1.0, 1.0], 1, 1, GridKind::Planar).unwrap();
    let geom = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
        ZoneGeometry::Point([0.5, 0.5]),
    ]);
    let mask = PolygonMask::from_planar_geometry(&geom).unwrap();
    let cov = mask.project(&grid).coverage().unwrap();
    let expected = std::f64::consts::SQRT_2 + 1.0;
    assert!(
        (cov.at(0, 0) - expected).abs() < 1e-12,
        "expected line (sqrt(2)) + point (1.0) = {expected}, got {}",
        cov.at(0, 0)
    );
}

#[test]
#[ignore = "tracks #61: push_tile_unmasked fallback skips histogram nodata check"]
fn issue_61_push_tile_unmasked_fallback_must_respect_nodata() {
    let transform = ValueTransform::default().with_nodata(-9999.0);
    let mut acc = BandStatsAcc::new(SampleType::Uint8, transform, 2);
    let data = BandData::F32(Cow::Borrowed(&[-9999.0_f32, 5.0_f32]));
    let region = TileRegion::dense(2, 1);
    acc.push_tile(&data, region).unwrap();
    let stats = acc.finish(2, &StatsOptions::new()).unwrap();
    assert_eq!(
        stats.valid_pixels,
        StatCount::Int(1),
        "nodata -9999.0 in F32 tile fed to Uint8 acc must be excluded, got {:?}",
        stats
    );
    assert_eq!(stats.min.map(|s| s.as_f64()), Some(5.0));
}

#[test]
#[ignore = "tracks #61: finalize_sorted inv_var_scale overflows to Inf on subnormal deviations, collapsing std"]
fn issue_61_dense_stats_subnormal_std_must_match_true_value() {
    let stats = dense_stats(&[0.0_f64, 1e-310_f64], &StatsOptions::new()).unwrap();
    let std = stats.std.expect("expected finite std");
    let expected = 0.5e-310_f64;
    assert!(
        std.is_finite() && (std - expected).abs() <= 1e-312,
        "dense_stats std on [0.0, 1e-310] should be ~{expected:e}, got {std:e}"
    );
}

#[test]
#[ignore = "tracks #62: StreamingZonalAcc weighted variance collapses to 0 on extreme weight ratios"]
fn issue_62_streaming_zonal_acc_weighted_std_must_not_collapse_to_zero() {
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    acc.push(0.0, CellWeight::new(1.0, 1e-20), true).unwrap();
    acc.push(1e10, CellWeight::new(1.0, 1.0), true).unwrap();
    let stats = acc.finish(Some(2.0));
    let std = stats.std.expect("expected std");
    assert!(
        (std - 1.0).abs() < 1e-6,
        "weighted std on extreme weight ratio should be ~1.0, got {std}"
    );
}

#[test]
#[ignore = "tracks #62: ZonalWeights::Line skips length_m finite/non-negative validation"]
fn issue_62_zonal_weights_line_must_reject_negative_or_nan_length() {
    let pixels = [10.0_f64, 20.0_f64];
    let cov = Coverage::new(Window::new(0, 0, 2, 1), vec![1.0, 1.0]).unwrap();
    let lengths = [-5.0_f64, 1.0_f64];
    let res = weighted_stats(
        &pixels,
        &cov,
        ZonalWeights::Line { length_m: &lengths },
        &StatsOptions::new(),
    );
    assert!(
        res.is_err(),
        "negative line length_m must be rejected, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #62: weighted 100th percentile returns 50.0 instead of 100.0 on extreme weight ratio"]
fn issue_62_weighted_100th_percentile_must_return_max_value() {
    let pixels = [0.0_f64, 100.0_f64];
    let cov = Coverage::new(Window::new(0, 0, 2, 1), vec![1.0, 1.0]).unwrap();
    let weights = [1.0_f64, 1e-20_f64];
    let opts = StatsOptions::new().with_percentiles(vec![100.0]);
    let stats = weighted_stats(
        &pixels,
        &cov,
        ZonalWeights::Line { length_m: &weights },
        &opts,
    )
    .unwrap();
    let p100 = stats.percentiles[0].1.expect("expected p100").as_f64();
    assert!(
        (p100 - 100.0).abs() < 1e-9,
        "100th percentile of [0.0, 100.0] with positive weights must be 100.0, got {p100}"
    );
}

#[test]
#[ignore = "tracks #63: antimeridian wrap missing in AreaModel::axis_aligned"]
fn issue_63_cell_areas_axis_aligned_must_wrap_antimeridian() {
    let affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 179.5,
        d: 0.0,
        e: -1.0,
        f: 1.0,
    };
    let grid = Grid::new(affine, 1, 1, GridKind::Planar).unwrap();
    let areas = CellAreas::axis_aligned(
        &grid,
        Window::new(0, 0, 1, 1),
        |x| {
            if x > 180.0 { x - 360.0 } else { x }
        },
        |y| y,
    );
    let expected = geographic_cell_area_m2([179.5, 0.0], [180.5, 1.0]);
    let got = areas.at(0, 0);
    assert!(
        (got - expected).abs() / expected < 1e-6,
        "axis_aligned cell straddling antimeridian should have area ~{expected}, got {got}"
    );
}

#[test]
#[ignore = "tracks #63: polar authalic cancellation returns 0.0 near 90 deg"]
fn issue_63_geographic_cell_area_near_pole_must_be_positive() {
    let area = geographic_cell_area_m2([0.0, 89.9999999], [1.0, 90.0]);
    assert!(
        area > 1e-7,
        "polar cell [0..1, 89.9999999..90.0] should have area ~1.09e-6 m^2, got {area}"
    );
}

#[test]
#[ignore = "tracks #63: CellAreas::equal_area intermediate overflow on extreme scale/unit_m"]
fn issue_63_cell_areas_equal_area_must_not_overflow_intermediate_det() {
    let affine = Affine2D {
        a: 1e200,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1e200,
        f: 0.0,
    };
    let grid = Grid::new(affine, 1, 1, GridKind::Planar).unwrap();
    let areas = CellAreas::equal_area(&grid, 1e-200).unwrap();
    let got = areas.at(0, 0);
    assert!(
        (got - 1.0).abs() < 1e-9,
        "equal_area with scale 1e200 and unit_m 1e-200 should be 1.0 m^2, got {got}"
    );
}

#[test]
#[ignore = "tracks #64: sorted_bin_ranges drops all values after -NaN"]
fn issue_64_sorted_bin_ranges_must_not_drop_finite_values_after_neg_nan() {
    let mut vals = vec![-f64::NAN, 0.5_f64, 1.5_f64];
    vals.sort_by(f64::total_cmp);
    let edges = [0.0, 1.0, 2.0];
    let ranges = histogram::sorted_bin_ranges(&vals, &edges, |v| *v);
    assert_eq!(
        ranges[0].len() + ranges[1].len(),
        2,
        "finite values after leading -NaN must still be binned, got {ranges:?}"
    );
}

#[test]
#[ignore = "tracks #64: unsorted_counts counts +/-Inf on infinite custom edges"]
fn issue_64_unsorted_counts_must_skip_non_finite_values_with_inf_edges() {
    let vals = [f32::NEG_INFINITY, 0.5_f32, f32::INFINITY];
    let edges = [f64::NEG_INFINITY, 0.0, f64::INFINITY];
    let counts = histogram::unsorted_counts(&vals, &edges);
    assert_eq!(
        counts,
        vec![0, 1],
        "non-finite values must be skipped even when edges include +/-Inf, got {counts:?}"
    );
}

#[cfg(feature = "geojson")]
#[test]
#[ignore = "tracks #65: ZoneGeometry::to_geojson emits invalid unclosed polygon rings"]
fn issue_65_to_geojson_must_close_polygon_rings() {
    let geom = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]);
    let json = geom.to_geojson();
    let ring = json["coordinates"][0].as_array().expect("exterior ring");
    assert_eq!(
        ring.first(),
        ring.last(),
        "RFC 7946 polygon ring must be closed (first == last), got {ring:?}"
    );
}

#[cfg(feature = "geojson")]
#[test]
#[ignore = "tracks #65: walk_geojson maps depth/leaf limits to InvalidInput instead of GeometryTooComplex"]
fn issue_65_from_geojson_complexity_limit_must_return_geometry_too_complex() {
    let mut val = serde_json::json!({"type": "Point", "coordinates": [0.0, 0.0]});
    for _ in 0..40 {
        val = serde_json::json!({"type": "GeometryCollection", "geometries": [val]});
    }
    let err = PolygonMask::from_planar_geojson(&val).unwrap_err();
    assert!(
        matches!(err, exactcover::Error::GeometryTooComplex { .. }),
        "exceeding GeoJSON nesting limit must return Error::GeometryTooComplex, got {err:?}"
    );
}

#[test]
#[ignore = "tracks #66: PolygonMask::bbox_in_grid returns None for single-point and axis-aligned LineString masks"]
fn issue_66_bbox_in_grid_must_support_point_and_axis_aligned_line() {
    let pt_mask = PolygonMask::from_planar_geometry(&ZoneGeometry::Point([1.0, 2.0])).unwrap();
    let pt_bbox = pt_mask.bbox_in_grid(|x, y| Some((x, y)));
    assert_eq!(
        pt_bbox,
        Some([1.0, 2.0, 1.0, 2.0]),
        "single-point mask must have Some bbox_in_grid"
    );

    let line_mask =
        PolygonMask::from_planar_geometry(&ZoneGeometry::LineString(vec![[1.0, 2.0], [5.0, 2.0]]))
            .unwrap();
    let line_bbox = line_mask.bbox_in_grid(|x, y| Some((x, y)));
    assert_eq!(
        line_bbox,
        Some([1.0, 2.0, 5.0, 2.0]),
        "horizontal LineString mask must have Some bbox_in_grid"
    );
}

#[test]
#[ignore = "tracks #67: Coverage::new omits Window origin+extent overflow checks"]
fn issue_67_coverage_new_must_reject_window_origin_plus_extent_overflow() {
    let win = Window::new(usize::MAX, 0, 1, 1);
    let res = Coverage::new(win, vec![0.5]);
    assert!(
        res.is_err(),
        "Coverage::new must reject Window whose col0 + width overflows usize, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #70: Affine2D::invert accepts singular matrices due to non-pow2 normalization"]
fn issue_70_affine_invert_must_reject_exact_singular_matrix() {
    let singular = Affine2D {
        a: 1.0,
        b: 3.0,
        c: 0.0,
        d: 15.0,
        e: 45.0,
        f: 0.0,
    };
    assert!(
        singular.invert().is_none(),
        "singular matrix [1, 3, 0, 15, 45, 0] (exact det = 0) must not invert"
    );
}

#[test]
#[ignore = "tracks #70: Grid::from_bbox disagrees with Grid::new on boundary rounding"]
fn issue_70_grid_from_bbox_must_agree_with_grid_new_on_boundary_point() {
    let g1 = Grid::from_bbox([3.0, 0.0, 20.0, 2.0], 2, 2, GridKind::Planar).unwrap();
    let g2 = Grid::new(g1.affine(), 2, 2, GridKind::Planar).unwrap();
    let feature = ZoneFeature::new(ZoneGeometry::Point([3.0, 1.5]));

    let mut b1 = Burner::new(
        &g1,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap();
    b1.push(&feature).unwrap();
    let l1 = b1.finish().unwrap();

    let mut b2 = Burner::new(
        &g2,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap();
    b2.push(&feature).unwrap();
    let l2 = b2.finish().unwrap();

    assert_eq!(
        l1.data, l2.data,
        "Grid::from_bbox and Grid::new(g1.affine(), ...) must produce identical burned labels on boundary point"
    );
}

#[test]
#[ignore = "tracks #73: empty geometries consume InstanceId counters"]
fn issue_73_burn_instance_id_must_not_increment_for_empty_geometry() {
    let grid = Grid::from_bbox([0.0, 0.0, 2.0, 2.0], 2, 2, GridKind::Planar).unwrap();
    let features = vec![
        ZoneFeature::new(ZoneGeometry::Polygon(vec![])),
        ZoneFeature::new(ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [0.0, 0.0],
        ]])),
    ];
    let mut burner = Burner::new(
        &grid,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap();
    for f in &features {
        burner.push(f).unwrap();
    }
    let labels = burner.finish().unwrap();
    let LabelData::U32(vals) = labels.data else {
        panic!("expected U32 labels");
    };
    assert_eq!(
        vals[0], 1,
        "first non-empty feature should receive InstanceId 1, not 2 (empty feature consumed ID 1)"
    );
}

#[test]
#[ignore = "tracks #73: missing class-map labels report bogus 0..len range"]
fn issue_73_burn_missing_class_map_label_must_not_report_bogus_range() {
    let grid = Grid::from_bbox([0.0, 0.0, 2.0, 2.0], 2, 2, GridKind::Planar).unwrap();
    let mut class_map = HashMap::new();
    class_map.insert("forest".to_string(), -7_i32);
    class_map.insert("water".to_string(), 100_i32);
    let feature = ZoneFeature::new(ZoneGeometry::Point([1.0, 1.0]))
        .with_property("cls", ZoneValue::String("urban".to_string()));
    let mut burner = Burner::new(
        &grid,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: Some(&class_map),
            all_touched: false,
            background: 0,
            merge: BurnMerge::Last,
        },
    )
    .unwrap();
    let err = burner.push(&feature).unwrap_err();
    let msg = err.to_string();
    assert!(
        !msg.contains("expected 0..2"),
        "discrete sparse class_map error must not report bogus 0..2 range, got: {msg}"
    );
}
