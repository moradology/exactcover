use super::*;
use crate::error::ErrorKind;

fn web_mercator_xy(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0;
    let x = R * lon_deg.to_radians();
    let y = R
        * (std::f64::consts::FRAC_PI_4 + lat_deg.to_radians() / 2.0)
            .tan()
            .ln();
    (x, y)
}

fn web_mercator_lonlat(x: f64, y: f64) -> Option<(f64, f64)> {
    const R: f64 = 6_378_137.0;
    let lon = (x / R).to_degrees();
    let lat = (2.0 * (y / R).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees();
    Some((lon, lat))
}

fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]])
}

fn too_complex(err: &Error, expected: &str) -> bool {
    matches!(err, Error::GeometryTooComplex { what, .. } if what.contains(expected))
}

#[test]
fn empty_mask_and_null_zone_geometry() {
    let empty = PolygonMask::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.vertex_count(), 0);
    assert_eq!(empty.bbox(), None);
    assert_eq!(empty.kind(), None);
    assert!(!empty.contains(0.0, 0.0));
    assert!(empty.bbox_in_grid(|x, y| Some((x, y))).is_none());
    assert!(empty.check_work_budget(1_000_000).is_ok());

    let m_null = PolygonMask::from_geometry(&ZoneGeometry::Null).unwrap();
    assert!(m_null.is_empty());
    assert_eq!(m_null.bbox(), None);
    assert_eq!(m_null, PolygonMask::empty());

    let m_gc =
        PolygonMask::from_geometry(&ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Null]))
            .unwrap();
    assert!(m_gc.is_empty());
}

#[test]
fn geometry_collection_flattens_nested_zone_geometries() {
    let gc = ZoneGeometry::GeometryCollection(vec![
        square(0.0, 0.0, 4.0, 4.0),
        ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::LineString(vec![[5.0, 5.0], [7.0, 7.0]]),
            ZoneGeometry::Null,
            ZoneGeometry::Point([10.0, -2.0]),
        ]),
    ]);
    let flat = flatten_geometry(&gc).unwrap();
    assert_eq!(flat.len(), 3, "Null members are dropped");
    let mask = PolygonMask::from_geometry(&gc).unwrap();
    assert_eq!(mask.polygons().len(), 1);
    assert_eq!(mask.lines().len(), 1);
    assert_eq!(mask.points(), [[10.0, -2.0]]);
    assert_eq!(mask.kind(), Some(GeomKind::Polygon));
    assert_eq!(mask.bbox(), Some([0.0, -2.0, 10.0, 7.0]));
    assert!(mask.contains(2.0, 2.0));
    assert!(!mask.contains(10.0, -2.0));
}

#[test]
fn zone_geometry_collection_limits() {
    // Nesting exactly MAX_GEOM_COLLECTION_DEPTH collections is accepted; one more is not.
    let mut nested = ZoneGeometry::Point([1.0, 2.0]);
    for _ in 0..MAX_GEOM_COLLECTION_DEPTH {
        nested = ZoneGeometry::GeometryCollection(vec![nested]);
    }
    let mask = PolygonMask::from_geometry(&nested).unwrap();
    assert_eq!(mask.points(), [[1.0, 2.0]]);
    assert_eq!(mask.kind(), Some(GeomKind::Point));
    let too_deep = ZoneGeometry::GeometryCollection(vec![nested]);
    let err = PolygonMask::from_geometry(&too_deep).unwrap_err();
    assert!(too_complex(&err, "nesting depth"), "{err:?}");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);

    let leaves = |n: usize| {
        ZoneGeometry::GeometryCollection(
            (0..n)
                .map(|i| ZoneGeometry::Point([i as f64, 0.0]))
                .collect(),
        )
    };
    assert!(PolygonMask::from_geometry(&leaves(MAX_LEAF_GEOMETRIES)).is_ok());
    let err = PolygonMask::from_geometry(&leaves(MAX_LEAF_GEOMETRIES + 1)).unwrap_err();
    assert!(too_complex(&err, "component count"), "{err:?}");
}

#[test]
fn zone_geometry_kinds_and_degenerate_inputs() {
    let line = PolygonMask::from_geometry(&ZoneGeometry::MultiLineString(vec![
        vec![[0.0, 0.0], [1.0, 1.0]],
        vec![[2.0, 2.0], [3.0, 2.0]],
    ]))
    .unwrap();
    assert_eq!(line.kind(), Some(GeomKind::Line));
    assert_eq!(line.lines().len(), 2);
    assert_eq!(line.bbox(), Some([0.0, 0.0, 3.0, 2.0]));

    let pts = PolygonMask::from_geometry(&ZoneGeometry::MultiPoint(vec![[1.0, 1.0], [2.0, 3.0]]))
        .unwrap();
    assert_eq!(pts.kind(), Some(GeomKind::Point));
    assert_eq!(pts.vertex_count(), 2);

    // A ring with fewer than three vertices, a line with fewer than two, and a polygon
    // with no area are all rejected.
    for geom in [
        ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 1.0]]]),
        ZoneGeometry::LineString(vec![[1.0, 2.0]]),
        ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]]),
    ] {
        let err = PolygonMask::from_geometry(&geom).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{geom:?}: {err:?}");
    }
}

#[test]
fn check_work_budget_exact_boundary() {
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
    ]]))
    .unwrap();
    assert_eq!(mask.vertex_count(), 4);
    assert!(mask.check_work_budget(64_000_000).is_ok());
    let err = mask.check_work_budget(64_000_001).unwrap_err();
    assert!(too_complex(&err, "work"), "{err:?}");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[test]
fn check_work_budget_overflow_rejected() {
    let mask = PolygonMask::from_geometry(&square(0.0, 0.0, 4.0, 4.0)).unwrap();
    let err = mask.check_work_budget(usize::MAX).unwrap_err();
    assert!(too_complex(&err, "work"), "{err:?}");
}

#[test]
fn from_geometry_non_finite_coord_returns_invalid_input() {
    let err_nan = PolygonMask::from_geometry(&ZoneGeometry::Point([f64::NAN, 0.0])).unwrap_err();
    assert!(matches!(err_nan, Error::InvalidInput(ref m) if m.contains("finite")));

    let err_inf =
        PolygonMask::from_geometry(&ZoneGeometry::Point([0.0, f64::INFINITY])).unwrap_err();
    assert!(matches!(err_inf, Error::InvalidInput(ref m) if m.contains("finite")));
}

#[test]
fn from_geometry_reprojects_projected_polygon() {
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let geom = square(x0, y0, x1, y1);
    let mask = PolygonMask::from_geometry_with(&geom, web_mercator_lonlat).unwrap();
    let bbox = mask.bbox().unwrap();
    assert!((bbox[0] - 0.0).abs() < 1e-9);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
    assert!(mask.contains(5.0, 20.0));

    // A transform that fails or returns non-finite coordinates rejects the geometry.
    let err = PolygonMask::from_geometry_with(&geom, |_, _| None).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(ref m) if m.contains("non-finite")));
}

#[test]
fn from_lonlat_geometry_rejects_out_of_bounds_while_planar_accepts_utm() {
    let utm_pt = ZoneGeometry::Point([500_000.0, 4_200_000.0]);
    let err = PolygonMask::from_lonlat_geometry(&utm_pt).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(ref m) if m.contains("WGS84")));

    // Planar and general `from_geometry` accept arbitrary finite coordinates without WGS84 rejection.
    let planar = PolygonMask::from_planar_geometry(&utm_pt).unwrap();
    assert_eq!(planar.points(), [[500_000.0, 4_200_000.0]]);
    assert_eq!(PolygonMask::from_geometry(&utm_pt).unwrap(), planar);
    assert_eq!(PolygonMask::try_from(&utm_pt).unwrap(), planar);
    assert_eq!(PolygonMask::try_from(utm_pt).unwrap(), planar);
}

#[test]
fn bbox_in_grid_projects_wgs84_polygon_to_web_mercator() {
    let mask = PolygonMask::from_geometry(&square(0.0, 0.0, 10.0, 45.0)).unwrap();
    let proj_bbox = mask
        .bbox_in_grid(|lo, la| Some(web_mercator_xy(lo, la)))
        .expect("non-degenerate projected bbox");
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    assert!((proj_bbox[0] - x0).abs() < 1e-4);
    assert!((proj_bbox[1] - y0).abs() < 1e-4);
    assert!((proj_bbox[2] - x1).abs() < 1e-4);
    assert!((proj_bbox[3] - y1).abs() < 1e-4);
}

#[test]
fn bbox_in_grid_supports_single_point_and_rejects_collapsed_polygon() {
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Point([5.0, 10.0])).unwrap();
    let (x, y) = web_mercator_xy(5.0, 10.0);
    assert_eq!(
        mask.bbox_in_grid(|lo, la| Some(web_mercator_xy(lo, la))),
        Some([x, y, x, y])
    );

    let poly = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]]))
    .unwrap();
    assert!(poly.bbox_in_grid(|_, _| Some((0.0, 0.0))).is_none());
}

#[test]
fn from_parts_and_from_polygons_take_owned_geometries() {
    assert_eq!(
        PolygonMask::from_parts(vec![], vec![], vec![]).unwrap(),
        PolygonMask::empty()
    );
    let poly = vec![vec![
        [500_000.0, 4_200_000.0],
        [500_100.0, 4_200_000.0],
        [500_100.0, 4_200_100.0],
        [500_000.0, 4_200_100.0],
    ]];
    let mask = PolygonMask::from_polygons(vec![poly.clone()]).unwrap();
    assert_eq!(mask.polygons().len(), 1);
    assert_eq!(mask.kind(), Some(GeomKind::Polygon));
    assert_eq!(
        mask.bbox(),
        Some([500_000.0, 4_200_000.0, 500_100.0, 4_200_100.0])
    );

    let mixed = PolygonMask::from_parts(
        vec![poly, vec![]],
        vec![vec![[0.0, 0.0], [1.0, 1.0]]],
        vec![[2.0, 3.0]],
    )
    .unwrap();
    assert_eq!(mixed.polygons().len(), 1, "empty polygon dropped");
    assert_eq!(mixed.lines().len(), 1);
    assert_eq!(mixed.points(), [[2.0, 3.0]]);

    assert!(PolygonMask::from_parts(vec![], vec![vec![[0.0, 0.0]]], vec![]).is_err());
    assert!(PolygonMask::from_parts(vec![], vec![], vec![[f64::NAN, 0.0]]).is_err());
}

#[cfg(feature = "geojson")]
mod geojson {
    use super::*;
    use crate::zone::ZoneValue;
    use serde_json::{Value, json};

    fn mask_and_bbox(v: &Value) -> (PolygonMask, [f64; 4]) {
        let mask = PolygonMask::from_geojson(v).unwrap();
        let bbox = mask.bbox().expect("non-empty mask has a bbox");
        (mask, bbox)
    }

    fn invalid(err: &Error, expected: &str) -> bool {
        matches!(err, Error::InvalidInput(m) if m.contains(expected))
    }

    #[test]
    fn polygon_with_hole_multipolygon_contains_and_work_budget() {
        // Outer [0..10] x [0..10] with inner hole [3..7] x [3..7]
        let donut = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
            ]
        });
        let (mask, bbox) = mask_and_bbox(&donut);
        assert!(!mask.is_empty());
        assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
        assert_eq!(mask.vertex_count(), 10);
        assert!(mask.contains(1.5, 1.5), "inside outer ring");
        assert!(mask.contains(8.5, 8.5), "inside outer ring");
        assert!(!mask.contains(5.0, 5.0), "inside hole must be excluded");
        assert!(!mask.contains(-1.0, 5.0), "out of bounds must be excluded");
        assert!(!mask.contains(15.0, 15.0), "out of bounds must be excluded");

        // MultiPolygon with two disjoint squares
        let mp = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]],
                [[[8.0, 8.0], [10.0, 8.0], [10.0, 10.0], [8.0, 10.0], [8.0, 8.0]]]
            ]
        });
        let (mp_mask, mp_bbox) = mask_and_bbox(&mp);
        assert_eq!(mp_bbox, [0.0, 0.0, 10.0, 10.0]);
        assert!(mp_mask.contains(1.0, 1.0));
        assert!(mp_mask.contains(9.0, 9.0));
        assert!(!mp_mask.contains(5.0, 5.0));

        // Work budget guard
        assert!(mask.check_work_budget(1_000).is_ok());
        assert!(mask.check_work_budget(30_000_000).is_err());
    }

    #[test]
    fn geojson_validation_errors() {
        // Degenerate / empty polygons and collections are rejected
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]]
            }))
            .is_err()
        );
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 1.0]]]
            }))
            .is_err()
        );
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "FeatureCollection",
                "features": []
            }))
            .is_err()
        );
        // Projected coordinates without CRS are rejected by from_lonlat_geojson with helpful error,
        // while from_geojson / from_planar_geojson / TryFrom<&Value> accept planar coordinates.
        let utm_json = json!({
            "type": "Point",
            "coordinates": [500_000.0, 4_200_000.0]
        });
        assert!(PolygonMask::from_lonlat_geojson(&utm_json).is_err());
        let planar = PolygonMask::from_planar_geojson(&utm_json).unwrap();
        assert_eq!(planar.points(), [[500_000.0, 4_200_000.0]]);
        assert_eq!(PolygonMask::from_geojson(&utm_json).unwrap(), planar);
        assert_eq!(PolygonMask::try_from(&utm_json).unwrap(), planar);
        // Unsupported geometry type
        let err = PolygonMask::from_geojson(&json!({
            "type": "CurvePolygon",
            "coordinates": []
        }))
        .unwrap_err();
        assert!(invalid(&err, "unsupported"), "{err:?}");
        // Deeply nested GeometryCollection exceeds MAX_GEOM_COLLECTION_DEPTH
        let mut nested = json!({"type": "Point", "coordinates": [1.0, 2.0]});
        for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
            nested = json!({"type": "GeometryCollection", "geometries": [nested]});
        }
        let err = PolygonMask::from_geojson(&nested).unwrap_err();
        assert!(too_complex(&err, "nesting depth"), "{err:?}");
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[test]
    fn zone_value_and_geometry_to_geojson_conversions() {
        assert_eq!(ZoneValue::Null.to_json(), json!(null));
        assert_eq!(ZoneValue::Bool(true).to_json(), json!(true));
        assert_eq!(ZoneValue::Int(-7).to_json(), json!(-7));
        assert_eq!(ZoneValue::UInt(42).to_json(), json!(42));
        assert_eq!(ZoneValue::Float(1.5).to_json(), json!(1.5));
        assert_eq!(ZoneValue::Float(f64::NAN).to_json(), json!(null));
        assert_eq!(
            ZoneValue::String("forest".into()).to_json(),
            json!("forest")
        );
        assert_eq!(
            ZoneValue::Json(r#"{"a":1}"#.into()).to_json(),
            json!({"a": 1})
        );
        assert_eq!(
            ZoneValue::Json("not-json".into()).to_json(),
            json!("not-json")
        );

        assert_eq!(ZoneGeometry::Null.to_geojson(), json!(null));
        assert_eq!(
            ZoneGeometry::Point([1.0, 2.0]).to_geojson(),
            json!({"type": "Point", "coordinates": [1.0, 2.0]})
        );
        let gc = ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Null,
            ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
            ZoneGeometry::GeometryCollection(vec![
                ZoneGeometry::Null,
                ZoneGeometry::MultiPoint(vec![[2.0, 3.0]]),
            ]),
            ZoneGeometry::Null,
        ]);
        let gc_json = gc.to_geojson();
        assert_eq!(gc_json["type"], "GeometryCollection");
        let members = gc_json["geometries"].as_array().unwrap();
        assert_eq!(members.len(), 2, "Null members must be omitted: {gc_json}");
        assert_eq!(members[0]["type"], "LineString");
        assert_eq!(members[1]["type"], "GeometryCollection");
        assert_eq!(members[1]["geometries"].as_array().unwrap().len(), 1);
        assert_eq!(members[1]["geometries"][0]["type"], "MultiPoint");

        // All-Null GeometryCollection serializes as an empty valid GeometryCollection, and
        // a collection containing a polygon + Null round-trips through PolygonMask::from_geojson.
        assert_eq!(
            ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Null]).to_geojson(),
            json!({"type": "GeometryCollection", "geometries": []})
        );
        let poly_gc = ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Null,
            ZoneGeometry::Polygon(vec![vec![
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 2.0],
                [0.0, 2.0],
                [0.0, 0.0],
            ]]),
        ]);
        let poly_gc_json = poly_gc.to_geojson();
        let mask = PolygonMask::from_geojson(&poly_gc_json)
            .expect("GeometryCollection::to_geojson must produce valid GeoJSON");
        assert!(mask.contains(1.0, 1.0));
        // Already-closed polygon ring is not duplicated.
        assert_eq!(
            poly_gc_json["geometries"][0]["coordinates"][0]
                .as_array()
                .unwrap()
                .len(),
            5
        );

        // Unclosed exterior ring, hole ring, and MultiPolygon rings are closed per RFC 7946.
        let unclosed = ZoneGeometry::Polygon(vec![
            vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            vec![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]],
        ]);
        let unclosed_json = unclosed.to_geojson();
        let ext = unclosed_json["coordinates"][0].as_array().unwrap();
        let hole = unclosed_json["coordinates"][1].as_array().unwrap();
        assert_eq!(ext.len(), 5);
        assert_eq!(ext.first(), ext.last());
        assert_eq!(hole.len(), 4);
        assert_eq!(hole.first(), hole.last());

        let mp = ZoneGeometry::MultiPolygon(vec![vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]]);
        let mp_json = mp.to_geojson();
        let mp_ring = mp_json["coordinates"][0][0].as_array().unwrap();
        assert_eq!(mp_ring.len(), 4);
        assert_eq!(mp_ring.first(), mp_ring.last());

        // MultiLineString lines remain unclosed.
        let mls = ZoneGeometry::MultiLineString(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]);
        let mls_json = mls.to_geojson();
        assert_eq!(mls_json["coordinates"][0].as_array().unwrap().len(), 3);
    }

    #[test]
    fn polygon_with_multiple_holes_excludes_each_hole() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[2.0, 2.0], [4.0, 2.0], [4.0, 8.0], [2.0, 8.0], [2.0, 2.0]],
                [[8.0, 2.0], [10.0, 2.0], [10.0, 8.0], [8.0, 8.0], [8.0, 2.0]]
            ]
        });
        let (mask, bbox) = mask_and_bbox(&poly);
        assert_eq!(bbox, [0.0, 0.0, 12.0, 10.0]);
        assert!(mask.contains(1.0, 5.0), "left margin inside outer ring");
        assert!(mask.contains(6.0, 5.0), "bridge between holes is inside");
        assert!(mask.contains(11.0, 5.0), "right margin inside outer ring");
        assert!(!mask.contains(3.0, 5.0), "first hole must be excluded");
        assert!(!mask.contains(9.0, 5.0), "second hole must be excluded");
        assert!(!mask.contains(-0.5, 5.0), "outside outer ring");
    }

    #[test]
    fn polygon_unclosed_ring_closes_implicit_edge() {
        let unclosed = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
            ]
        });
        let (mask, bbox) = mask_and_bbox(&unclosed);
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert_eq!(mask.vertex_count(), 4);
        assert!(mask.contains(2.0, 2.0));
        assert!(!mask.contains(5.0, 2.0));
    }

    #[test]
    fn multipolygon_nested_island_in_hole() {
        let island_in_hole = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [
                    [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]],
                    [[4.0, 4.0], [16.0, 4.0], [16.0, 16.0], [4.0, 16.0], [4.0, 4.0]]
                ],
                [
                    [[8.0, 8.0], [12.0, 8.0], [12.0, 12.0], [8.0, 12.0], [8.0, 8.0]]
                ]
            ]
        });
        let (mask, bbox) = mask_and_bbox(&island_in_hole);
        assert_eq!(bbox, [0.0, 0.0, 20.0, 20.0]);
        assert!(mask.contains(2.0, 2.0), "inside outer ring");
        assert!(!mask.contains(6.0, 6.0), "inside hole moat outside island");
        assert!(mask.contains(10.0, 10.0), "inside island nested in hole");
        assert!(!mask.contains(25.0, 10.0), "outside outer ring");
    }

    #[test]
    fn multipolygon_disjoint_parts_union_bbox() {
        let mp = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[-10.0, -5.0], [-5.0, -5.0], [-5.0, -1.0], [-10.0, -1.0], [-10.0, -5.0]]],
                [[[5.0, 1.0], [10.0, 1.0], [10.0, 5.0], [5.0, 5.0], [5.0, 1.0]]]
            ]
        });
        let (mask, bbox) = mask_and_bbox(&mp);
        assert_eq!(bbox, [-10.0, -5.0, 10.0, 5.0]);
        assert!(mask.contains(-7.5, -3.0));
        assert!(mask.contains(7.5, 3.0));
        assert!(!mask.contains(0.0, 0.0));
    }

    #[test]
    fn feature_extracts_polygon_geometry() {
        let feature = json!({
            "type": "Feature",
            "properties": { "name": "parcel-1" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[1.0, 2.0], [5.0, 2.0], [5.0, 6.0], [1.0, 6.0], [1.0, 2.0]]]
            }
        });
        let (mask, bbox) = mask_and_bbox(&feature);
        assert_eq!(bbox, [1.0, 2.0, 5.0, 6.0]);
        assert_eq!(mask.polygons().len(), 1);
        assert!(mask.contains(3.0, 4.0));
        assert!(!mask.contains(0.5, 4.0));
    }

    #[test]
    fn feature_collection_merges_multiple_features() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[6.0, 6.0], [8.0, 6.0], [8.0, 8.0], [6.0, 8.0], [6.0, 6.0]]]
                    }
                }
            ]
        });
        let (mask, bbox) = mask_and_bbox(&fc);
        assert_eq!(mask.polygons().len(), 2);
        assert_eq!(bbox, [0.0, 0.0, 8.0, 8.0]);
        assert!(mask.contains(1.0, 1.0));
        assert!(mask.contains(7.0, 7.0));
        assert!(!mask.contains(4.0, 4.0));
    }

    #[test]
    fn geometry_collection_flattens_nested_mixed_geometries() {
        let gc = json!({
            "type": "GeometryCollection",
            "geometries": [
                {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
                },
                {
                    "type": "GeometryCollection",
                    "geometries": [
                        { "type": "LineString", "coordinates": [[5.0, 5.0], [7.0, 7.0]] },
                        { "type": "Point", "coordinates": [10.0, -2.0] }
                    ]
                }
            ]
        });
        let (mask, bbox) = mask_and_bbox(&gc);
        assert_eq!(mask.polygons().len(), 1);
        assert_eq!(mask.lines().len(), 1);
        assert_eq!(mask.points().len(), 1);
        assert_eq!(bbox, [0.0, -2.0, 10.0, 7.0]);
        assert!(mask.contains(2.0, 2.0));
        assert!(!mask.contains(10.0, -2.0));
    }

    #[test]
    fn geometry_collection_at_exact_max_depth_succeeds() {
        let mut nested = json!({ "type": "Point", "coordinates": [1.0, 2.0] });
        for _ in 0..MAX_GEOM_COLLECTION_DEPTH {
            nested = json!({ "type": "GeometryCollection", "geometries": [nested] });
        }
        let (mask, bbox) = mask_and_bbox(&nested);
        assert_eq!(mask.points(), [[1.0, 2.0]]);
        assert_eq!(bbox, [1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn concave_l_shaped_polygon_contains() {
        let l_shape = json!({
            "type": "Polygon",
            "coordinates": [[
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 4.0],
                [4.0, 4.0],
                [4.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0]
            ]]
        });
        let (mask, bbox) = mask_and_bbox(&l_shape);
        assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
        assert!(mask.contains(2.0, 2.0), "junction corner");
        assert!(mask.contains(8.0, 2.0), "horizontal arm");
        assert!(mask.contains(2.0, 8.0), "vertical arm");
        assert!(!mask.contains(7.0, 7.0), "concave notch inside bbox");
        assert!(!mask.contains(-1.0, 5.0), "outside bbox");
    }

    #[test]
    fn concave_u_shaped_polygon_contains() {
        let u_shape = json!({
            "type": "Polygon",
            "coordinates": [[
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [7.0, 10.0],
                [7.0, 3.0],
                [3.0, 3.0],
                [3.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0]
            ]]
        });
        let (mask, _) = mask_and_bbox(&u_shape);
        assert!(mask.contains(1.5, 7.0), "left pillar");
        assert!(mask.contains(8.5, 7.0), "right pillar");
        assert!(mask.contains(5.0, 1.5), "bottom base");
        assert!(!mask.contains(5.0, 7.0), "interior bay must be excluded");
    }

    #[test]
    fn antimeridian_0_to_360_longitude_polygon() {
        let crossing = json!({
            "type": "Polygon",
            "coordinates": [[[175.0, -10.0], [185.0, -10.0], [185.0, 10.0], [175.0, 10.0], [175.0, -10.0]]]
        });
        let (mask, bbox) = mask_and_bbox(&crossing);
        assert_eq!(bbox, [175.0, -10.0, 185.0, 10.0]);
        assert!(mask.contains(180.0, 0.0));
        assert!(mask.contains(184.5, 5.0));
        assert!(!mask.contains(174.5, 0.0));
        assert!(!mask.contains(185.5, 0.0));
    }

    #[test]
    fn negative_360_longitude_boundary_accepted() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[-360.0, -90.0], [-350.0, -90.0], [-350.0, -80.0], [-360.0, -80.0], [-360.0, -90.0]]]
        });
        let (mask, bbox) = mask_and_bbox(&poly);
        assert_eq!(bbox, [-360.0, -90.0, -350.0, -80.0]);
        assert!(mask.contains(-355.0, -85.0));
    }

    #[test]
    fn wgs84_longitude_exceeding_360_rejected() {
        let err = PolygonMask::from_lonlat_geojson(&json!({
            "type": "Point",
            "coordinates": [360.1, 0.0]
        }))
        .unwrap_err();
        assert!(invalid(&err, "WGS84"), "{err:?}");
    }

    #[test]
    fn wgs84_latitude_exceeding_90_rejected() {
        let err = PolygonMask::from_lonlat_geojson(&json!({
            "type": "Point",
            "coordinates": [0.0, 90.1]
        }))
        .unwrap_err();
        assert!(invalid(&err, "WGS84"), "{err:?}");
    }

    #[test]
    fn polygon_3d_coordinates_ignore_elevation() {
        let poly_3d = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0, 100.0], [4.0, 0.0, 200.0], [4.0, 4.0, 300.0], [0.0, 4.0, 400.0], [0.0, 0.0, 100.0]]]
        });
        let (mask, bbox) = mask_and_bbox(&poly_3d);
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert!(mask.contains(2.0, 2.0));
    }

    #[test]
    fn point_populates_points_without_polygon_containment() {
        let (mask, bbox) = mask_and_bbox(&json!({
            "type": "Point",
            "coordinates": [12.5, -3.5]
        }));
        assert!(!mask.is_empty());
        assert_eq!(mask.points(), [[12.5, -3.5]]);
        assert_eq!(mask.kind(), Some(GeomKind::Point));
        assert_eq!(bbox, [12.5, -3.5, 12.5, -3.5]);
        assert!(!mask.contains(12.5, -3.5));
    }

    #[test]
    fn linestring_populates_lines_without_polygon_containment() {
        let (mask, bbox) = mask_and_bbox(&json!({
            "type": "LineString",
            "coordinates": [[0.0, 0.0], [4.0, 4.0]]
        }));
        assert!(!mask.is_empty());
        assert_eq!(mask.lines().len(), 1);
        assert_eq!(mask.kind(), Some(GeomKind::Line));
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert!(!mask.contains(2.0, 2.0));
    }

    #[test]
    fn from_geojson_with_reprojects_web_mercator_to_wgs84() {
        let (x0, y0) = web_mercator_xy(0.0, 0.0);
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
        });
        let mask = PolygonMask::from_geojson_with(&poly, web_mercator_lonlat).unwrap();
        let bbox = mask.bbox().unwrap();
        assert!((bbox[0] - 0.0).abs() < 1e-9);
        assert!((bbox[1] - 0.0).abs() < 1e-9);
        assert!((bbox[2] - 10.0).abs() < 1e-9);
        assert!((bbox[3] - 45.0).abs() < 1e-9);
        assert!(mask.contains(5.0, 20.0));
        assert!(!mask.contains(12.0, 20.0));
    }

    #[test]
    fn feature_missing_geometry_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Feature",
            "properties": {}
        }))
        .unwrap_err();
        assert!(invalid(&err, "missing geometry"), "{err:?}");
    }

    #[test]
    fn feature_null_geometry_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Feature",
            "geometry": null
        }))
        .unwrap_err();
        assert!(invalid(&err, "geometry.type"), "{err:?}");
    }

    #[test]
    fn feature_collection_missing_features_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection"
        }))
        .unwrap_err();
        assert!(invalid(&err, "missing features"), "{err:?}");
    }

    #[test]
    fn feature_collection_exceeding_max_features_is_too_complex() {
        let features: Vec<Value> = (0..65)
            .map(|i| {
                json!({
                    "type": "Feature",
                    "geometry": { "type": "Point", "coordinates": [i as f64, 0.0] }
                })
            })
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection",
            "features": features
        }))
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::GeometryTooComplex {
                    what: "GeoJSON FeatureCollection feature count",
                    limit: 64
                }
            ),
            "{err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[test]
    fn geometry_collection_missing_geometries_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "GeometryCollection"
        }))
        .unwrap_err();
        assert!(invalid(&err, "missing geometries"), "{err:?}");
    }

    #[test]
    fn geometry_collection_exceeding_max_leaves_is_too_complex() {
        let geoms: Vec<Value> = (0..=MAX_LEAF_GEOMETRIES)
            .map(|i| json!({ "type": "Point", "coordinates": [i as f64, 0.0] }))
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "GeometryCollection",
            "geometries": geoms
        }))
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::GeometryTooComplex {
                    limit: MAX_LEAF_GEOMETRIES,
                    ..
                }
            ),
            "{err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[test]
    fn polygon_empty_rings_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": []
        }))
        .unwrap_err();
        assert!(invalid(&err, "empty or degenerate"), "{err:?}");
    }

    #[test]
    fn linestring_fewer_than_two_vertices_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "LineString",
            "coordinates": [[1.0, 2.0]]
        }))
        .unwrap_err();
        assert!(invalid(&err, "at least 2"), "{err:?}");
    }

    #[test]
    fn non_numeric_coordinate_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": ["abc", 1.0]
        }))
        .unwrap_err();
        assert!(invalid(&err, "numeric"), "{err:?}");
    }

    #[test]
    fn short_coordinate_array_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [1.0]
        }))
        .unwrap_err();
        assert!(invalid(&err, "[lon, lat]"), "{err:?}");
    }

    #[test]
    fn missing_geometry_type_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "coordinates": [0.0, 0.0]
        }))
        .unwrap_err();
        assert!(invalid(&err, "geometry.type"), "{err:?}");
    }

    #[test]
    fn missing_coordinates_returns_invalid_input() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point"
        }))
        .unwrap_err();
        assert!(invalid(&err, "coordinates"), "{err:?}");
    }

    #[test]
    fn polygon_exceeding_max_rings_is_too_complex() {
        let ring = json!([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
        let rings = vec![ring; MAX_POLYGON_RINGS + 1];
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": rings
        }))
        .unwrap_err();
        assert!(
            matches!(err, Error::GeometryTooComplex { what, limit } if what.contains("ring/line") && limit == MAX_POLYGON_RINGS),
            "{err:?}"
        );
    }

    #[test]
    fn polygon_exceeding_max_vertices_is_too_complex() {
        let ring: Vec<Value> = (0..=MAX_POLYGON_VERTICES)
            .map(|i| {
                let angle = (i as f64) * 2.0 * std::f64::consts::PI / (MAX_POLYGON_VERTICES as f64);
                json!([angle.cos(), angle.sin()])
            })
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [ring]
        }))
        .unwrap_err();
        assert!(
            matches!(err, Error::GeometryTooComplex { what, limit } if what.contains("vertex") && limit == MAX_POLYGON_VERTICES),
            "{err:?}"
        );
    }

    #[test]
    fn check_work_budget_on_parsed_geojson() {
        let (mask, _) = mask_and_bbox(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]
        }));
        assert_eq!(mask.vertex_count(), 4);
        assert!(mask.check_work_budget(64_000_000).is_ok());
        let err = mask.check_work_budget(64_000_001).unwrap_err();
        assert!(too_complex(&err, "work"), "{err:?}");
    }

    #[test]
    fn zone_geometry_to_geojson_reprojects_polygon_to_wgs84() {
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let geom = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [x1, 0.0],
            [x1, y1],
            [0.0, y1],
            [0.0, 0.0],
        ]]);
        let gj = geom.to_geojson_with(|x, y| web_mercator_lonlat(x, y).unwrap());
        assert_eq!(gj["type"], "Polygon");
        let corner = &gj["coordinates"][0][2];
        assert!((corner[0].as_f64().unwrap() - 10.0).abs() < 1e-9);
        assert!((corner[1].as_f64().unwrap() - 45.0).abs() < 1e-9);
    }

    #[test]
    fn feature_collection_combined_frontier_exceeding_max_leaves_is_too_complex() {
        let geoms: Vec<Value> = (0..MAX_LEAF_GEOMETRIES)
            .map(|i| json!({ "type": "Point", "coordinates": [i as f64, 0.0] }))
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection",
            "features": [
                { "type": "Feature", "geometry": { "type": "GeometryCollection", "geometries": geoms } },
                { "type": "Feature", "geometry": { "type": "Point", "coordinates": [1.0, 1.0] } }
            ]
        }))
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::GeometryTooComplex {
                    limit: MAX_LEAF_GEOMETRIES,
                    ..
                }
            ),
            "{err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[test]
    fn zone_value_to_json_non_finite_floats_become_null() {
        assert_eq!(ZoneValue::Float(f64::INFINITY).to_json(), json!(null));
        assert_eq!(ZoneValue::Float(f64::NEG_INFINITY).to_json(), json!(null));
    }

    #[test]
    fn from_geojson_matches_from_geometry() {
        let gj = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        });
        assert_eq!(
            PolygonMask::from_geojson(&gj).unwrap(),
            PolygonMask::from_geometry(&square(0.0, 0.0, 4.0, 4.0)).unwrap()
        );
    }
}

#[test]
fn empty_polygons_are_not_retained() {
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Polygon(vec![]),
        ZoneGeometry::Point([1.0, 2.0]),
    ]);
    let mask = PolygonMask::from_geometry(&gc).unwrap();
    assert!(mask.polygons().is_empty());
    assert_eq!(mask.kind(), Some(GeomKind::Point));

    let multi = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::MultiPolygon(vec![vec![]; 1000]),
        ZoneGeometry::Point([1.0, 2.0]),
    ]);
    let mask = PolygonMask::from_geometry(&multi).unwrap();
    assert!(mask.polygons().is_empty());
}

#[test]
fn contains_is_exact_across_extreme_scales_and_orientations() {
    for scale in [1e-300_f64, 1e-200, 1.0, 1e200, 1e308] {
        let ccw = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [scale, 0.0],
            [scale, scale],
            [0.0, 0.0],
        ]]);
        let cw = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [scale, scale],
            [scale, 0.0],
            [0.0, 0.0],
        ]]);
        let m_ccw = PolygonMask::from_planar_geometry(&ccw).unwrap();
        let m_cw = PolygonMask::from_planar_geometry(&cw).unwrap();
        assert!(m_ccw.contains(0.75 * scale, 0.5 * scale));
        assert!(m_cw.contains(0.75 * scale, 0.5 * scale));
        assert!(!m_ccw.contains(0.25 * scale, 0.5 * scale));
        assert!(!m_cw.contains(0.25 * scale, 0.5 * scale));
    }

    // Span overflow across [-1e308, 1e308]
    let huge = ZoneGeometry::Polygon(vec![vec![
        [-1e308, -1e308],
        [1e308, 1e308],
        [1e308, -1e308],
        [-1e308, -1e308],
    ]]);
    let m_huge = PolygonMask::from_planar_geometry(&huge).unwrap();
    assert!(m_huge.contains(0.5e308, 0.0));
    assert!(!m_huge.contains(-0.5e308, 0.0));
    assert!(!m_huge.contains(f64::NAN, 0.0));
    assert!(!m_huge.contains(0.0, f64::INFINITY));
}
