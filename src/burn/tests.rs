use super::*;
use crate::affine::Affine2D;
use crate::error::ErrorKind;
use crate::grid::GridKind;
use crate::polygon::{MAX_GEOM_COLLECTION_DEPTH, MAX_LEAF_GEOMETRIES};

fn web_mercator_xy(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0;
    (
        R * lon_deg.to_radians(),
        R * (std::f64::consts::FRAC_PI_4 + lat_deg.to_radians() / 2.0)
            .tan()
            .ln(),
    )
}

fn web_mercator_lonlat(x: f64, y: f64) -> Option<(f64, f64)> {
    const R: f64 = 6_378_137.0;
    Some((
        (x / R).to_degrees(),
        (2.0 * (y / R).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees(),
    ))
}

// Local tangent-plane mapping about (lon -123, lat 37.95) at metre origin (500_000, 4_200_000).
const LOCAL_LON0: f64 = -123.0;
const LOCAL_LAT0: f64 = 37.95;
const LOCAL_X0: f64 = 500_000.0;
const LOCAL_Y0: f64 = 4_200_000.0;

fn local_to_lonlat(x: f64, y: f64) -> (f64, f64) {
    let (rm, rn, cos_phi) = crate::coverage::wgs84_radii_and_cos(LOCAL_LAT0);
    (
        LOCAL_LON0 + ((x - LOCAL_X0) / (rn * cos_phi)).to_degrees(),
        LOCAL_LAT0 + ((y - LOCAL_Y0) / rm).to_degrees(),
    )
}

fn lonlat_to_local(lon: f64, lat: f64) -> Option<(f64, f64)> {
    let (rm, rn, cos_phi) = crate::coverage::wgs84_radii_and_cos(LOCAL_LAT0);
    Some((
        LOCAL_X0 + (lon - LOCAL_LON0).to_radians() * rn * cos_phi,
        LOCAL_Y0 + (lat - LOCAL_LAT0).to_radians() * rm,
    ))
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

fn feat(geom: ZoneGeometry, props: Vec<(&str, ZoneValue)>) -> ZoneFeature {
    props
        .into_iter()
        .fold(ZoneFeature::new(geom), |f, (k, v)| f.with_property(k, v))
}

fn utm_grid(x0: f64, y_top: f64, res: f64) -> Affine2D {
    Affine2D {
        a: res,
        b: 0.0,
        c: x0,
        d: 0.0,
        e: -res,
        f: y_top,
    }
}

/// Planar grid; panics on invalid dimensions/transform.
fn planar(affine: Affine2D, width: u32, height: u32) -> Grid {
    Grid::new(affine, width, height, GridKind::Planar).unwrap()
}

/// Geographic grid; panics on invalid dimensions/transform.
fn geographic(affine: Affine2D, width: u32, height: u32) -> Grid {
    Grid::new(affine, width, height, GridKind::Geographic).unwrap()
}

/// Burn `feats` in order with a fresh [`Burner`].
fn burn(grid: &Grid, feats: &[ZoneFeature], mode: BurnMode<'_>) -> Result<Labels> {
    let mut burner = Burner::new(grid, mode)?;
    for f in feats {
        burner.push(f)?;
    }
    burner.finish()
}

/// Burn `feats` in order, reprojecting each vertex through `to_grid`.
fn burn_with(
    grid: &Grid,
    feats: &[ZoneFeature],
    mode: BurnMode<'_>,
    to_grid: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
) -> Result<Labels> {
    let mut burner = Burner::new(grid, mode)?.reproject(to_grid);
    for f in feats {
        burner.push(f)?;
    }
    burner.finish()
}

fn constant(fill_value: i32, background: i32, all_touched: bool) -> BurnMode<'static> {
    BurnMode::Constant {
        fill_value,
        background,
        all_touched,
    }
}

fn class_id(attribute: &str, background: i32, merge: BurnMerge) -> BurnMode<'_> {
    BurnMode::ClassId {
        attribute,
        class_map: None,
        background,
        all_touched: false,
        merge,
    }
}

fn fractional_classes<'a>(
    attribute: &'a str,
    num_classes: usize,
    class_map: Option<&'a HashMap<String, usize>>,
) -> BurnMode<'a> {
    BurnMode::FractionalClasses {
        attribute,
        num_classes: NonZeroUsize::new(num_classes).unwrap(),
        class_map,
    }
}

fn unwrap_i32(labels: Labels) -> Vec<i32> {
    match labels.data {
        LabelData::I32(data) => data,
        other => panic!("expected LabelData::I32, got {other:?}"),
    }
}

fn unwrap_u32(labels: Labels) -> Vec<u32> {
    match labels.data {
        LabelData::U32(data) => data,
        other => panic!("expected LabelData::U32, got {other:?}"),
    }
}

/// Fraction planes and the plane count.
fn unwrap_fractions(labels: Labels) -> (Vec<f32>, usize) {
    match labels.data {
        LabelData::Fractions { data, classes } => (data, classes),
        other => panic!("expected LabelData::Fractions, got {other:?}"),
    }
}

/// Single-plane fractions (asserts exactly one plane).
fn unwrap_f32(labels: Labels) -> Vec<f32> {
    let (data, classes) = unwrap_fractions(labels);
    assert_eq!(classes, 1);
    data
}

#[test]
fn burn_modes_are_copy_and_eq() {
    fn assert_copy_eq<T: Copy + Eq>() {}
    assert_copy_eq::<BurnMode<'_>>();

    let classes = HashMap::from([("forest".to_owned(), 0)]);
    let modes = [
        constant(1, 0, false),
        class_id("class", 0, BurnMerge::First),
        BurnMode::InstanceId {
            all_touched: true,
            merge: BurnMerge::Last,
        },
        BurnMode::FractionalForeground,
        fractional_classes("class", 1, Some(&classes)),
    ];
    for (i, mode) in modes.into_iter().enumerate() {
        assert_eq!(mode, modes[i]);
        assert!(!modes[..i].contains(&mode));
    }
    assert_ne!(modes[0], constant(2, 0, false));
}

#[test]
fn utm_donut_center_vs_all_touched_vs_exact_fractional() {
    let grid = planar(utm_grid(500_000.0, 4_200_100.0, 10.0), 10, 10);
    // 10x10 grid covering [500_000..500_100] x [4_200_000..4_200_100] (10m pixels).
    // Outer square: [500_012..500_088] x [4_200_012..4_200_088] => 76m x 76m = 5776 m²
    // Inner hole:   [500_035..500_065] x [4_200_035..4_200_065] => 30m x 30m =  900 m²
    // Exact analytical area = 5776 - 900 = 4876 m² = 48.76 px.
    let outer = rect(500_012.0, 4_200_012.0, 500_088.0, 4_200_088.0);
    let hole = rect(500_035.0, 4_200_035.0, 500_065.0, 4_200_065.0);
    let f = feat(ZoneGeometry::Polygon(vec![outer, hole]), vec![]);
    let feats = std::slice::from_ref(&f);

    let c_data = unwrap_i32(burn(&grid, feats, constant(1, 0, false)).unwrap());
    let t_data = unwrap_i32(burn(&grid, feats, constant(1, 0, true)).unwrap());
    let (e_data, classes) =
        unwrap_fractions(burn(&grid, feats, BurnMode::FractionalForeground).unwrap());
    assert_eq!(classes, 1);

    // Center pixel (5, 5) is deep inside the hole -> must be 0 in all three modes!
    assert_eq!(c_data[5 * 10 + 5], 0);
    assert_eq!(t_data[5 * 10 + 5], 0);
    assert_eq!(e_data[5 * 10 + 5], 0.0);

    // all_touched must cover strictly more pixels than center-point on fractional boundaries.
    let c_sum: i32 = c_data.iter().sum();
    let t_sum: i32 = t_data.iter().sum();
    assert!(
        t_sum > c_sum,
        "all_touched ({t_sum}) should exceed center ({c_sum})"
    );

    // Fractional area sum * res_x * res_y matches 4876.0 m² to < 1e-4.
    let exact_area_m2: f64 = e_data.iter().map(|&v| v as f64).sum::<f64>() * 100.0;
    assert!(
        (exact_area_m2 - 4876.0).abs() < 1e-3,
        "expected 4876.0 m², got {exact_area_m2}"
    );
}

#[test]
fn merge_modes_and_first_with_class_equal_to_background() {
    let grid = planar(utm_grid(0.0, 10.0, 1.0), 10, 10);
    // Feature 1 covers [0..6] x [0..10] with class 0 (same as background = 0!).
    // Feature 2 covers [4..10] x [0..10] with class 5.
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(5))],
    );
    let feats = [f1, f2];

    // First: overlap [4..6] MUST stay 0 (occupied by f1), NOT overwritten by f2!
    let first = unwrap_i32(burn(&grid, &feats, class_id("cls", 0, BurnMerge::First)).unwrap());
    assert_eq!(
        first[5 * 10 + 5],
        0,
        "First must preserve class 0 over background=0"
    );
    assert_eq!(first[5 * 10 + 8], 5);

    // Last: overlap [4..6] becomes 5.
    let last = unwrap_i32(burn(&grid, &feats, class_id("cls", 0, BurnMerge::Last)).unwrap());
    assert_eq!(last[5 * 10 + 5], 5);

    // MaxClassId: overlap [4..6] becomes max(0, 5) = 5.
    let max_id =
        unwrap_i32(burn(&grid, &feats, class_id("cls", 0, BurnMerge::MaxClassId)).unwrap());
    assert_eq!(max_id[5 * 10 + 5], 5);

    // MinClassId: overlap [4..6] becomes min(0, 5) = 0; non-overlapping f2 is 5.
    let min_id =
        unwrap_i32(burn(&grid, &feats, class_id("cls", 0, BurnMerge::MinClassId)).unwrap());
    assert_eq!(min_id[5 * 10 + 5], 0);
    assert_eq!(min_id[5 * 10 + 8], 5);
}

#[test]
fn multipolygon_and_nested_geometry_collection_share_instance_id() {
    let grid = planar(utm_grid(0.0, 10.0, 1.0), 10, 10);
    let mp = ZoneGeometry::MultiPolygon(vec![
        vec![rect(0.0, 0.0, 2.0, 2.0)],
        vec![rect(8.0, 8.0, 10.0, 10.0)],
    ]);
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Null,
        ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Polygon(vec![rect(3.0, 3.0, 5.0, 5.0)]),
            ZoneGeometry::Point([6.5, 6.5]),
        ]),
    ]);
    let feats = [feat(mp, vec![]), feat(gc, vec![])];

    let data = unwrap_u32(
        burn(
            &grid,
            &feats,
            BurnMode::InstanceId {
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap(),
    );
    // Both MultiPolygon parts have instance ID 1.
    assert_eq!(data[9 * 10 + 1], 1);
    assert_eq!(data[10 + 9], 1);
    // Both nested GeometryCollection parts (polygon + point) have instance ID 2.
    assert_eq!(data[6 * 10 + 4], 2);
    assert_eq!(data[3 * 10 + 6], 2);
    // Uncovered pixel is 0.
    assert_eq!(data[0], 0);
}

#[test]
fn error_guards_nan_negative_allocation_singular_and_hole_preservation() {
    let affine = utm_grid(0.0, 10.0, 1.0);
    let grid = planar(affine, 10, 10);

    // 1. Singular transform rejected (by the grid, before any burner exists).
    let singular = Affine2D {
        a: 0.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 0.0,
        f: 0.0,
    };
    assert!(matches!(
        Grid::new(singular, 4, 4, GridKind::Planar),
        Err(Error::SingularTransform)
    ));

    // 2. Oversized fractional tensor rejected by AllocationLimitExceeded when the buffer is
    //    allocated (100 * 100 px * 10 planes * 4 bytes = 400_000 bytes > 1024).
    let big = planar(affine, 100, 100);
    let res = burn_capped(&big, &[], fractional_classes("cls", 10, None), 1024);
    assert!(
        matches!(
            res,
            Err(Error::AllocationLimitExceeded {
                requested_bytes: 400_000,
                max_bytes: 1024,
            })
        ),
        "{res:?}"
    );

    // 3. Negative class ID: allowed in ClassId (-1 ignore label), rejected in FractionalClasses
    let neg_feat = feat(
        ZoneGeometry::Polygon(vec![rect(1.0, 1.0, 5.0, 5.0)]),
        vec![("cls", ZoneValue::Int(-1))],
    );
    let neg_out = unwrap_i32(
        burn(
            &grid,
            std::slice::from_ref(&neg_feat),
            class_id("cls", 0, BurnMerge::MaxClassId),
        )
        .unwrap(),
    );
    assert_eq!(neg_out[7 * 10 + 2], -1);

    assert!(matches!(
        burn(
            &grid,
            std::slice::from_ref(&neg_feat),
            fractional_classes("cls", 3, None)
        ),
        Err(Error::InvalidClassId { num_classes: 3, .. })
    ));

    // 4. NaN & Null attributes skipped cleanly in ClassId
    let nan_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Float(f64::NAN))],
    );
    let null_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Null)],
    );
    let skip_out = unwrap_i32(
        burn(
            &grid,
            &[nan_feat, null_feat],
            class_id("cls", 7, BurnMerge::Last),
        )
        .unwrap(),
    );
    assert!(skip_out.iter().all(|&v| v == 7));

    // 5. Degenerate outer ring must NEVER promote hole ring to exterior
    let deg_outer = vec![[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]; // collinear, zero area
    let valid_hole = rect(2.0, 2.0, 8.0, 8.0);
    let hole_feat = feat(ZoneGeometry::Polygon(vec![deg_outer, valid_hole]), vec![]);
    let no_promo = unwrap_i32(burn(&grid, &[hole_feat], constant(1, 0, false)).unwrap());
    assert!(no_promo.iter().all(|&v| v == 0));

    // 6. Non-finite input coordinate rejected with InvalidGeometry
    let bad_coord = feat(ZoneGeometry::Point([f64::NAN, 5.0]), vec![]);
    assert!(matches!(
        burn(&grid, &[bad_coord], constant(1, 0, false)),
        Err(Error::InvalidGeometry(_))
    ));
}

/// Burn with an explicit label-buffer cap.
fn burn_capped(
    grid: &Grid,
    feats: &[ZoneFeature],
    mode: BurnMode<'_>,
    max_bytes: usize,
) -> Result<Labels> {
    let mut burner = Burner::new(grid, mode)?.max_bytes(max_bytes);
    for f in feats {
        burner.push(f)?;
    }
    burner.finish()
}

#[test]
fn label_buffer_is_capped_lazily_and_plane_overflow_is_rejected_up_front() {
    let grid = planar(utm_grid(0.0, 10.0, 1.0), 10, 10);
    let square = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![],
    );

    // `new` does not allocate, so a cap below the buffer size only fails on push/finish.
    let mut burner = Burner::new(&grid, constant(1, 0, false))
        .unwrap()
        .max_bytes(399);
    assert!(matches!(
        burner.push(&square),
        Err(Error::AllocationLimitExceeded {
            requested_bytes: 400,
            max_bytes: 399,
        })
    ));
    let res = Burner::new(&grid, constant(1, 0, false))
        .unwrap()
        .max_bytes(399)
        .finish();
    assert!(matches!(res, Err(ref e) if e.kind() == ErrorKind::LimitExceeded));

    // A cap of exactly the buffer size is accepted.
    let out = burn_capped(
        &grid,
        std::slice::from_ref(&square),
        constant(1, 0, false),
        400,
    )
    .unwrap();
    assert_eq!(unwrap_i32(out), vec![1; 100]);

    // w * h * planes * 4 overflowing usize is rejected by `new` itself.
    assert!(matches!(
        Burner::new(&grid, fractional_classes("cls", usize::MAX, None)),
        Err(Error::AllocationLimitExceeded { .. })
    ));
}

#[test]
fn burn_streaming_and_antimeridian() {
    // Grid spanning [178..182] x [-2..2] (crosses +180 antimeridian)
    let affine = Affine2D {
        a: 0.5,
        b: 0.0,
        c: 178.0,
        d: 0.0,
        e: -0.5,
        f: 2.0,
    };
    let grid = geographic(affine, 8, 8);
    // Feature encoded on the western side [-180..-178.5] x [-1..1], shifting +360 into [180..181.5]
    let f_west = feat(
        ZoneGeometry::Polygon(vec![rect(-180.0, -1.0, -178.5, 1.0)]),
        vec![("cls", ZoneValue::String("water".into()))],
    );
    let mut class_map = HashMap::new();
    class_map.insert("water".to_string(), 1usize);

    let labels = burn(
        &grid,
        &[f_west],
        fractional_classes("cls", 2, Some(&class_map)),
    )
    .unwrap();
    let (width, height) = (labels.width, labels.height);
    let (geo_data, geo_classes) = unwrap_fractions(labels);
    assert_eq!((geo_classes, width, height), (2, 8, 8));
    assert_eq!(geo_data.len(), 2 * 64);
    // 1.5 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 12.0 px on class plane 1
    let geo_plane1_sum: f32 = geo_data[64..].iter().sum();
    assert!(
        (geo_plane1_sum as f64 - 12.0).abs() < 1e-3,
        "expected 12.0 px on same-CRS antimeridian plane 1, got {geo_plane1_sum}"
    );

    // Actual geographic antimeridian test: source in EPSG:3857 polygon at [-180..-178.5] lon
    let p0 = web_mercator_xy(-179.9, -1.0);
    let p1 = web_mercator_xy(-178.5, 1.0);
    let f_merc = feat(
        ZoneGeometry::Polygon(vec![rect(p0.0, p0.1, p1.0, p1.1)]),
        vec![("cls", ZoneValue::String("water".into()))],
    );
    let (data, classes) = unwrap_fractions(
        burn_with(
            &grid,
            &[f_merc],
            fractional_classes("cls", 2, Some(&class_map)),
            &web_mercator_lonlat,
        )
        .unwrap(),
    );
    assert_eq!(classes, 2);
    let plane0_sum: f32 = data[..64].iter().sum();
    let plane1_sum: f32 = data[64..].iter().sum();
    assert_eq!(plane0_sum, 0.0);
    // 1.4 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 11.2 px
    assert!(
        (plane1_sum as f64 - 11.2).abs() < 0.25,
        "expected ~11.2 px on antimeridian plane 1, got {plane1_sum}"
    );
}

#[test]
fn empty_out_of_bounds_and_zero_dimension_burn_edge_cases() {
    let affine = utm_grid(0.0, 10.0, 1.0);

    // Zero width or height is rejected with InvalidInput when building the grid.
    for (w, h) in [(0, 4), (4, 0), (0, 0)] {
        assert!(matches!(
            Grid::new(affine, w, h, GridKind::Planar),
            Err(Error::InvalidInput(_))
        ));
    }

    // Empty polygon, Null geometry, and completely out-of-bounds polygon leave background untouched.
    let empty_poly = feat(
        ZoneGeometry::Polygon(vec![]),
        vec![("cls", ZoneValue::Int(2))],
    );
    let null_geom = feat(ZoneGeometry::Null, vec![("cls", ZoneValue::Int(2))]);
    let oob_poly = feat(
        ZoneGeometry::Polygon(vec![rect(50.0, 50.0, 60.0, 60.0)]),
        vec![("cls", ZoneValue::Int(2))],
    );
    let feats = [empty_poly, null_geom, oob_poly];
    let grid = planar(affine, 8, 8);

    let data = unwrap_i32(burn(&grid, &feats, constant(1, -9, true)).unwrap());
    assert!(data.iter().all(|&v| v == -9));

    let (fdata, classes) =
        unwrap_fractions(burn(&grid, &feats, fractional_classes("cls", 3, None)).unwrap());
    assert_eq!(classes, 3);
    assert_eq!(fdata.len(), 3 * 64);
    assert!(fdata.iter().all(|&v| v == 0.0));
}

#[test]
fn multi_hole_polygon_and_overlapping_zones_fractional_and_instance_merge() {
    let grid = planar(utm_grid(0.0, 10.0, 1.0), 10, 10);

    // Outer [0..10]x[0..10] (100 px) with two disjoint holes:
    // hole1: [1..3]x[1..3] (4 px), hole2: [6..9]x[6..9] (9 px) => exact area = 87.0 px.
    let multi_hole = feat(
        ZoneGeometry::Polygon(vec![
            rect(0.0, 0.0, 10.0, 10.0),
            rect(1.0, 1.0, 3.0, 3.0),
            rect(6.0, 6.0, 9.0, 9.0),
        ]),
        vec![],
    );
    let data = unwrap_f32(burn(&grid, &[multi_hole], BurnMode::FractionalForeground).unwrap());
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 87.0).abs() < 1e-4, "expected 87.0 px, got {total}");
    // Centers of both holes must be 0.0 (y=10-row => hole1 y in [1..3] is rows 7..9, hole2 y in [6..9] is rows 1..4).
    assert_eq!(data[8 * 10 + 1], 0.0);
    assert_eq!(data[2 * 10 + 7], 0.0);

    // Overlapping zones on separate classes accumulate independently per plane.
    let z0 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let z1 = feat(
        ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(1))],
    );
    let zones = [z0, z1];
    let (frac, classes) =
        unwrap_fractions(burn(&grid, &zones, fractional_classes("cls", 2, None)).unwrap());
    assert_eq!(classes, 2);
    // Overlap column x=4..6 has 1.0 on BOTH plane 0 and plane 1.
    assert_eq!(frac[5 * 10 + 4], 1.0);
    assert_eq!(frac[100 + 5 * 10 + 4], 1.0);

    // Overlapping zones in InstanceId: First keeps 1, Last/MaxClassId keeps 2, MinClassId keeps 1.
    for (merge, expected_overlap) in [
        (BurnMerge::First, 1u32),
        (BurnMerge::Last, 2u32),
        (BurnMerge::MaxClassId, 2u32),
        (BurnMerge::MinClassId, 1u32),
    ] {
        let inst = unwrap_u32(
            burn(
                &grid,
                &zones,
                BurnMode::InstanceId {
                    all_touched: false,
                    merge,
                },
            )
            .unwrap(),
        );
        assert_eq!(inst[5 * 10 + 4], expected_overlap, "merge={merge}");
        assert_eq!(inst[5 * 10 + 1], 1, "merge={merge}");
        assert_eq!(inst[5 * 10 + 8], 2, "merge={merge}");
    }
}

#[test]
fn concave_l_shape_center_rasterization() {
    let grid = planar(utm_grid(0.0, 5.0, 1.0), 6, 5);
    // 6x5 north-up grid: col c has center x = c + 0.5, row r has center y = 4.5 - r.
    // Concave L-shape: vertical stem x in [1..3], y in [0..4] + bottom arm x in [1..5], y in [0..2].
    let l_ring = vec![
        [1.0, 0.0],
        [5.0, 0.0],
        [5.0, 2.0],
        [3.0, 2.0],
        [3.0, 4.0],
        [1.0, 4.0],
        [1.0, 0.0],
    ];
    let f = feat(ZoneGeometry::Polygon(vec![l_ring]), vec![]);
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        0, 0, 0, 0, 0, 0, // r=0, y=4.5
        0, 1, 1, 0, 0, 0, // r=1, y=3.5
        0, 1, 1, 0, 0, 0, // r=2, y=2.5 (concave notch at c=3,4)
        0, 1, 1, 1, 1, 0, // r=3, y=1.5
        0, 1, 1, 1, 1, 0, // r=4, y=0.5
    ];
    assert_eq!(data, expected);
}

// #143. Row masks from Rasterio 1.5.2 / GDAL 3.12.2, all_touched=False.
// Burn each polygon separately so merge order cannot hide shared-edge overlap.
fn check_center_mask(grid: &Grid, mut rings: Polygon, rows: [&str; 4]) {
    let expected: Vec<_> = rows
        .iter()
        .flat_map(|row| row.bytes().map(|b| i32::from(b - b'0')))
        .collect();
    for _ in 0..2 {
        let f = ZoneFeature::new(ZoneGeometry::Polygon(rings.clone()));
        assert_eq!(
            unwrap_i32(burn(grid, &[f], constant(1, 0, false)).unwrap()),
            expected
        );
        for ring in &mut rings {
            ring.reverse();
        }
    }
}

#[test]
fn center_square_depends_on_grid_orientation() {
    let square = vec![rect(0.5, 0.5, 3.5, 3.5)];
    let north = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    check_center_mask(&north, square.clone(), ["0111"; 4]);
    let south = planar(Affine2D::from_matrix([1., 0., 0., 0., 1., 0.]), 4, 4);
    check_center_mask(&south, square, ["0111", "0111", "0111", "0000"]);
}

#[test]
fn center_shared_diagonal_belongs_to_left_triangle() {
    let g = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    check_center_mask(
        &g,
        vec![vec![[0., 0.], [4., 0.], [0., 4.], [0., 0.]]],
        ["1000", "1100", "1110", "1111"],
    );
    check_center_mask(
        &g,
        vec![vec![[4., 4.], [0., 4.], [4., 0.], [4., 4.]]],
        ["0111", "0011", "0001", "0000"],
    );
}

#[test]
fn center_shared_vertical_is_exclusive_but_horizontal_overlaps() {
    let g = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    check_center_mask(&g, vec![rect(0., 0., 1.5, 4.)], ["1100"; 4]);
    check_center_mask(&g, vec![rect(1.5, 0., 4., 4.)], ["0011"; 4]);
    check_center_mask(
        &g,
        vec![rect(0., 0., 4., 1.5)],
        ["0000", "0000", "1111", "1111"],
    );
    check_center_mask(
        &g,
        vec![rect(0., 1.5, 4., 4.)],
        ["1111", "1111", "1111", "0000"],
    );
}

#[test]
fn center_hole_and_clipped_concave_step() {
    let g = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let mut hole = rect(0.5, 0.5, 2.5, 2.5);
    hole.reverse();
    check_center_mask(
        &g,
        vec![rect(0., 0., 4., 4.), hole],
        ["1111", "1001", "1001", "1111"],
    );
    let step = vec![
        [-1., 0.5],
        [5., 0.5],
        [5., 1.5],
        [1.5, 1.5],
        [1.5, 4.],
        [-1., 4.],
        [-1., 0.5],
    ];
    check_center_mask(&g, vec![step], ["1100", "1100", "1111", "1111"]);
}

#[test]
fn right_triangle_center_rasterization() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 5, 4);
    // 5x4 north-up grid; hypotenuse 4x + 5y = 20 => x_hi(y) = 5 - 1.25y.
    // No pixel center lies on the hypotenuse.
    let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 0, 0, 0, 0, // r=0, y=3.5 -> x_hi=0.625
        1, 1, 0, 0, 0, // r=1, y=2.5 -> x_hi=1.875
        1, 1, 1, 0, 0, // r=2, y=1.5 -> x_hi=3.125
        1, 1, 1, 1, 0, // r=3, y=0.5 -> x_hi=4.375
    ];
    assert_eq!(data, expected);
}

#[test]
fn right_triangle_all_touched_rasterization() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 5, 4);
    let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, true)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 0, 0, 0, // r=0, y in [3..4] -> x_hi in [0..1.25]
        1, 1, 1, 0, 0, // r=1, y in [2..3] -> x_hi in [1.25..2.5]
        1, 1, 1, 1, 0, // r=2, y in [1..2] -> x_hi in [2.5..3.75]
        1, 1, 1, 1, 1, // r=3, y in [0..1] -> x_hi in [3.75..5.0]
    ];
    assert_eq!(data, expected);
}

#[test]
fn right_triangle_exact_fractional_coverage() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // 4x4 grid, right triangle x >= 0, y >= 0, x + y <= 4 (exact area = 8.0 px).
    let tri = vec![[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_f32(burn(&grid, &[f], BurnMode::FractionalForeground).unwrap());
    #[rustfmt::skip]
    let expected: [f32; 16] = [
        0.5, 0.0, 0.0, 0.0,
        1.0, 0.5, 0.0, 0.0,
        1.0, 1.0, 0.5, 0.0,
        1.0, 1.0, 1.0, 0.5,
    ];
    for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "pixel {i}: expected {want}, got {got}"
        );
    }
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!(
        (total - 8.0).abs() < 1e-5,
        "expected total 8.0, got {total}"
    );
}

#[test]
fn asymmetric_hole_center_rasterization() {
    let grid = planar(utm_grid(0.0, 5.0, 1.0), 5, 5);
    // Outer covers full 5x5 grid; off-center hole in top-left quadrant: x in [1..3], y in [3..4] (row 1, cols 1..2).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 5.0, 5.0), rect(1.0, 3.0, 3.0, 4.0)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(3, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        3, 3, 3, 3, 3,
        3, 0, 0, 3, 3,
        3, 3, 3, 3, 3,
        3, 3, 3, 3, 3,
        3, 3, 3, 3, 3,
    ];
    assert_eq!(data, expected);
}

#[test]
fn asymmetric_multipolygon_exact_fractional() {
    let grid = planar(utm_grid(0.0, 5.0, 1.0), 5, 5);
    // Part 1: top-left [0..2] x [3..5] = 4.0 px (rows 0..2, cols 0..2).
    // Part 2: bottom-right [3.5..5.0] x [0..1.5] = 2.25 px (rows 3..5, cols 3..5).
    let mp = ZoneGeometry::MultiPolygon(vec![
        vec![rect(0.0, 3.0, 2.0, 5.0)],
        vec![rect(3.5, 0.0, 5.0, 1.5)],
    ]);
    let data =
        unwrap_f32(burn(&grid, &[feat(mp, vec![])], BurnMode::FractionalForeground).unwrap());
    assert!((data[0] - 1.0).abs() < 1e-5);
    assert!((data[3 * 5 + 3] - 0.25).abs() < 1e-5);
    assert!((data[3 * 5 + 4] - 0.5).abs() < 1e-5);
    assert!((data[4 * 5 + 3] - 0.5).abs() < 1e-5);
    assert!((data[4 * 5 + 4] - 1.0).abs() < 1e-5);
    assert_eq!(data[2 * 5 + 2], 0.0);
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!(
        (total - 6.25).abs() < 1e-5,
        "expected total 6.25, got {total}"
    );
}

#[test]
fn clipping_partially_outside_center() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // Extends past left (x=-2) and top (y=6); inside 4x4 grid covers x in [0..2], y in [2..4] (rows 0..2, cols 0..2).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(-2.0, 2.0, 2.0, 6.0)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 0, 0,
        1, 1, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn clipping_partially_outside_exact_fractional() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // Extends past right (x=6) and bottom (y=-1); clipped to [2.5..4.0] x [0.0..1.5] => 2.25 px.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(2.5, -1.0, 6.0, 1.5)]),
        vec![],
    );
    let data = unwrap_f32(burn(&grid, &[f], BurnMode::FractionalForeground).unwrap());
    #[rustfmt::skip]
    let expected: [f32; 16] = [
        0.0, 0.0, 0.0,  0.0,
        0.0, 0.0, 0.0,  0.0,
        0.0, 0.0, 0.25, 0.5,
        0.0, 0.0, 0.5,  1.0,
    ];
    for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "pixel {i}: expected {want}, got {got}"
        );
    }
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 2.25).abs() < 1e-5, "expected 2.25, got {total}");
}

#[test]
fn oversized_polygon_covers_entire_grid_exact() {
    let grid = planar(utm_grid(0.0, 3.0, 1.0), 4, 3);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(-50.0, -50.0, 50.0, 50.0)]),
        vec![],
    );
    let data = unwrap_f32(burn(&grid, &[f], BurnMode::FractionalForeground).unwrap());
    assert_eq!(data.len(), 12);
    assert!(data.iter().all(|&v| (v - 1.0).abs() < 1e-5));
}

#[test]
fn subpixel_polygon_missed_by_center_mode() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // Lies strictly inside pixel (c=1, r=1) = [1..2] x [2..3], avoiding center (1.5, 2.5).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    assert!(data.iter().all(|&v| v == 0));
}

#[test]
fn subpixel_polygon_captured_by_all_touched() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, true)).unwrap());
    let mut expected = vec![0; 16];
    expected[4 + 1] = 1;
    assert_eq!(data, expected);
}

#[test]
fn subpixel_polygon_exact_fractional_area() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // 0.3 x 0.3 = 0.09 inside pixel (c=1, r=1).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_f32(burn(&grid, &[f], BurnMode::FractionalForeground).unwrap());
    for (i, &v) in data.iter().enumerate() {
        let want = if i == 4 + 1 { 0.09 } else { 0.0 };
        assert!(
            (v - want).abs() < 1e-5,
            "pixel {i}: expected {want}, got {v}"
        );
    }
}

#[test]
fn geographic_point_and_line_burn_on_the_next_longitude_turn() {
    let grid = geographic(Affine2D::from_gdal([180.0, 1.0, 0.0, 1.0, 0.0, -1.0]), 1, 1);
    for geom in [
        ZoneGeometry::Point([-179.5, 0.5]),
        ZoneGeometry::LineString(vec![[-179.75, 0.5], [-179.25, 0.5]]),
    ] {
        let labels = burn(&grid, &[feat(geom, vec![])], constant(7, 0, true)).unwrap();
        assert_eq!(unwrap_i32(labels), [7]);
    }
}

#[test]
fn multipoint_burns_floor_cells() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // [0.2, 3.8] -> (c=0, r=0); [3.9, 0.1] -> (c=3, r=3).
    let f = feat(
        ZoneGeometry::MultiPoint(vec![[0.2, 3.8], [3.9, 0.1]]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(9, 0, false)).unwrap());
    let mut expected = vec![0; 16];
    expected[0] = 9;
    expected[3 * 4 + 3] = 9;
    assert_eq!(data, expected);
}

#[test]
fn out_of_bounds_points_are_clipped() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let f = feat(
        ZoneGeometry::MultiPoint(vec![[-0.5, 2.0], [4.5, 2.0], [2.0, -0.1], [2.0, 4.1]]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(9, 0, false)).unwrap());
    assert!(data.iter().all(|&v| v == 0));
}

#[test]
fn linestring_diagonal_dda_rasterization() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // From (0.5, 3.5) -> pixel (0.5, 0.5) to (3.5, 0.5) -> pixel (3.5, 3.5).
    let f = feat(
        ZoneGeometry::LineString(vec![[0.5, 3.5], [3.5, 0.5]]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ];
    assert_eq!(data, expected);
}

#[test]
fn multilinestring_burns_all_segments() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    // Horizontal segment across row 0 (y=3.5) + vertical segment down col 3 (x=3.5).
    let f = feat(
        ZoneGeometry::MultiLineString(vec![
            vec![[0.2, 3.5], [2.8, 3.5]],
            vec![[3.5, 2.8], [3.5, 0.2]],
        ]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 1, 0,
        0, 0, 0, 1,
        0, 0, 0, 1,
        0, 0, 0, 1,
    ];
    assert_eq!(data, expected);
}

#[test]
fn fractional_modes_reject_non_polygon_geometries() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let non_polys = [
        ("Point", ZoneGeometry::Point([1.5, 1.5])),
        ("MultiPoint", ZoneGeometry::MultiPoint(vec![[1.5, 1.5]])),
        (
            "LineString",
            ZoneGeometry::LineString(vec![[0.5, 0.5], [3.5, 3.5]]),
        ),
        (
            "MultiLineString",
            ZoneGeometry::MultiLineString(vec![vec![[0.5, 0.5], [3.5, 3.5]]]),
        ),
    ];
    for (name, geom) in non_polys {
        let res = burn(
            &grid,
            &[feat(geom.clone(), vec![])],
            BurnMode::FractionalForeground,
        );
        assert!(
            matches!(
                res,
                Err(Error::UnsupportedGeometry {
                    kind,
                    mode: "fractional_foreground",
                }) if kind == name
            ),
            "expected UnsupportedGeometry, got {res:?}"
        );
        let res = burn(
            &grid,
            &[feat(geom, vec![("cls", ZoneValue::Int(0))])],
            fractional_classes("cls", 1, None),
        );
        assert!(
            matches!(
                res,
                Err(Error::UnsupportedGeometry {
                    mode: "fractional_classes",
                    ..
                })
            ),
            "expected UnsupportedGeometry, got {res:?}"
        );
    }
}

#[test]
fn empty_feature_slice_returns_background() {
    let grid = planar(utm_grid(0.0, 3.0, 1.0), 4, 3);
    let labels = burn(&grid, &[], constant(1, -42, false)).unwrap();
    assert_eq!(
        labels,
        Labels {
            data: LabelData::I32(vec![-42; 12]),
            width: 4,
            height: 3,
        }
    );
}

#[test]
fn class_id_string_class_map_lookup() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let mut map = HashMap::new();
    map.insert("forest".to_string(), 10);
    map.insert("water".to_string(), 20);
    let mode = || BurnMode::ClassId {
        attribute: "landcover",
        class_map: Some(&map),
        background: -1,
        all_touched: false,
        merge: BurnMerge::Last,
    };

    let f_forest = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]),
        vec![("landcover", ZoneValue::String("forest".into()))],
    );
    let f_water = feat(
        ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]),
        vec![("landcover", ZoneValue::String("water".into()))],
    );
    let data = unwrap_i32(burn(&grid, &[f_forest, f_water], mode()).unwrap());
    assert_eq!(data[0], 10);
    assert_eq!(data[3 * 4 + 3], 20);
    assert_eq!(data[3], -1);

    let f_unknown = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
        vec![("landcover", ZoneValue::String("urban".into()))],
    );
    let err = burn(&grid, &[f_unknown], mode()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    let msg = err.to_string();
    assert!(msg.contains("urban"), "{msg}");
    assert!(!msg.contains("expected 0.."), "{msg}");
}

#[test]
fn class_id_parses_scalar_zone_values() {
    let grid = planar(utm_grid(0.0, 1.0, 1.0), 1, 1);
    let cases = [
        (ZoneValue::Bool(true), 1),
        (ZoneValue::Bool(false), 0),
        (ZoneValue::UInt(42), 42),
        (ZoneValue::Float(3.0), 3),
        (ZoneValue::String(" -7 ".into()), -7),
    ];
    for (val, expected) in cases {
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
            vec![("cls", val)],
        );
        let data = unwrap_i32(burn(&grid, &[f], class_id("cls", 99, BurnMerge::Last)).unwrap());
        assert_eq!(data[0], expected);
    }

    let frac_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
        vec![("cls", ZoneValue::Float(1.5))],
    );
    let err = burn(&grid, &[frac_feat], class_id("cls", 99, BurnMerge::Last)).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    assert!(!err.to_string().contains("0..0"), "{err}");

    let bad_str = ZoneFeature::new(ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]))
        .with_property("cls", "not_a_number");
    let err = burn(&grid, &[bad_str], class_id("cls", 99, BurnMerge::Last)).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    assert!(!err.to_string().contains("0..0"), "{err}");
}

#[test]
fn exact_fractional_same_class_overlap_clamps_to_one() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 3.0, 4.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(1.0, 0.0, 4.0, 4.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let data = unwrap_f32(burn(&grid, &[f1, f2], fractional_classes("cls", 1, None)).unwrap());
    assert!(
        data.iter().all(|&v| (v - 1.0).abs() < 1e-5),
        "overlapping same-class polygons must clamp to 1.0, got {data:?}"
    );
}

#[test]
fn exact_fractional_rejects_out_of_range_class_index() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    for bad in [
        ZoneValue::Int(-1),
        ZoneValue::Int(3),
        ZoneValue::Int(1_i64 << 32),
        ZoneValue::UInt(1_u64 << 32),
        ZoneValue::UInt(u64::MAX),
        ZoneValue::Float(-1.0),
        ZoneValue::Float(1.5),
        ZoneValue::Float(3.0),
        ZoneValue::Float((1_u64 << 32) as f64),
        ZoneValue::Float(f64::MAX),
        ZoneValue::String("18446744073709551616".into()),
    ] {
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]),
            vec![("cls", bad.clone())],
        );
        let res = burn(&grid, &[f], fractional_classes("cls", 3, None));
        assert!(
            matches!(res, Err(Error::InvalidClassId { num_classes: 3, .. })),
            "expected InvalidClassId for {bad:?}, got {res:?}"
        );
    }

    // Non-finite Float attributes are skipped cleanly in both ClassId and FractionalClasses.
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 4.0, 4.0)]),
            vec![("cls", ZoneValue::Float(non_finite))],
        );
        let cls_out = unwrap_i32(
            burn(
                &grid,
                std::slice::from_ref(&f),
                class_id("cls", 7, BurnMerge::Last),
            )
            .unwrap(),
        );
        assert!(cls_out.iter().all(|&v| v == 7));
        let (frac_out, classes) =
            unwrap_fractions(burn(&grid, &[f], fractional_classes("cls", 3, None)).unwrap());
        assert_eq!(classes, 3);
        assert!(frac_out.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn instance_id_skips_null_geometry_without_incrementing() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let feats = [
        feat(ZoneGeometry::Null, vec![]),
        feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]),
            vec![],
        ),
        feat(ZoneGeometry::Null, vec![]),
        feat(
            ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]),
            vec![],
        ),
    ];
    let data = unwrap_u32(
        burn(
            &grid,
            &feats,
            BurnMode::InstanceId {
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap(),
    );
    assert_eq!(data[0], 1);
    assert_eq!(data[3 * 4 + 3], 2);
    assert_eq!(data[3], 0);
}

#[test]
fn instance_id_skips_empty_geometries_without_incrementing() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let feats = [
        feat(ZoneGeometry::Polygon(vec![]), vec![]),
        feat(
            ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0]]]),
            vec![],
        ),
        feat(ZoneGeometry::MultiPolygon(vec![]), vec![]),
        feat(ZoneGeometry::LineString(vec![]), vec![]),
        feat(ZoneGeometry::MultiLineString(vec![]), vec![]),
        feat(ZoneGeometry::MultiPoint(vec![]), vec![]),
        feat(ZoneGeometry::GeometryCollection(vec![]), vec![]),
        feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]),
            vec![],
        ),
        feat(ZoneGeometry::Polygon(vec![]), vec![]),
        feat(
            ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]),
            vec![],
        ),
    ];
    let data = unwrap_u32(
        burn(
            &grid,
            &feats,
            BurnMode::InstanceId {
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap(),
    );
    assert_eq!(data[0], 1);
    assert_eq!(data[3 * 4 + 3], 2);
    assert_eq!(data[3], 0);
}

#[test]
fn occupied_bits_multi_word_first_merge() {
    let grid = planar(utm_grid(0.0, 10.0, 1.0), 10, 10);
    // Feature 1 covers bottom rows (idx 70..100, in word 1 of OccupiedBits) with class 0 == background.
    // Feature 2 covers the entire grid with class 5.
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 3.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(5))],
    );
    let data = unwrap_i32(burn(&grid, &[f1, f2], class_id("cls", 0, BurnMerge::First)).unwrap());
    // Row 8, col 5 -> idx = 85 (> 64) must stay 0 (first feature).
    assert_eq!(data[8 * 10 + 5], 0);
    // Row 2, col 5 -> idx = 25 (only covered by f2) must be 5.
    assert_eq!(data[2 * 10 + 5], 5);
}

#[test]
fn geometry_collection_exceeding_max_depth_rejected() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let mut g = ZoneGeometry::Point([1.5, 1.5]);
    for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
        g = ZoneGeometry::GeometryCollection(vec![g]);
    }
    let res = burn(&grid, &[feat(g, vec![])], constant(1, 0, false));
    assert!(
        matches!(
            res,
            Err(Error::GeometryTooComplex {
                limit: MAX_GEOM_COLLECTION_DEPTH,
                ..
            })
        ),
        "{res:?}"
    );
    assert_eq!(res.unwrap_err().kind(), ErrorKind::LimitExceeded);
}

#[test]
fn geometry_collection_exceeding_max_leaves_rejected() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let leaves: Vec<ZoneGeometry> = (0..=MAX_LEAF_GEOMETRIES)
        .map(|_| ZoneGeometry::Point([1.5, 1.5]))
        .collect();
    let g = ZoneGeometry::GeometryCollection(leaves);
    let res = burn(&grid, &[feat(g, vec![])], constant(1, 0, false));
    assert!(
        matches!(
            res,
            Err(Error::GeometryTooComplex {
                limit: MAX_LEAF_GEOMETRIES,
                ..
            })
        ),
        "{res:?}"
    );
}

#[test]
fn non_square_pixel_affine_exact_fractional() {
    // Anisotropic pixels: 2m wide (a=2.0), 5m tall (e=-5.0), origin (100, 1020), 5x4 grid.
    let affine = Affine2D {
        a: 2.0,
        b: 0.0,
        c: 100.0,
        d: 0.0,
        e: -5.0,
        f: 1020.0,
    };
    let grid = planar(affine, 5, 4);
    // Polygon [101..107] x [1002.5..1017.5] maps to pixel box [0.5..3.5] x [0.5..3.5] => 9.0 px.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(101.0, 1002.5, 107.0, 1017.5)]),
        vec![],
    );
    let data = unwrap_f32(burn(&grid, &[f], BurnMode::FractionalForeground).unwrap());
    assert!((data[0] - 0.25).abs() < 1e-5); // corner (0,0)
    assert!((data[1] - 0.5).abs() < 1e-5); // top edge (1,0)
    assert!((data[5 + 1] - 1.0).abs() < 1e-5); // interior (1,1)
    assert_eq!(data[4], 0.0); // col 4 untouched
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 9.0).abs() < 1e-5, "expected 9.0 px, got {total}");
}

#[test]
fn south_up_affine_rasterization() {
    // South-up grid: e = +1.0, so world y increases with pixel row index.
    let affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };
    let grid = planar(affine, 4, 4);
    // Polygon [0..2] x [0..1] must land on row 0 (cols 0..2), NOT row 3.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 1.0)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn rotated_affine_rasterization() {
    // Axis-swapped affine: world_x = py, world_y = px.
    let affine = Affine2D {
        a: 0.0,
        b: 1.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };
    let grid = planar(affine, 4, 4);
    // World [0..1] x [0..3] => pixel py in [0..1], px in [0..3] => row 0, cols 0..3.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 3.0)]),
        vec![],
    );
    let data = unwrap_i32(burn(&grid, &[f], constant(1, 0, false)).unwrap());
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 1, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn cross_crs_geographic_to_utm_exact_fractional() {
    let grid = planar(utm_grid(500_000.0, 4_200_100.0, 10.0), 10, 10);
    // Interior 60m x 60m UTM square [500_020..500_080] x [4_200_020..4_200_080] = 36.0 px.
    let corners_utm = [
        (500_020.0, 4_200_020.0),
        (500_080.0, 4_200_020.0),
        (500_080.0, 4_200_080.0),
        (500_020.0, 4_200_080.0),
        (500_020.0, 4_200_020.0),
    ];
    let ring_ll: Vec<[f64; 2]> = corners_utm
        .iter()
        .map(|&(x, y)| {
            let (lon, lat) = local_to_lonlat(x, y);
            [lon, lat]
        })
        .collect();
    let f = feat(ZoneGeometry::Polygon(vec![ring_ll]), vec![]);
    let data = unwrap_f32(
        burn_with(
            &grid,
            &[f],
            BurnMode::FractionalForeground,
            &lonlat_to_local,
        )
        .unwrap(),
    );
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!(
        (total - 36.0).abs() < 0.05,
        "expected ~36.0 px for 60m x 60m reprojected square, got {total}"
    );
    assert!((data[5 * 10 + 5] - 1.0).abs() < 1e-4);
    assert_eq!(data[0], 0.0);
}

#[test]
fn cross_crs_mercator_point_to_geographic_grid() {
    // 4x4 geographic grid spanning lon [0..4], lat [0..4] (1 deg pixels, north-up).
    let affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 4.0,
    };
    let grid = geographic(affine, 4, 4);
    // Point at lon=2.5, lat=1.5 => col=2, row=2 in geographic grid.
    let (mx, my) = web_mercator_xy(2.5, 1.5);
    let f = feat(ZoneGeometry::Point([mx, my]), vec![]);
    let data =
        unwrap_i32(burn_with(&grid, &[f], constant(7, 0, false), &web_mercator_lonlat).unwrap());
    let mut expected = vec![0; 16];
    expected[2 * 4 + 2] = 7;
    assert_eq!(data, expected);
}

#[test]
fn exact_fractional_keeps_tiny_positive_coverage() {
    let grid = planar(utm_grid(0.0, 1.0, 1.0), 1, 1);
    let side = 2f64.powi(-20);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.25, 0.25, 0.25 + side, 0.25 + side)]),
        vec![],
    );
    let data = unwrap_f32(
        burn(
            &grid,
            std::slice::from_ref(&f),
            BurnMode::FractionalForeground,
        )
        .unwrap(),
    );
    assert_eq!(data, vec![2f32.powi(-40)]);
}

#[test]
fn inline_reproject_push_geometry_and_burn_features_work() {
    let grid = planar(utm_grid(0.0, 4.0, 1.0), 4, 4);
    let square = ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]);
    let props = std::collections::BTreeMap::from([("cls".to_string(), ZoneValue::Int(5))]);

    // Inline closure chaining with Burner::reproject (no intermediate `let` binding) + push_geometry.
    let mut burner = Burner::new(&grid, class_id("cls", 0, BurnMerge::Last))
        .unwrap()
        .reproject(|x, y| Some((x + 1.0, y + 1.0)));
    burner.push_geometry(&square, &props).unwrap();
    let labels = unwrap_i32(burner.finish().unwrap());
    // Shifted square covers [1..3] x [1..3] -> rows 1..3, cols 1..3.
    assert_eq!(labels[4 + 1], 5);
    assert_eq!(labels[2 * 4 + 2], 5);
    assert_eq!(labels[0], 0);

    // One-shot burn_features convenience helper.
    let feats = [ZoneFeature::new(square).with_property("cls", ZoneValue::Int(9))];
    let one_shot =
        unwrap_i32(burn_features(&grid, &feats, class_id("cls", 0, BurnMerge::Last)).unwrap());
    assert_eq!(one_shot[2 * 4], 9);
    assert_eq!(one_shot[3 * 4 + 1], 9);
    assert_eq!(one_shot[0], 0);
}

#[test]
fn discrete_burn_long_edge_avoids_global_t_cancellation_and_overflow() {
    let grid = planar(
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        },
        4,
        4,
    );
    // Half-plane x <= y / 2: at y = 0.5, 1.5, 2.5, 3.5 -> x = 0.25, 0.75, 1.25, 1.75.
    let expected = vec![0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0];
    for l in [1e16_f64, 1e20, 1e150] {
        let poly = ZoneGeometry::Polygon(vec![vec![
            [-l, -2.0 * l],
            [l, 2.0 * l],
            [-l, 2.0 * l],
            [-l, -2.0 * l],
        ]]);
        let got = unwrap_i32(burn(&grid, &[feat(poly, vec![])], constant(1, 0, false)).unwrap());
        assert_eq!(got, expected, "mismatch at L={l:e}");
    }
    // Extreme scale where y1 - y0 overflows f64::MAX.
    let l = 1e308_f64;
    let diag = ZoneGeometry::Polygon(vec![vec![[-l, -l], [l, l], [-l, l], [-l, -l]]]);
    let got = unwrap_i32(burn(&grid, &[feat(diag, vec![])], constant(1, 0, false)).unwrap());
    assert_eq!(got[4], 1);
    assert_eq!(got[12], 1);
    assert_eq!(got[3], 0);
}

#[test]
fn edge_x_at_y_is_orientation_invariant_and_accurate_on_asymmetric_long_edge() {
    let a = [-10_000_000_000_000_000.0_f64, -0.375];
    let b = [7_142_857_142_857_143.0_f64, 1.125];
    let x_ab = super::edge_x_at_y(a[0], a[1], b[0], b[1], 0.5);
    let x_ba = super::edge_x_at_y(b[0], b[1], a[0], a[1], 0.5);
    assert_eq!(x_ab.to_bits(), x_ba.to_bits());
    assert!(
        (x_ab - (1.0 / 12.0)).abs() < 1e-15,
        "expected 1/12, got {x_ab:?}"
    );
}

/// Independent per-center reference for #143. The old ceil(x - 0.5)
/// bounds assigned ties to the opposite side and ignored horizontal spans.
fn center_fill_bruteforce(poly: &[Vec<[f64; 2]>], window: RasterWindow) -> Vec<(usize, usize)> {
    let RasterWindow {
        c0,
        r0,
        win_w,
        win_h,
        ..
    } = window;
    let mut out = Vec::new();
    let (mut lo_r, mut hi_r) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[_, py] in poly.first().into_iter().flatten() {
        lo_r = lo_r.min(py);
        hi_r = hi_r.max(py);
    }
    if !lo_r.is_finite() {
        return out;
    }
    let row_start = (lo_r.floor() as isize).max(r0 as isize) as usize;
    let row_end = ((hi_r.ceil() as isize).min((r0 + win_h) as isize)).max(0) as usize;
    let mut xs = Vec::new();
    for row in row_start..row_end {
        let y = row as f64 + 0.5;
        xs.clear();
        for ring in poly {
            let n = ring.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let [x0, y0] = ring[i];
                let [x1, y1] = ring[(i + 1) % n];
                if y0 == y && y1 == y && x1 < x0 {
                    for col in c0..c0 + win_w {
                        let x = col as f64 + 0.5;
                        if x1 < x && x <= x0 {
                            out.push((col, row));
                        }
                    }
                }
                if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                    xs.push(edge_x_at_y(x0, y0, x1, y1, y));
                }
            }
        }
        if xs.len() < 2 {
            continue;
        }
        xs.sort_unstable_by(f64::total_cmp);
        for &[x_lo, x_hi] in xs.as_chunks::<2>().0 {
            for col in c0..c0 + win_w {
                let x = col as f64 + 0.5;
                if x_lo < x && x <= x_hi {
                    out.push((col, row));
                }
            }
        }
    }
    out.sort_unstable_by_key(|&(c, r)| (r, c));
    out.dedup();
    out
}

fn assert_center_fill_parity(name: &str, poly: &[Vec<[f64; 2]>], window: RasterWindow) {
    let mut got = Vec::new();
    let mut scratch = CenterFillScratch::default();
    fill_polygon_center(poly, window, &mut scratch, &mut |c, r| got.push((c, r)));
    // A horizontal span can overlap the parity fill. Compare pixel sets.
    got.sort_unstable_by_key(|&(c, r)| (r, c));
    got.dedup();
    assert_eq!(got, center_fill_bruteforce(poly, window), "{name}");
}

#[test]
fn center_fill_active_edge_sweep_matches_bruteforce() {
    let w = |c0, r0, win_w, win_h| RasterWindow {
        c0,
        r0,
        win_w,
        win_h,
        width: c0 + win_w,
        height: r0 + win_h,
    };
    let full = w(0, 0, 64, 64);
    let mut cases: Vec<(&str, Vec<Vec<[f64; 2]>>)> = Vec::new();
    // Concave "comb" with many teeth.
    let mut comb = vec![[1.0, 1.0], [60.0, 1.0], [60.0, 30.0]];
    for k in 0..10 {
        let x = 58.0 - 6.0 * k as f64;
        comb.push([x, 30.0]);
        comb.push([x - 1.5, 8.3 + k as f64]);
        comb.push([x - 3.0, 30.0]);
    }
    comb.push([1.0, 30.0]);
    cases.push(("concave comb", vec![comb]));
    // Outer ring with two holes, one touching the outer ring at a vertex.
    cases.push((
        "holes",
        vec![
            vec![[2.0, 2.0], [50.0, 2.0], [50.0, 50.0], [2.0, 50.0]],
            vec![[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]],
            vec![[30.5, 10.5], [40.5, 12.0], [35.0, 30.0]],
            vec![[2.0, 40.0], [8.0, 36.0], [8.0, 44.0]],
        ],
    ));
    // Bow-tie (self-touching at a vertex) and self-overlapping star.
    cases.push((
        "bowtie",
        vec![vec![
            [5.0, 5.0],
            [30.0, 30.0],
            [30.0, 5.0],
            [5.0, 30.0],
            [17.5, 17.5],
        ]],
    ));
    cases.push((
        "pentagram",
        vec![
            (0..5)
                .map(|k| {
                    let a = (k * 2) as f64 * std::f64::consts::TAU / 5.0;
                    [32.0 + 28.0 * a.cos(), 32.0 + 28.0 * a.sin()]
                })
                .collect(),
        ],
    ));
    // Vertices exactly on scanline centres, horizontal edges, duplicate vertices.
    cases.push((
        "on-scanline",
        vec![vec![
            [3.0, 4.5],
            [3.0, 4.5],
            [20.0, 4.5],
            [20.0, 12.5],
            [11.0, 20.5],
            [3.0, 12.5],
        ]],
    ));
    cases.push(("clipped horizontal", vec![rect(-2.5, 4.5, 49.5, 20.5)]));
    // Tall thin sliver, and a tall thin zig-zag.
    cases.push((
        "tall thin",
        vec![vec![[10.0, 0.2], [10.3, 0.2], [10.3, 63.9], [10.0, 63.9]]],
    ));
    cases.push((
        "zigzag",
        vec![
            (0..64)
                .map(|i| [20.0 + (i % 2) as f64 * 0.7, i as f64])
                .chain(
                    (0..64)
                        .rev()
                        .map(|i| [21.5 + (i % 2) as f64 * 0.7, i as f64]),
                )
                .collect(),
        ],
    ));
    // Degenerate / partially invalid input.
    cases.push(("degenerate", vec![vec![[1.0, 1.0], [5.0, 5.0]]]));
    cases.push((
        "nan",
        vec![vec![[1.0, 1.0], [5.0, f64::NAN], [9.0, 9.0], [2.0, 12.0]]],
    ));
    // Pseudo-random star polygons (xorshift, deterministic).
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..40 {
        let n = 3 + (rnd() * 40.0) as usize;
        let ring: Vec<[f64; 2]> = (0..n).map(|_| [rnd() * 64.0, rnd() * 64.0]).collect();
        let hole: Vec<[f64; 2]> = (0..4).map(|_| [rnd() * 64.0, rnd() * 64.0]).collect();
        cases.push(("random", vec![ring, hole]));
    }
    let windows = [full, w(10, 7, 30, 25), w(0, 40, 64, 30), w(60, 0, 4, 64)];
    for (name, poly) in &cases {
        for win in windows {
            assert_center_fill_parity(name, poly, win);
        }
    }
}
