//! Stored-sample precision regressions for #130.
use exactcover::{
    BandData, BandStatsAcc, Grid, GridKind, PolygonMask, SampleType, StatCount, StatsOptions,
    TileRegion, ValueTransform, ZoneGeometry,
};

fn check(acc: BandStatsAcc, n: usize, count: usize, sum: f64) {
    let stats = acc.finish(n, &StatsOptions::default()).unwrap();
    assert_eq!(stats.count, StatCount::Int(count));
    assert_eq!(stats.sum, sum);
    assert_eq!(stats.mean, Some(sum / count as f64));
}

#[test]
fn decimal_nodata_dense_and_polygon_masked() {
    let grid = Grid::from_bbox([0., 0., 2., 1.], 2, 1, GridKind::Planar).unwrap();
    let polygon = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0., 0.],
        [2., 0.],
        [2., 1.],
        [0., 1.],
        [0., 0.],
    ]]))
    .unwrap();
    let coverage = polygon.project(&grid).coverage().unwrap();
    let mask = [0, 1].map(|x| u8::from(coverage.at(x, 0) > 0.0));
    assert_eq!(mask, [1, 1]);

    let tile = BandData::from(&[0.1_f32, 2.0]);
    let region = TileRegion::dense(2, 1);
    let transform = ValueTransform::IDENTITY.with_nodata(0.1);
    let mut dense = BandStatsAcc::new(SampleType::Float32, transform, 2);
    dense.push_tile(&tile, region).unwrap();
    check(dense, 2, 1, 2.0);
    let mut masked = BandStatsAcc::new(SampleType::Float32, transform, 2);
    masked.push_tile_masked(&tile, region, &mask).unwrap();
    check(masked, 2, 1, 2.0);
}

#[test]
fn float32_nodata_before_scaling_and_at_range_limits() {
    let max = f64::from(f32::MAX);
    for (nd, v) in [
        (0.1, 0.1_f32),
        (-999.9, -999.9),
        (1e-45, f32::from_bits(1)),
        (-0., 0.),
        (0., -0.),
        (max, f32::MAX),
    ] {
        let t = ValueTransform::IDENTITY.with_nodata(nd);
        check(BandStatsAcc::from_f32_vec(vec![v, 2.], t), 2, 1, 2.);
        let scaled = t.with_scale_offset(2., 1.).unwrap();
        check(BandStatsAcc::from_f32_vec(vec![v, 2.], scaled), 2, 1, 5.);
        let mut acc = BandStatsAcc::new(SampleType::Float32, scaled, 2);
        acc.push_tile_coords(&BandData::from(&[v, 2.]), 2, &[0, 1], &[0])
            .unwrap();
        check(acc, 2, 1, 5.);
    }
    for nd in [
        1e100,
        -1e100,
        max.next_up(),
        -max.next_up(),
        f64::NAN,
        f64::INFINITY,
    ] {
        let t = ValueTransform::IDENTITY.with_nodata(nd);
        let v = f32::MAX.copysign(nd as f32);
        let acc =
            BandStatsAcc::from_f32_vec(vec![v, f32::NAN, f32::INFINITY, f32::NEG_INFINITY], t);
        check(acc, 4, 1, f64::from(v));
    }
}

#[test]
fn float64_and_integer_overrides_stay_exact() {
    let t = ValueTransform::IDENTITY.with_nodata(0.1);
    let widened = f64::from(0.1_f32);
    check(
        BandStatsAcc::from_f64_vec(vec![0.1, widened], t),
        2,
        1,
        widened,
    );
    let mut acc = BandStatsAcc::new(SampleType::Float64, t, 2);
    acc.push_tile(&BandData::from(&[0.1, widened]), TileRegion::dense(2, 1))
        .unwrap();
    check(acc, 2, 1, widened);

    let mut acc = BandStatsAcc::new(
        SampleType::Uint8,
        ValueTransform::IDENTITY.with_nodata(1.0_f64.next_up()),
        2,
    );
    let tile = BandData::U8 {
        data: std::borrow::Cow::Borrowed(&[1, 2]),
        nodata: None,
    };
    acc.push_tile_coords(&tile, 2, &[0, 1], &[0]).unwrap();
    check(acc, 2, 2, 3.);
}

#[test]
fn strided_float32_tiles_use_stored_precision_across_accumulators() {
    let t = ValueTransform::IDENTITY.with_nodata(0.1);
    let tile = BandData::from(&[0.1_f32, 99., 2.]);
    let region = TileRegion::dense(3, 1).strided(0, 0, std::num::NonZeroUsize::new(2).unwrap());
    for sample in [
        SampleType::Float32,
        SampleType::Float64,
        SampleType::Uint8,
        SampleType::Uint16,
    ] {
        let mut acc = BandStatsAcc::new(sample, t, 2);
        acc.push_tile(&tile, region).unwrap();
        check(acc, 2, 1, 2.);
    }
}
