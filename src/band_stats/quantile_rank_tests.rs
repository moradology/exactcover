use std::num::NonZeroUsize;

use super::test_json::stats_json;
use super::{
    Acc, BandStatsAcc, DtypeRule, Histogram, HistogramSpec, StatCount, StatScalar, StatsOptions,
    TileRegion, ValueTransform, quantile_linear_type7, quantile_linear_type7_f32, quantile_rank,
    weighted_step_stats,
};
use crate::band_data::{BandData, SampleType};

/// An accumulator over pre-filled storage, as if `sample` tiles had been pushed into it.
fn with_storage(acc: Acc, transform: ValueTransform, sample: SampleType) -> BandStatsAcc {
    BandStatsAcc {
        acc,
        transform,
        dtype: DtypeRule::Sample(sample),
    }
}

fn u8_storage(h: [u64; 256], transform: ValueTransform) -> BandStatsAcc {
    with_storage(Acc::HistU8(Box::new(h)), transform, SampleType::Uint8)
}

fn scaled(scale: f64, offset: f64) -> ValueTransform {
    ValueTransform::IDENTITY
        .with_scale_offset(scale, offset)
        .unwrap()
}

#[test]
fn ranks_are_rio_tilers() {
    // An even count's median is its lower middle value; an odd count's, its middle one.
    assert_eq!(quantile_rank(4, 0.5), 1);
    assert_eq!(quantile_rank(5, 0.5), 2);
    assert_eq!(quantile_rank(65536, 0.5), 32767);
    // A whole `q * n` is that many values in: the last of them.
    assert_eq!(quantile_rank(100, 0.02), 1);
    assert_eq!(quantile_rank(65536, 0.25), 16383);
    // Otherwise the value whose count first passes it.
    assert_eq!(quantile_rank(50577, 0.02), 1011);
    assert_eq!(quantile_rank(50577, 0.98), 49565);
    assert_eq!(
        (
            quantile_rank(1, 0.5),
            quantile_rank(0, 0.5),
            quantile_rank(7, 0.0),
            quantile_rank(7, 1.0)
        ),
        (0, 0, 0, 6)
    );
}

#[test]
fn linear_type7_matches_numpy() {
    let vals = [0.0f64, 10.0, 20.0, 30.0, 40.0];
    assert!((quantile_linear_type7(&vals, 0.0) - 0.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.25) - 10.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.5) - 20.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 1.0) - 40.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.125) - 5.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&[42.0], 0.5) - 42.0).abs() < 1e-12);
    assert!(quantile_linear_type7::<f64>(&[], 0.5).is_nan());

    let vals32 = [0.0f32, 10.0, 20.0, 30.0, 40.0];
    assert!((quantile_linear_type7_f32(&vals32, 0.125) - 5.0).abs() < 1e-12);
    assert!((quantile_linear_type7_f32(&[7.5f32], 0.98) - 7.5).abs() < 1e-12);
}

#[test]
fn push_tile_methods_guard_short_buffers_bad_coords_and_mismatched_variants() {
    let short_u8 = BandData::U8 {
        data: vec![1u8, 2, 3].into(),
        nodata: None,
    };
    let valid_u8 = BandData::U8 {
        data: vec![10u8, 20, 30, 40].into(),
        nodata: None,
    };
    let valid_f64 = BandData::F64(vec![1.5, 2.5, 3.5, 4.5].into());
    let valid_f32 = BandData::F32(vec![5.0f32, 10.0, 15.0, 20.0].into());
    let bad_rgb = BandData::RgbU8Channel {
        rgb: vec![1u8; 12].into(),
        channel: 3,
        nodata: None,
    };
    let rect = TileRegion::new(2, 2, 2);

    // push_tile_masked: short BandData, short mask, bad RGB channel. (A short `HistU16` is no
    // longer representable: its storage is a fixed-size array.)
    let mut acc_u8 = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
    assert!(
        acc_u8
            .push_tile_masked(&short_u8, rect, &[1, 1, 1, 1])
            .is_err()
    );
    assert!(matches!(
        acc_u8.push_tile_masked(&valid_u8, rect, &[1, 1]),
        Err(crate::Error::LengthMismatch {
            expected: 4,
            actual: 2,
            ..
        })
    ));
    assert!(
        acc_u8
            .push_tile_masked(&bad_rgb, rect, &[1, 1, 1, 1])
            .is_err()
    );

    // push_tile_coords: out-of-bounds coords, overflow
    let mut acc_f64 = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, 0);
    assert!(
        acc_f64
            .push_tile_coords(&valid_f64, 2, &[0, 5], &[0])
            .is_err()
    );
    assert!(
        acc_f64
            .push_tile_coords(&valid_f64, usize::MAX, &[0], &[2])
            .is_err()
    );

    // Strided regions: a zero step is unrepresentable (`NonZeroUsize`); a region reaching past
    // the buffer is rejected.
    let strided = TileRegion::new(2, 2, 3).strided(1, 0, NonZeroUsize::MIN);
    assert!(acc_f64.push_tile(&valid_f64, strided).is_err());

    // push_tile: short BandData returns Err
    assert!(acc_u8.push_tile(&short_u8, rect).is_err());

    // None of the rejected pushes accumulated anything.
    assert!(matches!(acc_u8.acc, Acc::HistU8(ref h) if h.iter().all(|&c| c == 0)));
    assert!(matches!(acc_f64.acc, Acc::Floats64(ref v) if v.is_empty()));

    // Valid mismatched accumulator/band combinations succeed without panicking
    let mut f64_from_u8 = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, 0);
    f64_from_u8
        .push_tile_masked(&valid_u8, rect, &[1, 0, 1, 1])
        .expect("Floats64 + U8 masked");
    assert!(matches!(f64_from_u8.acc, Acc::Floats64(ref v) if v == &[10.0, 30.0, 40.0]));

    let mut u8_from_f32 = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
    u8_from_f32
        .push_tile_coords(&valid_f32, 2, &[0, 1], &[1])
        .expect("HistU8 + F32 coords");
    assert!(matches!(u8_from_f32.acc, Acc::HistU8(ref h) if h[15] == 1 && h[20] == 1));

    let mut u16_from_u8 = BandStatsAcc::new(SampleType::Uint16, ValueTransform::IDENTITY, 0);
    u16_from_u8
        .push_tile_masked(&valid_u8, rect, &[1, 1, 1, 1])
        .expect("HistU16 + U8 masked");
    assert!(matches!(u16_from_u8.acc, Acc::HistU16(ref h) if h[10] == 1 && h[40] == 1));
}

#[test]
fn weighted_step_stats_edge_cases() {
    // 1. All-NaN / non-finite raster -> null summary stats, 0% valid.
    let opts = StatsOptions::default().with_percentiles([0.0, 50.0, 100.0]);
    let all_nan = stats_json(
        &weighted_step_stats(
            &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            &[1.0, 0.5, 0.25],
            &opts,
        )
        .unwrap(),
    );
    assert!(all_nan["min"].is_null());
    assert!(all_nan["max"].is_null());
    assert!(all_nan["mean"].is_null());
    assert!(all_nan["std"].is_null());
    assert!(all_nan["median"].is_null());
    assert!(all_nan["percentile_0"].is_null());
    assert!(all_nan["percentile_50"].is_null());
    assert_eq!(all_nan["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(all_nan["masked_pixels"].as_f64().unwrap(), 3.0);
    assert_eq!(all_nan["valid_percent"].as_f64().unwrap(), 0.0);

    // 2. Single-pixel raster with fractional weight.
    let single = stats_json(&weighted_step_stats(&[42.25], &[0.5], &opts).unwrap());
    assert_eq!(single["min"].as_f64().unwrap(), 42.25);
    assert_eq!(single["max"].as_f64().unwrap(), 42.25);
    assert_eq!(single["mean"].as_f64().unwrap(), 42.25);
    assert_eq!(single["median"].as_f64().unwrap(), 42.25);
    assert_eq!(single["std"].as_f64().unwrap(), 0.0);
    assert_eq!(single["count"].as_f64().unwrap(), 0.5);
    assert!((single["sum"].as_f64().unwrap() - 21.125).abs() < 1e-12);
    assert_eq!(single["unique"].as_f64().unwrap(), 1.0);
    assert_eq!(single["percentile_50"].as_f64().unwrap(), 42.25);

    // 3. Zero-weight pixels mixed with non-uniform weights: zero-weight cells are excluded,
    //    and step quantiles follow cumulative weight over covered cells.
    let weighted_opts =
        StatsOptions::default().with_percentiles([0.0, 10.0, 25.0, 50.0, 90.0, 100.0]);
    let weighted = stats_json(
        &weighted_step_stats(
            &[10.0, 20.0, 30.0, 40.0],
            &[-0.0, 0.25, 0.75, 0.0],
            &weighted_opts,
        )
        .unwrap(),
    );
    // count = 1.0, sum = 0.25*20 + 0.75*30 = 27.5, mean = 27.5
    assert_eq!(weighted["min"].as_f64().unwrap(), 20.0);
    assert_eq!(weighted["max"].as_f64().unwrap(), 30.0);
    assert_eq!(weighted["unique"].as_f64().unwrap(), 2.0);
    assert_eq!(weighted["valid_pixels"].as_f64().unwrap(), 2.0);
    assert_eq!(weighted["masked_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(weighted["valid_percent"].as_f64().unwrap(), 100.0);
    assert!((weighted["count"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((weighted["mean"].as_f64().unwrap() - 27.5).abs() < 1e-6);
    assert_eq!(weighted["percentile_0"].as_f64().unwrap(), 20.0);
    assert_eq!(weighted["percentile_10"].as_f64().unwrap(), 20.0);
    assert_eq!(weighted["percentile_25"].as_f64().unwrap(), 20.0);
    assert_eq!(weighted["percentile_50"].as_f64().unwrap(), 30.0);
    assert_eq!(weighted["percentile_90"].as_f64().unwrap(), 30.0);
    assert_eq!(weighted["percentile_100"].as_f64().unwrap(), 30.0);

    // 3b. All-zero coverage weights -> empty stats (no NaN mean/std), 0 masked/valid.
    let all_zero = weighted_step_stats(&[10.0, 20.0], &[0.0, 0.0], &weighted_opts).unwrap();
    assert!(all_zero.min.is_none());
    assert!(all_zero.max.is_none());
    assert!(all_zero.mean.is_none());
    assert!(all_zero.std.is_none());
    assert!(all_zero.median.is_none());
    assert!(all_zero.majority.is_none());
    assert!(all_zero.minority.is_none());
    assert_eq!(all_zero.count, StatCount::Float(0.0));
    assert_eq!(all_zero.valid_pixels, StatCount::Float(0.0));
    assert_eq!(all_zero.masked_pixels, StatCount::Float(0.0));
    assert_eq!(all_zero.valid_percent, 0.0);
    assert!(all_zero.percentiles.iter().all(|(_, v)| v.is_none()));

    // 3c. Masked/valid counts are computed over covered cells only.
    let partial = weighted_step_stats(
        &[10.0, 20.0, f64::NAN, 40.0],
        &[0.0, 0.5, 0.5, 0.0],
        &weighted_opts,
    )
    .unwrap();
    assert_eq!(partial.min, Some(StatScalar::F64(20.0)));
    assert_eq!(partial.max, Some(StatScalar::F64(20.0)));
    assert_eq!(partial.valid_pixels, StatCount::Float(1.0));
    assert_eq!(partial.masked_pixels, StatCount::Float(1.0));
    assert_eq!(partial.valid_percent, 50.0);

    // 3d. Negative or non-finite coverage weights return Error::InvalidMeasure
    //     (even when paired with a NaN value).
    for bad_w in [-0.1_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = weighted_step_stats(&[1.0, f64::NAN], &[1.0, bad_w], &opts).unwrap_err();
        assert!(
            matches!(
                err,
                crate::Error::InvalidMeasure {
                    what: "coverage",
                    ..
                }
            ),
            "expected InvalidMeasure for weight {bad_w}, got {err:?}"
        );
    }

    // 4. Categorical mode with explicit categories (including unseen category 99 and zero-weight cells).
    let cat_opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: Some(vec![1.0.into(), 2.0.into(), 99.0.into()]),
    });
    let cat = weighted_step_stats(
        &[2.0, 1.0, 2.0, 2.0, 3.0, 99.0],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        &cat_opts,
    )
    .unwrap();
    assert_eq!(
        cat.histogram,
        Some(Histogram::Categorical(vec![
            (1.0.into(), 1.0),
            (2.0.into(), 3.0),
            (99.0.into(), 0.0)
        ]))
    );
    assert_eq!(cat.majority, Some(StatScalar::F64(2.0)));
    assert_eq!(cat.minority, Some(StatScalar::F64(1.0)));
    assert_eq!(cat.unique, Some(StatCount::Float(3.0)));
}

#[test]
fn band_stats_acc_finish_all_nan_single_pixel_extreme_and_categorical() {
    let opts = StatsOptions::default().with_percentiles([0.0, 25.0, 50.0, 75.0, 100.0]);
    let finish = |acc: BandStatsAcc, denom: usize, opts: &StatsOptions| {
        stats_json(&acc.finish(denom, opts).unwrap())
    };

    // 1. All-NaN Floats and all-nodata HistU8 produce empty stats.
    let mut nan_slab = vec![f32::NAN; 4];
    nan_slab[1] = f32::INFINITY;
    let mut f_acc = BandStatsAcc::new(SampleType::Float32, ValueTransform::IDENTITY, 4);
    f_acc
        .push_tile(&BandData::F32(nan_slab.into()), TileRegion::new(2, 2, 2))
        .unwrap();
    let empty_f = finish(f_acc, 4, &opts);
    assert!(empty_f["min"].is_null());
    assert!(empty_f["mean"].is_null());
    assert_eq!(empty_f["valid_pixels"], 0);
    assert_eq!(empty_f["masked_pixels"], 4);

    let all_nd_u8 = BandData::U8 {
        data: vec![255u8; 4].into(),
        nodata: Some(255),
    };
    let mut u8_acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 4);
    u8_acc
        .push_tile(&all_nd_u8, TileRegion::new(2, 2, 2))
        .unwrap();
    let empty_u8 = finish(u8_acc, 4, &opts);
    assert!(empty_u8["min"].is_null());
    assert_eq!(empty_u8["valid_pixels"], 0);

    // 2. Single-pixel Floats64 and extreme f64 values (> 1e150) keep finite mean & std.
    let f64_acc = |vals: Vec<f64>| {
        with_storage(
            Acc::Floats64(vals),
            ValueTransform::IDENTITY,
            SampleType::Float64,
        )
    };
    let single_f64 = finish(f64_acc(vec![-7.5]), 1, &opts);
    assert_eq!(single_f64["min"], -7.5);
    assert_eq!(single_f64["max"], -7.5);
    assert_eq!(single_f64["mean"], -7.5);
    assert_eq!(single_f64["std"], 0.0);
    assert_eq!(single_f64["unique"], 1);

    let extreme = finish(f64_acc(vec![1e200, 3e200]), 2, &opts);
    let ext_mean = extreme["mean"].as_f64().unwrap();
    let ext_std = extreme["std"].as_f64().unwrap();
    assert!(ext_mean.is_finite() && ((ext_mean - 2e200) / 2e200).abs() < 1e-12);
    assert!(ext_std.is_finite() && ((ext_std - 1e200) / 1e200).abs() < 1e-12);

    // 3. HistU8 with negative unscale, nodata, categorical filter, and percentiles.
    let mut h = [0u64; 256];
    h[1] = 2; // unscaled: 1 * -2 + 10 = 8
    h[2] = 5; // unscaled: 2 * -2 + 10 = 6
    h[3] = 1; // unscaled: 3 * -2 + 10 = 4
    h[9] = 4; // excluded via nodata = 9.0
    let cat_opts = StatsOptions::default()
        .with_histogram(HistogramSpec::Categorical {
            categories: Some(vec![4.0.into(), 6.0.into()]),
        })
        .with_percentiles([0.0, 50.0, 100.0]);
    let neg_scale = scaled(-2.0, 10.0).with_nodata(9.0);
    let cat_json = finish(u8_storage(h, neg_scale), 12, &cat_opts);
    assert_eq!(cat_json["min"], 4.0);
    assert_eq!(cat_json["max"], 8.0);
    assert_eq!(cat_json["valid_pixels"], 8);
    assert_eq!(cat_json["masked_pixels"], 4);
    assert_eq!(cat_json["majority"], 6.0);
    assert_eq!(cat_json["minority"], 4.0);
    assert_eq!(cat_json["percentile_0"], 4.0);
    assert_eq!(cat_json["percentile_50"], 6.0);
    assert_eq!(cat_json["percentile_100"], 8.0);
    assert_eq!(cat_json["categories"]["4"], 1);
    assert_eq!(cat_json["categories"]["6"], 5);
    assert!(cat_json["categories"].get("8").is_none());

    // 4. Integer histogram collision: distinct raw values [1, 2] with tiny scale=1e-20 and
    //    offset=7 both round to 7.0 -> unique must be 1 and category "7" count must be 2.
    let mut h_collide = [0u64; 256];
    h_collide[1] = 1;
    h_collide[2] = 1;
    let collide_opts =
        StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories: None });
    let collide_json = finish(u8_storage(h_collide, scaled(1e-20, 7.0)), 2, &collide_opts);
    assert_eq!(collide_json["unique"], 1);
    assert_eq!(collide_json["categories"]["7"], 2);
    assert_eq!(collide_json["majority"], 7.0);
    assert_eq!(collide_json["minority"], 7.0);
    assert_eq!(collide_json["valid_pixels"], 2);

    // 5. High-precision f64 scale/offset on HistU8 does not narrow to f32.
    let mut h_f64 = [0u64; 256];
    h_f64[1] = 1;
    h_f64[2] = 1;
    let f64_json = finish(u8_storage(h_f64, scaled(1e-6, 100_000_000.0)), 2, &opts);
    assert_eq!(f64_json["unique"], 2);
    assert_eq!(f64_json["min"], 100_000_000.000_001);
    assert_eq!(f64_json["max"], 100_000_000.000_002);
}

#[test]
fn from_f32_vec_and_from_f64_vec_filter_nodata_and_apply_transform_in_place() {
    let tf = scaled(2.0, 10.0).with_nodata(-9999.0);
    let acc32 = BandStatsAcc::from_f32_vec(vec![1.0, f32::NAN, -9999.0, 3.0], tf);
    let st32 = acc32.finish(4, &StatsOptions::default()).unwrap();
    // Valid values after transform: 1*2+10 = 12, 3*2+10 = 16 -> mean 14.
    assert_eq!(st32.mean, Some(14.0));
    assert_eq!(st32.count, StatCount::Int(2));
    assert_eq!(st32.valid_percent, 50.0);

    let acc64 = BandStatsAcc::from_f64_vec(vec![1.0, f64::INFINITY, -9999.0, 3.0], tf);
    let st64 = acc64.finish(4, &StatsOptions::default()).unwrap();
    assert_eq!(st64.mean, Some(14.0));
    assert_eq!(st64.count, StatCount::Int(2));
    assert_eq!(st64.valid_percent, 50.0);
}

#[test]
fn tile_region_dense_with_row_stride_and_display_traits() {
    assert_eq!(TileRegion::dense(4, 3), TileRegion::new(4, 4, 3));
    assert_eq!(
        TileRegion::dense(4, 3).with_row_stride(8),
        TileRegion::new(8, 4, 3)
    );
    assert_eq!(StatScalar::F32(2.5).to_string(), "2.5");
    assert_eq!(StatScalar::F64(3.25).to_string(), "3.25");
    assert_eq!(StatCount::Int(7).to_string(), "7");
    assert_eq!(StatCount::Float(1.5).to_string(), "1.5");
}
