use std::num::NonZeroUsize;

use serde_json::{Value, json};

use super::test_json::stats_json;
use super::{
    Acc, BandStats, BandStatsAcc, CategoryStat, DtypeRule, GeomMeasure, Histogram, HistogramSpec,
    Sample, StatCount, StatScalar, StatsOptions, TileRegion, ValueTransform, dense_stats,
    f32_to_sortable_u32, quantile_linear_type7, quantile_linear_type7_f32, sort_f32_radix,
    sort_f64_radix, sortable_u32_to_f32, weighted_step_stats, zeroed_hist,
};
use crate::band_data::{BandData, SampleType};
use crate::histogram::HistDtype;

/// `dense_stats` as TiTiler-shaped JSON.
fn dense<T: Sample>(data: &[T], opts: &StatsOptions) -> Value {
    stats_json(&dense_stats(data, opts).unwrap())
}

/// `weighted_step_stats` as TiTiler-shaped JSON.
fn step(values: &[f64], coverage: &[f32], opts: &StatsOptions) -> Value {
    stats_json(&weighted_step_stats(values, coverage, opts).unwrap())
}

/// Finish an accumulator with the default options as TiTiler-shaped JSON.
fn finish_default(acc: BandStatsAcc, denom_pixels: usize) -> Value {
    stats_json(&acc.finish(denom_pixels, &StatsOptions::default()).unwrap())
}

/// An accumulator over pre-filled storage, as if `sample` tiles had been pushed into it.
fn with_storage(acc: Acc, transform: ValueTransform, sample: SampleType) -> BandStatsAcc {
    BandStatsAcc {
        acc,
        transform,
        dtype: DtypeRule::Sample(sample),
    }
}

fn hist_u8(h: [u64; 256]) -> Acc {
    Acc::HistU8(Box::new(h))
}

fn scaled(scale: f64, offset: f64) -> ValueTransform {
    ValueTransform::IDENTITY
        .with_scale_offset(scale, offset)
        .unwrap()
}

fn categorical(categories: Option<Vec<f64>>) -> StatsOptions {
    StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: categories.map(|v| v.into_iter().map(Into::into).collect()),
    })
}

fn bins(count: usize, range: Option<(f64, f64)>, dtype: Option<HistDtype>) -> StatsOptions {
    StatsOptions::default().with_histogram(HistogramSpec::Bins {
        count,
        range,
        dtype,
    })
}

// -------------------------------------------------------------------------
// Unweighted vs weighted summary statistics
// -------------------------------------------------------------------------

#[test]
fn f32_unweighted_summary_statistics_match_analytical_values() {
    // Classic textbook dataset: n=8, sum=40, mean=5, var=4, std=2.
    // Sorted: [2, 4, 4, 4, 5, 5, 7, 9]; quantile_rank(8, 0.5) = 3 -> median = 4.
    let data = [7.0f32, 4.0, 2.0, 9.0, 5.0, 4.0, 5.0, 4.0];
    let typed = dense_stats(&data, &StatsOptions::default()).unwrap();
    assert_eq!(typed.min, Some(StatScalar::F32(2.0)));
    assert_eq!(typed.count, StatCount::Int(8));
    assert_eq!(typed.measure, GeomMeasure::None);
    assert!(!typed.residual_pixel_set);
    let stats = stats_json(&typed);

    assert_eq!(stats["min"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 9.0);
    assert!((stats["sum"].as_f64().unwrap() - 40.0).abs() < 1e-12);
    assert!((stats["mean"].as_f64().unwrap() - 5.0).abs() < 1e-12);
    assert!((stats["std"].as_f64().unwrap() - 2.0).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 4.0);
    assert_eq!(stats["majority"].as_f64().unwrap(), 4.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["unique"], 5);
    assert_eq!(stats["count"], 8);
    assert_eq!(stats["valid_pixels"], 8);
    assert_eq!(stats["masked_pixels"], 0);
    assert_eq!(stats["valid_percent"], 100.0);
}

#[test]
fn f64_unweighted_preserves_precision_beyond_f32_mantissa() {
    // Values above 2^24 (16_777_216) cannot be represented distinctly in f32.
    let data = [16_777_217.0f64, 16_777_218.0, 16_777_219.0];
    let typed = dense_stats(&data, &StatsOptions::default()).unwrap();
    assert_eq!(typed.min, Some(StatScalar::F64(16_777_217.0)));
    let stats = stats_json(&typed);

    assert_eq!(stats["min"].as_f64().unwrap(), 16_777_217.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 16_777_219.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 16_777_218.0);
    assert_eq!(stats["sum"].as_f64().unwrap(), 50_331_654.0);
    assert!((stats["std"].as_f64().unwrap() - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 16_777_218.0);
    assert_eq!(stats["unique"], 3);
}

#[test]
fn weighted_step_summary_statistics_match_analytical_values() {
    // Weights [0.25, 0.25, 0.5] sum to 1.0 (exact in f32).
    // mean = 0.25*10 + 0.25*20 + 0.5*40 = 2.5 + 5 + 20 = 27.5
    // var  = 0.25*(17.5)^2 + 0.25*(7.5)^2 + 0.5*(12.5)^2
    //      = 76.5625 + 14.0625 + 78.125 = 168.75
    let values = [10.0, 20.0, 40.0];
    let coverage = [0.25f32, 0.25, 0.5];
    let stats = step(&values, &coverage, &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 40.0);
    assert!((stats["count"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!((stats["sum"].as_f64().unwrap() - 27.5).abs() < 1e-12);
    assert!((stats["mean"].as_f64().unwrap() - 27.5).abs() < 1e-12);
    assert!((stats["std"].as_f64().unwrap() - 168.75f64.sqrt()).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["unique"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["valid_percent"].as_f64().unwrap(), 100.0);
}

#[test]
fn weighted_step_rejects_length_mismatch_and_invalid_histogram() {
    let err = weighted_step_stats(&[1.0, 2.0], &[1.0], &StatsOptions::default()).unwrap_err();
    assert!(matches!(
        err,
        crate::Error::LengthMismatch {
            expected: 2,
            actual: 1,
            ..
        }
    ));
    let bad_edges = StatsOptions::default().with_histogram(HistogramSpec::Edges(vec![1.0]));
    assert!(weighted_step_stats(&[1.0], &[1.0], &bad_edges).is_err());
}

#[test]
fn band_stats_json_emits_optional_zonal_fields() {
    let mut stats = BandStats::empty(
        StatCount::Float(0.0),
        &StatsOptions::default(),
        HistDtype::Float64,
    );
    // Not a zonal result: no measure keys, and no `description` (removed with TiTiler shaping).
    let json = stats_json(&stats);
    assert!(json.get("area").is_none());
    assert!(json.get("length").is_none());
    assert!(json.get("category_areas").is_none());
    assert!(json.get("description").is_none());

    // Zonal results carry fractional (coverage-sum) counts.
    stats.count = StatCount::Float(4.0);
    stats.measure = GeomMeasure::Polygon {
        area_m2: Some(500.0),
    };
    stats.categories = Some(vec![CategoryStat {
        value: 1.0.into(),
        count: 2.0,
        area_m2: Some(250.0),
    }]);
    stats.histogram = Some(Histogram::Numeric {
        counts: vec![1.5, 2.5],
        edges: vec![0.0, 1.0, 2.0],
    });
    stats.min = Some(StatScalar::F64(0.5));

    let json = stats_json(&stats);
    assert_eq!(json["area"], 500.0);
    assert_eq!(json["category_areas"]["1"], 250.0);
    assert_eq!(json["min"], 0.5);
    assert_eq!(json["histogram"], json!([[1.5, 2.5], [0.0, 1.0, 2.0]]));

    // A polygon without a known area serialises `"area": null`; lines add their length.
    stats.measure = GeomMeasure::Polygon { area_m2: None };
    assert!(stats_json(&stats)["area"].is_null());
    stats.measure = GeomMeasure::Line { length_m: 42.5 };
    let json = stats_json(&stats);
    assert!(json["area"].is_null());
    assert_eq!(json["length"], 42.5);
    stats.measure = GeomMeasure::None;
    assert!(stats_json(&stats).get("area").is_none());
}

// -------------------------------------------------------------------------
// Percentiles
// -------------------------------------------------------------------------

#[test]
fn rio_tiler_percentiles_are_p2_and_p98() {
    let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
    let stats = dense(&data, &StatsOptions::rio_tiler());

    // quantile_rank(100, 0.02) = 1 -> 2.0; quantile_rank(100, 0.98) = 97 -> 98.0.
    assert_eq!(stats["percentile_2"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["percentile_98"].as_f64().unwrap(), 98.0);
    assert!(stats.get("percentile_50").is_none());
}

#[test]
fn custom_and_fractional_percentiles_format_keys_and_clamp_bounds() {
    let data = [10.0f32, 20.0, 30.0, 40.0, 50.0];
    let opts = StatsOptions::default().with_percentiles([-10.0, 0.0, 12.5, 50.0, 100.0, 150.0]);
    let stats = dense(&data, &opts);

    assert_eq!(stats["percentile_-10"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_0"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_50"].as_f64().unwrap(), 30.0);
    assert_eq!(stats["percentile_100"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["percentile_150"].as_f64().unwrap(), 50.0);
}

#[test]
fn single_element_percentiles_all_equal_the_element() {
    let opts = StatsOptions::default().with_percentiles([0.0, 2.0, 50.0, 98.0, 100.0]);
    let stats = dense(&[7.25f32], &opts);

    for key in [
        "percentile_0",
        "percentile_2",
        "percentile_50",
        "percentile_98",
        "percentile_100",
    ] {
        assert_eq!(stats[key].as_f64().unwrap(), 7.25, "mismatch at {key}");
    }
}

#[test]
fn constant_value_percentiles_and_zero_std() {
    let data = [5.0f32; 20];
    let stats = dense(&data, &StatsOptions::rio_tiler());

    assert_eq!(stats["min"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["median"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["std"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["unique"], 1);
    assert_eq!(stats["percentile_2"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["percentile_98"].as_f64().unwrap(), 5.0);
}

#[test]
fn weighted_step_p100_reaches_the_last_tiny_mass() {
    let opts = StatsOptions::default().with_percentiles([100.0]);
    let w = 2.0_f32.powi(-25);
    let stats = step(&[1., 2., 3.], &[1., w, w], &opts);
    assert_eq!(stats["percentile_100"], 3.0);
}

#[test]
fn weighted_step_percentiles_follow_cumulative_coverage() {
    // Exact dyadic weights -> cumulative [0.125, 0.375, 0.625, 1.0].
    let values = [100.0, 200.0, 300.0, 400.0];
    let coverage = [0.125f32, 0.25, 0.25, 0.375];
    let opts = StatsOptions::default().with_percentiles([10.0, 12.5, 25.0, 50.0, 75.0]);
    let stats = step(&values, &coverage, &opts);

    assert_eq!(stats["percentile_10"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["percentile_25"].as_f64().unwrap(), 200.0);
    assert_eq!(stats["percentile_50"].as_f64().unwrap(), 300.0);
    assert_eq!(stats["percentile_75"].as_f64().unwrap(), 400.0);
}

#[test]
fn quantile_linear_type7_clamps_out_of_range_probabilities() {
    let vals64 = [10.0f64, 20.0, 30.0];
    assert_eq!(quantile_linear_type7(&vals64, -0.5), 10.0);
    assert_eq!(quantile_linear_type7(&vals64, 1.5), 30.0);

    let vals32 = [10.0f32, 20.0, 30.0];
    assert_eq!(quantile_linear_type7_f32(&vals32, -0.25), 10.0);
    assert_eq!(quantile_linear_type7_f32(&vals32, 2.0), 30.0);
}

// -------------------------------------------------------------------------
// Histograms
// -------------------------------------------------------------------------

#[test]
fn histogram_rio_tiler_auto_bins_counts_and_right_endpoint() {
    let data = [0.0f32, 1.0, 2.0, 5.0, 9.5, 10.0];
    let stats = dense(&data, &StatsOptions::rio_tiler());

    let counts = stats["histogram"][0].as_array().unwrap();
    let edges = stats["histogram"][1].as_array().unwrap();
    assert_eq!(edges.len(), 11);
    assert_eq!(edges[0].as_f64().unwrap(), 0.0);
    assert_eq!(edges[10].as_f64().unwrap(), 10.0);
    assert_eq!(
        counts
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![1, 1, 1, 0, 0, 1, 0, 0, 0, 2]
    );
}

#[test]
fn histogram_explicit_bins_and_range_drops_out_of_range() {
    let data = [-5.0f32, 0.0, 1.5, 3.9, 4.0, 8.0, 12.0];
    let stats = dense(&data, &bins(4, Some((0.0, 8.0)), None));

    assert_eq!(
        stats["histogram"],
        json!([[2, 1, 1, 1], [0.0, 2.0, 4.0, 6.0, 8.0]])
    );
}

#[test]
fn histogram_explicit_edges_use_uneven_bins() {
    let data = [-1.0f32, 0.0, 0.5, 1.0, 4.9, 5.0, 10.0, 11.0];
    let opts =
        StatsOptions::default().with_histogram(HistogramSpec::Edges(vec![0.0, 1.0, 5.0, 10.0]));
    let stats = dense(&data, &opts);

    assert_eq!(
        stats["histogram"],
        json!([[2, 2, 2], [0.0, 1.0, 5.0, 10.0]])
    );
}

#[test]
fn invalid_histogram_requests_are_rejected() {
    for spec in [
        HistogramSpec::Edges(vec![1.0]),
        HistogramSpec::Edges(vec![0.0, f64::NAN]),
        HistogramSpec::Edges(vec![2.0, 1.0]),
        HistogramSpec::Bins {
            count: 4,
            range: Some((1.0, 0.0)),
            dtype: None,
        },
        HistogramSpec::Bins {
            count: 4,
            range: Some((0.0, f64::INFINITY)),
            dtype: None,
        },
    ] {
        let opts = StatsOptions::default().with_histogram(spec.clone());
        assert!(dense_stats(&[1.0f32], &opts).is_err(), "{spec:?}");
    }
}

#[test]
fn histogram_hist_dtype_controls_edge_precision() {
    let data = [0.0f32, 0.5, 1.0];
    let edges_of = |dtype| -> Vec<f64> {
        match dense_stats(&data, &bins(3, None, Some(dtype)))
            .unwrap()
            .histogram
        {
            Some(Histogram::Numeric { edges, .. }) => edges,
            other => panic!("expected numeric histogram, got {other:?}"),
        }
    };
    let edges_f32 = edges_of(HistDtype::Float32);
    let edges_f64 = edges_of(HistDtype::Float64);

    assert_eq!(edges_f32.len(), 4);
    assert_eq!(edges_f64.len(), 4);
    // Float32 rounds 1/3 to f32 precision; Float64 retains full f64 precision.
    assert_eq!(edges_f32[1], f64::from(1.0f32 / 3.0f32));
    assert_eq!(edges_f64[1], 1.0f64 / 3.0f64);
    assert_ne!(edges_f32[1], edges_f64[1]);
}

#[test]
fn histogram_constant_values_widens_range_by_half() {
    let data = [5.0f32, 5.0, 5.0];
    let stats = dense(
        &data,
        &StatsOptions::default().with_histogram(HistogramSpec::bins(2)),
    );

    assert_eq!(stats["histogram"], json!([[0, 3], [4.5, 5.0, 5.5]]));
}

#[test]
fn weighted_step_histogram_supports_explicit_edges() {
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Edges(vec![0.0, 10.0, 20.0]));
    let stats =
        weighted_step_stats(&[5.0, 15.0, 20.0, 25.0], &[1.0, 1.0, 1.0, 1.0], &opts).unwrap();

    assert_eq!(
        stats.histogram,
        Some(Histogram::Numeric {
            counts: vec![1.0, 2.0],
            edges: vec![0.0, 10.0, 20.0],
        })
    );
}

// -------------------------------------------------------------------------
// Categorical mode
// -------------------------------------------------------------------------

#[test]
fn categorical_f32_unfiltered_reports_all_classes_and_histogram() {
    let data = [3.0f32, 1.0, 3.0, 2.0, 1.0, 3.0];
    let stats = dense(&data, &categorical(None));

    assert_eq!(stats["categories"], json!({"1": 2, "2": 1, "3": 3}));
    assert_eq!(stats["histogram"], json!([[2, 1, 3], [1, 2, 3]]));
    assert_eq!(stats["majority"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["unique"], 3);

    // An empty category list behaves like no filter.
    assert_eq!(dense(&data, &categorical(Some(Vec::new()))), stats);
}

#[test]
fn categorical_f32_filtered_includes_missing_zero_in_histogram_and_excludes_unlisted() {
    let data = [1.0f32, 2.0, 2.0, 3.0];
    let stats = dense(&data, &categorical(Some(vec![2.0, 99.0])));

    assert_eq!(stats["categories"], json!({"2": 2, "99": 0}));
    assert!(stats["categories"].get("1").is_none());
    assert!(stats["categories"].get("3").is_none());
    assert_eq!(stats["histogram"], json!([[2, 0], [2, 99]]));
}

#[test]
fn categorical_fractional_values_preserve_float_keys() {
    let data = [1.5f32, 2.5, 1.5];
    let stats = dense(&data, &categorical(None));

    assert_eq!(stats["categories"], json!({"1.5": 2, "2.5": 1}));
    assert_eq!(stats["histogram"], json!([[2, 1], [1.5, 2.5]]));
}

#[test]
fn categorical_weighted_step_unfiltered_uses_sorted_observed_keys() {
    let stats =
        weighted_step_stats(&[3.0, 1.0, 3.0], &[0.5, 1.0, 0.5], &categorical(None)).unwrap();

    assert_eq!(
        stats.histogram,
        Some(Histogram::Categorical(vec![
            (1.0.into(), 1.0),
            (3.0.into(), 2.0)
        ]))
    );
}

#[test]
fn empty_categorical_band_stats_has_empty_categories_and_histogram() {
    let stats = dense::<f32>(&[], &categorical(None));

    assert_eq!(stats["categories"], json!({}));
    assert_eq!(stats["histogram"], json!([[], []]));
    assert_eq!(stats["valid_pixels"], 0);
}

// -------------------------------------------------------------------------
// Nodata / NaN / ±Inf / empty / masked edge cases
// -------------------------------------------------------------------------

#[test]
fn empty_f32_and_f64_inputs_produce_null_stats() {
    let opts = StatsOptions::rio_tiler();
    for stats in [dense::<f32>(&[], &opts), dense::<f64>(&[], &opts)] {
        assert!(stats["min"].is_null());
        assert!(stats["max"].is_null());
        assert!(stats["mean"].is_null());
        assert!(stats["std"].is_null());
        assert!(stats["median"].is_null());
        assert!(stats["percentile_2"].is_null());
        assert!(stats["percentile_98"].is_null());
        assert_eq!(stats["count"], 0);
        assert_eq!(stats["sum"], 0.0);
        assert_eq!(stats["unique"], 0);
        assert_eq!(stats["valid_pixels"], 0);
        assert_eq!(stats["masked_pixels"], 0);
        assert_eq!(stats["valid_percent"], 0.0);
        assert_eq!(stats["histogram"][0].as_array().unwrap().len(), 10);
    }
}

#[test]
fn empty_weighted_step_input_produces_null_stats() {
    let stats = step(&[], &[], &StatsOptions::default());

    assert!(stats["min"].is_null());
    assert!(stats["mean"].is_null());
    assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["valid_percent"].as_f64().unwrap(), 0.0);
}

#[test]
fn non_finite_values_are_masked_and_valid_percent_is_rounded() {
    let stats32 = dense(
        &[1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0, 5.0],
        &StatsOptions::default(),
    );
    assert_eq!(stats32["valid_pixels"], 3);
    assert_eq!(stats32["masked_pixels"], 3);
    assert_eq!(stats32["valid_percent"], 50.0);
    assert_eq!(stats32["mean"].as_f64().unwrap(), 3.0);

    // 1 valid of 3 -> 33.333...% rounded to 2 decimal places.
    let stats64 = dense(
        &[10.0f64, f64::NAN, f64::INFINITY],
        &StatsOptions::default(),
    );
    assert_eq!(stats64["valid_pixels"], 1);
    assert_eq!(stats64["masked_pixels"], 2);
    assert_eq!(stats64["valid_percent"], 33.33);
    assert_eq!(stats64["mean"].as_f64().unwrap(), 10.0);
}

#[test]
fn nodata_nan_does_not_mask_finite_values() {
    let transform = ValueTransform::IDENTITY.with_nodata(f64::NAN);
    assert_eq!(transform.nodata(), None);
    let band = BandData::F32(vec![1.0, 2.0, 3.0, 4.0].into());
    let mut acc = BandStatsAcc::new(SampleType::Float32, transform, 4);
    acc.push_tile(&band, TileRegion::new(2, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    assert_eq!(stats["valid_pixels"], 4);
    assert_eq!(stats["masked_pixels"], 0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 2.5);
}

#[test]
fn value_transform_rejects_non_finite_scale_or_offset() {
    assert!(
        ValueTransform::IDENTITY
            .with_scale_offset(f64::NAN, 0.0)
            .is_err()
    );
    assert!(
        ValueTransform::IDENTITY
            .with_scale_offset(1.0, f64::INFINITY)
            .is_err()
    );
    let t = scaled(2.0, 1.0).with_nodata(7.0);
    assert_eq!(t.scale_offset(), Some((2.0, 1.0)));
    assert_eq!(t.nodata(), Some(7.0));
    assert_eq!(ValueTransform::default(), ValueTransform::IDENTITY);
}

#[test]
fn hist_u8_nodata_ignores_fractional_and_out_of_range_values() {
    for nd in [5.5, -1.0, 300.0, f64::NAN] {
        let mut h = [0u64; 256];
        h[5] = 2;
        h[10] = 3;
        let acc = with_storage(
            hist_u8(h),
            ValueTransform::IDENTITY.with_nodata(nd),
            SampleType::Uint8,
        );
        let stats = finish_default(acc, 5);
        assert_eq!(stats["valid_pixels"], 5, "unexpected mask for nd={nd:?}");
    }

    let mut h = [0u64; 256];
    h[5] = 2;
    h[10] = 3;
    let acc = with_storage(
        hist_u8(h),
        ValueTransform::IDENTITY.with_nodata(5.0),
        SampleType::Uint8,
    );
    let masked = finish_default(acc, 5);
    assert_eq!(masked["valid_pixels"], 3);
    assert_eq!(masked["masked_pixels"], 2);
    assert_eq!(masked["min"].as_f64().unwrap(), 10.0);
}

// -------------------------------------------------------------------------
// Typed fast paths, unscale, tile push modes, and radix sort
// -------------------------------------------------------------------------

#[test]
fn new_selects_expected_accumulator_storage() {
    let storage = |st| BandStatsAcc::new(st, ValueTransform::IDENTITY, 4).acc;
    for st in [SampleType::Uint1, SampleType::Uint4, SampleType::Uint8] {
        assert!(matches!(storage(st), Acc::HistU8(_)), "{st:?}");
    }
    for st in [SampleType::Uint12, SampleType::Uint16] {
        assert!(
            matches!(storage(st), Acc::HistU16(ref h) if h.len() == 65_536),
            "{st:?}"
        );
    }
    for st in [SampleType::Int16, SampleType::Float32] {
        assert!(matches!(storage(st), Acc::Floats(_)), "{st:?}");
    }
    for st in [SampleType::Int32, SampleType::Uint32, SampleType::Float64] {
        assert!(matches!(storage(st), Acc::Floats64(_)), "{st:?}");
    }
    let debug = format!(
        "{:?}",
        BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0)
    );
    assert!(debug.contains("hist_u8"), "{debug}");
}

#[test]
fn push_tile_u8_respects_row_stride_and_nodata() {
    // 4x2 tile, reading only the left 2x2 sub-window; columns 2..4 hold sentinel 200.
    let band = BandData::U8 {
        data: vec![10, 0, 200, 200, 30, 50, 200, 200].into(),
        nodata: Some(0),
    };
    let mut acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 4);
    acc.push_tile(&band, TileRegion::new(4, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
}

#[test]
fn push_tile_rgb_u8_channel_selects_target_channel() {
    // 2x2 interleaved RGB; green channel is [10, 255 (nodata), 30, 50].
    let rgb: Vec<u8> = vec![
        1, 10, 2, // (0,0)
        3, 255, 4, // (1,0)
        5, 30, 6, // (0,1)
        7, 50, 8, // (1,1)
    ];
    let band = BandData::RgbU8Channel {
        rgb: rgb.into(),
        channel: 1,
        nodata: Some(255),
    };
    let mut acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 4);
    acc.push_tile(&band, TileRegion::new(2, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
}

#[test]
fn push_tile_u16_fast_path_above_u8_range() {
    let band = BandData::U16 {
        data: vec![1000, 2000, 3000, 65535].into(),
        nodata: Some(65535),
    };
    let mut acc = BandStatsAcc::new(SampleType::Uint16, ValueTransform::IDENTITY, 4);
    acc.push_tile(&band, TileRegion::new(2, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 1000.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 3000.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 2000.0);
}

#[test]
fn push_tile_f32_applies_unscale_and_nodata() {
    let band = BandData::F32(vec![10.0, 20.0, -9999.0, 30.0].into());
    let transform = scaled(0.5, 5.0).with_nodata(-9999.0);
    let mut acc = BandStatsAcc::new(SampleType::Float32, transform, 4);
    assert_eq!(acc.transform(), transform);
    acc.push_tile(&band, TileRegion::new(2, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    // Unscaled valid pixels: [10*0.5+5=10, 20*0.5+5=15, 30*0.5+5=20].
    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 15.0);
}

#[test]
fn push_tile_i64_with_valid_mask_and_unscale() {
    let band = BandData::I64 {
        data: vec![-10, 20, 30, 40].into(),
        nodata: Some(-10),
        valid: Some(vec![1, 1, 0, 1].into()),
    };
    let mut acc = BandStatsAcc::new(SampleType::Int64, scaled(2.0, 1.0), 4);
    acc.push_tile(&band, TileRegion::new(2, 2, 2)).unwrap();
    let stats = finish_default(acc, 4);

    // Valid non-nodata values: 20 -> 41, 40 -> 81.
    assert_eq!(stats["valid_pixels"], 2);
    assert_eq!(stats["masked_pixels"], 2);
    assert_eq!(stats["min"].as_f64().unwrap(), 41.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 81.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 61.0);
}

#[test]
fn push_tile_masked_u16_respects_mask_bits_and_nodata() {
    // 3x2 tile, reading 2x2 sub-window; mask selects (0,0)=100, (0,1)=999(nodata), (1,1)=300.
    let band = BandData::U16 {
        data: vec![100, 200, 999, 999, 300, 999].into(),
        nodata: Some(999),
    };
    let mut acc = BandStatsAcc::new(SampleType::Uint16, ValueTransform::IDENTITY, 4);
    acc.push_tile_masked(&band, TileRegion::new(3, 2, 2), &[1, 0, 1, 1])
        .unwrap();
    let stats = finish_default(acc, 4);

    assert_eq!(stats["valid_pixels"], 2);
    assert_eq!(stats["min"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 300.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 200.0);
}

#[test]
fn push_tile_strided_unmasked_and_masked_sampling() {
    // 4x4 grid with values 0..16.
    let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let band = BandData::F32(vals.into());
    let region = TileRegion::new(4, 4, 4).strided(1, 0, NonZeroUsize::new(2).unwrap());
    assert_eq!(
        (region.row_stride(), region.width(), region.height()),
        (4, 4, 4)
    );

    // Unmasked visits (1,0)=1, (3,0)=3, (1,2)=9, (3,2)=11.
    let mut acc_unmasked = BandStatsAcc::new(SampleType::Float32, ValueTransform::IDENTITY, 0);
    acc_unmasked.push_tile(&band, region).unwrap();
    assert!(matches!(acc_unmasked.acc, Acc::Floats(ref v) if v == &[1.0, 3.0, 9.0, 11.0]));

    // Masked (one byte per sample) keeps only (1,0)=1 and (1,2)=9.
    let mut acc_masked = BandStatsAcc::new(SampleType::Float32, ValueTransform::IDENTITY, 0);
    acc_masked
        .push_tile_masked(&band, region, &[1, 0, 1, 0])
        .unwrap();
    assert!(matches!(acc_masked.acc, Acc::Floats(ref v) if v == &[1.0, 9.0]));

    // A strided mask shorter than the sample count is rejected.
    assert!(matches!(
        acc_masked.push_tile_masked(&band, region, &[1, 0, 1]),
        Err(crate::Error::LengthMismatch {
            expected: 4,
            actual: 3,
            ..
        })
    ));
}

#[test]
fn push_tile_coords_samples_explicit_coordinates_with_unscale() {
    // 3x3 grid: row 0=[0,1,2], row 1=[3,4,5], row 2=[6,7,8].
    let band = BandData::F64((0..9).map(|i| i as f64).collect::<Vec<_>>().into());
    let mut acc = BandStatsAcc::new(SampleType::Float64, scaled(10.0, -1.0), 0);
    acc.push_tile_coords(&band, 3, &[0, 2], &[1, 2]).unwrap();

    // Visits (0,1)=3, (2,1)=5, (0,2)=6, (2,2)=8 -> unscaled [29, 49, 59, 79].
    assert!(matches!(acc.acc, Acc::Floats64(ref v) if v == &[29.0, 49.0, 59.0, 79.0]));
}

#[test]
fn hist_u16_finish_positive_unscale_transforms_stats() {
    let mut h = zeroed_hist::<65_536>();
    h[100] = 1;
    h[200] = 1;
    h[300] = 1;
    let acc = with_storage(Acc::HistU16(h), scaled(0.01, -1.0), SampleType::Uint16);
    let stats = finish_default(acc, 3);

    // Raw [100, 200, 300] * 0.01 - 1.0 = [0.0, 1.0, 2.0].
    assert!((stats["min"].as_f64().unwrap() - 0.0).abs() < 1e-6);
    assert!((stats["max"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((stats["mean"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((stats["median"].as_f64().unwrap() - 1.0).abs() < 1e-6);
}

#[test]
fn sort_f32_radix_large_mixed_sign_matches_total_cmp() {
    // >= 512 elements exercises the 3-pass LSD radix sort path.
    let mut data: Vec<f32> = (0i32..600)
        .map(|i| {
            let signed = (i * 37 % 600) - 300;
            (signed as f32) * 0.125
        })
        .collect();
    data[0] = -0.0;
    data[1] = 0.0;
    data[2] = -f32::MIN_POSITIVE;
    data[3] = f32::MIN_POSITIVE;
    data[4] = -1e20;
    data[5] = 1e20;

    let mut expected = data.clone();
    expected.sort_by(f32::total_cmp);
    sort_f32_radix(&mut data);

    for (a, b) in data.iter().zip(expected.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn sort_f64_radix_large_mixed_sign_matches_total_cmp() {
    // >= 512 elements exercises the 6-pass LSD radix sort path.
    let mut data: Vec<f64> = (0..600)
        .map(|i| {
            let signed = (i as i64 * 73 % 600) - 300;
            (signed as f64) * 0.0625
        })
        .collect();
    data[0] = -0.0;
    data[1] = 0.0;
    data[2] = -f64::MIN_POSITIVE;
    data[3] = f64::MIN_POSITIVE;
    data[4] = -1e100;
    data[5] = 1e100;

    let mut expected = data.clone();
    expected.sort_by(f64::total_cmp);
    sort_f64_radix(&mut data);

    for (a, b) in data.iter().zip(expected.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn f32_sortable_u32_round_trips_and_preserves_order() {
    let ascending = [
        -1e30f32,
        -1.0,
        -f32::MIN_POSITIVE,
        0.0,
        f32::MIN_POSITIVE,
        1.0,
        1e30,
    ];
    let keys: Vec<u32> = ascending.iter().map(|&v| f32_to_sortable_u32(v)).collect();
    for w in keys.windows(2) {
        assert!(w[0] < w[1], "keys not strictly increasing: {:?}", w);
    }
    for (&v, &k) in ascending.iter().zip(&keys) {
        assert_eq!(sortable_u32_to_f32(k), v);
    }
}

#[test]
fn sealed_sample_sort_keys_preserve_order() {
    use super::sealed::Sealed;

    let mut keys: Vec<u32> = [3.0f32, -1.0, 0.5, -0.0]
        .iter()
        .map(|&v| v.to_sort_key())
        .collect();
    <f32 as Sealed>::sort_keys(&mut keys);
    let back: Vec<f64> = keys
        .iter()
        .map(|&k| <f32 as Sealed>::sort_key_to_f64(k))
        .collect();
    assert_eq!(back, [-1.0, 0.0, 0.5, 3.0]);

    let mut keys: Vec<u64> = [1e300f64, -2.5, 16_777_217.0]
        .iter()
        .map(|&v| v.to_sort_key())
        .collect();
    <f64 as Sealed>::sort_keys(&mut keys);
    let back: Vec<f64> = keys
        .iter()
        .map(|&k| <f64 as Sealed>::sort_key_to_f64(k))
        .collect();
    assert_eq!(back, [-2.5, 16_777_217.0, 1e300]);
    assert_eq!(<f64 as Sealed>::HIST_DTYPE, Some(HistDtype::Float64));
    assert_eq!(<f32 as Sealed>::HIST_DTYPE, None);
}

#[test]
fn finalize_sorted_handles_constant_256_block_fast_path() {
    // 260 copies of 10.0 and 40 copies of 20.0 (300 total) exercises the 256-element
    // constant-run fast path in `finalize_sorted`.
    let mut data = vec![10.0f32; 260];
    data.extend(std::iter::repeat_n(20.0f32, 40));
    let stats = dense(&data, &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["sum"].as_f64().unwrap(), 3400.0);
    assert!((stats["mean"].as_f64().unwrap() - (3400.0 / 300.0)).abs() < 1e-12);
    assert_eq!(stats["unique"], 2);
    assert_eq!(stats["majority"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["valid_pixels"], 300);
}

#[test]
fn dense_and_weighted_stats_handle_underflow_categorical_midpoint_and_p100() {
    let sort = |v: &mut [f64]| v.sort_unstable_by(f64::total_cmp);

    // 1. Tiny variance [0, 2^-600] must not underflow std to 0.
    let tiny = 2.0f64.powi(-600);
    let s = BandStatsAcc::finalize_sorted(
        vec![0.0, tiny],
        2,
        &StatsOptions::default(),
        HistDtype::Float64,
        sort,
    );
    assert_eq!(s.std, Some(2.0f64.powi(-601)));

    // 2. Toggling categorical must not change sum or mean.
    let big = (1u64 << 54) as f64;
    let data = vec![-big, -1.0, 2.0, big];
    let s1 = BandStatsAcc::finalize_sorted(
        data.clone(),
        4,
        &StatsOptions::default(),
        HistDtype::Float64,
        sort,
    );
    let s2 = BandStatsAcc::finalize_sorted(data, 4, &categorical(None), HistDtype::Float64, sort);
    assert_eq!(s1.sum, s2.sum);
    assert_eq!(s1.mean, s2.mean);

    // 3. Type-7 midpoint must not overflow on +/- 2^1023.
    let l = 2.0f64.powi(1023);
    assert_eq!(quantile_linear_type7(&[l, l], 0.5), l);
    assert_eq!(quantile_linear_type7(&[-l, l], 0.5), 0.0);

    // 4. Weighted-step p100 returns the positive-mass upper endpoint and canonicalizes -0.0.
    let ws = step(
        &[1.0, 2.0],
        &[1.0, 2.0f32.powi(-60)],
        &StatsOptions::default().with_percentiles([100.0]),
    );
    assert_eq!(ws["percentile_100"].as_f64(), Some(2.0));

    let ws_zero =
        weighted_step_stats(&[-0.0, 0.0], &[1.0, 1.0], &categorical(Some(vec![0.0]))).unwrap();
    let Some(Histogram::Categorical(v)) = ws_zero.histogram else {
        panic!("expected categorical")
    };
    assert_eq!(v, [(0.0.into(), 2.0)]);
}

#[test]
fn hist_u16_empty_finishes_to_empty_stats() {
    // Wrong-length `HistU16` storage is no longer representable (`Box<[u64; 65_536]>`); an
    // all-zero histogram finishes to empty statistics.
    let acc = with_storage(
        Acc::HistU16(zeroed_hist()),
        ValueTransform::IDENTITY,
        SampleType::Uint16,
    );
    let stats = acc.finish(0, &StatsOptions::default()).unwrap();
    assert_eq!(stats.valid_pixels, StatCount::Int(0));
    assert_eq!(stats.min, None);
}

#[test]
fn hist_u8_finish_uses_uint8_sample_type() {
    let band = BandData::U8 {
        data: vec![3, 3].into(),
        nodata: None,
    };
    let mut acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
    acc.push_tile(&band, TileRegion::new(2, 2, 1)).unwrap();
    let stats = acc.finish(2, &StatsOptions::rio_tiler()).unwrap();
    assert_eq!(stats.max, Some(StatScalar::F64(3.0)));
    // Uint8 without unscaling builds float64 edges: 3 +/- 0.5 in ten bins.
    let Some(Histogram::Numeric { edges, counts }) = stats.histogram else {
        panic!("expected numeric histogram")
    };
    assert_eq!(edges.len(), 11);
    assert_eq!((edges[0], edges[10]), (2.5, 3.5));
    assert_eq!(counts.iter().sum::<f64>(), 2.0);
}

#[test]
fn finish_rejects_invalid_histogram_request() {
    let acc = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Edges(Vec::new()));
    assert!(acc.finish(0, &opts).is_err());
}

#[test]
fn scale_offset_evaluates_in_f64_and_discards_post_scale_overflow() {
    let opts = StatsOptions::default();

    // f64 scale exceeding f32::MAX (2^130 > f32::MAX) must not turn 0.0 * scale + 5.0 into NaN.
    let big_scale = ValueTransform::IDENTITY
        .with_scale_offset(2.0f64.powi(130), 5.0)
        .unwrap();
    let unit = (2.0f64.powi(-130)) as f32;
    let s32 = BandStatsAcc::from_f32_vec(vec![0.0, unit, 2.0 * unit], big_scale)
        .finish(3, &opts)
        .unwrap();
    assert_eq!(s32.count, StatCount::Int(3));
    assert_eq!(s32.min, Some(StatScalar::F32(5.0)));
    assert_eq!(s32.max, Some(StatScalar::F32(7.0)));
    assert_eq!(s32.mean, Some(6.0));

    // Finite samples that overflow after scaling must be excluded rather than corrupting stats.
    let overflow_scale = ValueTransform::IDENTITY
        .with_scale_offset(100.0, 0.0)
        .unwrap();
    let s32_ov = BandStatsAcc::from_f32_vec(vec![1.0, 1e38, -1e38, 3.0], overflow_scale)
        .finish(4, &opts)
        .unwrap();
    assert_eq!(s32_ov.count, StatCount::Int(2));
    assert_eq!(s32_ov.min, Some(StatScalar::F32(100.0)));
    assert_eq!(s32_ov.max, Some(StatScalar::F32(300.0)));
    assert_eq!(s32_ov.mean, Some(200.0));

    let s64_ov = BandStatsAcc::from_f64_vec(vec![1.0, 1e308, -1e308, 3.0], overflow_scale)
        .finish(4, &opts)
        .unwrap();
    assert_eq!(s64_ov.count, StatCount::Int(2));
    assert_eq!(s64_ov.min, Some(StatScalar::F64(100.0)));
    assert_eq!(s64_ov.max, Some(StatScalar::F64(300.0)));
    assert_eq!(s64_ov.mean, Some(200.0));
}

#[test]
fn hist_stats_preserve_mean_and_std_under_extreme_scale_and_offset() {
    let opts = StatsOptions::new();

    // Tiny scale: unscaled `(v - mean)^2` underflows to 0.0; exact std is `0.5e-160`.
    let tiny = ValueTransform::IDENTITY
        .with_scale_offset(1e-160, 0.0)
        .unwrap();
    let mut acc = BandStatsAcc::new(SampleType::Uint8, tiny, 2);
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&[0, 1]),
            nodata: None,
        },
        TileRegion::dense(2, 1),
    )
    .unwrap();
    let st = acc.finish(2, &opts).unwrap();
    assert!(((st.std.unwrap() - 0.5e-160) / 0.5e-160).abs() < 1e-12);

    // Large scale: unscaled `(v - mean)^2` overflows to +inf; exact std is `0.5e160`.
    let huge = ValueTransform::IDENTITY
        .with_scale_offset(1e160, 0.0)
        .unwrap();
    let mut acc = BandStatsAcc::new(SampleType::Uint8, huge, 2);
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&[0, 1]),
            nodata: None,
        },
        TileRegion::dense(2, 1),
    )
    .unwrap();
    let st = acc.finish(2, &opts).unwrap();
    assert!(((st.std.unwrap() - 0.5e160) / 0.5e160).abs() < 1e-12);

    // Huge offset: `sum` overflows to +inf, yet constant band has exact mean `1e308` and std `0.0`.
    let big_off = ValueTransform::IDENTITY
        .with_scale_offset(1.0, 1e308)
        .unwrap();
    let mut acc = BandStatsAcc::new(SampleType::Uint8, big_off, 3);
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&[0, 0, 0]),
            nodata: None,
        },
        TileRegion::dense(3, 1),
    )
    .unwrap();
    let st = acc.finish(3, &opts).unwrap();
    assert_eq!(st.mean, Some(1e308));
    assert_eq!(st.std, Some(0.0));
}

#[test]
fn finish_raw_histogram_matches_bound_transform_for_u8_and_u16() {
    let opts = StatsOptions::new();

    // U8 with scale, offset, and raw-space nodata override (including transformed HistDtype::Float32).
    let vt_u8 = ValueTransform::IDENTITY
        .with_scale_offset(0.5, -10.0)
        .unwrap()
        .with_nodata(255.0);
    let raw_u8 = [0u8, 10, 20, 255, 40, 255];
    let tile_u8 = BandData::U8 {
        data: std::borrow::Cow::Borrowed(&raw_u8),
        nodata: None,
    };

    let mut bound = BandStatsAcc::new(SampleType::Uint8, vt_u8, raw_u8.len());
    bound
        .push_tile(&tile_u8, TileRegion::dense(raw_u8.len(), 1))
        .unwrap();
    let expected = bound.finish(raw_u8.len(), &opts).unwrap();

    let mut deferred = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, raw_u8.len());
    deferred
        .push_tile(&tile_u8, TileRegion::dense(raw_u8.len(), 1))
        .unwrap();
    let got = deferred
        .finish_raw_histogram(vt_u8, raw_u8.len(), &opts)
        .unwrap();
    assert_eq!(got, expected);

    // U16 with scale/offset overflowing a subset of buckets to +inf and raw-space nodata.
    let vt_u16 = ValueTransform::IDENTITY
        .with_scale_offset(1e308, 0.0)
        .unwrap()
        .with_nodata(1.0);
    let raw_u16 = [0u16, 1, 2, 1000];
    let tile_u16 = BandData::U16 {
        data: std::borrow::Cow::Borrowed(&raw_u16),
        nodata: None,
    };

    let mut bound_u16 = BandStatsAcc::new(SampleType::Uint16, vt_u16, raw_u16.len());
    bound_u16
        .push_tile(&tile_u16, TileRegion::dense(raw_u16.len(), 1))
        .unwrap();
    let expected_u16 = bound_u16.finish(raw_u16.len(), &opts).unwrap();

    let mut deferred_u16 =
        BandStatsAcc::new(SampleType::Uint16, ValueTransform::IDENTITY, raw_u16.len());
    deferred_u16
        .push_tile(&tile_u16, TileRegion::dense(raw_u16.len(), 1))
        .unwrap();
    let got_u16 = deferred_u16
        .finish_raw_histogram(vt_u16, raw_u16.len(), &opts)
        .unwrap();
    assert_eq!(got_u16, expected_u16);
    assert_eq!(got_u16.valid_pixels, StatCount::Int(1));
    assert_eq!(got_u16.mean, Some(0.0));
}

#[test]
fn finish_raw_histogram_rejects_float_storage_and_non_identity_transforms() {
    let opts = StatsOptions::new();
    let vt = ValueTransform::IDENTITY
        .with_scale_offset(2.0, 1.0)
        .unwrap();

    // Float32 and Float64 storage must be rejected.
    let f32_acc = BandStatsAcc::new(SampleType::Float32, ValueTransform::IDENTITY, 4);
    assert!(f32_acc.finish_raw_histogram(vt, 0, &opts).is_err());

    let f64_acc = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, 4);
    assert!(f64_acc.finish_raw_histogram(vt, 0, &opts).is_err());

    let i16_acc = BandStatsAcc::new(SampleType::Int16, ValueTransform::IDENTITY, 4);
    assert!(i16_acc.finish_raw_histogram(vt, 0, &opts).is_err());

    // Already-bound scale_offset (even 1.0, 0.0) must be rejected.
    let scaled_acc = BandStatsAcc::new(
        SampleType::Uint8,
        ValueTransform::IDENTITY
            .with_scale_offset(1.0, 0.0)
            .unwrap(),
        4,
    );
    assert!(scaled_acc.finish_raw_histogram(vt, 0, &opts).is_err());

    // Already-bound nodata must be rejected.
    let nodata_acc = BandStatsAcc::new(
        SampleType::Uint16,
        ValueTransform::IDENTITY.with_nodata(0.0),
        4,
    );
    assert!(nodata_acc.finish_raw_histogram(vt, 0, &opts).is_err());
}

#[test]
fn finalize_hist_all_post_transform_infinities_yields_empty_stats() {
    let opts = StatsOptions::new();
    let vt = ValueTransform::IDENTITY
        .with_scale_offset(1e308, 0.0)
        .unwrap();
    let raw = [2u8, 3u8, 4u8];
    let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, raw.len());
    acc.push_tile(
        &BandData::U8 {
            data: std::borrow::Cow::Borrowed(&raw),
            nodata: None,
        },
        TileRegion::dense(raw.len(), 1),
    )
    .unwrap();
    let st = acc.finish(raw.len(), &opts).unwrap();
    assert_eq!(st.valid_pixels, StatCount::Int(0));
    assert_eq!(st.masked_pixels, StatCount::Int(3));
    assert_eq!(st.min, None);
    assert_eq!(st.max, None);
    assert_eq!(st.mean, None);
    assert_eq!(st.std, None);
}

#[test]
fn conditioned_moments_metamorphic_translation_and_pow2_scaling_parity() {
    let opts = StatsOptions::new();
    let raw_samples: &[&[u8]] = &[
        &[0, 1],
        &[0, 1, 2],
        &[0, 0, 0, 1],
        &[10, 20, 30, 40, 250],
        &[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233],
    ];

    for &raw in raw_samples {
        let base_phys: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let base_sorted = BandStatsAcc::from_f64_vec(base_phys, ValueTransform::IDENTITY)
            .finish(raw.len(), &opts)
            .unwrap();
        let base_mean = base_sorted.mean.unwrap();
        let base_std = base_sorted.std.unwrap();

        // 1. Translation invariance: std(2 * X + offset) == 2 * std(X) across large offsets
        //    including 2^53 (where ULP is 2.0 so every 2 * x + offset is exact in f64).
        let scale = 2.0_f64;
        for offset in [
            0.0_f64,
            1e9,
            -1e12,
            (1u64 << 52) as f64,
            (1u64 << 53) as f64,
            -((1u64 << 53) as f64),
        ] {
            let vt = ValueTransform::IDENTITY
                .with_scale_offset(scale, offset)
                .unwrap();
            let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, raw.len());
            acc.push_tile(
                &BandData::U8 {
                    data: std::borrow::Cow::Borrowed(raw),
                    nodata: None,
                },
                TileRegion::dense(raw.len(), 1),
            )
            .unwrap();
            let hist_st = acc.finish(raw.len(), &opts).unwrap();
            let phys: Vec<f64> = raw.iter().map(|&v| f64::from(v) * scale + offset).collect();
            let sorted_st = BandStatsAcc::from_f64_vec(phys, ValueTransform::IDENTITY)
                .finish(raw.len(), &opts)
                .unwrap();

            let want_std = scale * base_std;
            let hist_std = hist_st.std.unwrap();
            let sorted_std = sorted_st.std.unwrap();
            assert!(
                ((hist_std - want_std) / want_std).abs() < 1e-12,
                "translation hist std mismatch offset={offset:e}: got={hist_std:e}, want={want_std:e}"
            );
            assert!(
                ((sorted_std - want_std) / want_std).abs() < 1e-12,
                "translation sorted std mismatch offset={offset:e}: got={sorted_std:e}, want={want_std:e}"
            );
            assert!(
                ((hist_std - sorted_std) / want_std).abs() < 1e-12,
                "translation hist vs sorted std mismatch offset={offset:e}: hist={hist_std:e}, sorted={sorted_std:e}"
            );
            assert_eq!(
                hist_st.mean, sorted_st.mean,
                "translation hist vs sorted mean mismatch offset={offset:e}"
            );
        }

        // 2. Power-of-two scaling equivariance across subnormal, tiny, normal, and huge regimes.
        for exp in [-1070_i32, -1050, -1025, -600, -150, 0, 150, 600, 1000] {
            let s = if exp < -1022 {
                f64::from_bits(1u64 << (exp + 1074))
            } else {
                super::pow2_normal(exp)
            };
            assert!(s > 0.0 && s.is_finite());
            for sign in [1.0_f64, -1.0] {
                let signed_s = sign * s;
                let vt = ValueTransform::IDENTITY
                    .with_scale_offset(signed_s, 0.0)
                    .unwrap();
                let mut acc = BandStatsAcc::new(SampleType::Uint8, vt, raw.len());
                acc.push_tile(
                    &BandData::U8 {
                        data: std::borrow::Cow::Borrowed(raw),
                        nodata: None,
                    },
                    TileRegion::dense(raw.len(), 1),
                )
                .unwrap();
                let hist_st = acc.finish(raw.len(), &opts).unwrap();
                let phys: Vec<f64> = raw.iter().map(|&v| f64::from(v) * signed_s).collect();
                let sorted_st = BandStatsAcc::from_f64_vec(phys, ValueTransform::IDENTITY)
                    .finish(raw.len(), &opts)
                    .unwrap();

                let want_mean = base_mean * signed_s;
                let want_std = base_std * s;
                // Subnormal representability has fewer mantissa bits (down to ~4 bits at 2^-1070).
                let tol = if exp < -1022 {
                    2.0_f64.powi(-1074 - exp + 4).max(1e-12)
                } else {
                    1e-12
                };
                let hist_mean = hist_st.mean.unwrap();
                let sorted_mean = sorted_st.mean.unwrap();
                let hist_std = hist_st.std.unwrap();
                let sorted_std = sorted_st.std.unwrap();

                assert!(
                    hist_mean.is_finite()
                        && sorted_mean.is_finite()
                        && ((hist_mean - want_mean) / want_mean).abs() <= tol
                        && ((sorted_mean - want_mean) / want_mean).abs() <= tol,
                    "pow2 mean mismatch exp={exp} sign={sign}: hist={hist_mean:e} sorted={sorted_mean:e} want={want_mean:e}"
                );
                assert!(
                    hist_std.is_finite()
                        && sorted_std.is_finite()
                        && ((hist_std - want_std) / want_std).abs() <= tol
                        && ((sorted_std - want_std) / want_std).abs() <= tol,
                    "pow2 std mismatch exp={exp} sign={sign}: hist={hist_std:e} sorted={sorted_std:e} want={want_std:e}"
                );
                assert!(
                    ((hist_std - sorted_std) / want_std).abs() <= tol,
                    "pow2 hist vs sorted std mismatch exp={exp} sign={sign}: hist={hist_std:e} sorted={sorted_std:e}"
                );
            }
        }
    }
}

#[test]
fn conditioned_moments_extreme_subnormal_and_max_boundaries() {
    let opts = StatsOptions::new();

    // Smallest representable subnormal pair: [0, 2^-1074] -> exact mean & std = 2^-1074 / 2 (rounds to 0 or min subnormal).
    // With [0, 2 * 2^-1074] = [0, 2^-1073], exact mean = 2^-1074 and exact std = 2^-1074.
    let tiny = f64::from_bits(2); // 2^-1073
    let st_tiny = dense_stats(&[0.0, tiny], &opts).unwrap();
    assert_eq!(st_tiny.mean, Some(f64::from_bits(1)));
    assert_eq!(st_tiny.std, Some(f64::from_bits(1)));

    // Opposing extremes: [-f64::MAX, +f64::MAX] -> exact mean = 0.0, std = f64::MAX (no overflow).
    let st_max = dense_stats(&[-f64::MAX, f64::MAX], &opts).unwrap();
    assert_eq!(st_max.mean, Some(0.0));
    let std_max = st_max.std.unwrap();
    assert!(
        std_max.is_finite() && ((std_max - f64::MAX) / f64::MAX).abs() < 1e-12,
        "expected finite std ~ f64::MAX, got {std_max:e}"
    );
}

#[test]
fn conditioned_moments_32_f64_min_and_32_f64_max_std_stays_finite() {
    let mut vals = vec![f64::MIN; 32];
    vals.extend(std::iter::repeat_n(f64::MAX, 32));
    let st = dense_stats(&vals, &StatsOptions::default()).unwrap();
    assert_eq!(st.mean, Some(0.0));
    let std = st.std.expect("std present");
    assert!(std.is_finite(), "std must not overflow to +inf: {std}");
    assert_eq!(std, f64::MAX);
}

#[test]
fn weighted_step_stats_handles_extreme_values_and_cancellation() {
    let opts = StatsOptions::default();

    // 1. Large equal finite values must not overflow mean or std.
    let st_big = weighted_step_stats(&[1e308, 1e308], &[1.0, 1.0], &opts).unwrap();
    assert_eq!(st_big.mean, Some(1e308));
    assert_eq!(st_big.std, Some(0.0));

    // 2. Opposite large finite values must not overflow (v - mean)^2.
    let st_opp = weighted_step_stats(&[-1e200, 1e200], &[1.0, 1.0], &opts).unwrap();
    assert_eq!(st_opp.mean, Some(0.0));
    assert!((st_opp.std.unwrap() - 1e200).abs() / 1e200 < 1e-12);

    let st_opp_max = weighted_step_stats(&[-1e308, 1e308], &[1.0, 1.0], &opts).unwrap();
    assert_eq!(st_opp_max.mean, Some(0.0));
    assert!((st_opp_max.std.unwrap() - 1e308).abs() / 1e308 < 1e-12);

    // 3. Sorted opposite extremes with a small middle term must not cancel to 0.
    for perm in [
        [-1e16, 1.0, 1e16],
        [1.0, -1e16, 1e16],
        [1e16, 1.0, -1e16],
        [1e16, -1e16, 1.0],
    ] {
        let st = weighted_step_stats(&perm, &[1.0, 1.0, 1.0], &opts).unwrap();
        assert_eq!(st.sum, 1.0, "sum canceled for {perm:?}");
        assert!(
            (st.mean.unwrap() - 1.0 / 3.0).abs() < 1e-15,
            "mean canceled for {perm:?}: got {:?}",
            st.mean
        );
    }

    // 4. Tiny offset around a huge value preserves both mean and std.
    let st_off = weighted_step_stats(&[1e16, 1e16 + 2.0], &[1.0, 1.0], &opts).unwrap();
    assert_eq!(st_off.mean, Some(1e16 + 1.0));
    assert_eq!(st_off.std, Some(1.0));

    // 5. Four opposite 1e308 values cancel cleanly to sum = 0, mean = 0, std = 1e308.
    let st_quad = weighted_step_stats(&[-1e308, -1e308, 1e308, 1e308], &[1.0; 4], &opts).unwrap();
    assert_eq!(st_quad.sum, 0.0);
    assert_eq!(st_quad.mean, Some(0.0));
    assert!((st_quad.std.unwrap() - 1e308).abs() / 1e308 < 1e-12);
}

#[test]
fn integer_tiles_compare_nodata_before_scaling() {
    let n = 1_i64 << 53;
    let band = BandData::I64 {
        data: vec![n, n + 1, i64::MAX - 1, i64::MAX].into(),
        nodata: Some(i64::MAX - 1),
        valid: None,
    };
    let run = |transform| {
        let mut acc = BandStatsAcc::new(SampleType::Int64, transform, 4);
        acc.push_tile_masked(&band, TileRegion::dense(4, 1), &[1, 1, 1, 0])
            .unwrap();
        acc.push_tile_coords(&band, 4, &[3], &[0]).unwrap();
        acc.finish(4, &categorical(None)).unwrap()
    };
    for transform in [ValueTransform::IDENTITY, scaled(1., 0.)] {
        let stats = run(transform.with_nodata(n as f64));
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![
                (StatScalar::I64(n + 1), 1.),
                (StatScalar::I64(i64::MAX), 1.)
            ]))
        );
        assert_eq!(
            run(transform.with_nodata(i64::MAX as f64)).unique.unwrap(),
            3.
        );
    }
    for transform in [scaled(2., 0.), scaled(1., 4.)] {
        let stats = run(transform);
        assert_eq!(stats.unique.unwrap(), 2.);
        let (scale, offset) = transform.scale_offset().unwrap();
        assert_eq!(
            stats.majority,
            Some(StatScalar::F64(n as f64 * scale + offset))
        );
        assert_eq!(run(transform.with_nodata(n as f64)).count, 2.);
    }
}

#[test]
fn category_order_and_hash_agree() {
    use StatScalar::{F64, I64, U64};
    use std::collections::{BTreeSet, HashSet};
    let keys = [
        F64(-0.),
        F64(0.),
        I64(i64::MAX),
        I64(i64::MAX - 1),
        U64(u64::MAX),
        U64(u64::MAX - 1),
    ];
    assert_eq!(HashSet::from(keys).len(), 5);
    assert_eq!(BTreeSet::from(keys).len(), 5);
    assert_ne!(U64(u64::MAX), u64::MAX as f64);
}
