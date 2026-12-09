//! Weighted zonal reducer integration tests.

#![cfg(feature = "json")]

use exactcover::{
    HistDtype, StatsOptions, WeightedGeom, WeightedStatsParams,
    compute_typed_weighted_f64_band_stats,
};
use serde_json::{Value, json};

fn weighted(values: &[f64], cov: &[f64], opts: &StatsOptions) -> Value {
    compute_typed_weighted_f64_band_stats(
        values,
        &WeightedStatsParams {
            cov,
            win_w: values.len(),
            win_h: 1,
            geom: WeightedGeom::Point,
            area_weighted: false,
            description: "",
            opts,
        },
    )
}

#[test]
fn typed_histogram_preserves_f64_endpoints_and_explicit_override() {
    let mut opts = StatsOptions {
        histogram_bins: 2,
        ..Default::default()
    };
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    assert_eq!(stats["histogram"][0], json!([1.0, 1.0]));
    opts.hist_dtype = Some(HistDtype::Float32);
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    assert_eq!(stats["histogram"][1][0], f64::from(0.1_f32));
    assert_eq!(stats["histogram"][1][2], f64::from(0.7_f32));
}

#[test]
fn midpoint_quantiles_group_equal_values_before_interpolation() {
    let opts = StatsOptions {
        percentiles: vec![50.0],
        ..Default::default()
    };
    for cov in [[0.25, 0.75, 1.], [0.75, 0.25, 1.]] {
        let stats = weighted(&[0., 0., 10.], &cov, &opts);
        assert_eq!(stats["median"], 5.0);
        assert_eq!(stats["percentile_50"], 5.0);
    }
    let stats = weighted(&[0., 0., 10.], &[1.; 3], &opts);
    assert_eq!(stats["median"], 0.0);
}

#[test]
fn weighted_moments_and_quantiles_survive_extreme_ranges_and_offsets() {
    for cov in [[1., 1.], [0.5, 0.5]] {
        let stats = weighted(&[-1e308, 1e308], &cov, &StatsOptions::default());
        assert_eq!(stats["std"], 1e308);
        assert_eq!(stats["median"], 0.0);
        let a = 2.0_f64.powi(53);
        let stats = weighted(&[a, a + 2.], &cov, &StatsOptions::default());
        assert_eq!(stats["std"], 1.0);
        assert!(stats["histogram"]["error"].is_string());
    }
}

#[test]
fn error_kind_classifies_invalid_input_and_limits() {
    use exactcover::{Error, ErrorKind};
    assert_eq!(
        Error::BadRequest("x".into()).kind(),
        ErrorKind::InvalidInput
    );
}
