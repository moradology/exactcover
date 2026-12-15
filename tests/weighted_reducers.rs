//! Weighted zonal reducer integration tests.

use exactcover::histogram::HistDtype;
use exactcover::{
    BandStats, Coverage, Histogram, HistogramSpec, StatsOptions, Weighting, Window, ZonalWeights,
    weighted_stats,
};

/// Coverage-weighted point-zone statistics of a single row of `values`.
fn weighted(values: &[f64], cov: &[f64], opts: &StatsOptions) -> BandStats {
    let cov = Coverage::new(Window::new(0, 0, values.len(), 1), cov.to_vec()).unwrap();
    let opts = opts.clone().with_weighting(Weighting::Coverage);
    weighted_stats(values, &cov, ZonalWeights::Point, &opts).unwrap()
}

fn numeric_histogram(stats: &BandStats) -> (&[f64], &[f64]) {
    match &stats.histogram {
        Some(Histogram::Numeric { counts, edges }) => (counts, edges),
        other => panic!("expected a numeric histogram, got {other:?}"),
    }
}

#[test]
fn typed_histogram_preserves_f64_endpoints_and_explicit_override() {
    let mut opts = StatsOptions::default().with_histogram(HistogramSpec::bins(2));
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    assert_eq!(numeric_histogram(&stats).0, [1.0, 1.0]);
    opts.histogram = Some(HistogramSpec::Bins {
        count: 2,
        range: None,
        dtype: Some(HistDtype::Float32),
    });
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    let edges = numeric_histogram(&stats).1;
    assert_eq!(edges[0], f64::from(0.1_f32));
    assert_eq!(edges[2], f64::from(0.7_f32));
}

#[test]
fn percentile_boundaries_survive_rounding_in_both_directions() {
    // Dividing by 100 first rounds the target down for P29 and up for P7.
    for zeros in [29, 7] {
        let mut values = [100.0; 100];
        values[..zeros].fill(0.0);
        let p = zeros as f64;
        let opts = StatsOptions::default().with_percentiles([p.next_down(), p, p.next_up()]);
        for weight in [1.0, 0.5] {
            let stats = weighted(&values, &[weight; 100], &opts);
            let results: Vec<_> = stats
                .percentiles
                .iter()
                .map(|&(_, v)| v.unwrap().as_f64())
                .collect();
            assert_eq!(results, [0.0, 50.0, 100.0], "P{p}, weight {weight}");
        }
    }
}

#[test]
fn midpoint_quantiles_group_equal_values_before_interpolation() {
    let opts = StatsOptions::default().with_percentiles([50.0]);
    for cov in [[0.25, 0.75, 1.], [0.75, 0.25, 1.]] {
        let stats = weighted(&[0., 0., 10.], &cov, &opts);
        assert_eq!(stats.median.map(|m| m.as_f64()), Some(5.0));
        let [(p, v)] = stats.percentiles[..] else {
            panic!("expected one percentile, got {:?}", stats.percentiles);
        };
        assert_eq!(p, 50.0);
        assert_eq!(v.map(|v| v.as_f64()), Some(5.0));
    }
    let stats = weighted(&[0., 0., 10.], &[1.; 3], &opts);
    assert_eq!(stats.median.map(|m| m.as_f64()), Some(0.0));
}

#[test]
fn weighted_moments_and_quantiles_survive_extreme_ranges_and_offsets() {
    for cov in [[1., 1.], [0.5, 0.5]] {
        let stats = weighted(&[-1e308, 1e308], &cov, &StatsOptions::default());
        assert_eq!(stats.std, Some(1e308));
        assert_eq!(stats.median.map(|m| m.as_f64()), Some(0.0));
        let a = 2.0_f64.powi(53);
        let stats = weighted(&[a, a + 2.], &cov, &StatsOptions::default());
        assert_eq!(stats.std, Some(1.0));
        // Ten equal-width bins over [2^53, 2^53 + 2] are not representable in f64.
        assert!(stats.histogram.is_none(), "{:?}", stats.histogram);
    }
}

#[test]
fn error_kind_classifies_invalid_input_and_limits() {
    use exactcover::{Error, ErrorKind};
    assert_eq!(
        Error::InvalidInput("x".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        Error::WindowTooLarge {
            width: 2,
            height: 2,
            max_cells: 1
        }
        .kind(),
        ErrorKind::LimitExceeded
    );
}
