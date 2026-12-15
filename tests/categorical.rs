//! Requested categorical bins on dense bands and a full-pixel polygon (#129).
use exactcover::{
    BandData, BandStats, Grid, GridKind, Histogram, HistogramSpec, PolygonMask, StatsOptions,
    ZoneGeometry, dense_band_stats, zonal_band_stats,
};

fn both(band: BandData<'_>, categories: Option<Vec<f64>>) -> [BandStats; 2] {
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical { categories });
    let grid = Grid::from_bbox([0., 0., 1., 1.], 1, 1, GridKind::Planar).unwrap();
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0., 0.],
        [1., 0.],
        [1., 1.],
        [0., 1.],
    ]]))
    .unwrap();
    let dense = dense_band_stats(&band, &opts).unwrap();
    let polygon = zonal_band_stats(&grid, &mask, &[band], &opts, None)
        .unwrap()
        .pop()
        .unwrap();
    [dense, polygon]
}

#[test]
fn float32_decimal_bins_use_sample_precision() {
    for label in [64.1, 0.1] {
        let sample = label as f32;
        for stats in both(BandData::from(&[sample]), Some(vec![label])) {
            assert_single_bin(stats, sample);
        }
    }
}

fn assert_single_bin(stats: BandStats, sample: f32) {
    let key = f64::from(sample);
    assert_eq!(
        stats.histogram,
        Some(Histogram::Categorical(vec![(key, 1.)]))
    );
    let cats = stats.categories.unwrap();
    assert_eq!(cats.len(), 1);
    assert_eq!((cats[0].value, cats[0].count), (key, 1.));
}

#[test]
fn adjacent_float32_is_distinct() {
    let next = f64::from(1_f32.next_up());
    let results = both(BandData::from(&[1_f32]), Some(vec![next]));
    assert!(results[0].categories.as_ref().unwrap().is_empty());
    for stats in results {
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![(next, 0.)]))
        );
    }
}

#[test]
fn float32_range_and_signed_zero() {
    let max = f64::from(f32::MAX);
    for stats in both(
        BandData::from(&[f32::MAX]),
        Some(vec![1e100, max.next_up(), max]),
    ) {
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![
                (1e100, 0.),
                (max.next_up(), 0.),
                (max, 1.)
            ]))
        );
    }
    for filter in [None, Some(vec![0., -0.])] {
        let expected = filter.as_ref().map_or(1, Vec::len);
        for stats in both(BandData::from(&[-0_f32]), filter) {
            let Some(Histogram::Categorical(bins)) = stats.histogram else {
                panic!()
            };
            assert_eq!(bins.len(), expected);
            for (label, count) in bins {
                assert_eq!((label.to_bits(), count), (0, 1.));
            }
            for cat in stats.categories.unwrap() {
                assert_eq!(cat.value.to_bits(), 0);
            }
        }
    }
}

fn byte(value: u8) -> BandData<'static> {
    BandData::U8 {
        data: vec![value].into(),
        nodata: Some(0),
    }
}

#[test]
fn float64_and_integer_filters_stay_exact() {
    let near = 1_f64.next_up();
    for band in [BandData::from(&[1_f64]), byte(1)] {
        for stats in both(band, Some(vec![near, 1.])) {
            assert_eq!(
                stats.histogram,
                Some(Histogram::Categorical(vec![(near, 0.), (1., 1.)]))
            );
        }
    }
}

#[test]
fn all_nodata_keeps_only_explicit_bins() {
    for categories in [None, Some(vec![]), Some(vec![1.]), Some(vec![2., 1., 2.])] {
        let bins = categories
            .iter()
            .flatten()
            .map(|&v| (v, 0.))
            .collect::<Vec<_>>();
        for stats in both(byte(0), categories) {
            assert_eq!(stats.count.as_f64(), 0.);
            assert_eq!(stats.histogram, Some(Histogram::Categorical(bins.clone())));
        }
    }
}

#[test]
fn float32_requests_preserve_order_duplicates_and_unmatched_nan() {
    let key = f64::from(0.1_f32);
    for (sample, count) in [(0.1_f32, 1.), (f32::NAN, 0.)] {
        for stats in both(BandData::from(&[sample]), Some(vec![0.1, f64::NAN, key])) {
            let Some(Histogram::Categorical(bins)) = stats.histogram else {
                panic!()
            };
            assert_eq!(bins.len(), 3);
            assert_eq!(bins[0], (key, count));
            assert!(bins[1].0.is_nan());
            assert_eq!(bins[1].1, 0.);
            assert_eq!(bins[2], (key, count));
        }
    }
}

#[test]
fn scaled_signed_integer_bins_use_stored_precision() {
    use exactcover::{BandStatsAcc, SampleType, TileRegion, ValueTransform};

    for sample in [SampleType::Int16, SampleType::Int8] {
        for (offset, label) in [(0., 0.1), (64., 64.1)] {
            let transform = ValueTransform::IDENTITY
                .with_scale_offset(0.1, offset)
                .unwrap();
            let mut acc = BandStatsAcc::new(sample, transform, 1);
            acc.push_tile(&BandData::from(&[1_f32]), TileRegion::dense(1, 1))
                .unwrap();
            let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
                categories: Some(vec![label]),
            });
            // The polygon API receives the transformed f32 tested above.
            assert_single_bin(acc.finish(1, &opts).unwrap(), label as f32);
        }
    }
}
