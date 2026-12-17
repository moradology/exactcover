//! Requested categorical bins on dense bands and a full-pixel polygon (#129).
use exactcover::{
    BandData, BandStats, Grid, GridKind, Histogram, HistogramSpec, PolygonMask, StatsOptions,
    ZoneGeometry, dense_stats_typed, zonal_stats_typed,
};

fn both(band: BandData<'_>, categories: Option<Vec<f64>>) -> [BandStats; 2] {
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: categories.map(|v| v.into_iter().map(Into::into).collect()),
    });
    let grid = Grid::from_bbox([0., 0., 1., 1.], 1, 1, GridKind::Planar).unwrap();
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![vec![
        [0., 0.],
        [1., 0.],
        [1., 1.],
        [0., 1.],
    ]]))
    .unwrap();
    let dense = dense_stats_typed(&band, &opts).unwrap();
    let polygon = zonal_stats_typed(&grid, &mask, &[band], &opts)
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
        Some(Histogram::Categorical(vec![(key.into(), 1.)]))
    );
    let cats = stats.categories.unwrap();
    assert_eq!(cats.len(), 1);
    assert_eq!((cats[0].value, cats[0].count), (key.into(), 1.));
}

#[test]
fn adjacent_float32_is_distinct() {
    let next = f64::from(1_f32.next_up());
    let results = both(BandData::from(&[1_f32]), Some(vec![next]));

    for stats in results {
        let cats = stats.categories.as_ref().unwrap();
        assert_eq!(cats.len(), 1);
        assert_eq!((cats[0].value, cats[0].count), (next.into(), 0.));
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![(next.into(), 0.)]))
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
                (1e100.into(), 0.),
                (max.next_up().into(), 0.),
                (max.into(), 1.)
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
                assert_eq!((label.as_f64().to_bits(), count), (0, 1.));
            }
            for cat in stats.categories.unwrap() {
                assert_eq!(cat.value.as_f64().to_bits(), 0);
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
                Some(Histogram::Categorical(vec![
                    (near.into(), 0.),
                    (1.0.into(), 1.)
                ]))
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
            .map(|&v| (exactcover::StatScalar::F64(v), 0.))
            .collect::<Vec<_>>();
        for (stats, area) in both(byte(0), categories).into_iter().zip([None, Some(0.)]) {
            let cats = stats.categories.unwrap();
            assert_eq!(cats.len(), bins.len());
            for (cat, &(value, count)) in cats.iter().zip(&bins) {
                assert_eq!((cat.value, cat.count, cat.area_m2), (value, count, area));
            }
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
            assert_eq!(bins[0], (key.into(), count));
            assert!(bins[1].0.as_f64().is_nan());
            assert_eq!(bins[1].1, 0.);
            assert_eq!(bins[2], (key.into(), count));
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
                categories: Some(vec![label.into()]),
            });
            // The polygon API receives the transformed f32 tested above.
            assert_single_bin(acc.finish(1, &opts).unwrap(), label as f32);
        }
    }
}

#[test]
fn empty_and_masked_accumulators_retain_requested_category() {
    use exactcover::{BandStatsAcc, SampleType, TileRegion, ValueTransform, weighted_step_stats};
    let opts = StatsOptions::default().with_histogram(HistogramSpec::Categorical {
        categories: Some(vec![3.0.into()]),
    });
    let empty = BandStatsAcc::new(SampleType::Uint8, ValueTransform::IDENTITY, 0);
    let mut masked = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, 1);
    masked
        .push_tile(&BandData::from(&[f64::NAN]), TileRegion::new(1, 1, 1))
        .unwrap();
    for stats in [
        empty.finish(0, &opts).unwrap(),
        masked.finish(1, &opts).unwrap(),
        weighted_step_stats(&[3.], &[0.], &opts).unwrap(),
    ] {
        assert_eq!(
            stats.histogram,
            Some(Histogram::Categorical(vec![(3.0.into(), 0.)]))
        );
        let cats = stats.categories.unwrap();
        assert_eq!(cats.len(), 1);
        assert_eq!(
            (cats[0].value, cats[0].count, cats[0].area_m2),
            (3.0.into(), 0., None)
        );
    }
}
