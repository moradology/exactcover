use super::*;
use crate::band_data::SampleType;

fn np_counts(values: &[f64], edges: &[f64]) -> Vec<u64> {
    let mut counts = vec![0u64; edges.len() - 1];
    for &v in values {
        if let Some(b) = bin_of(edges, v) {
            counts[b] += 1;
        }
    }
    counts
}

#[test]
fn float64_edges_follow_linspace() {
    // numpy.histogram([7, 255], bins=10)[1]
    let e = bin_edges(10, None, None, Some((7.0, 255.0)), HistDtype::Float64).unwrap();
    assert_eq!(e[3], 81.4);
    assert_eq!(e[6], 155.8);
    assert_eq!(e[9], 230.20000000000002);
    assert_eq!(e[10], 255.0);
    // numpy.histogram(np.array([-8399, 8399], np.int16), bins=10)[1]
    let e = bin_edges(10, None, None, Some((-8399.0, 8399.0)), HistDtype::Float64).unwrap();
    assert_eq!(e[4], -1679.8000000000002);
    assert_eq!(e[7], 3359.6000000000004);
    assert_eq!(e[9], 6719.199999999999);
}

#[test]
fn float32_edges_between_data_bounds() {
    // numpy.histogram(np.array([80.00247, 919.9995], np.float32), bins=10)[1]
    let lo = f64::from(80.002_47_f32);
    let hi = f64::from(919.999_5_f32);
    let e = bin_edges(10, None, None, Some((lo, hi)), HistDtype::Float32).unwrap();
    assert_eq!(e[0], 80.00247192382812);
    assert_eq!(e[1], 164.00218200683594);
    assert_eq!(e[2], 248.00189208984375);
    assert_eq!(e[10], 919.99951171875);
}

#[test]
fn float32_edges_from_a_requested_range_are_cast() {
    // numpy.histogram(np.array([1, 2, 3], np.float32), bins=3, range=(0.1, 3.0))[1]
    let e = bin_edges(
        3,
        None,
        Some((0.1, 3.0)),
        Some((1.0, 3.0)),
        HistDtype::Float32,
    )
    .unwrap();
    assert_eq!(
        e,
        vec![
            f64::from(0.1_f32),
            f64::from(1.066_666_7_f32),
            f64::from(2.033_333_3_f32),
            3.0
        ]
    );
}

#[test]
fn one_value_widens_by_half() {
    let e = bin_edges(10, None, None, Some((7.0, 7.0)), HistDtype::Float64).unwrap();
    assert_eq!(e[0], 6.5);
    assert_eq!(e[5], 7.0);
    assert_eq!(e[10], 7.5);
    assert_eq!(
        np_counts(&[7.0, 7.0], &e),
        vec![0, 0, 0, 0, 0, 2, 0, 0, 0, 0]
    );
    // numpy.histogram(np.full(4, 1037.8, np.float32))[1]
    let v = f64::from(1037.8_f32);
    let e = bin_edges(10, None, None, Some((v, v)), HistDtype::Float32).unwrap();
    assert_eq!(e[0], 1037.300048828125);
    assert_eq!(e[1], 1037.4000244140625);
    assert_eq!(e[5], 1037.800048828125);
    assert_eq!(e[10], 1038.300048828125);
    assert_eq!(np_counts(&[v], &e)[5], 1);
    // No data: numpy's range is 0 .. 1.
    let e = bin_edges(10, None, None, None, HistDtype::Float64).unwrap();
    assert_eq!(e[3], 0.30000000000000004);
    assert_eq!(e[10], 1.0);
}

#[test]
fn values_on_edges_and_outside() {
    let e = [0.0, 10.0, 20.0];
    assert_eq!(bin_of(&e, -0.1), None);
    assert_eq!(bin_of(&e, 0.0), Some(0));
    assert_eq!(bin_of(&e, 10.0), Some(1));
    assert_eq!(bin_of(&e, 20.0), Some(1));
    assert_eq!(bin_of(&e, 20.000001), None);
    assert_eq!(bin_of(&e, f64::NAN), None);
    // numpy.histogram(np.float32(1037.8), bins=[0, 1037.8]): float32 1037.8 is above the edge.
    assert_eq!(bin_of(&[0.0, 1037.8], f64::from(1037.8_f32)), None);
}

#[test]
fn sorted_ranges_match_bin_of() {
    let vals: Vec<f64> = (0..=40).map(|i| i as f64 * 0.5).collect();
    for edges in [
        vec![0.0, 10.0, 20.0],
        vec![2.0, 2.5, 7.0, 7.5],
        vec![-1.0, 25.0],
    ] {
        let ranges = sorted_bin_ranges(&vals, &edges, |v| *v);
        let counts: Vec<u64> = ranges.iter().map(|r| r.len() as u64).collect();
        assert_eq!(counts, np_counts(&vals, &edges), "{edges:?}");
        let mut walk = AscendingBins::new(&edges);
        let binner = Binner::new(&edges);
        for &v in &vals {
            assert_eq!(walk.bin_of(v), bin_of(&edges, v), "{v} in {edges:?}");
            assert_eq!(binner.bin_of(v), bin_of(&edges, v), "{v} in {edges:?}");
        }
        let f: Vec<f32> = vals
            .iter()
            .rev()
            .map(|&v| v as f32)
            .chain([f32::NAN])
            .collect();
        assert_eq!(
            unsorted_counts(&f, &edges),
            np_counts(&vals, &edges),
            "{edges:?}"
        );
    }
}

#[test]
fn large_unsorted_counts_match_a_serial_count() {
    // Long enough to share with helper threads; concurrent callers count on their own.
    let values: Vec<f32> = (0..300_001u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) % 10_007) as f32 / 64.0 - 1.0)
        .chain([f32::NAN, f32::INFINITY])
        .collect();
    let wide: Vec<f64> = values.iter().map(|&v| v as f64).collect();
    let few = vec![0.0, 0.5, 2.0, 7.0, 7.25, 100.0];
    // Uneven and many enough to search by guess, some of them equal to values.
    let many: Vec<f64> = (0..=450).map(|i| (i * i) as f64 / 2048.0).collect();
    assert!(Binner::new(&many).edges_below().is_some());
    for edges in [few, many] {
        let expected = np_counts(&wide, &edges);
        assert_eq!(unsorted_counts(&values, &edges), expected);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| assert_eq!(unsorted_counts(&values, &edges), expected));
            }
        });
    }
}

#[test]
fn dtype_inference() {
    assert_eq!(HistDtype::infer([1.0, 2.0, f32::NAN]), HistDtype::Float64);
    assert_eq!(HistDtype::infer([1.0, 2.5]), HistDtype::Float32);
    assert_eq!(
        HistDtype::for_sample_type(SampleType::Uint16, true),
        HistDtype::Float32
    );
    assert_eq!(
        HistDtype::for_sample_type(SampleType::Int16, false),
        HistDtype::Float64
    );
    assert_eq!(
        HistDtype::for_sample_type(SampleType::Float64, true),
        HistDtype::Float64
    );
}

#[test]
fn subnormal_bins_are_strictly_increasing_or_return_an_error() {
    let u = f64::from(f32::from_bits(1));
    let edges = bin_edges(10, None, None, Some((0.0, 16.0 * u)), HistDtype::Float32).unwrap();
    assert_eq!(
        edges.iter().map(|&e| e / u).collect::<Vec<_>>(),
        [0., 2., 3., 5., 6., 8., 10., 11., 13., 14., 16.]
    );
    assert!(bin_edges(17, None, None, Some((0.0, 16.0 * u)), HistDtype::Float32).is_err());
}

#[test]
fn extreme_float32_spans_and_ranges_stay_finite() {
    let e = bin_edges(
        4,
        None,
        None,
        Some((f64::from(f32::MIN), f64::from(f32::MAX))),
        HistDtype::Float32,
    )
    .unwrap();
    assert_eq!(e.len(), 5);
    assert!(
        e.iter().all(|v| v.is_finite()),
        "edges must stay finite: {e:?}"
    );
    assert_eq!(e[0], f64::from(f32::MIN));
    assert_eq!(e[4], f64::from(f32::MAX));
    let e2 = bin_edges(
        4,
        None,
        Some((-1e100, 1e100)),
        Some((0.0, 1.0)),
        HistDtype::Float32,
    )
    .unwrap();
    assert!(
        e2.iter().all(|v| v.is_finite()),
        "wide range edges must stay finite: {e2:?}"
    );
}

#[test]
fn hist_dtype_and_burn_enums_display_from_str() {
    for dt in [HistDtype::Float32, HistDtype::Float64] {
        assert_eq!(dt.to_string().parse::<HistDtype>().unwrap(), dt);
    }
    for (s, dt) in [
        ("f32", HistDtype::Float32),
        (" Float64 ", HistDtype::Float64),
    ] {
        assert_eq!(s.parse::<HistDtype>().unwrap(), dt);
    }
    assert_eq!(HistDtype::Float32.as_str(), "float32");
    let err: ParseHistDtypeError = " bogus".parse::<HistDtype>().unwrap_err();
    assert_eq!(err.input(), " bogus");
    assert!(err.to_string().contains("float32"));

    for m in [
        crate::burn::BurnMerge::Last,
        crate::burn::BurnMerge::First,
        crate::burn::BurnMerge::MaxClassId,
        crate::burn::BurnMerge::MinClassId,
    ] {
        assert_eq!(m.to_string().parse::<crate::burn::BurnMerge>().unwrap(), m);
    }
    let err = "bogus".parse::<crate::burn::BurnMerge>().unwrap_err();
    assert_eq!(err.input(), "bogus");
    assert!(err.to_string().contains("last"));
    let mode = crate::burn::BurnMode::Constant {
        fill_value: 1,
        background: 0,
        all_touched: false,
    };
    assert_eq!(mode.to_string(), "constant");
}

#[test]
fn all_binners_skip_non_finite_values_even_with_infinite_edges() {
    let edges = [f64::NEG_INFINITY, 0.0, f64::INFINITY];
    let mut vals = vec![
        -f64::NAN,
        f64::NEG_INFINITY,
        -1.5,
        0.5,
        f64::INFINITY,
        f64::NAN,
    ];
    vals.sort_by(f64::total_cmp);

    let binner = Binner::new(&edges);
    let mut asc = AscendingBins::new(&edges);
    for &v in &vals {
        let expected = if !v.is_finite() {
            None
        } else if v < 0.0 {
            Some(0)
        } else {
            Some(1)
        };
        assert_eq!(bin_of(&edges, v), expected);
        assert_eq!(binner.bin_of(v), expected);
        assert_eq!(asc.bin_of(v), expected);
    }

    for edges in [[f64::NEG_INFINITY; 2], [f64::INFINITY; 2]] {
        for v in [f64::NEG_INFINITY, f64::MIN, 0.0, f64::MAX, f64::INFINITY] {
            assert_eq!(Binner::new(&edges).bin_of(v), None, "{v} in {edges:?}");
        }
    }

    let ranges = sorted_bin_ranges(&vals, &edges, |v| *v);
    assert_eq!(ranges, vec![2..3, 3..4]);

    let vals_f32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
    assert_eq!(unsorted_counts(&vals_f32, &edges), vec![1, 1]);
    let weights = vec![2.0; vals_f32.len()];
    assert_eq!(
        unsorted_weighted_counts(&vals_f32, &weights, 0.0, &edges),
        vec![2.0, 2.0]
    );
}
