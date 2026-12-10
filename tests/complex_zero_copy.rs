//! Zero-copy complex SAR `BandData` functional & numerical parity integration tests.

use std::borrow::Cow;
use std::num::NonZeroUsize;

use exactcover::histogram::HistDtype;
use exactcover::{
    AreaWeights, Band, BandData, BandStatsAcc, CellAreas, Coverage, Grid, GridKind, HistogramSpec,
    PolygonMask, SampleType, StatsOptions, TileRegion, ValueTransform, Weighting, ZonalWeights,
    ZoneGeometry, dense_band_stats, dense_stats, weighted_band_stats, weighted_stats,
    zonal_band_stats, zonal_stats,
};

fn make_complex_f32(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    let mut interleaved = Vec::with_capacity(n * 2);
    let mut mags = Vec::with_capacity(n);
    for i in 0..n {
        let (r, im_v) = match i % 29 {
            0 => (f32::NAN, 1.0),
            1 => (1.0, f32::INFINITY),
            2 => (f32::NEG_INFINITY, f32::NAN),
            3 => (1e30_f32, 1e30_f32),
            4 => (1e-30_f32, 1e-30_f32),
            _ => (
                ((i as f32) * 0.37).sin() * 100.0,
                ((i as f32) * 0.71).cos() * 100.0,
            ),
        };
        re.push(r);
        im.push(im_v);
        interleaved.push(r);
        interleaved.push(im_v);
        mags.push(if r.is_finite() && im_v.is_finite() {
            r.hypot(im_v)
        } else {
            f32::NAN
        });
    }
    (re, im, interleaved, mags)
}

fn make_complex_f64(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    let mut interleaved = Vec::with_capacity(n * 2);
    let mut mags = Vec::with_capacity(n);
    for i in 0..n {
        let (r, im_v) = match i % 31 {
            0 => (f64::NAN, 2.0),
            1 => (2.0, f64::INFINITY),
            2 => (f64::INFINITY, f64::NAN),
            3 => (1e200_f64, 1e200_f64),
            4 => (1e-200_f64, 1e-200_f64),
            _ => (
                ((i as f64) * 0.37).sin() * 1e4,
                ((i as f64) * 0.71).cos() * 1e4,
            ),
        };
        re.push(r);
        im.push(im_v);
        interleaved.push(r);
        interleaved.push(im_v);
        mags.push(if r.is_finite() && im_v.is_finite() {
            r.hypot(im_v)
        } else {
            f64::NAN
        });
    }
    (re, im, interleaved, mags)
}

#[test]
fn band_stats_acc_complex_parity_across_all_push_paths() {
    let n = 64 * 64;
    let (re32, im32, inter32, mags32) = make_complex_f32(n);
    let (re64, im64, inter64, mags64) = make_complex_f64(n);
    let mask: Vec<u8> = (0..n).map(|i| u8::from(i % 3 != 0)).collect();
    let xs: Vec<usize> = (0..64).step_by(2).collect();
    let ys: Vec<usize> = (0..64).step_by(2).collect();
    let region = TileRegion::new(64, 64, 64);
    let strided = region.strided(1, 1, NonZeroUsize::new(2).unwrap());
    let opts = StatsOptions::default();

    let run_all = |sample: SampleType, band: &BandData<'_>| {
        let mut acc = BandStatsAcc::new(sample, ValueTransform::IDENTITY, n * 4);
        acc.push_tile(band, region).unwrap();
        acc.push_tile_masked(band, region, &mask).unwrap();
        acc.push_tile(band, strided).unwrap();
        acc.push_tile_coords(band, 64, &xs, &ys).unwrap();
        acc.finish(n * 4, &opts).unwrap()
    };

    let ref32 = run_all(SampleType::Float32, &BandData::F32(Cow::Borrowed(&mags32)));
    let p32 = run_all(
        SampleType::ComplexFloat32,
        &BandData::complex_f32_planar(&re32[..], &im32[..]),
    );
    let i32_s = run_all(
        SampleType::ComplexFloat32,
        &BandData::complex_f32_interleaved(&inter32[..]),
    );
    assert_eq!(p32, ref32);
    assert_eq!(i32_s, ref32);

    let ref64 = run_all(SampleType::Float64, &BandData::F64(Cow::Borrowed(&mags64)));
    let p64 = run_all(
        SampleType::ComplexFloat64,
        &BandData::complex_f64_planar(&re64[..], &im64[..]),
    );
    let i64_s = run_all(
        SampleType::ComplexFloat64,
        &BandData::complex_f64_interleaved(&inter64[..]),
    );
    assert_eq!(p64, i64_s);
    assert_eq!(p64.count, ref64.count);
    assert!((p64.mean.unwrap() - ref64.mean.unwrap()).abs() <= 1e-12 * ref64.mean.unwrap().abs());
    assert!((p64.std.unwrap() - ref64.std.unwrap()).abs() <= 1e-12 * ref64.std.unwrap().abs());
}

#[test]
fn sparse_polygon_weighted_band_stats_parity() {
    let w = 64usize;
    let h = 64usize;
    let n = w * h;
    let (re32, im32, inter32, mags32) = make_complex_f32(n);
    let (re64, im64, inter64, mags64) = make_complex_f64(n);

    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [10.25, 10.25],
        [35.75, 10.25],
        [35.75, 35.75],
        [10.25, 35.75],
    ]]);
    let mask = PolygonMask::from_geometry(&poly).unwrap();
    let projected = mask.project(&grid).unwrap();
    let sub_cov = projected.coverage().unwrap();
    let mut full_cov_vals = vec![0.0_f64; n];
    let sw = sub_cov.window();
    for dy in 0..sw.height {
        for dx in 0..sw.width {
            full_cov_vals[(sw.row0 + dy) * w + (sw.col0 + dx)] = sub_cov.at(dx, dy);
        }
    }
    let cov = Coverage::new(grid.window(), full_cov_vals).unwrap();
    let cells = CellAreas::equal_area(&grid, 1.0).unwrap();
    let weights = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&cells),
        total_area_px: Some(projected.area_px()),
    };
    let opts = StatsOptions::default();

    let stats_p32 = weighted_band_stats(
        &BandData::complex_f32_planar(&re32[..], &im32[..]),
        &cov,
        weights,
        &opts,
    )
    .unwrap();
    let stats_i32 = weighted_band_stats(
        &BandData::complex_f32_interleaved(&inter32[..]),
        &cov,
        weights,
        &opts,
    )
    .unwrap();
    let stats_p64 = weighted_band_stats(
        &BandData::complex_f64_planar(&re64[..], &im64[..]),
        &cov,
        weights,
        &opts,
    )
    .unwrap();
    let stats_i64 = weighted_band_stats(
        &BandData::complex_f64_interleaved(&inter64[..]),
        &cov,
        weights,
        &opts,
    )
    .unwrap();

    let ref32 = weighted_stats(&mags32, &cov, weights, &opts).unwrap();
    let ref64 = weighted_stats(&mags64, &cov, weights, &opts).unwrap();
    assert_eq!(stats_p32, ref32);
    assert_eq!(stats_i32, ref32);
    assert_eq!(stats_p64.count, ref64.count);
    assert_eq!(stats_i64, stats_p64);
    assert!(
        (stats_p64.mean.unwrap() - ref64.mean.unwrap()).abs() <= 1e-12 * ref64.mean.unwrap().abs()
    );
    assert!(
        (stats_p64.std.unwrap() - ref64.std.unwrap()).abs() <= 1e-12 * ref64.std.unwrap().abs()
    );
}

#[test]
fn dense_band_stats_and_zonal_band_stats_match_precomputed_across_all_variants() {
    let w = 16usize;
    let h = 16usize;
    let n = w * h;
    let (re32, im32, inter32, mags32) = make_complex_f32(n);
    let (re64, im64, inter64, mags64) = make_complex_f64(n);
    let u8_data: Vec<u8> = (0..n).map(|i| (i % 250) as u8).collect();
    let u8_f32: Vec<f32> = u8_data
        .iter()
        .map(|&v| if v == 0 { f32::NAN } else { f32::from(v) })
        .collect();
    let opts = StatsOptions::default().with_weighting(Weighting::Area);

    let dp32 =
        dense_band_stats(&BandData::complex_f32_planar(&re32[..], &im32[..]), &opts).unwrap();
    let di32 = dense_band_stats(&BandData::complex_f32_interleaved(&inter32[..]), &opts).unwrap();
    let dref32 = dense_stats(&mags32, &opts).unwrap();
    assert_eq!(dp32, dref32);
    assert_eq!(di32, dref32);

    let dp64 =
        dense_band_stats(&BandData::complex_f64_planar(&re64[..], &im64[..]), &opts).unwrap();
    let di64 = dense_band_stats(&BandData::complex_f64_interleaved(&inter64[..]), &opts).unwrap();
    let dref64 = dense_stats(&mags64, &opts).unwrap();
    assert_eq!(dp64, di64);
    assert_eq!(dp64.count, dref64.count);
    assert!(
        (dp64.mean.unwrap() - dref64.mean.unwrap()).abs() <= 1e-12 * dref64.mean.unwrap().abs()
    );

    let grid = Grid::from_bbox([0.0, 0.0, 16.0, 16.0], 16, 16, GridKind::Geographic).unwrap();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [2.5, 2.5],
        [13.5, 2.5],
        [13.5, 13.5],
        [2.5, 13.5],
    ]]);
    let mask = PolygonMask::from_geometry(&poly).unwrap();

    let bands = [
        BandData::complex_f32_planar(&re32[..], &im32[..]),
        BandData::complex_f32_interleaved(&inter32[..]),
        BandData::complex_f64_planar(&re64[..], &im64[..]),
        BandData::complex_f64_interleaved(&inter64[..]),
        BandData::U8 {
            data: Cow::Borrowed(&u8_data),
            nodata: Some(0),
        },
    ];
    let z_out = zonal_band_stats(&grid, &mask, &bands, &opts, None).unwrap();
    let z_ref32 = zonal_stats(
        &grid,
        &mask,
        &[
            Band {
                name: "c32",
                data: &mags32,
            },
            Band {
                name: "u8",
                data: &u8_f32,
            },
        ],
        &opts,
        None,
    )
    .unwrap();
    let z_ref64 = zonal_stats(
        &grid,
        &mask,
        &[Band {
            name: "c64",
            data: &mags64,
        }],
        &opts,
        None,
    )
    .unwrap();

    assert_eq!(z_out[0], z_ref32[0]);
    assert_eq!(z_out[1], z_ref32[0]);
    assert_eq!(z_out[2], z_out[3]);
    assert_eq!(z_out[2].count, z_ref64[0].count);
    assert!(
        (z_out[2].mean.unwrap() - z_ref64[0].mean.unwrap()).abs()
            <= 1e-12 * z_ref64[0].mean.unwrap().abs()
    );
    assert_eq!(z_out[4], z_ref32[1]);
}

#[test]
fn complex_sample_type_hist_dtype_and_value_transform() {
    assert_eq!(
        HistDtype::for_sample_type(SampleType::ComplexFloat32, false),
        HistDtype::Float32
    );
    assert_eq!(
        HistDtype::for_sample_type(SampleType::ComplexFloat32, true),
        HistDtype::Float32
    );
    assert_eq!(
        HistDtype::for_sample_type(SampleType::ComplexFloat64, false),
        HistDtype::Float64
    );
    assert_eq!(
        HistDtype::for_sample_type(SampleType::ComplexFloat64, true),
        HistDtype::Float64
    );

    let re = [3.0_f32, 0.0, 6.0, 0.0];
    let im = [4.0_f32, 0.0, 8.0, 1.0];
    let vt = ValueTransform::IDENTITY
        .with_nodata(0.0)
        .with_scale_offset(2.0, 1.0)
        .unwrap();
    let mut acc = BandStatsAcc::new(SampleType::ComplexFloat32, vt, 4);
    acc.push_tile(
        &BandData::complex_f32_planar(&re[..], &im[..]),
        TileRegion::new(2, 2, 2),
    )
    .unwrap();
    let stats = acc
        .finish(
            4,
            &StatsOptions::default().with_histogram(HistogramSpec::bins(3)),
        )
        .unwrap();
    assert_eq!(stats.valid_pixels.as_f64(), 3.0);
    assert!((stats.mean.unwrap() - 35.0 / 3.0).abs() < 1e-5);
}

#[test]
fn malformed_complex_band_data_returns_error() {
    let opts = StatsOptions::default();
    assert!(
        dense_band_stats(
            &BandData::complex_f32_interleaved(&[1.0_f32, 2.0, 3.0][..]),
            &opts
        )
        .is_err()
    );
    assert!(
        dense_band_stats(
            &BandData::complex_f64_planar(&[1.0_f64, 2.0][..], &[3.0_f64][..]),
            &opts
        )
        .is_err()
    );
}
