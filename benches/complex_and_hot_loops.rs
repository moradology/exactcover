//! Reproducible release-mode throughput benchmarks for zero-copy complex `BandData` views
//! and hot-loop optimizations in `band_stats` and `reducers`.
//!
//! Run with: `cargo bench --bench complex_and_hot_loops`

use std::borrow::Cow;
use std::hint::black_box;
use std::time::{Duration, Instant};

use exactcover::{
    AreaWeights, BandData, BandStatsAcc, CellAreas, Coverage, Grid, GridKind, PolygonMask,
    SampleType, StatsOptions, TileRegion, ValueTransform, ZonalWeights, ZoneGeometry, dense_stats,
    weighted_stats, weighted_stats_typed,
};

fn bench<R>(name: &str, iters: usize, mut f: impl FnMut() -> R) -> Duration {
    // Warmup
    for _ in 0..3 {
        black_box(f());
    }
    let mut best = Duration::MAX;
    for _ in 0..iters {
        let t0 = Instant::now();
        black_box(f());
        let dt = t0.elapsed();
        if dt < best {
            best = dt;
        }
    }
    println!("{name:<52} {:>8.3} ms", best.as_secs_f64() * 1e3);
    best
}

fn main() {
    let opts = StatsOptions::rio_tiler();

    // 1024x1024 complex SAR tile (1,048,576 pixels)
    let w = 1024usize;
    let h = 1024usize;
    let n = w * h;
    let re32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 100.0).collect();
    let im32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 100.0).collect();
    let inter32: Vec<f32> = re32.iter().zip(&im32).flat_map(|(&r, &i)| [r, i]).collect();
    let re64: Vec<f64> = re32.iter().map(|&v| f64::from(v)).collect();
    let im64: Vec<f64> = im32.iter().map(|&v| f64::from(v)).collect();
    let inter64: Vec<f64> = inter32.iter().map(|&v| f64::from(v)).collect();

    // Build 1% sparse polygon coverage (~102x102 with fractional edges) on 1024x1024 grid
    let grid =
        Grid::from_bbox([0.0, 0.0, 10.0, 10.0], w as u32, h as u32, GridKind::Planar).unwrap();
    let poly_1pct = ZoneGeometry::Polygon(vec![vec![
        [1.0025, 1.0025],
        [2.0275, 1.0025],
        [2.0275, 2.0275],
        [1.0025, 2.0275],
    ]]);
    let mask_1pct = PolygonMask::from_geometry(&poly_1pct).unwrap();
    let proj_1pct = mask_1pct.project(&grid);
    let sub_cov = proj_1pct.coverage().unwrap();
    let mut full_cov_1pct = vec![0.0_f64; n];
    let sw = sub_cov.window();
    for dy in 0..sw.height {
        for dx in 0..sw.width {
            full_cov_1pct[(sw.row0 + dy) * w + (sw.col0 + dx)] = sub_cov.at(dx, dy);
        }
    }
    let cov_1pct = Coverage::new(grid.window(), full_cov_1pct).unwrap();
    let cells = CellAreas::equal_area(&grid, 1.0).unwrap();
    let weights_1pct = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&cells),
        total_area_px: Some(proj_1pct.area_px()),
    };

    println!("=== 1. Sparse 1% Polygon on 1024x1024 Complex SAR Tile ===");
    let b_pre32 = bench(
        "baseline: precompute Vec<f32> hypot + weighted_stats",
        10,
        || {
            let mags: Vec<f32> = re32
                .iter()
                .zip(&im32)
                .map(|(&r, &i)| {
                    if r.is_finite() && i.is_finite() {
                        r.hypot(i)
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            weighted_stats(&mags, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    let b_zc_p32 = bench(
        "zero-copy: weighted_stats_typed (ComplexF32Planar)",
        10,
        || {
            let band = BandData::complex_f32_planar(&re32[..], &im32[..]);
            weighted_stats_typed(&band, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    let b_zc_i32 = bench(
        "zero-copy: weighted_stats_typed (ComplexF32Interl.)",
        10,
        || {
            let band = BandData::complex_f32_interleaved(&inter32[..]);
            weighted_stats_typed(&band, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    println!(
        "  -> f32 speedup: planar {:.2}x, interleaved {:.2}x\n",
        b_pre32.as_secs_f64() / b_zc_p32.as_secs_f64(),
        b_pre32.as_secs_f64() / b_zc_i32.as_secs_f64(),
    );

    let b_pre64 = bench(
        "baseline: precompute Vec<f64> hypot + weighted_stats",
        10,
        || {
            let mags: Vec<f64> = re64
                .iter()
                .zip(&im64)
                .map(|(&r, &i)| {
                    if r.is_finite() && i.is_finite() {
                        r.hypot(i)
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            weighted_stats(&mags, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    let b_zc_p64 = bench(
        "zero-copy: weighted_stats_typed (ComplexF64Planar)",
        10,
        || {
            let band = BandData::complex_f64_planar(&re64[..], &im64[..]);
            weighted_stats_typed(&band, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    let b_zc_i64 = bench(
        "zero-copy: weighted_stats_typed (ComplexF64Interl.)",
        10,
        || {
            let band = BandData::complex_f64_interleaved(&inter64[..]);
            weighted_stats_typed(&band, &cov_1pct, weights_1pct, &opts).unwrap()
        },
    );
    println!(
        "  -> f64 speedup: planar {:.2}x, interleaved {:.2}x\n",
        b_pre64.as_secs_f64() / b_zc_p64.as_secs_f64(),
        b_pre64.as_secs_f64() / b_zc_i64.as_secs_f64(),
    );

    println!("=== 2. Streaming Tile Accumulation (1024x1024 Complex SAR) ===");
    let region = TileRegion::new(w, w, h);
    let mask_25pct: Vec<u8> = (0..n).map(|i| u8::from(i % 4 == 0)).collect();

    let t_pre_acc32 = bench("baseline: precompute Vec<f32> + push_tile", 10, || {
        let mags: Vec<f32> = re32
            .iter()
            .zip(&im32)
            .map(|(&r, &i)| {
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f32::NAN
                }
            })
            .collect();
        let mut acc = BandStatsAcc::new(SampleType::Float32, ValueTransform::IDENTITY, n);
        acc.push_tile(&BandData::F32(Cow::Borrowed(&mags)), region)
            .unwrap();
        acc
    });
    let t_zc_acc32 = bench("zero-copy: push_tile (ComplexF32Planar)", 10, || {
        let band = BandData::complex_f32_planar(&re32[..], &im32[..]);
        let mut acc = BandStatsAcc::new(SampleType::ComplexFloat32, ValueTransform::IDENTITY, n);
        acc.push_tile(&band, region).unwrap();
        acc
    });
    let t_zc_acc32_i = bench("zero-copy: push_tile (ComplexF32Interleaved)", 10, || {
        let band = BandData::complex_f32_interleaved(&inter32[..]);
        let mut acc = BandStatsAcc::new(SampleType::ComplexFloat32, ValueTransform::IDENTITY, n);
        acc.push_tile(&band, region).unwrap();
        acc
    });
    println!(
        "  -> f32 dense push_tile speedup: planar {:.2}x, interleaved {:.2}x\n",
        t_pre_acc32.as_secs_f64() / t_zc_acc32.as_secs_f64(),
        t_pre_acc32.as_secs_f64() / t_zc_acc32_i.as_secs_f64(),
    );

    let t_pre_acc64_m = bench(
        "baseline: precompute Vec<f64> + push_tile_masked 25%",
        10,
        || {
            let mags: Vec<f64> = re64
                .iter()
                .zip(&im64)
                .map(|(&r, &i)| {
                    if r.is_finite() && i.is_finite() {
                        r.hypot(i)
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            let mut acc = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, n / 4);
            acc.push_tile_masked(&BandData::F64(Cow::Borrowed(&mags)), region, &mask_25pct)
                .unwrap();
            acc
        },
    );
    let t_zc_acc64_m = bench(
        "zero-copy: push_tile_masked 25% (ComplexF64Planar)",
        10,
        || {
            let band = BandData::complex_f64_planar(&re64[..], &im64[..]);
            let mut acc =
                BandStatsAcc::new(SampleType::ComplexFloat64, ValueTransform::IDENTITY, n / 4);
            acc.push_tile_masked(&band, region, &mask_25pct).unwrap();
            acc
        },
    );
    println!(
        "  -> f64 masked 25% push_tile speedup: {:.2}x\n",
        t_pre_acc64_m.as_secs_f64() / t_zc_acc64_m.as_secs_f64(),
    );

    println!("=== 3. Real-Dtype Hot Loops (1024x1024) ===");
    let f64_band = BandData::F64(Cow::Borrowed(&re64));
    bench("BandStatsAcc::push_tile (F64, 1M px)", 10, || {
        let mut acc = BandStatsAcc::new(SampleType::Float64, ValueTransform::IDENTITY, n);
        acc.push_tile(&f64_band, region).unwrap();
        acc
    });

    let i64_vals: Vec<i64> = (0..n).map(|i| (i as i64) - 500_000).collect();
    let i64_band = BandData::I64 {
        data: Cow::Borrowed(&i64_vals),
        nodata: Some(-999_999),
        valid: Some(Cow::Borrowed(&mask_25pct)),
    };
    bench(
        "BandStatsAcc::push_tile (I64 + valid mask, 1M px)",
        10,
        || {
            let mut acc = BandStatsAcc::new(SampleType::Int64, ValueTransform::IDENTITY, n / 4);
            acc.push_tile(&i64_band, region).unwrap();
            acc
        },
    );

    bench("dense_stats (f32, 1M px)", 10, || {
        dense_stats(&re32, &opts).unwrap()
    });

    // Dense fractional polygon (512x512 = 262,144 pixels) for weighted_stats f32 & f64
    let fw = 512usize;
    let fh = 512usize;
    let fn_px = fw * fh;
    let mut frac_cov_vals = vec![1.0_f64; fn_px];
    for x in 0..fw {
        frac_cov_vals[x] = 0.5;
        frac_cov_vals[(fh - 1) * fw + x] = 0.5;
    }
    let fgrid = Grid::from_bbox(
        [0.0, 0.0, fw as f64, fh as f64],
        fw as u32,
        fh as u32,
        GridKind::Planar,
    )
    .unwrap();
    let frac_cov = Coverage::new(fgrid.window(), frac_cov_vals).unwrap();
    let fcells = CellAreas::equal_area(&fgrid, 1.0).unwrap();
    let fweights = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&fcells),
        total_area_px: Some(fn_px as f64 - fw as f64),
    };
    bench("weighted_stats (f32, 512x512 fractional poly)", 10, || {
        weighted_stats(&re32[..fn_px], &frac_cov, fweights, &opts).unwrap()
    });
    bench("weighted_stats (f64, 512x512 fractional poly)", 10, || {
        weighted_stats(&re64[..fn_px], &frac_cov, fweights, &opts).unwrap()
    });
}
