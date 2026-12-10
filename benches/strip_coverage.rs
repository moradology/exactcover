//! Reproducible release-mode benchmarks for zero-alloc random-access strip coverage
//! (`ProjectedMask::coverage_into` + y-bucketed spatial edge index) vs. unindexed per-strip
//! `Coverage::rasterize`.
//!
//! Run with: `cargo bench --bench strip_coverage`

use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::{Duration, Instant};

use exactcover::{Coverage, CoverageScratch, Grid, GridKind, PolygonMask, Window, ZoneGeometry};

fn bench<R>(name: &str, iters: usize, mut f: impl FnMut() -> R) -> Duration {
    for _ in 0..2 {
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
    println!("{name:<58} {:>8.3} ms", best.as_secs_f64() * 1e3);
    best
}

fn noisy_polygon(cx: f64, cy: f64, r_base: f64, n_verts: usize) -> Vec<[f64; 2]> {
    (0..n_verts)
        .map(|i| {
            let theta = TAU * (i as f64) / (n_verts as f64);
            let wobble = 0.12 * r_base * (7.0 * theta).sin()
                + 0.05 * r_base * (23.0 * theta).cos()
                + 0.02 * r_base * (61.0 * theta).sin();
            let r = r_base + wobble;
            [cx + r * theta.cos(), cy + r * theta.sin()]
        })
        .collect()
}

fn main() {
    let w = 2048usize;
    let h = 2048usize;
    let strip_h = 16usize;
    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();

    let strips_seq: Vec<Window> = (0..h)
        .step_by(strip_h)
        .map(|r| Window::new(0, r, w, strip_h))
        .collect();
    assert_eq!(strips_seq.len(), 128);

    // Deterministic shuffled order simulating out-of-order HTTP tile/strip arrival.
    let mut strips_ooo = strips_seq.clone();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for i in (1..strips_ooo.len()).rev() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let j = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) as usize) % (i + 1);
        strips_ooo.swap(i, j);
    }

    // 1. Small polygon (~100 vertices) on 2048x2048
    println!("=== 1. Small Polygon (100 vertices, 2048x2048, 128 x 16-row strips) ===");
    let small_ring = noisy_polygon(1024.3, 1024.7, 750.0, 100);
    let small_px_polys = vec![vec![
        small_ring.iter().map(|&[x, y]| [x, h as f64 - y]).collect(),
    ]];
    let small_mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![small_ring])).unwrap();
    let small_proj = small_mask.project(&grid);

    bench("small 100v: PolygonMask::project()", 20, || {
        small_mask.project(&grid)
    });
    bench(
        "small 100v: ProjectedMask::coverage() full window",
        10,
        || small_proj.coverage().unwrap(),
    );
    let t_small_base = bench(
        "small 100v: baseline Coverage::rasterize (128 strips)",
        5,
        || {
            let mut sum = 0.0;
            for &sw in &strips_seq {
                let cov = Coverage::rasterize(&small_px_polys, &[], &[], sw).unwrap();
                sum += cov.sum();
            }
            sum
        },
    );
    let mut scratch = CoverageScratch::for_window(w, strip_h);
    let t_small_into = bench("small 100v: coverage_into warm (128 strips)", 5, || {
        let mut sum = 0.0;
        for &sw in &strips_seq {
            let view = small_proj.coverage_into(sw, &mut scratch).unwrap();
            sum += view.sum();
        }
        sum
    });
    println!(
        "  -> small 100v strip speedup: {:.2}x\n",
        t_small_base.as_secs_f64() / t_small_into.as_secs_f64()
    );

    // 2. Large high-vertex polygons (10,000 and 20,000 vertices) on 2048x2048
    for n_verts in [10_000usize, 20_000usize] {
        println!("=== 2. Large Polygon ({n_verts} vertices, 2048x2048, 128 x 16-row strips) ===");
        let ring = noisy_polygon(1024.3, 1024.7, 820.0, n_verts);
        let px_polys = vec![vec![ring.iter().map(|&[x, y]| [x, h as f64 - y]).collect()]];
        let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring])).unwrap();
        let proj = mask.project(&grid);

        bench(&format!("{n_verts}v: PolygonMask::project()"), 10, || {
            mask.project(&grid)
        });
        bench(
            &format!("{n_verts}v: ProjectedMask::coverage() full window"),
            5,
            || proj.coverage().unwrap(),
        );
        let t_base = bench(
            &format!("{n_verts}v: baseline Coverage::rasterize (128 strips)"),
            5,
            || {
                let mut sum = 0.0;
                for &sw in &strips_seq {
                    let cov = Coverage::rasterize(&px_polys, &[], &[], sw).unwrap();
                    sum += cov.sum();
                }
                sum
            },
        );
        let t_cold = bench(
            &format!("{n_verts}v: coverage_into cold (project+index+128 strips)"),
            5,
            || {
                let fresh = mask.project(&grid);
                let mut local_scratch = CoverageScratch::for_window(w, strip_h);
                let mut sum = 0.0;
                for &sw in &strips_seq {
                    let view = fresh.coverage_into(sw, &mut local_scratch).unwrap();
                    sum += view.sum();
                }
                sum
            },
        );
        let t_warm_seq = bench(
            &format!("{n_verts}v: coverage_into warm sequential (128 strips)"),
            5,
            || {
                let mut sum = 0.0;
                for &sw in &strips_seq {
                    let view = proj.coverage_into(sw, &mut scratch).unwrap();
                    sum += view.sum();
                }
                sum
            },
        );
        let t_warm_ooo = bench(
            &format!("{n_verts}v: coverage_into warm out-of-order (128 strips)"),
            5,
            || {
                let mut sum = 0.0;
                for &sw in &strips_ooo {
                    let view = proj.coverage_into(sw, &mut scratch).unwrap();
                    sum += view.sum();
                }
                sum
            },
        );
        println!(
            "  -> {n_verts}v speedup vs baseline: cold {:.2}x | warm seq {:.2}x | warm ooo {:.2}x\n",
            t_base.as_secs_f64() / t_cold.as_secs_f64(),
            t_base.as_secs_f64() / t_warm_seq.as_secs_f64(),
            t_base.as_secs_f64() / t_warm_ooo.as_secs_f64(),
        );
    }
}
