//! Zonal statistics timing: `StreamingZonalAcc` and batch `zonal_stats_band`, ns per cell.
//!
//!   zonal-bench time <workload> <dataset> <reps>   one JSON line: median, quartiles, result bits
//!   zonal-bench sizeof                             size_of::<StreamingZonalAcc>()
//!
//! The same source is built against each exactcover version (see run.sh), so every version runs
//! in its own process. Every timed call passes the whole result through `black_box`, so no
//! statistic can be optimized away.

use exactcover::{
    CellWeight, GeomKind, Grid, GridKind, PolygonMask, StatsOptions, StreamingZonalAcc,
    ValidCellWeight, ZoneGeometry, zonal_stats_band,
};
use std::{hint::black_box, time::Instant};

/// Cells per timed run (batch: a 1024 x 1024 raster).
const N: usize = 1 << 20;

/// xorshift64, so every version sees the same data.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// `(value, coverage)` per cell.
fn dataset(kind: &str) -> Vec<(f64, f64)> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    (0..N)
        .map(|i| {
            let temperature = |r: &mut Rng| (270.0 + 40.0 * r.unit()) as f32 as f64;
            let v = match kind {
                // f32 temperatures in kelvin.
                "f32temp" | "f32edge" | "f32full" => temperature(&mut r),
                // Integer reflectances.
                "u16refl" => (r.next() % 10_000) as f64,
                // Mixed-sign full-precision f64 over 12 decades.
                "f64wide" => (r.unit() - 0.5) * 10f64.powi((r.next() % 12) as i32 - 6),
                // Temperatures with ~1% unmasked f32::MIN nodata sentinels.
                "f32sentinel" if r.next() % 100 == 0 => f32::MIN as f64,
                "f32sentinel" => temperature(&mut r),
                // A sentinel every 64th cell: every zone of 64 starts in nodata.
                "f32zonestart" if i % 64 == 0 => f32::MIN as f64,
                "f32zonestart" => temperature(&mut r),
                // Adversarial: random sign and mantissa, exponents uniform in [-1000, 1000].
                "f64full" => {
                    let m = (r.unit() + 1.0) * if r.next() & 1 == 0 { 1.0 } else { -1.0 };
                    m * 2f64.powi((r.next() % 2001) as i32 - 1000)
                }
                _ => panic!("unknown dataset {kind}"),
            };
            let cov = match kind {
                "f32full" => 1.0,
                "f32edge" => r.unit(),
                // Otherwise 1 cell in 10 is partly covered, at random.
                _ if r.next() % 10 == 0 => r.unit(),
                _ => 1.0,
            };
            (v, cov)
        })
        .collect()
}

fn w(cov: f64) -> CellWeight {
    CellWeight::new(cov, cov).with_area_m2(cov)
}

/// One zone of every cell.
fn push_all(c: &[(f64, f64)]) -> f64 {
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    for &(v, cov) in c {
        acc.push(black_box(v), w(cov), cov > 1e-6).unwrap();
    }
    black_box(acc.finish(None)).sum
}

/// Many small zones: new, `per` pushes, finish.
fn zones(c: &[(f64, f64)], per: usize) -> f64 {
    let mut t = 0.0;
    for chunk in c.chunks(per) {
        let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
        for &(v, cov) in chunk {
            acc.push(black_box(v), w(cov), cov > 1e-6).unwrap();
        }
        t += black_box(acc.finish(None)).sum;
    }
    t
}

/// Strip accumulators merged into one zone.
fn strips(c: &[(f64, f64)], strip: usize) -> f64 {
    let mut total = StreamingZonalAcc::new(GeomKind::Polygon);
    for chunk in c.chunks(strip) {
        let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
        for &(v, cov) in chunk {
            acc.push(black_box(v), w(cov), cov > 1e-6).unwrap();
        }
        total.merge(&acc).unwrap();
    }
    black_box(total.finish(None)).sum
}

/// `push_slice` of f32 strips into one long-lived accumulator.
fn slices(vals: &[f32], ws: &[ValidCellWeight], strip: usize) -> f64 {
    let mut acc = StreamingZonalAcc::new(GeomKind::Polygon);
    for (v, ws) in vals.chunks(strip).zip(ws.chunks(strip)) {
        acc.push_slice(black_box(v), ws).unwrap();
    }
    black_box(acc.finish(None)).sum
}

/// Batch `zonal_stats_band` over a 1024 x 1024 f32 raster and one star-shaped polygon.
struct Batch {
    grid: Grid,
    mask: PolygonMask,
    band: Vec<f32>,
}
fn batch_data(c: &[(f64, f64)]) -> Batch {
    let side = 1024usize;
    let s = side as f64;
    let grid = Grid::from_bbox([0.0, 0.0, s, s], side as u32, side as u32, GridKind::Planar).unwrap();
    let ring: Vec<[f64; 2]> = (0..=96)
        .map(|k| {
            let a = k as f64 * std::f64::consts::TAU / 96.0;
            let rad = s * (0.40 + 0.04 * (5.0 * a).sin());
            [s / 2.0 + rad * a.cos(), s / 2.0 + rad * a.sin()]
        })
        .collect();
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring])).unwrap();
    let band = (0..side * side).map(|i| c[i % c.len()].0 as f32).collect();
    Batch { grid, mask, band }
}
fn batch(b: &Batch) -> f64 {
    let stats = zonal_stats_band(&b.grid, &b.mask, black_box(&b.band), &StatsOptions::default());
    black_box(stats.unwrap()).sum
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("sizeof") => println!("{}", std::mem::size_of::<StreamingZonalAcc>()),
        Some("time") => {
            let (workload, ds) = (args[2].as_str(), args[3].as_str());
            let reps: usize = args[4].parse().unwrap();
            let c = dataset(ds);
            let vals: Vec<f32> = c.iter().map(|&(v, _)| v as f32).collect();
            let ws: Vec<ValidCellWeight> = c.iter().map(|&(_, cov)| ValidCellWeight::new(w(cov)).unwrap()).collect();
            let bd = (workload == "batch").then(|| batch_data(&c));
            let run = || match workload {
                "push_all" => push_all(&c),
                "zones64" => zones(&c, 64),
                "zones4" => zones(&c, 4),
                "strips4096" => strips(&c, 4096),
                "slices4096" => slices(&vals, &ws, 4096),
                "batch" => batch(bd.as_ref().unwrap()),
                _ => panic!("unknown workload {workload}"),
            };
            let result = run();
            for _ in 0..3 {
                black_box(run());
            }
            let mut ns: Vec<f64> = (0..reps)
                .map(|_| {
                    let t = Instant::now();
                    black_box(run());
                    t.elapsed().as_nanos() as f64 / N as f64
                })
                .collect();
            ns.sort_by(f64::total_cmp);
            println!(
                "{{\"median_ns\": {:.4}, \"p25_ns\": {:.4}, \"p75_ns\": {:.4}, \"result_bits\": \"{:016x}\"}}",
                ns[reps / 2],
                ns[reps / 4],
                ns[3 * reps / 4],
                result.to_bits()
            );
        }
        _ => {
            eprintln!("usage: zonal-bench time <workload> <dataset> <reps> | sizeof");
            std::process::exit(2);
        }
    }
}
