# Zonal statistics speed

Times `StreamingZonalAcc` and batch `zonal_stats_band` in exactcover 0.3.0, 0.3.1 and this
checkout. The versions differ in how they sum:

- **0.3.0** sums `coverage * value` in plain `f64`, so it is fast but not exact.
- **0.3.1** sums exactly in a full-width integer.
- **0.3.2** keeps that exact sum in registers.

All three compute the same statistics, and the 0.3.1 and 0.3.2 sums are bit-identical. The runs check that.

![Zonal statistics: time per cell](../zonal_speed.png)

## What is timed

**Workloads.** Each covers 2^20 pushed cells:

- **One zone:** every cell into one accumulator, then `finish`.
- **Zones of 64 and zones of 4:** `new`, the pushes, then `finish`, for every zone. Small zones show the per-zone cost.
- **Strips:** accumulators of 4096 cells, merged into one.
- **`push_slice`:** f32 strips of 4096 cells into one accumulator.
- **Batch:** `zonal_stats_band` over a 1024 × 1024 f32 raster and one star-shaped polygon.

**Data.** The values are:

- f32 temperatures (270–310);
- integers 0–9999;
- mixed-sign `f64` over 12 decades.

In each of these, 1 cell in 10 is partly covered, at random. Two more sets use the f32 temperatures with every cell partly covered, or every cell fully covered.

**Unusual data.** Kept out of the geometric mean:

- f32 data with 1% unmasked `f32::MIN` nodata sentinels;
- f32 data where every zone of 64 starts with a sentinel;
- random `f64` with exponents across the whole range. This is the worst case for an exact sum.

**Method.**

- Each version is built into its own binary.
- Each run is its own process, pinned to one core.
- Every timed call passes the whole result through `black_box`, so no statistic can be optimized away.
- A cell's time is the median of 41 runs (15 for batch) in each pass. Six passes alternate the order of the versions, and `results.json` reports the median over passes.

## Reproduce

Needs Rust, git (the 0.3.0 and 0.3.1 tags are built from this checkout) and `uv`. Pinning uses
`taskset` and works on Linux only; elsewhere the runs are unpinned.

```sh
cd benchmarks/zonal
./run.sh 15 6                                                  # CPU core to pin to, passes (~35 min)
uv run --no-project --python 3.12 score.py work/times.jsonl > results.json
uv run --no-project --python 3.12 plot.py results.json ../zonal_speed.png "your CPU"
```

`score.py` exits with an error if any sum from this checkout differs from 0.3.1's. Timings vary
by machine and background load. The published numbers come from an AMD Threadripper 3960X.
