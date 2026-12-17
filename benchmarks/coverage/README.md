# Coverage accuracy vs time

Compares `exactcover` with GDAL rasterization at several supersampling factors and with
[`exactextract`](https://github.com/isciences/exactextract) 0.3.0 (C++) on one task: per-cell
fractional coverage of real country polygons, at 256 and 1024 px on the long side.

- **Ground truth** is GEOS cell-by-cell intersection area (`prepare.py`), independent of every
  method tested. Summed cell areas match polygon areas to about 1e-10.
- **Error** is the mean absolute coverage error per partially covered cell, over six countries
  (Norway, Indonesia, Chile, Switzerland, Italy, Canada: fjords, archipelagos, thin and
  compact shapes).
- **Timing** covers the core call only, single-threaded, with geometry already parsed. For GDAL
  that is `GDALRasterizeGeometries` plus block-averaging to a coverage grid; for `exactextract`,
  `raster_cell_intersection`; for `exactcover`, `Coverage::rasterize`. Each is the best of 5-7 runs.
  A Python-level comparison (rasterio, `exactextract` bindings) inflates GDAL and `exactextract`
  times with binding overhead, so use the native harnesses here.

![Coverage accuracy vs time](../coverage_pareto.png)

## Reproduce

Needs Rust, a C++17 compiler, GEOS and GDAL (headers and libraries), CMake and `uv`. The
numbers in the main README came from a conda-forge environment (`gdal`, `geos`, `cmake`, `rust`,
compilers) on an x86_64 Linux machine.

```sh
cd benchmarks/coverage
./fetch_data.sh                                              # Natural Earth, public domain
uv run --no-project --python 3.12 prepare.py                 # work/cases.bin + work/truth.npz

# exactcover (single thread; add --features par for the parallel build)
mkdir -p work/rust && (cd rust && cargo run --release -- ../work/cases.bin ../work/rust) > work/rust/rust_times.json

# exactextract (build libexactextract with -DBUILD_CLI=OFF -DBUILD_TEST=OFF -DBUILD_PYTHON=OFF)
# and GDAL, in one C++ binary
g++ -O2 -std=c++17 -I"$PREFIX/include" -I/path/to/exactextract/src -I/path/to/exactextract/build \
    cpp/harness.cpp /path/to/exactextract/build/libexactextract.a \
    -L"$PREFIX/lib" -lgeos_c -lgdal -o work/cbench
mkdir -p work/cpp && ./work/cbench work/cases.bin work/cpp > work/cpp/cpp_times.json

uv run --no-project --python 3.12 score.py work/rust work/cpp > results.json
uv run --no-project --python 3.12 plot.py results.json ../coverage_pareto.png "your CPU"
```

Timings vary by machine and background load (the same code was about 3x faster on an Apple M-series
laptop than on the Threadripper used for the published numbers, with the same ranking). Errors are
deterministic.

Natural Earth data is public domain (naturalearthdata.com). No data is committed here.
