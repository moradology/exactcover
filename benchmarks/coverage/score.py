# /// script
# dependencies = ["numpy"]
# ///
"""Score harness outputs against work/truth.npz.

    uv run --no-project --python 3.12 score.py work/rust work/cpp > results.json

work/rust holds the Rust harness output (case*.f64, rust_times.json), work/cpp the C++ harness
output (*_case*.f64, cpp_times.json). Error is the mean absolute coverage error per partially
covered cell, summed over the six countries.
"""
import collections, json, sys
import numpy as np

rust_dir, cpp_dir = sys.argv[1:3]
cases = json.load(open("work/cases.json")); truth = np.load("work/truth.npz")
rt = {i: d["us"] for i, d in enumerate(json.load(open(f"{rust_dir}/rust_times.json")))}
ct = collections.defaultdict(dict)
for d in json.load(open(f"{cpp_dir}/cpp_times.json")): ct[d["method"]][d["case"]] = d["us"]
names = {"exactextract": "exactextract 0.3.0 (C++ core)", "gdal_k1": "GDAL rasterize (cell centre)",
         "gdal_k2": "GDAL 2x2 supersample", "gdal_k4": "GDAL 4x4 supersample", "gdal_k8": "GDAL 8x8 supersample",
         "gdal_k16": "GDAL 16x16 supersample", "gdal_at": "GDAL all_touched"}
out = {}
for N in sorted({c["N"] for c in cases}):
    idx = [i for i, c in enumerate(cases) if c["N"] == N]; out[str(N)] = {}
    def score(label, load, times):
        if any(i not in times for i in idx): return           # method skipped (buffer too large)
        err = part = mx = 0
        for i in idx:
            t = truth[f"t{i}"]; g = load(i).reshape(t.shape)
            err += np.abs(g - t).sum(); part += int(((t > 1e-9) & (t < 1 - 1e-9)).sum()); mx = max(mx, np.abs(g - t).max())
        out[str(N)][label] = dict(mae_per_boundary_cell=err / part, max_abs=float(mx), us_total=sum(times[i] for i in idx))
    score("exactcover (1 thread)", lambda i: np.fromfile(f"{rust_dir}/case{i}.f64", "<f8"), rt)
    for key, label in names.items():
        stem = "ee" if key == "exactextract" else key
        score(label, lambda i, s=stem: np.fromfile(f"{cpp_dir}/{s}_case{i}.f64", "<f8"), ct[key])
json.dump(out, open("/dev/stdout", "w"), indent=1)
