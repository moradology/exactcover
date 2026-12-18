# /// script
# dependencies = []
# ///
"""Summarise work/times.jsonl (from run.sh) into results.json.

    uv run --no-project --python 3.12 score.py work/times.jsonl > results.json

Each cell's time per version is the median over passes of the per-run medians. Exits non-zero if
any sum from this checkout differs from 0.3.1 by a single bit: the sums must be identical.
"""
import collections, json, math, statistics, sys

lines = [json.loads(l) for l in open(sys.argv[1])]
machine = next(l for l in lines if "cpu" in l)
versions = {l["version"]: {"label": l["label"], "sizeof": l["sizeof"]} for l in lines if "sizeof" in l}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
bits = collections.defaultdict(dict)
order = []
for l in lines:
    if "median_ns" not in l:
        continue
    key = (l["workload"], l["dataset"])
    if key not in runs:
        order.append(key)
    runs[key][l["version"]].append(l["median_ns"])
    bits[key].setdefault(l["version"], set()).add(l["result_bits"])

GUARDS = {"f32sentinel", "f32zonestart", "f64full"}
cells, bad = [], []
for w, d in order:
    ns = {v: round(statistics.median(xs), 3) for v, xs in runs[(w, d)].items()}
    spread = {v: round(max(xs) - min(xs), 3) for v, xs in runs[(w, d)].items()}
    b = {v: sorted(s) for v, s in bits[(w, d)].items()}
    identical = b["head"] == b["0.3.1"] and len(b["head"]) == 1
    if not identical:
        bad.append(f"{w} {d}: head {b['head']} vs 0.3.1 {b['0.3.1']}")
    cells.append({"workload": w, "dataset": d, "guard": d in GUARDS, "ns_per_cell": ns,
                  "pass_spread_ns": spread, "sum_bits_match_0.3.1": identical})

def geomean(num, den):
    xs = [c["ns_per_cell"][num] / c["ns_per_cell"][den] for c in cells if not c["guard"] and c["workload"] != "batch"]
    return round(math.exp(sum(map(math.log, xs)) / len(xs)), 3)

out = {"machine": machine, "versions": versions, "cells": cells,
       "streaming_geomean_vs_0.3.0": {"0.3.1": geomean("0.3.1", "0.3.0"), "head": geomean("head", "0.3.0")}}
json.dump(out, sys.stdout, indent=1)
print()
if bad:
    sys.exit("sums differ from 0.3.1:\n" + "\n".join(bad))
