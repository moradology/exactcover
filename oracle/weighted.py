"""Regenerate the statistics fixture in CI, compare Rust to fresh C++ results."""

import json
import sys

import numpy as np
from gen_exactextract import NumPyRasterSource, cases, exact_extract, geo


def row_weights(h):
    # Integrate the WGS84 surface element numerically, independently of
    # exactcover's closed form. A constant scale cancels from mean and std.
    edges = np.deg2rad(np.linspace(80, 10, h + 1))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    mid = (edges[1:] + edges[:-1]) / 2
    phi = mid[:, None] + nodes * (edges[0] - edges[1]) / 2
    f = 1 / 298.257223563
    return (np.cos(phi) / (1 - f * (2 - f) * np.sin(phi) ** 2) ** 2) @ weights


results = []
for case in cases():
    if case["mode"] == "overlap" or not case["polygons"]:
        continue
    w, h = case["width"], case["height"]
    data = ((np.arange(h * w) * 13) % 37 - 10).astype(float).reshape(h, w)
    data.flat[::7] = -9999
    weights = np.broadcast_to(row_weights(h)[:, None], (h, w)).copy()

    def source(values):
        return NumPyRasterSource(values, xmin=0, ymin=0, xmax=w, ymax=h, nodata=-9999)

    feat = {
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [geo(p, h) for p in case["polygons"]],
        },
    }
    fields = ["count", "sum", "mean", "stdev", "weighted_mean", "weighted_stdev"]
    p = exact_extract(source(data), [feat], fields, weights=source(weights))[0][
        "properties"
    ]
    if p["count"] > 0:
        results.append({"name": case["name"], **{key: float(p[key]) for key in fields}})
with open(sys.argv[1], "w") as file:
    json.dump(results, file, allow_nan=False, indent=2)
    file.write("\n")
