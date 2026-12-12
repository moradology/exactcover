#!/usr/bin/env python3
"""Generate per-cell coverage fixtures from pinned C++ exactextract (Python binding).

Usage: uv run --with exactextract==0.3.0 --with numpy python oracle/gen_exactextract.py OUT.json

Geometry is authored in *pixel space* (x = column, y = row, row 0 at the top). The raster handed
to exactextract spans x in [0, W], y in [0, H] with y flipped (y_geo = H - y_px), so cell_id is
row-major from the top-left exactly like exactcover's windows. Output is the raw per-cell
`(cell_id, coverage)` list, before any weighted reduction.
"""
import json
import sys

import numpy as np
import exactextract
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource

PINNED = "0.3.0"
if exactextract.__version__ != PINNED:
    sys.exit(f"exactextract {exactextract.__version__} != pinned {PINNED}")


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def closed(ring):
    return ring if ring[0] == ring[-1] else ring + [ring[0]]


def cases():
    out = []

    # abs_floor: absolute tolerance on top of 1e-6 relative (exactextract stores f32). Dyadic
    # geometry is bit-exact in both libraries (floor 0 for slivers, so a dropped or leaked sliver
    # fails). Non-dyadic coordinates leave ~1e-15 prefix-sum roundoff in cells no edge touches,
    # which exactextract reports as absent, hence the 1e-14 floor there.
    def add(name, w, h, polygons, mode="exact", note="", abs_floor=1e-16):
        out.append(dict(name=name, width=w, height=h, polygons=polygons, mode=mode, note=note,
                        abs_floor=abs_floor))

    # dyadic slivers 2^-k, including areas far below 1e-12 (k=20 -> 2^-40 ~ 9.1e-13)
    for k in (1, 2, 4, 8, 12, 16, 19, 20, 24, 28):
        s = 2.0 ** -k
        add(f"sliver_2^-{k}", 3, 3, [[rect(1.0, 1.0, 1.0 + s, 1.0 + s)]],
            note="square of side 2^-k at cell corner; area 2^-2k", abs_floor=0.0)
    add("sliver_thin_strip", 4, 4, [[rect(0.25, 0.0, 0.25 + 2.0 ** -30, 4.0)]], abs_floor=0.0)
    # holes
    add("hole_off_grid", 8, 8, [[rect(0.5, 0.5, 7.5, 7.5), rect(2.25, 2.25, 5.75, 5.5)]])
    add("hole_touching_outer_edge", 6, 6, [[rect(1, 1, 5, 5), rect(1, 2, 3, 4)]])
    add("two_holes", 8, 8, [[rect(0.5, 0.5, 7.5, 7.5), rect(1.5, 1.5, 3.5, 3.5), rect(4.25, 4.25, 6.75, 6.75)]])
    add("island_in_hole", 8, 8, [[rect(0.75, 0.75, 7.25, 7.25), rect(2.25, 2.25, 5.75, 5.75)],
                                 [rect(3.25, 3.25, 4.75, 4.75)]])
    # edges / corners
    add("aligned_cells", 5, 5, [[rect(1, 1, 4, 3)]])
    add("ring_on_raster_border", 4, 4, [[rect(0, 0, 4, 4)]])
    add("corner_touch_diamond", 4, 4, [[[[2, 0], [4, 2], [2, 4], [0, 2], [2, 0]]]])
    add("touching_corner_only", 4, 4, [[[[1, 1], [2, 1], [1.5, 0.0], [1, 1]]]])
    add("triangle", 6, 6, [[[[0.3, 0.2], [5.4, 1.1], [2.2, 5.7], [0.3, 0.2]]]], abs_floor=1e-14)
    add("concave_L", 8, 8, [[[[0.5, 0.5], [6.75, 0.5], [6.75, 3.25], [3.5, 3.25], [3.5, 7.25], [0.5, 7.25], [0.5, 0.5]]]])
    add("thin_diagonal", 6, 6, [[[[0, 0.0], [6, 5.5], [6, 6], [0, 0.5], [0, 0.0]]]], abs_floor=1e-14)
    # winding
    add("winding_cw", 6, 6, [[rect(1.25, 0.75, 4.75, 5.25)]])
    add("winding_ccw", 6, 6, [[rect(1.25, 0.75, 4.75, 5.25)[::-1]]])
    add("winding_hole_flipped", 8, 8, [[rect(0.5, 0.5, 7.5, 7.5)[::-1], rect(2.25, 2.25, 5.75, 5.5)[::-1]]])
    # window partially outside polygon / polygon partially outside window
    add("polygon_overhangs_raster", 4, 4, [[rect(-3.5, -2.25, 2.5, 6.0)]])
    add("polygon_covers_raster", 3, 3, [[rect(-1, -1, 10, 10)]])
    add("polygon_far_outside", 3, 3, [[rect(10, 10, 12, 12)]])
    add("window_inside_big_polygon_edge", 5, 5, [[[[ -2.5, 2.5], [2.5, -2.5], [7.5, 2.5], [2.5, 7.5], [-2.5, 2.5]]]])
    # multi-polygon, disjoint (same cell shared)
    add("multipolygon_shared_cell", 4, 4, [[rect(0.25, 0.25, 0.5, 0.5)], [rect(0.6, 0.6, 0.9, 0.9)]])
    # overlap: documented divergence
    add("overlap_same_cell", 4, 4, [[rect(0.0, 0.0, 0.75, 0.75)], [rect(0.25, 0.25, 1.0, 1.0)]],
        mode="overlap",
        note="exactextract sums overlapping parts of a MultiPolygon (1.125 here, i.e. >1); "
             "exactcover documents capped addition min(1, a+b). Expected divergence, asserted "
             "as exactcover == min(1, exactextract).")
    # empty geometry
    add("empty_polygon", 3, 3, [], note="no polygons -> no covered cells")
    return out


def geo(poly, h):
    rings = [[[x, h - y] for x, y in closed(r)] for r in poly]
    return rings


def run(case):
    w, h = case["width"], case["height"]
    if not case["polygons"]:
        return []
    rast = NumPyRasterSource(np.ones((h, w)), xmin=0, ymin=0, xmax=w, ymax=h, nodata=-9999)
    geom = {"type": "MultiPolygon", "coordinates": [geo(p, h) for p in case["polygons"]]}
    feat = {"type": "Feature", "properties": {}, "geometry": geom}
    res = exact_extract(rast, [feat], ["cell_id", "coverage"])
    p = res[0]["properties"]
    return [[int(i), float(c)] for i, c in zip(np.atleast_1d(p["cell_id"]), np.atleast_1d(p["coverage"]))]


def main():
    path = sys.argv[1]
    cs = cases()
    for c in cs:
        c["expected"] = run(c)
    with open(path, "w") as f:
        json.dump({"exactextract_version": PINNED, "cases": cs}, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
