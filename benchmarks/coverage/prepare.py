# /// script
# dependencies = ["shapely", "numpy"]
# ///
"""Build benchmark inputs and the GEOS ground truth.

    uv run --no-project --python 3.12 prepare.py [GRID_SIZE ...]   # default: 256 1024

Writes work/cases.bin (polygons in y-down pixel space, read by both harnesses) and
work/truth.npz (exact per-cell coverage from GEOS, independent of every method tested).
"""
import json, math, os, struct, sys
import numpy as np, shapely
from shapely import affinity
from shapely.geometry import shape, box

WANT = ["Norway", "Indonesia", "Chile", "Switzerland", "Italy", "Canada"]
SIZES = [int(a) for a in sys.argv[1:]] or [256, 1024]


def truth(poly, W, H, blk=32):
    """Exact per-cell coverage. `poly` is in y-up pixel space (cell = 1x1); row 0 is the top."""
    out = np.zeros((H, W)); shapely.prepare(poly)
    for by in range(0, H, blk):
        for bx in range(0, W, blk):
            x1, y1 = min(bx + blk, W), min(by + blk, H)
            bb = box(bx, by, x1, y1)
            if not poly.intersects(bb): continue
            rows, cols = slice(H - y1, H - by), slice(bx, x1)
            if poly.contains(bb): out[rows, cols] = 1; continue
            clipped = poly.intersection(bb)
            xs, ys = np.meshgrid(np.arange(bx, x1), np.arange(by, y1))
            a = shapely.area(shapely.intersection(shapely.box(xs, ys, xs + 1, ys + 1), clipped))
            out[rows, cols] = a[::-1]
    return out


def ring(coords):
    pts = [(float(x), float(y)) for x, y in coords]
    return pts[:-1] if pts[0] == pts[-1] else pts


feats = {f["properties"]["NAME"]: shape(f["geometry"])
         for f in json.load(open("data/ne_50m_admin_0_countries.geojson"))["features"] if f["properties"]["NAME"] in WANT}
os.makedirs("work", exist_ok=True)
cases, tr = [], {}
with open("work/cases.bin", "wb") as f:
    cases_meta = [(n, N) for n in WANT for N in SIZES]
    f.write(struct.pack("<I", len(cases_meta)))
    for i, (name, N) in enumerate(cases_meta):
        g = feats[name]; minx, miny, maxx, maxy = g.bounds
        cell = max(maxx - minx, maxy - miny) / N
        W, H = math.ceil((maxx - minx) / cell), math.ceil((maxy - miny) / cell)
        up = affinity.affine_transform(g, [1 / cell, 0, 0, 1 / cell, -minx / cell, -miny / cell])
        t = truth(up, W, H); tr[f"t{i}"] = t
        print(f"{name} {N}: {W}x{H}, {int(((t > 1e-9) & (t < 1 - 1e-9)).sum())} boundary cells, area err {t.sum() - up.area:+.1e}", flush=True)
        down = affinity.affine_transform(up, [1, 0, 0, -1, 0, H])
        polys = list(down.geoms) if down.geom_type == "MultiPolygon" else [down]
        f.write(struct.pack("<III", W, H, len(polys)))
        for p in polys:
            rings = [ring(p.exterior.coords)] + [ring(r.coords) for r in p.interiors]
            f.write(struct.pack("<I", len(rings)))
            for r in rings:
                f.write(struct.pack("<I", len(r))); f.write(np.asarray(r, "<f8").tobytes())
        cases.append(dict(name=name, N=N, W=W, H=H))
np.savez_compressed("work/truth.npz", **tr)
json.dump(cases, open("work/cases.json", "w"))
