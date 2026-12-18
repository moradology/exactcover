# /// script
# dependencies = ["matplotlib", "numpy"]
# ///
"""uv run --no-project --python 3.12 plot.py results.json ../coverage_pareto.png "Threadripper 3960X" """
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
BG, INK, MUTED, PURPLE = "#faf8f2", "#1f1f2e", "#6b6b78", "#b07cc6"
R = json.load(open(sys.argv[1]))["1024"]
pts = {k: (v["us_total"] / 6000, -np.log10(v["mae_per_boundary_cell"])) for k, v in R.items() if "parallel" not in k}   # ms/polygon, digits of accuracy
def frontier(p):
    keep = [k for k, (x, y) in p.items() if not any(x2 <= x and y2 >= y and (x2, y2) != (x, y) for m, (x2, y2) in p.items() if m != k)]
    return sorted(keep, key=lambda k: p[k][0])
def kind(k): return "ec" if k.startswith("exactcover") else "ee" if k.startswith("exactextract") else "gdal"
sty = {"ec": ("o", "#7b4b94", 200), "ee": ("D", "#c0752f", 110), "gdal": ("s", "#2f6fa8", 110)}
fe = frontier(pts)
fig, ax = plt.subplots(figsize=(10.5, 6.6), facecolor=BG); ax.set_facecolor(BG)
xs = [v[0] for v in pts.values()]; ys = [v[1] for v in pts.values()]
x0, x1 = min(xs) / 2.5, max(xs) * 4; ylo, yhi = min(ys) - 1.6, max(ys) + 1.2
ax.set_xscale("log"); ax.set_xlim(x0, x1); ax.set_ylim(ylo, yhi)
fx, fy = [pts[k][0] for k in fe], [pts[k][1] for k in fe]
lx, ly = [fx[0]] + fx + [x1], [ylo] + fy + [fy[-1]]
im = ax.imshow(np.linspace(0, 1, 256).reshape(-1, 1), extent=[x0, x1, ylo, yhi], origin="lower", aspect="auto",
               cmap=LinearSegmentedColormap.from_list("g", [(0.69, .49, .78, 0), (0.69, .49, .78, .5)]), zorder=1)
clip = Polygon(np.column_stack([lx + [x1], ly + [ylo]]), transform=ax.transData, closed=True, fc="none", ec="none")
ax.add_patch(clip); im.set_clip_path(clip)
ax.plot(lx[1:-1], ly[1:-1], color=PURPLE, lw=2.4, zorder=3)
ax.plot([fx[-1], x1], [fy[-1], fy[-1]], color=PURPLE, lw=2.4, alpha=.5, ls=(0, (1, 3)), zorder=3)
ax.plot([fx[0], fx[0]], [ylo, fy[0]], color=PURPLE, lw=2.4, alpha=.5, ls=(0, (1, 3)), zorder=3)
off = {"exactcover (1 thread)": (12, 8), "exactcover (parallel)": (-8, -22), "GDAL rasterize (cell centre)": (-95, 14),
       "GDAL all_touched": (10, -18), "GDAL 2x2 supersample": (-6, -20), "GDAL 4x4 supersample": (-30, 12), "GDAL 8x8 supersample": (10, 8),
       "exactextract 0.3.0 (C++ core)": (10, 8)}
for k, (x, y) in pts.items():
    m, c, s = sty[kind(k)]; on = k in fe
    ax.scatter(x, y, s=s, marker=m, facecolor=c if on else BG, edgecolor=c, linewidth=1.8, zorder=4)
    ax.annotate(k, (x, y), xytext=off.get(k, (8, 7)), textcoords="offset points", fontsize=11 if kind(k) == "ec" else 9.5,
                fontweight="bold" if kind(k) == "ec" else "normal", color=INK if on else MUTED, zorder=5, ha="left")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.grid(axis="y", color="#d9d6cc", lw=.8); ax.set_axisbelow(True)
ticks = list(range(0, 16, 2)); ax.set_yticks(ticks); ax.set_yticklabels(["1" if t == 0 else f"1e-{t}" for t in ticks])
ax.set_xlabel("Time per polygon, ms (log scale; 6 countries on a 1024-px grid)", fontsize=11.5, fontweight="bold", color=INK)
ax.set_ylabel("Mean abs. coverage error per boundary cell\n(log scale, more accurate is up)", fontsize=11.5, fontweight="bold", color=INK)
fig.suptitle("Coverage fractions: accuracy vs time (filled = on the frontier, hollow = dominated)", fontsize=15, color=INK)
ax.set_title("Core calls only, single thread, geometry pre-parsed; vs GEOS truth; " + sys.argv[3] + ". Upper-left is better.", fontsize=10.5, color=INK, pad=8)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=150, facecolor=BG)
print("frontier:", fe)
