# /// script
# dependencies = ["matplotlib"]
# ///
"""uv run --no-project --python 3.12 plot.py results.json ../zonal_speed.png "Threadripper 3960X" """
import json, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, INK, MUTED, GRID = "#faf8f2", "#1f1f2e", "#6b6b78", "#d9d6cc"
R = json.load(open(sys.argv[1]))
head = R["versions"]["head"]["label"]
# Version, legend label, marker, colour, size. Colours checked for colour-blind separation.
SERIES = [("0.3.0", "0.3.0 (inexact f64 sum)", "s", "#257de0", 50),
          ("0.3.1", "0.3.1 (exact sum)", "D", "#f47230", 45),
          ("head", f"{head} (exact sum)", "o", "#7b4b94", 80)]
# Each version sits slightly off the row centre, so equal times don't hide a marker.
DY = {"0.3.0": 0.2, "0.3.1": 0.0, "head": -0.2}
WORKLOADS = {"push_all": "One zone of 2^20 cells", "zones64": "Zones of 64 cells", "zones4": "Zones of 4 cells",
             "strips4096": "Strips of 4096 cells merged into one zone",
             "slices4096": "push_slice of f32 strips of 4096 cells",
             "batch": "Batch zonal_stats_band, 1024 x 1024 f32 raster"}
DATASETS = {"f32temp": "f32, 270-310", "u16refl": "integers 0-9999", "f64wide": "mixed-sign f64, 12 decades",
            "f32edge": "f32, every cell partly covered", "f32full": "f32, every cell fully covered",
            "f32sentinel": "f32, 1% nodata sentinels", "f32zonestart": "f32, each zone starts with a sentinel",
            "f64full": "random f64, full exponent range"}

rows = []   # (label, cell or None for a section header)
for w, title in WORKLOADS.items():
    rows.append((title, None))
    rows += [(DATASETS[c["dataset"]], c) for c in R["cells"] if c["workload"] == w and not c["guard"]]
rows.append(("Unusual data (not in the geometric mean)", None))
rows += [(f"{DATASETS[c['dataset']]}, {WORKLOADS[c['workload']].lower()}", c) for c in R["cells"] if c["guard"]]

fig, ax = plt.subplots(figsize=(11, 0.3 * len(rows) + 1.9), facecolor=BG)
ax.set_facecolor(BG)
y = {i: len(rows) - i for i in range(len(rows))}
ns = [c["ns_per_cell"][v] for _, c in rows if c for v, *_ in SERIES]
x0, x1 = min(ns) / 1.25, max(ns) * 1.25
ax.set_xscale("log"); ax.set_xlim(x0, x1); ax.set_ylim(0.3, len(rows) + 0.7)
for i, (label, c) in enumerate(rows):
    if c is None:
        ax.text(x0, y[i], label, fontsize=10.5, fontweight="bold", color=INK, va="center", ha="left")
        continue
    t = c["ns_per_cell"]
    ax.plot([min(t.values()), max(t.values())], [y[i]] * 2, color=GRID, lw=2, zorder=1)
    for v, _, m, col, s in SERIES:
        ax.scatter(t[v], y[i] + DY[v], marker=m, s=s, facecolor=col, edgecolor=BG, linewidth=1.5, zorder=3)
    ax.text(x1 * 1.04, y[i], f"{t['head']:.1f} ns, {t['head'] / t['0.3.0']:.2f}x 0.3.0", fontsize=9,
            color=INK, va="center", ha="left")
ax.set_yticks([y[i] for i, (_, c) in enumerate(rows) if c])
ax.set_yticklabels([label for label, c in rows if c], fontsize=9, color=INK)
ax.tick_params(axis="y", length=0)
ax.set_xticks([4, 6, 8, 10, 15, 20, 30, 40, 60, 80]); ax.set_xticklabels(["4", "6", "8", "10", "15", "20", "30", "40", "60", "80"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.set_xlabel("ns per cell (log scale; left is faster)", fontsize=11, fontweight="bold", color=INK)
for v, label, m, col, s in SERIES:
    ax.scatter([], [], marker=m, s=s, facecolor=col, edgecolor=BG, label=label)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10, labelcolor=INK)
g = R["streaming_geomean_vs_0.3.0"]
fig.suptitle("Zonal statistics: time per cell, exactcover 0.3.0 vs 0.3.1 vs " + head, fontsize=15, color=INK)
fig.text(0.5, 0.004, f"Geometric mean over the 25 streaming cells, vs 0.3.0: 0.3.1 {g['0.3.1']:.2f}x, {head} {g['head']:.2f}x. "
         f"Sums bit-identical to 0.3.1.\nSingle thread, one pinned core, {sys.argv[3]}; {head} timed at "
         f"{R['machine'].get('commit', 'this checkout')}. Median of 6 passes.", ha="center", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0.025, 0.86, 0.985))
fig.savefig(sys.argv[2], dpi=150, facecolor=BG)
