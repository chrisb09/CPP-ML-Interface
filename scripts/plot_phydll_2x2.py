#!/usr/bin/env python3
"""PRELIMINARY PhyDLL CPU 2x2: {yield} x {readiness}, 96 solver + 96 DL clients.

Data: c23ms, batch 2^16 (4 forward chunks) — a fast error-catching sweep, NOT
the final thesis numbers (2^21 on c23mm is pending). All four combos ran as
independent concurrent jobs on separate c23ms nodes, so neighbour load differs
per combo; treat the percentages as indicative.

Metric: per-step ML step time (coupling_s), MAX over ranks (the solver waits
for its slowest rank). Steady = all ML steps after the warm-up step 1.
Bars = mean, whiskers = 95% CI, dots = individual steps.
"""
import csv
import glob
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_thesis_src = Path.home() / "Master-Thesis" / "gitlab" / "sourcecode"
if _thesis_src.exists() and str(_thesis_src) not in sys.path:
    sys.path.insert(0, str(_thesis_src))
try:
    import thesis_style as ts
    ts.apply()
except ImportError:
    pass

R = Path("/hpcwork/ro092286/cmi_workspace/results/h2_full")
OUT = Path("/hpcwork/ro092286/cmi_workspace/results/figures/h2_full")
FIG_FORMAT = os.environ.get("CMI_FIG_FORMAT", "png").lower().lstrip(".")
if FIG_FORMAT not in ("png", "pdf", "svg", "pgf"):
    raise SystemExit(f"CMI_FIG_FORMAT must be png|pdf|svg|pgf, got {FIG_FORMAT!r}")

VARIANT = os.environ.get("CMI_2X2_VARIANT", "c23ms_b16")


def _out_path(fname):
    stem = fname.rsplit(".", 1)[0] if "." in fname else fname
    return OUT / f"{stem}.{FIG_FORMAT}"


def ci95(v):
    n = len(v)
    if n < 2:
        return 0.0
    t = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 2.262)
    return t * st.stdev(v) / n ** 0.5


# CSVs are read through cmiviz_io: loose run dirs as before, or, if a run's
# CSVs were packed away (inode quota, see results/h2_full/README.md), straight
# from <run>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io


def steps(tag):
    """Per-step ML step time (ms): max over ranks, ML steps after warm-up."""
    by = {}
    rundir = str(R / f"cpu96_phydll_2x2_{tag}_{VARIANT}")
    for f in cmiviz_io.glob_csvs(rundir, "ml_timing_rank*.csv"):
        with cmiviz_io.open_csv(rundir, f) as fh:
            for r in csv.DictReader(fh):
                s = int(r["step"])
                if s >= 2:
                    by.setdefault(s, []).append(float(r["coupling_s"]) * 1e3)
    return [max(v) for _, v in sorted(by.items())]


# (tag, yield, readiness, label)
COMBOS = [
    ("y0_r0", 0, 0, "yield off\nreadiness off"),
    ("y0_r1", 0, 1, "yield off\nreadiness on"),
    ("y1_r0", 1, 0, "yield on\nreadiness off"),
    ("y1_r1", 1, 1, "yield on\nreadiness on"),
]
COLORS = ["#e76f51", "#6baed6", "#7fc49b", "#4575b4"]

data = []
for tag, y, r, label in COMBOS:
    v = steps(tag)
    data.append(dict(tag=tag, y=y, r=r, label=label, v=v,
                     mean=st.mean(v) if v else 0.0,
                     ci=ci95(v) if v else 0.0))

ymax = max((d["mean"] + d["ci"] for d in data), default=1.0)
ylim = ymax * 1.28

fig, ax = plt.subplots(figsize=(7.2, 4.8))
xs = range(len(data))
for x, d in zip(xs, data):
    ax.bar(x, d["mean"], width=0.62, color=COLORS[x], zorder=2,
           edgecolor="0.25", linewidth=0.6)
    ax.errorbar(x, d["mean"], yerr=d["ci"], fmt="none", ecolor="0.2",
                elinewidth=1.1, capsize=5, zorder=3)
    for j, val in enumerate(d["v"]):
        ax.scatter(x + (j - (len(d["v"]) - 1) / 2) * 0.045, val, s=11,
                   color="0.15", zorder=4, alpha=0.7)
    top = max(d["mean"] + d["ci"], max(d["v"]) if d["v"] else 0)
    ax.annotate(f"{d['mean']:.0f}", (x, top + ylim * 0.015),
                ha="center", fontsize=9, zorder=6)

ax.set_xticks(list(xs))
ax.set_xticklabels([f"{d['label']}\nn={len(d['v'])}" for d in data], fontsize=8.2)
ax.set_ylabel("ML step time (ms)")
ax.set_ylim(0, ylim)
ax.set_xlim(-0.6, len(data) - 0.4)
ax.grid(axis="y", color="0.85", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# effect annotations
base = data[0]["mean"]
for x, d in zip(xs, data):
    if x == 0:
        continue
    pct = (d["mean"] / base - 1) * 100
    ax.annotate(f"{pct:+.0f}% vs\nnone", (x, ylim * 0.9), ha="center", va="top",
                fontsize=7, color="0.3")

title = ("PhyDLL CPU coupling: yield x readiness (PRELIMINARY)\n"
         f"96 solver + 96 DL clients, one 96-core node, batch 2^16 ({VARIANT})")
ax.set_title(title, fontsize=9.5, loc="left")
caption = (
    "solver: reactiveMLFoam $\\cdot$ model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
    "bars: mean ML step time, whiskers: 95% CI, dots: individual steps (all ML steps after warm-up)\n"
    "PRELIMINARY: c23ms / batch $2^{16}$ error-catching sweep; 4 combos ran concurrently on separate nodes "
    "(different neighbour load). Final numbers pending on c23mm at batch 2^21.\n"
    "metric: per-step maximum over ranks $\\cdot$ % relative to no yield / no readiness"
)
fig.text(0.5, 0.0, caption, ha="center", va="top", fontsize=6.6, color="0.3")

fig.savefig(_out_path(f"phydll_cpu_2x2_{VARIANT}.png"), dpi=200,
            format=FIG_FORMAT, bbox_inches="tight")
plt.close(fig)
print(f"wrote {_out_path(f'phydll_cpu_2x2_{VARIANT}.png').name}")
for d in data:
    print(f"  {d['tag']}: mean={d['mean']:.0f} ms  CI±{d['ci']:.0f}  n={len(d['v'])}")
