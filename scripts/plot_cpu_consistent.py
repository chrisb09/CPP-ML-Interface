#!/usr/bin/env python3
"""Consistent CPU-inference comparison (one c23mm node, serial sub-runs).

Two figures, same five configs, same colours:
  1. ml_step_cpu96_consistent       -- ML step time: bars = mean, whiskers =
     95% CI, dots = the individual per-step samples (max over ranks), after
     dropping the first TWO warm-up steps (step >= 3, the project convention).
  2. ml_memory_cpu96_consistent     -- whole-job peak memory: two bars per
     config, cgroup memory.current (envelope) and anon+shmem (working set).

Data: results/h2_full/cpu96_consistent_<tag>/ (job 6092756).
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

R = Path(os.environ.get("CMI_RESULTS_ROOT", "/hpcwork/ro092286/cmi_workspace/results/h2_full"))
OUT = Path(os.environ.get("CMI_FIG_OUT", "/hpcwork/ro092286/cmi_workspace/results/figures/h2_full"))
FIG_FORMAT = os.environ.get("CMI_FIG_FORMAT", "png").lower().lstrip(".")
if FIG_FORMAT not in ("png", "pdf", "svg", "pgf"):
    raise SystemExit(f"CMI_FIG_FORMAT must be png|pdf|svg|pgf, got {FIG_FORMAT!r}")

GiB = 1024 ** 3

# (tag, pretty label, colour).  Order: AIx, PhyDLL, PhyDLL+ready, SmartSim tp96/48
CONFIGS = [
    ("aix",            "AIx",                 "#4C72B0"),
    ("phydll",         "PhyDLL",              "#2a9d8f"),
    ("phydll_yield",   "PhyDLL\n+ yield",     "#6cbfa6"),
    ("phydll_ready",   "PhyDLL\n+ readin.",   "#e9c46a"),
    ("smartsim_tpq96", "SmartSim\nTPQ 96",    "#C44E52"),
    ("smartsim_tpq48", "SmartSim\nTPQ 48",    "#d98c8c"),
]


# CSVs are read through cmiviz_io: loose run dirs as before, or, if a run's
# CSVs were packed away (inode quota, see results/h2_full/README.md), straight
# from <run>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io


def steps(tag):
    """Per-step ML time = max over ranks (solver waits for slowest), steady =
    steps after the first two warm-up steps."""
    bystep = {}
    rundir = str(R / f"cpu96_consistent_{tag}")
    for f in cmiviz_io.glob_csvs(rundir, "ml_timing_rank*.csv"):
        for r in csv.DictReader(cmiviz_io.open_csv(rundir, f)):
            if int(r["step"]) >= 3:
                bystep.setdefault(int(r["step"]), []).append(float(r["coupling_s"]) * 1e3)
    return [max(v) for _, v in sorted(bystep.items())]


def ci95(v):
    n = len(v)
    if n < 2:
        return 0.0
    t = {7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}.get(n, 2.2)
    return t * st.stdev(v) / n ** 0.5


def peak_mem(tag):
    """Return (peak_current_bytes, peak_working_set_bytes) from the sampler."""
    cur = ws = 0
    p = R / f"cpu96_consistent_{tag}" / "memory_usage.txt"
    if not p.exists():
        return (0, 0)
    for line in open(p):
        if line.startswith("# sampler peak_current "):
            cur = int(line.split()[3])
        elif line.startswith("# sampler peak_working_set "):
            ws = int(line.split()[3])
    return (cur, ws)


def have(tag):
    return cmiviz_io.csv_exists(str(R / f"cpu96_consistent_{tag}"), "ml_timing_rank0.csv")


# ---------------------------------------------------------------- time chart
def time_chart():
    cfgs = [(t, lbl, c) for (t, lbl, c) in CONFIGS if have(t)]
    x = range(len(cfgs))
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    W = 0.6
    allvals = []
    for i, (tag, lbl, col) in enumerate(cfgs):
        v = steps(tag)
        if not v:
            continue
        m, e = st.mean(v), ci95(v)
        ax.bar(i, m, W, color=col, zorder=2, yerr=e, capsize=4,
               error_kw=dict(lw=1.2))
        # individual samples as jittered dots
        ys = [i + (j - len(v) / 2) / max(len(v), 1) * W * 0.62 for j in range(len(v))]
        ax.scatter(ys, v, s=16, color="black", alpha=0.5, zorder=3)
        ax.annotate(f"{m/1000:.1f} s", (i, m + e), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8.5)
        allvals += v
    ax.set_xticks(list(x))
    ax.set_xticklabels([lbl for _, lbl, _ in cfgs])
    ax.set_ylabel("ML step time (ms)")
    ax.set_title("CPU inference, one c23mm node, batch $2^{21}$, no auto-batching",
                 pad=14)
    top = max(allvals) if allvals else 1
    ax.set_ylim(0, top * 1.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.0, -0.20,
            "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ "
            "model: H2 manifold chemistry surrogate (model_stateless.pt, modelType H2_ML)\n"
            "bars = mean $\\cdot$ whiskers = 95\\% CI $\\cdot$ dots = individual steps "
            "(max over ranks) after the first two warm-up steps\n"
            "all configs: yield = 0, batch size $2^{21}$, serial sub-runs on "
            "the same exclusive node (job 6092756)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color="0.25")
    fig.tight_layout()
    out = OUT / f"ml_step_cpu96_consistent.{FIG_FORMAT}"
    fig.savefig(out, dpi=200, format=FIG_FORMAT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.name}")


# -------------------------------------------------------------- memory chart
def mem_chart():
    cfgs = [(t, lbl, c) for (t, lbl, c) in CONFIGS if have(t)]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    W = 0.38
    for i, (tag, lbl, col) in enumerate(cfgs):
        cur, ws = peak_mem(tag)
        ax.bar(i - W / 2 - 0.01, cur / GiB, W, color=col, zorder=2,
               label="cgroup memory.current" if i == 0 else None)
        ax.bar(i + W / 2 + 0.01, ws / GiB, W, color=col, alpha=0.55, zorder=2,
               hatch="//", edgecolor="white", linewidth=0.5,
               label="working set (anon+shmem)" if i == 0 else None)
        ax.annotate(f"{cur/GiB:.0f}", (i - W / 2 - 0.01, cur / GiB),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5)
        ax.annotate(f"{ws/GiB:.0f}", (i + W / 2 + 0.01, ws / GiB),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([lbl for _, lbl, _ in cfgs])
    ax.set_ylabel("peak whole-job memory (GiB)")
    ax.set_title("CPU inference, peak memory, one c23mm node", pad=14)
    ax.legend(frameon=False, loc="upper right", fontsize=8,
              bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 400)
    ax.text(0.0, -0.20,
            "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ "
            "model: H2 manifold chemistry surrogate (model_stateless.pt, modelType H2_ML)\n"
            "memory.current = whole cgroup envelope $\\cdot$ working set = anon+shmem "
            "(excludes reclaimable page cache)\n"
            "sampled every 2 s in a per-config window on the same exclusive node; "
            "node has 500 GiB, allocation --mem=480G (job 6092756)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color="0.25")
    fig.tight_layout()
    out = OUT / f"ml_memory_cpu96_consistent.{FIG_FORMAT}"
    fig.savefig(out, dpi=200, format=FIG_FORMAT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    time_chart()
    mem_chart()
