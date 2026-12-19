#!/usr/bin/env python3
"""Chain charts: the smartsim put-chain family per campaign shape.
cN = SMARTSIM_MPI_SEQUENTIAL_PUT = N (N interleaved MPI put chains through
the token ring; 1 = one global chain 0->1->..., N>1 = N staggered chains).

Columns: plain smartsim (+ batch-timeout variant where run) as the baseline,
the chains c1..cN, and the phydll pair as an external reference where run.
Bars/whiskers/dots: all ML steps after the warm-up step, per-step maximum
over ranks (the solver waits for the slowest rank).
"""
import csv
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
import os as _os
OUT = Path("/hpcwork/ro092286/cmi_workspace/results/figures/h2_full")
FIG_FORMAT = _os.environ.get("CMI_FIG_FORMAT", "png").lower().lstrip(".")
if FIG_FORMAT not in ("png", "pdf", "svg", "pgf"):
    raise SystemExit(f"CMI_FIG_FORMAT must be png|pdf|svg|pgf, got {FIG_FORMAT!r}")


def _out_path(fname):
    stem = fname.rsplit(".", 1)[0] if "." in fname else fname
    return OUT / f"{stem}.{FIG_FORMAT}"

C_DEF, C_TO, C_CHAIN, C_PHY, C_PHYR = ("#C44E52", "#d98c8c", "#A0454A",
                                       "#2a9d8f", "#e9c46a")


# CSVs are read through cmiviz_io: loose run dirs as before, or, if a run's
# CSVs were packed away (inode quota, see results/h2_full/README.md), straight
# from <run>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io


def steps(d):
    bystep = {}
    for f in cmiviz_io.glob_csvs(str(R / d), "ml_timing_rank*.csv"):
        for r in csv.DictReader(cmiviz_io.open_csv(str(R / d), f)):
            if int(r["step"]) >= 2:
                bystep.setdefault(int(r["step"]), []).append(
                    float(r["coupling_s"]) * 1e3)
    return [max(v) for k, v in sorted(bystep.items())]


def ci95(v):
    n = len(v)
    if n < 2:
        return 0.0
    t = {9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}.get(n, 2.262)
    return t * st.stdev(v) / n ** 0.5


def have(d):
    if not cmiviz_io.csv_exists(str(R / d), "ml_timing_rank0.csv"):
        return False
    try:
        return any(int(r["step"]) >= 2
                   for r in csv.DictReader(cmiviz_io.open_csv(str(R / d), "ml_timing_rank0.csv")))
    except (OSError, ValueError, KeyError):
        return False


def chain_chart(fname, title, spec, ref_dir, ylim, caption, width=9.2):
    """spec: [(tick, [(dir, color, legend, sub), ...]), ...] -- groups of
    1-2 columns; groups whose columns all lack data are skipped."""
    fig, ax = plt.subplots(figsize=(width, 4.9))
    labeled = set()

    def legend_once(label):
        if label is None or label in labeled:
            return None
        labeled.add(label)
        return label

    ref = st.mean(steps(ref_dir))
    ticks, subqueue = [], []
    x = 0.0
    for tick, cols in spec:
        cols = [c for c in cols if have(c[0])]
        if not cols:
            continue
        n = len(cols)
        for i, (d, color, legend, sub) in enumerate(cols):
            bx = x + (i - (n - 1) / 2) * (0.30 if n > 1 else 0.0)
            w = 0.26 if n > 1 else 0.50
            v = steps(d)
            m, e = st.mean(v), ci95(v)
            ax.bar(bx, m, w, color=color, label=legend_once(legend), yerr=e,
                   capsize=3, error_kw=dict(lw=1.1), zorder=2)
            ys = [bx + (j - len(v) / 2) / max(len(v), 1) * w * 0.7
                  for j in range(len(v))]
            ax.scatter(ys, v, s=11, color="black", alpha=0.55, zorder=3)
            ax.annotate(f"{m:.0f}", (bx, m + e + ylim * 0.013),
                       ha="center", fontsize=8.5)
            if d != ref_dir:
                p = (m - ref) / ref * 100
                ax.annotate(f"({p:+.1f}%)", (bx, m + e + ylim * 0.013),
                            textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=5, color="0.35")
            if sub:
                subqueue.append((bx, sub))
        ticks.append((x, tick))
        x += 1

    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks])
    ax.tick_params(axis="x", pad=12)
    ax.set_ylabel("ML step time (ms)")
    ax.set_title(title, pad=52)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncol=5, fontsize=7.2, columnspacing=1.0, handlelength=1.2)
    ax.set_xlim(-0.6, x - 1 + 0.9)
    ax.set_ylim(0, ylim)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    # Sub-x-labels sit BETWEEN the axis and the tick-label row; the tick row
    # is pushed below them; the caption goes below everything. All placements
    # are measured post-layout (two-pass per label: draw, measure, reposition).
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv_axes = ax.transAxes.inverted()

    def _top(a):
        return inv_axes.transform((0, a.get_window_extent(r).y1))[1]

    def _bottom(a):
        return inv_axes.transform((0, a.get_window_extent(r).y0))[1]

    sub_texts = []
    if subqueue:
        px_per_frac = (ax.transAxes.transform((0, 1))[1]
                       - ax.transAxes.transform((0, 0))[1])
        margin = 4 * fig.dpi / 72 / px_per_frac
        for bx, sub in subqueue:
            t = ax.text(bx, -0.5, sub, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", rotation=30,
                        rotation_mode="anchor", fontsize=6, color="0.35")
            top = _top(t)
            t.set_position((bx, -0.5 - margin - top))
            sub_texts.append(t)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        tick_top = min(_top(tl) for tl in ax.get_xticklabels())
        deepest = min(_bottom(t) for t in sub_texts)
        gap = 5 * fig.dpi / 72 / px_per_frac
        delta = tick_top - (deepest - gap)
        if delta > 0:
            ax.tick_params(axis="x", pad=12 + delta * px_per_frac * 72 / fig.dpi)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
    tick_bottom = min(_bottom(tl) for tl in ax.get_xticklabels())
    lowest = min([_bottom(t) for t in sub_texts] + [tick_bottom])
    ax.text(0.5, lowest - 0.028, caption, transform=ax.transAxes,
            ha="center", va="top", fontsize=7.6, color="0.25")
    fig.savefig(_out_path(fname), dpi=200, format=FIG_FORMAT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {_out_path(fname).name}")


def chains(prefix, n, suffix=""):
    return [("c%d" % i, [(f"{prefix}_chain_c{i}{suffix}", C_CHAIN,
                           "put chain (cN)", None)]) for i in range(1, n + 1)]


PHY_PAIR = lambda pre, sfx="": ("phydll", [
    (f"{pre}_phydll{sfx}", C_PHY, "phydll default", None),
    (f"{pre}_phydll_ready{sfx}", C_PHYR, "phydll readiness", None),
])

CAP = ("solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ "
       "model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
       "cN: N interleaved MPI put chains through the token ring "
       "(SMARTSIM\\_MPI\\_SEQUENTIAL\\_PUT = N; 1 = one global chain, N > 1 = N staggered chains)\n"
       "bars/whiskers/dots: all ML steps after the warm-up step (mean, 95\\% CI, step order; "
       "per-step maximum over ranks) $\\cdot$ (\\%) vs. plain smartsim")

# ================================================================ 24c1g
chain_chart(
    "ml_step_chains_24c1g_bs2p21.png",
    "24c1g $\\cdot$ smartsim put chains $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    spec=[
        ("smartsim", [
            ("24c1g_smartsim_bs2p21", C_DEF, "smartsim", "default"),
            ("24c1g_smartsim_to10_bs2p21", C_TO, "smartsim (batch timeout)",
             "t = 10 ms"),
        ]),
    ] + chains("24c1g_smartsim", 8, "_bs2p21") + [
        ("c2 + t 10", [("24c1g_smartsim_chain_c2_to10_bs2p21", C_TO,
                        "chain + batch timeout", None)]),
    ],
    ref_dir="24c1g_smartsim_bs2p21",
    ylim=10200,
    caption=CAP + "\nsmartsim: default (min = 24, no timeout); t = 10 ms batch timeout",
)

# ================================================================ 96c4g
chain_chart(
    "ml_step_chains_96c4g_bs2p21.png",
    "96c4g $\\cdot$ smartsim put chains $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    spec=[
        ("smartsim", [
            ("96c4g_smartsim_bs2p21_mb96", C_DEF, "smartsim", "min 96"),
            ("96c4g_smartsim_bs2p21_mb96to10", C_TO,
             "smartsim (batch timeout)", "min 96, t 10"),
        ]),
    ] + chains("96c4g_smartsim", 8, "_bs2p21") + [
        ("c3 + t 10", [("96c4g_smartsim_chain_c3_to10_bs2p21", C_TO,
                        "chain + batch timeout", None)]),
    ] + [PHY_PAIR("96c4g", "_bs2p21")],
    ref_dir="96c4g_smartsim_bs2p21_mb96",
    ylim=6600,
    caption=CAP + "\nsmartsim: min = 96; min 96, t 10: + 10 ms batch timeout",
    width=10.0,
)

# ================================================================ 96+96c4g
chain_chart(
    "ml_step_chains_192c4g_bs2p21.png",
    "96+96c4g (1:1 het) $\\cdot$ smartsim put chains $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    spec=[
        ("smartsim", [
            ("192c4g_smartsim", C_DEF, "smartsim", "default"),
            ("192c4g_smartsim_mbto10_bs2p21", C_TO,
             "smartsim (batch timeout)", "t = 10 ms"),
        ]),
    ] + chains("192c4g_smartsim", 8, "_bs2p21") + [
        ("c3 + t 10", [("192c4g_smartsim_chain_c3_to10_bs2p21", C_TO,
                        "chain + batch timeout", None)]),
    ] + [PHY_PAIR("192c4g", "_bs2p21")],
    ref_dir="192c4g_smartsim",
    ylim=8000,
    caption=CAP + "\nsmartsim: default (min = 192, no timeout); t = 10 ms batch timeout",
    width=10.0,
)

# ================================================================ 384c16g (4:4)
chain_chart(
    "ml_step_chains_384c16g_bs2p21.png",
    "384+384c16g (4:4 het) $\\cdot$ smartsim put chains $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    spec=[
        ("smartsim", [
            ("384c16g_smartsim", C_DEF, "smartsim", "default"),
        ]),
    ] + chains("384c16g_smartsim", 4) + [
        ("c4 + t 10", [("384c16g_smartsim_chain_c4_to10", C_TO,
                        "chain + batch timeout", None)]),
    ] + [PHY_PAIR("384c16g")],
    ref_dir="384c16g_smartsim",
    ylim=13200,
    caption=CAP + "\nsmartsim: default (min = 384, no timeout) — no timeout variant was run at this shape",
    width=8.6,
)
