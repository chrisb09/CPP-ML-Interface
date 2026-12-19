#!/usr/bin/env python3
"""v9 schema, new steady definition: all ML steps after the first TWO
warm-up steps (no percentile filtering) -- bars, whiskers, dots, stage means and
predictions all use the same population.

- p2p (pred.) and collective are PAIRS under their tick (collective with
  sub-x-labels; predictions distinguished by color)
- both stacked collective columns annotated (small text)
- nopipe stacks have distinct H2D/D2H segments
- (%) vs. the collective without pipelining
"""
import csv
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
import os as _os
OUT = Path(os.environ.get("CMI_FIG_OUT", "/hpcwork/ro092286/cmi_workspace/results/figures/h2_full"))
FIG_FORMAT = _os.environ.get("CMI_FIG_FORMAT", "png").lower().lstrip(".")
if FIG_FORMAT not in ("png", "pdf", "svg", "pgf"):
    raise SystemExit(f"CMI_FIG_FORMAT must be png|pdf|svg|pgf, got {FIG_FORMAT!r}")


def _out_path(fname):
    stem = fname.rsplit(".", 1)[0] if "." in fname else fname
    return OUT / f"{stem}.{FIG_FORMAT}"


# CSVs are read through cmiviz_io: loose run dirs as before, or, if a run's
# CSVs were packed away (inode quota, see results/h2_full/README.md), straight
# from <run>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io


def steps(d):
    """Per-step ML step time: max over ranks (the solver waits for the
    slowest rank; rank0 alone understates the async variants)."""
    bystep = {}
    for f in cmiviz_io.glob_csvs(str(R / d), "ml_timing_rank*.csv"):
        for r in csv.DictReader(cmiviz_io.open_csv(str(R / d), f)):
            if int(r["step"]) >= 3:
                bystep.setdefault(int(r["step"]), []).append(
                    float(r["coupling_s"]) * 1e3)
    return [max(v) for k, v in sorted(bystep.items())]


def ci95(v):
    n = len(v)
    if n < 2:
        return 0.0
    t = {9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}.get(n, 2.262)
    return t * st.stdev(v) / n ** 0.5


def stages(d, rank=0):
    rows = [r for r in csv.DictReader(cmiviz_io.open_csv(str(R / d), f"aix_diagnostics/aix_rank_{rank}.csv"))
            if r["is_controller"] == "1" and int(r["call"]) >= 2]
    s = lambda k: [float(r[k]) for r in rows]
    input_ = [(a + b) * 1e3 for a, b in zip(s("gather_arrival_wait_s"), s("gather_collective_s"))]
    outp = [(a + b) * 1e3 for a, b in zip(s("scatter_arrival_wait_s"), s("scatter_collective_s"))]
    return {"input": st.mean(input_), "h2d": st.mean(s("h2d_gpu_ms")),
            "fwd": st.mean(s("forward_gpu_ms")), "d2h": st.mean(s("d2h_gpu_ms")),
            "out": st.mean(outp)}


def have(d):
    if not cmiviz_io.csv_exists(str(R / d), "ml_timing_rank0.csv"):
        return False
    try:
        return any(int(r["step"]) >= 3
                   for r in csv.DictReader(cmiviz_io.open_csv(str(R / d), "ml_timing_rank0.csv")))
    except (OSError, ValueError, KeyError):
        return False


S_IN, S_H2D, S_FWD, S_D2H, S_OUT, S_OVH = ("#9ec5e8", "#6baed6", "#7fc49b",
                                           "#e07a5f", "#b3a7d6", "#d9d9d9")


def chart(fname, title, groups, singles, color_pairs, multis, pred_pair,
          coll_pair, ylim, caption, width=9.2, ncol=5):
    W = 0.36
    fig, ax = plt.subplots(figsize=(width, 4.9))
    labeled = set()

    def legend_once(label):
        if label is None or label in labeled:
            return None
        labeled.add(label)
        return label

    coll_runs = [c[1] for c in coll_pair if c[1]]
    ref = st.mean(steps(coll_runs[-1])) if coll_runs else None

    def annotate_bar(bx, m, e, val, pct=True):
        ax.annotate(f"{val:.0f}", (bx, m + e + ylim * 0.013), ha="center", fontsize=8.5)
        if pct and ref:
            p = (val - ref) / ref * 100
            ax.annotate(f"({p:+.1f}%)", (bx, m + e + ylim * 0.013),
                        textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=5, color="0.35")

    def draw_run(bx, d, color, legend, pct=True):
        v = steps(d)
        m, e = st.mean(v), ci95(v)
        ax.bar(bx, m, W, color=color, label=legend_once(legend), yerr=e,
               capsize=3, error_kw=dict(lw=1.1), zorder=2)
        ys = [bx + (j - len(v) / 2) / max(len(v), 1) * W * 0.7 for j in range(len(v))]
        ax.scatter(ys, v, s=11, color="black", alpha=0.55, zorder=3)
        annotate_bar(bx, m, e, m, pct)

    ticks = []
    subqueue = []
    x = 0.0
    for name, d24, d1 in groups:
        if have(d24):
            if d1 and have(d1):
                draw_run(x - W / 2 - 0.01, d24, "#4C72B0", "credits 24")
                draw_run(x + W / 2 + 0.01, d1, "#DD8452", "credits 1")
            else:
                draw_run(x, d24, "#4C72B0", "credits 24")
        ticks.append((x, name))
        x += 1
    for name, d, color, legend, pct in singles:
        if have(d):
            draw_run(x, d, color, legend, pct)
        ticks.append((x, name))
        x += 1
    for name, da, db, ca, cb, la, lb, pct in color_pairs:
        if have(da):
            if db and have(db):
                draw_run(x - W / 2 - 0.01, da, ca, la, pct)
                draw_run(x + W / 2 + 0.01, db, cb, lb, pct)
            else:
                draw_run(x, da, ca, la, pct)
        ticks.append((x, name))
        x += 1
    for name, cols in multis:
        cols = [c for c in cols if have(c[0])]
        n = len(cols)
        for i, (d, color, legend, sub) in enumerate(cols):
            bx = x + (i - (n - 1) / 2) * 0.30
            v = steps(d)
            m, e = st.mean(v), ci95(v)
            ax.bar(bx, m, 0.26, color=color, label=legend_once(legend), yerr=e,
                   capsize=3, error_kw=dict(lw=1.1), zorder=2)
            ys = [bx + (j - len(v) / 2) / max(len(v), 1) * 0.26 * 0.7 for j in range(len(v))]
            ax.scatter(ys, v, s=11, color="black", alpha=0.55, zorder=3)
            ax.annotate(f"{m:.0f}", (bx, m + e + ylim * 0.013), ha="center", fontsize=8)
            if sub:
                subqueue.append((bx, sub))
        ticks.append((x, name))
        x += 1
    xp = x
    if pred_pair:
        for i, (val, color, legend) in enumerate(pred_pair):
            bx = xp + (i - (len(pred_pair) - 1) / 2) * (W + 0.02)
            ax.bar(bx, val, W, color=color, edgecolor="0.2", linewidth=1.0,
                   hatch="///", label=legend_once(legend), zorder=2)
            annotate_bar(bx, val, 0, val)
        ticks.append((xp, "p2p (pred.)"))
    xc = xp + 1.5
    for i, (sub, d, segs, pct) in enumerate(coll_pair):
        if d is None or not have(d):
            continue
        bx = xc + (i - (len(coll_pair) - 1) / 2) * (W + 0.02)
        bottom = 0.0
        for val, color, lab, hatch in segs:
            ax.bar(bx, val, W, bottom=bottom, color=color, edgecolor="white",
                   linewidth=0.6, label=legend_once(lab), zorder=2, hatch=hatch)
            side = -1 if i == 0 else 1
            ax.annotate(f"{lab} {val:.0f}",
                        (bx + side * (W / 2 + 0.05), bottom + val / 2),
                        va="center", ha="left" if side > 0 else "right",
                        fontsize=3.5, color="0.25")
            bottom += val
        v = steps(d)
        e = ci95(v)
        ax.errorbar(bx, bottom, yerr=e, capsize=3, color="black", lw=1.1, zorder=3)
        ys = [bx + (j - len(v) / 2) / max(len(v), 1) * W * 0.7 for j in range(len(v))]
        ax.scatter(ys, v, s=11, color="black", alpha=0.55, zorder=4)
        ax.annotate(f"{bottom:.0f}", (bx, bottom + e + ylim * 0.013),
                    ha="center", fontsize=8.5)
        if pct and ref:
            p = (bottom - ref) / ref * 100
            ax.annotate(f"({p:+.1f}%)", (bx, bottom + e + ylim * 0.013),
                        textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=5, color="0.35")
        if sub:
            subqueue.append((bx, sub))
    ticks.append((xc, "collective"))

    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks])
    ax.tick_params(axis="x", pad=12)
    ax.set_ylabel("ML step time (ms)")
    ax.set_title(title, pad=52)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncol=ncol, fontsize=7.2, columnspacing=1.0, handlelength=1.2)
    ax.set_xlim(-0.6, xc + 0.9)
    ax.set_ylim(0, ylim)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    # Sub-x-labels sit BETWEEN the axis and the tick-label row; the tick row
    # is pushed below them; the caption goes below everything. All placements
    # are measured post-layout (two-pass per label: draw, measure, reposition),
    # so they are immune to tight_layout rescaling.
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv_axes = ax.transAxes.inverted()

    def _top(a):
        return inv_axes.transform((0, a.get_window_extent(r).y1))[1]

    def _bottom(a):
        return inv_axes.transform((0, a.get_window_extent(r).y0))[1]

    sub_texts = []
    if subqueue:
        px_per_frac = ax.transAxes.transform((0, 1))[1] - ax.transAxes.transform((0, 0))[1]
        margin = 4 * fig.dpi / 72 / px_per_frac
        for bx, sub in subqueue:
            t = ax.text(bx, -0.5, sub, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", rotation=30, rotation_mode="anchor",
                        fontsize=6, color="0.35")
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


def predictions(coll_dir, nopipe_dir, ranks_per_controller):
    """Two predictions: from the pipelined collective's stages and from the
    nopipe collective's stages (per-rank tau incl. H2D/D2H, v9 formula)."""
    out = []
    for d in (coll_dir, nopipe_dir):
        if d is None or not have(d):
            continue
        sg = stages(d)
        mean = st.mean(steps(d))
        per = {k: v / ranks_per_controller for k, v in sg.items()}
        if d == coll_dir:
            overhead = mean - (sg["input"] + sg["fwd"] + sg["out"])
        else:
            overhead = max(mean - sum(sg.values()), 0)
        out.append(sum(per.values()) + 23 * max(per.values()) + max(overhead, 0))
    return out


# ================================================================ 24c1g
COLL = "24c1g_aix_collective_bind"
NOP = "24c1g_aix_collective_nopipe_bind"
sg, sgn = stages(COLL), stages(NOP)
coll_mean, nop_mean = st.mean(steps(COLL)), st.mean(steps(NOP))
ovh = coll_mean - (sg["input"] + sg["fwd"] + sg["out"])
ovh_n = max(nop_mean - sum(sgn.values()), 0)
pred_p, pred_n = predictions(COLL, NOP, 24)

chart(
    "ml_step_24c1g_bs2p21_exclusive_v11.png",
    "24c1g $\\cdot$ batch size $2^{21}$ $\\cdot$ exclusive nodes $\\cdot$ no Score-P",
    groups=[
        ("sync", "24c1g_aix_p2p_full_bind",
         "24c1g_aix_p2p_credit1_bind"),
        ("funneled", "24c1g_aix_p2p_funneled_bind",
         "24c1g_aix_p2p_funneled_c1_bind"),
        ("async", "24c1g_aix_p2p_async_bind",
         "24c1g_aix_p2p_async_c1_bind"),
    ],
    singles=[],
    color_pairs=[("phydll", "24c1g_phydll_bind2", "24c1g_phydll_ready_bind",
                  "#2a9d8f", "#e9c46a", "phydll default", "phydll readiness", False)],
    multis=[("smartsim", [
        ("24c1g_smartsim_bind", "#C44E52", "smartsim", "default"),
        ("24c1g_smartsim_to10_bind", "#d98c8c", "smartsim (batch timeout)", "t = 10 ms"),
    ])],
    pred_pair=[(pred_p, "#e0a356", "p2p predicted (pipelined)"),
                (pred_n, "#8172B3", "p2p predicted (no pipelining)")],
    coll_pair=[
        ("pipelined", COLL,
         [(sg["input"], S_IN, "input", None),
          (sg["fwd"], S_FWD, "forward", None),
          (sg["out"], S_OUT, "output", None),
          (ovh, S_OVH, "overhead", "//")], True),
        ("no pipelining", NOP,
         [(sgn["input"], S_IN, "input", None),
          (sgn["h2d"], S_H2D, "H2D", None),
          (sgn["fwd"], S_FWD, "forward", None),
          (sgn["d2h"], S_D2H, "D2H", None),
          (sgn["out"], S_OUT, "output", None),
          (ovh_n, S_OVH, "overhead", "//")], False),
    ],
    ylim=16500,
    caption=(
        "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
        "bars/whiskers/dots: all ML steps after the first two warm-up steps (mean, 95\\% CI, step order) "
        "$\\cdot$ (\\%) vs. collective without pipelining\n"
        "stacks: pipelined: input/forward/output + overhead (H2D/D2H overlap the forward); "
        "no pipelining: + H2D/D2H disjoint — the serialized D2H is the pipelining penalty\n"
        "smartsim sub-labels: default (min = 24); t = 10 ms batch timeout $\\cdot$ "
        "all 24c1g bars: exclusive node, socket-pinned (24 cores + 1 GPU per socket), no Score-P"
    ),
)

# ================================================================ 96c4g
COLL96 = "96c4g_aix_collective_nosp"
NOP96 = "96c4g_aix_collective_nopipe"
sg96, sgn96 = stages(COLL96), stages(NOP96)
coll96_mean, nop96_mean = st.mean(steps(COLL96)), st.mean(steps(NOP96))
ovh96 = coll96_mean - (sg96["input"] + sg96["fwd"] + sg96["out"])
ovh96_n = max(nop96_mean - sum(sgn96.values()), 0)
pred96_p, pred96_n = predictions(COLL96, NOP96, 24)

preds96 = [(pred96_p, "#e0a356", "p2p predicted (pipelined)")]
colls96 = [("pipelined", COLL96,
            [(sg96["input"], S_IN, "input", None),
             (sg96["fwd"], S_FWD, "forward", None),
             (sg96["out"], S_OUT, "output", None),
             (ovh96, S_OVH, "overhead", "//")], True)]
if have(NOP96):
    preds96.append((pred96_n, "#8172B3", "p2p predicted (no pipelining)"))
    colls96.append(("no pipelining", NOP96,
                    [(sgn96["input"], S_IN, "input", None),
                     (sgn96["h2d"], S_H2D, "H2D", None),
                     (sgn96["fwd"], S_FWD, "forward", None),
                     (sgn96["d2h"], S_D2H, "D2H", None),
                     (sgn96["out"], S_OUT, "output", None),
                     (ovh96_n, S_OVH, "overhead", "//")], False))

chart(
    "ml_step_96c4g_bs2p21.png",
    "96c4g $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    groups=[
        ("sync", "96c4g_aix_p2p_full_nosp", "96c4g_aix_p2p_credit1_nosp"),
        ("async", "96c4g_aix_p2p_async_nosp", "96c4g_aix_p2p_async_credit1_nosp"),
        ("funneled", "96c4g_aix_p2p_funneled_nosp", "96c4g_aix_p2p_funneled_credit1_nosp"),
    ],
    singles=[],
    color_pairs=[("phydll", "96c4g_phydll_bs2p21", "96c4g_phydll_ready_bs2p21",
                  "#2a9d8f", "#e9c46a", "phydll default", "phydll readiness", False)],
    multis=[("smartsim", [
        ("96c4g_smartsim_bs2p21_mb96", "#C44E52", "smartsim", "min 96"),
        ("96c4g_smartsim_bs2p21_mb96to10", "#d98c8c", "smartsim (batch timeout)", "min 96, t 10"),
    ])],
    pred_pair=preds96,
    coll_pair=colls96,
    ylim=6600,
    caption=(
        "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
        "bars/whiskers/dots: all ML steps after the first two warm-up steps (mean, 95\\% CI, step order) "
        "$\\cdot$ (\\%) vs. collective without pipelining\n"
        "stacks: pipelined: input/forward/output + overhead (H2D/D2H overlap the forward); "
        "no pipelining: + H2D/D2H disjoint — the serialized D2H is the pipelining penalty\n"
        "smartsim sub-labels: minimum batch size; t = 10 ms batch timeout"
    ),
    width=8.6, ncol=6,
)

# ================================================================ 192c4g (1:1)
C1TO1 = "192c4g_aix_collective_bs2p21"
N1 = "192c4g_aix_collective_nopipe_bs2p21"
sg1, sgn1 = stages(C1TO1, rank=96), stages(N1, rank=96)
m1, mn1 = st.mean(steps(C1TO1)), st.mean(steps(N1))
ovh1 = m1 - (sg1["input"] + sg1["fwd"] + sg1["out"])
ovh1_n = max(mn1 - sum(sgn1.values()), 0)
pred1_p = (sum(v / 24 for v in sg1.values())
           + 23 * max(v / 24 for v in sg1.values()) + max(ovh1, 0))
pred1_n = (sum(v / 24 for v in sgn1.values())
           + 23 * max(v / 24 for v in sgn1.values()) + ovh1_n)

pairs_1 = [
    ("sync", "192c4g_aix_p2p_full_bs2p21", "192c4g_aix_p2p_credit1_bs2p21"),
    ("async", "192c4g_aix_p2p_async_bs2p21", "192c4g_aix_p2p_async_credit1_bs2p21"),
    ("funneled", "192c4g_aix_p2p_funneled_bs2p21", "192c4g_aix_p2p_funneled_credit1_bs2p21"),
]
cp1 = [("phydll", "192c4g_phydll_bs2p21", "192c4g_phydll_ready_bs2p21",
        "#2a9d8f", "#e9c46a", "phydll default", "phydll readiness", False)]
chart(
    "ml_step_192c4g_bs2p21.png",
    "96+96c4g (1:1 het) $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    groups=pairs_1,
    singles=[],
    color_pairs=cp1 if have("192c4g_phydll_bs2p21") else [],
    multis=[("smartsim", [
        ("192c4g_smartsim", "#C44E52", "smartsim", "default"),
        ("192c4g_smartsim_mbto10_bs2p21", "#d98c8c", "smartsim (batch timeout)", "t = 10 ms"),
    ])] if have("192c4g_smartsim_mbto10_bs2p21") else [],
    pred_pair=[(pred1_p, "#e0a356", "p2p predicted (pipelined)"),
               (pred1_n, "#8172B3", "p2p predicted (no pipelining)")],
    coll_pair=[
        ("pipelined", C1TO1,
         [(sg1["input"], S_IN, "input", None),
          (sg1["fwd"], S_FWD, "forward", None),
          (sg1["out"], S_OUT, "output", None),
          (ovh1, S_OVH, "overhead", "//")], True),
        ("no pipelining", N1,
         [(sgn1["input"], S_IN, "input", None),
          (sgn1["h2d"], S_H2D, "H2D", None),
          (sgn1["fwd"], S_FWD, "forward", None),
          (sgn1["d2h"], S_D2H, "D2H", None),
          (sgn1["out"], S_OUT, "output", None),
          (ovh1_n, S_OVH, "overhead", "//")], False),
    ],
    ylim=8200,
    caption=(
        "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
        "bars/whiskers/dots: per-step maximum over ranks, all ML steps after the first two warm-up "
        "step (mean, 95\\% CI, step order) $\\cdot$ (\\%) vs. collective without pipelining\n"
        "stacks: pipelined: input/forward/output + overhead (H2D/D2H overlap the forward); "
        "no pipelining: + H2D/D2H disjoint — the serialized D2H is the pipelining penalty"
    ),
    width=9.2,
    ncol=6,
)

# ================================================================ 384c16g (4:4)
C384 = "384c16g_aix_collective"
N384 = "384c16g_aix_collective_nopipe"
sg384, sgn384 = stages(C384, rank=384), stages(N384, rank=384)
m384, mn384 = st.mean(steps(C384)), st.mean(steps(N384))
ovh384 = m384 - (sg384["input"] + sg384["fwd"] + sg384["out"])
ovh384_n = max(mn384 - sum(sgn384.values()), 0)
pred384 = (sum(v / 24 for v in sg384.values())
           + 23 * max(v / 24 for v in sg384.values()) + max(ovh384, 0))
pred384_n = (sum(v / 24 for v in sgn384.values())
             + 23 * max(v / 24 for v in sgn384.values()) + ovh384_n)

chart(
    "ml_step_384c16g_bs2p21.png",
    "384+384c16g (4:4 het) $\\cdot$ batch size $2^{21}$ $\\cdot$ no Score-P",
    groups=[("sync", "384c16g_aix_p2p_full", "384c16g_aix_p2p_credit1"),
            ("async", "384c16g_aix_p2p_async", "384c16g_aix_p2p_async_credit1")],
    singles=[],
    color_pairs=[("phydll", "384c16g_phydll", "384c16g_phydll_ready",
                  "#2a9d8f", "#e9c46a", "phydll default", "phydll readiness", False)],
    multis=[("smartsim", [
        ("384c16g_smartsim", "#C44E52", "smartsim", "default"),
        ("384c16g_smartsim_to10", "#d98c8c", "smartsim (batch timeout)", "t = 10 ms"),
    ])],
    pred_pair=[(pred384, "#e0a356", "p2p predicted (pipelined)"),
               (pred384_n, "#8172B3", "p2p predicted (no pipelining)")],
    coll_pair=[
        ("pipelined", C384,
         [(sg384["input"], S_IN, "input", None),
          (sg384["fwd"], S_FWD, "forward", None),
          (sg384["out"], S_OUT, "output", None),
          (ovh384, S_OVH, "overhead", "//")], True),
        ("no pipelining", N384,
         [(sgn384["input"], S_IN, "input", None),
          (sgn384["h2d"], S_H2D, "H2D", None),
          (sgn384["fwd"], S_FWD, "forward", None),
          (sgn384["d2h"], S_D2H, "D2H", None),
          (sgn384["out"], S_OUT, "output", None),
          (ovh384_n, S_OVH, "overhead", "//")], False),
    ],
    ylim=12600,
    caption=(
        "solver: reactiveMLFoam (OpenFOAM-based reacting flow) $\\cdot$ model: H2 manifold chemistry surrogate (modelType H2_ML)\n"
        "bars/whiskers/dots: per-step maximum over ranks, all ML steps after the first two warm-up "
        "step (mean, 95\\% CI, step order) $\\cdot$ (\\%) vs. collective without pipelining\n"
        "stacks: pipelined: input/forward/output + overhead (H2D/D2H overlap the forward); "
        "no pipelining: + H2D/D2H disjoint — the serialized D2H is the pipelining penalty\n"
        "funneled was not run at this shape $\\cdot$ smartsim sub-labels: default (min = 384); t = 10 ms batch timeout"
    ),
    width=9.2,
    ncol=6,
)
