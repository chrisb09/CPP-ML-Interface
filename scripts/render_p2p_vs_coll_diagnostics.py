#!/usr/bin/env python3
"""Render P2P ML-step timelines with collective reference lines.

The collective AIX path logs one row per rank per inference call to
``<results>/aix_diagnostics/aix_rank_<N>.csv``:

    gather_arrival_wait_s, gather_collective_s, device_cpu_s,
    h2d_gpu_ms, forward_gpu_ms, d2h_gpu_ms, device_batches,
    scatter_arrival_wait_s, scatter_collective_s

Those five stages are additive and sum to the call's wall time, so the
collective's stage-completion times can be drawn as reference lines on a P2P
timeline (dotted = inputs done, dashed = inference done, dash-dot = output
done) without needing an OTF2 trace.

The P2P path writes per-rank event timelines instead
(``p2p_timeline/aix_p2p_timeline_rank_*.csv``).  There the per-range phases of
a workgroup overlap (pipelined), so this script reports them as windows rather
than a stack: input (first worker send -> last input ready), inference (first
range-inference start -> last end) and output (first result send -> last
result received).

Usage:
  render_p2p_vs_coll_diagnostics.py --step 11 \
    --coll-diagnostics results/h2_full/96c4g_aix_collective/aix_diagnostics \
    --p2p credit1=results/h2_full/96c4g_aix_p2p_credit1/p2p_timeline \
    --p2p full=results/h2_full/96c4g_aix_p2p_full/p2p_timeline \
    --out-dir results/h2_full/p2p_vs_coll_step11
"""

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_p2p_timeline import (  # noqa: E402
    get_workgroup_mapping,
    read_events,
    render_step,
    synchronize_step_clocks,
)
# CSVs are read through cmiviz_io: loose files as before, or, if a run's CSVs
# were packed away (inode quota, see results/h2_full/README.md), straight from
# <run_dir>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io  # noqa: E402

try:
    import thesis_style as ts
    ts.apply()
    TITLE, LABEL, TICK = ts.FIGURE_TITLE, ts.AXIS_LABEL, ts.TICK
except Exception:  # pragma: no cover - style is optional
    TITLE, LABEL, TICK = 11, 8, 7

STAGES = ("input", "h2d", "forward", "d2h", "output")
STAGE_LABELS = {
    "input": "input (gather)",
    "h2d": "H2D",
    "forward": "forward",
    "d2h": "D2H",
    "output": "output (scatter)",
}
STAGE_COLORS = {
    "input": "#4c9ed9",
    "h2d": "#8ecae6",
    "forward": "#8e6bbd",
    "d2h": "#f4a261",
    "output": "#e76f51",
}
PHASE_COLORS = {"input": "#4c9ed9", "inference": "#8e6bbd", "output": "#f4a261"}
COLL_COLOR = "#2a9d8f"


def coll_stages(diag_dir: Path, call_index: int):
    """Per-controller stage durations (ms) for one collective inference call."""
    out = {}
    rundir = str(diag_dir.parent)
    for rel in cmiviz_io.glob_csvs(rundir, f"{diag_dir.name}/aix_rank_*.csv"):
        for row in csv.DictReader(cmiviz_io.open_csv(rundir, rel)):
            if int(row["call"]) != call_index or row["is_controller"] != "1":
                continue
            out[int(row["world_rank"])] = {
                "input": (float(row["gather_arrival_wait_s"])
                          + float(row["gather_collective_s"])) * 1e3,
                "h2d": float(row["h2d_gpu_ms"]),
                "forward": float(row["forward_gpu_ms"]),
                "d2h": float(row["d2h_gpu_ms"]),
                "output": (float(row["scatter_arrival_wait_s"])
                           + float(row["scatter_collective_s"])) * 1e3,
            }
    return out


def cumulative(stages):
    """Stage durations -> [(stage, start_ms, end_ms)] laid end to end."""
    out, t = [], 0.0
    for stage in STAGES:
        out.append((stage, t, t + stages[stage]))
        t += stages[stage]
    return out


def p2p_windows(events, step: int):
    """Per-workgroup phase windows (ms, relative to the figure origin)."""
    step_events = [e for e in events if e["step"] == step]
    if not step_events:
        return {}, {}, {},{}
    wg_map = get_workgroup_mapping(step_events)
    step_events = synchronize_step_clocks(step_events, wg_map)
    start = min(e["time_s"] for e in step_events)

    def span(events_, begin, end):
        starts = [e["time_s"] for e in events_ if e["event"] == begin]
        ends = [e["time_s"] for e in events_ if e["event"] == end]
        if not starts or not ends:
            return None
        return ((min(starts) - start) * 1e3, (max(ends) - start) * 1e3)

    def merged(events_, begin, end):
        """Union of [begin_i, end_i] intervals (ms), for pipeline density."""
        out, open_start = [], None
        for ev in sorted(events_, key=lambda e: e["time_s"]):
            if ev["event"] == begin:
                open_start = ev["time_s"]
            elif ev["event"] == end and open_start is not None:
                out.append(((open_start - start) * 1e3, (ev["time_s"] - start) * 1e3))
                open_start = None
        return out

    windows, marks = {}, {}
    for ctrl, members in wg_map.items():
        ctrl_ev = [e for e in step_events if e["world_rank"] == ctrl]
        worker_ev = [e for e in step_events
                     if e["world_rank"] in members and e["world_rank"] != ctrl]
        both = ctrl_ev + worker_ev
        windows[ctrl] = {
            "input": span(both, "input_send_start", "input_ready"),
            "inference": span(ctrl_ev, "range_inference_start", "range_inference_end"),
            "output": span(both, "result_send_start", "result_received"),
            "inference_blocks": merged(ctrl_ev, "range_inference_start",
                                       "range_inference_end"),
            "output_blocks": merged(both, "result_send_start", "result_received"),
        }
        marks[ctrl] = {k: (v[1] if v else None)
                       for k, v in windows[ctrl].items()}
    return windows, marks, start, wg_map


def render_phase_windows(rows, out_path: Path, step: int):
    """Phase windows; P2P inference/output are drawn as merged busy blocks.

    A pipelined P2P run keeps all phases open for most of the step, so a stack
    would be misleading: the blocks show when the workgroup was actually busy
    and where the gaps are.
    """
    names = list(rows)
    fig, ax = plt.subplots(figsize=(7.6, 1.3 + 0.85 * len(names)))
    band = 0.30
    for yi, name in enumerate(names):
        ends = []
        for ctrl, ph in rows[name].items():
            off = (ctrl - 1.5) * 0.115
            win = ph.get("input")
            if win:
                ax.barh(yi + off, win[1] - win[0], left=win[0], height=band * 0.45,
                        color=PHASE_COLORS["input"], alpha=0.45,
                        edgecolor="none")
            for a, b in ph.get("inference_blocks") or ([ph["inference"]]
                                                      if ph.get("inference") else []):
                ax.barh(yi + off, b - a, left=a, height=band * 0.45,
                        color=PHASE_COLORS["inference"], alpha=0.85,
                        edgecolor="none")
            for a, b in ph.get("output_blocks") or ([ph["output"]]
                                                    if ph.get("output") else []):
                ax.barh(yi + off, b - a, left=a, height=band * 0.45,
                        color=PHASE_COLORS["output"], alpha=0.9,
                        edgecolor="none")
            if ph.get("output"):
                ends.append(ph["output"][1])
        if ends:
            ax.axvline(max(ends), color="black", linewidth=0.8, linestyle=":")
            ax.text(max(ends) + 8, yi, f"step end {max(ends):.0f} ms",
                    va="center", fontsize=TICK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=TICK)
    ax.set_xlabel("time since ML step start (ms)", fontsize=LABEL)
    ax.set_title(f"Coupling phase occupancy, ML step {step}", fontsize=TITLE)
    ax.grid(axis="x", alpha=0.2, linewidth=0.4)
    ax.legend(handles=[Patch(facecolor=PHASE_COLORS[k], label=k,
                             alpha=0.85, edgecolor="none")
                       for k in ("input", "inference", "output")],
              fontsize=TICK, ncol=3, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_collective_stages(per_ctrl, out_path: Path, step: int):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for yi, (ctrl, stages) in enumerate(sorted(per_ctrl.items())):
        for stage, a, b in cumulative(stages):
            ax.barh(yi, b - a, left=a, height=0.6, color=STAGE_COLORS[stage],
                    edgecolor="white", linewidth=0.5,
                    label=STAGE_LABELS[stage] if yi == 0 else None)
        ax.text(cumulative(stages)[-1][2], yi,
                f" {cumulative(stages)[-1][2]:.0f} ms", va="center",
                fontsize=TICK)
    ax.set_yticks(range(len(per_ctrl)))
    ax.set_yticklabels([f"controller r{c}" for c in sorted(per_ctrl)],
                       fontsize=TICK)
    ax.set_xlabel("time since ML step start (ms)", fontsize=LABEL)
    ax.set_title(f"Collective coupling stages, ML step {step}", fontsize=TITLE)
    ax.grid(axis="x", alpha=0.2, linewidth=0.4)
    ax.legend(fontsize=TICK, ncol=5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--coll-diagnostics", type=Path, required=True)
    ap.add_argument("--p2p", nargs="+", action="append", required=True,
                    metavar="NAME=DIR")
    ap.add_argument("--coll-name", default="collective")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coll = coll_stages(args.coll_diagnostics, args.step - 1)
    if not coll:
        raise SystemExit(f"no collective diagnostics for call {args.step - 1}")

    # Collective reference lines: stage completion times on the call's own axis.
    coll_done = {}
    for ctrl, stages in coll.items():
        ends = {stage: b for stage, _, b in cumulative(stages)}
        coll_done[ctrl] = ends

    p2p_items = [item for group in args.p2p for item in group]
    windows = {args.coll_name: {
        ctrl: {"input": (0.0, e["input"]),
               "inference": (e["input"], e["d2h"]),
               "output": (e["d2h"], e["output"])}
        for ctrl, e in coll_done.items()}}

    rows_csv = []
    for item in p2p_items:
        name, _, directory = item.partition("=")
        events = read_events(Path(directory))
        phases, marks, _, _ = p2p_windows(events, args.step)
        overlays = {}
        for ctrl in sorted(set(phases) | set(coll_done)):
            ov = []
            if ctrl in coll_done:
                e = coll_done[ctrl]
                ov.append((e["input"], f"{args.coll_name} wg{ctrl}: inputs done",
                           ":", COLL_COLOR))
                ov.append((e["d2h"], f"{args.coll_name} wg{ctrl}: inference done",
                           "--", COLL_COLOR))
                ov.append((e["output"], f"{args.coll_name} wg{ctrl}: output done",
                           "-.", COLL_COLOR))
            overlays[ctrl] = ov
        render_step(events, args.step, out_dir, args.model or "transformer",
                    overlays=overlays,
                    output_name=f"p2p_timeline_step_{args.step:03d}_{name}_vs_coll.png")
        windows[name] = phases
        for ctrl, ph in phases.items():
            for phase in ("input", "inference", "output"):
                win = ph.get(phase)
                rows_csv.append({
                    "config": name, "workgroup": ctrl, "phase": phase,
                    "start_ms": f"{win[0]:.3f}" if win else "",
                    "end_ms": f"{win[1]:.3f}" if win else "",
                    "span_ms": f"{win[1] - win[0]:.3f}" if win else "",
                })
        print(f"[+] {name}: step {args.step}, {len(phases)} workgroups -> {out_dir}")

    for ctrl, e in coll_done.items():
        for phase, win in windows[args.coll_name][ctrl].items():
            rows_csv.append({
                "config": args.coll_name, "workgroup": ctrl, "phase": phase,
                "start_ms": f"{win[0]:.3f}", "end_ms": f"{win[1]:.3f}",
                "span_ms": f"{win[1] - win[0]:.3f}",
            })

    with (out_dir / f"phases_step_{args.step:03d}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["config", "workgroup", "phase",
                                                "start_ms", "end_ms", "span_ms"])
        writer.writeheader()
        writer.writerows(rows_csv)

    render_phase_windows(windows, out_dir / f"phase_windows_step_{args.step:03d}.png",
                         args.step)
    render_collective_stages(coll, out_dir / f"collective_stages_step_{args.step:03d}.png",
                             args.step)

    print(f"\n{'config':<12} {'input':>7} {'inference':>10} {'output':>7} "
          f"{'end':>7}  (ms, mean over workgroups)")
    for name, ph in windows.items():
        def mean_span(key):
            vals = [w[key] for w in ph.values() if w.get(key)]
            return st.mean(b - a for a, b in vals) if vals else float("nan")
        ends = [w["output"][1] for w in ph.values() if w.get("output")]
        print(f"{name:<12} {mean_span('input'):7.1f} {mean_span('inference'):10.1f} "
              f"{mean_span('output'):7.1f} {st.mean(ends) if ends else float('nan'):7.1f}")
    print("\ncollective 5-stage (mean over controllers):")
    for stage in STAGES:
        print(f"  {STAGE_LABELS[stage]:<18} {st.mean(c[stage] for c in coll.values()):7.1f} ms")


if __name__ == "__main__":
    main()
