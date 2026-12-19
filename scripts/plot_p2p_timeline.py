#!/usr/bin/env python3
"""Render clock-corrected AIx P2P event logs as one multi-workgroup timeline plot per ML step."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Optional, Dict, Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Apply thesis style for consistent fonts.  The thesis_style.py lives in
# Master-Thesis/gitlab/sourcecode/.  We search there as a fallback when the
# script is run from the smartsim repo.
import sys as _sys
_thesis_src = Path.home() / "Master-Thesis" / "gitlab" / "sourcecode"
if _thesis_src.exists() and str(_thesis_src) not in _sys.path:
    _sys.path.insert(0, str(_thesis_src))
try:
    import thesis_style as ts
    ts.apply()
    _HAS_TS = True
except ImportError:
    _HAS_TS = False


# CSVs are read through cmiviz_io: loose files as before, or, if a run's
# CSVs were packed away (inode quota, see results/h2_full/README.md), straight
# from <run_dir>.csv.tar.gz in RAM.  CMIVIZ_PREFER: auto (default)|dir|archive.
import cmiviz_io


def read_collective_ref(diag_dir: Path):
    """Per-controller cumulative phase-end times (ms) of a collective run,
    averaged over the calls after warm-up (call >= 2):
    {world_rank: (gather_end, inference_end, scatter_end)}."""
    refs = {}
    rundir = str(diag_dir.parent)
    for rel in cmiviz_io.glob_csvs(rundir, f"{diag_dir.name}/aix_rank_*.csv"):
        rows = []
        with cmiviz_io.open_csv(rundir, rel) as f:
            for row in csv.DictReader(f):
                if int(row["is_controller"]) != 1 or int(row["call"]) < 2:
                    continue
                gi = (float(row["gather_arrival_wait_s"])
                      + float(row["gather_collective_s"])) * 1e3
                fw = float(row["forward_gpu_ms"])
                so = (float(row["scatter_arrival_wait_s"])
                      + float(row["scatter_collective_s"])) * 1e3
                rows.append((gi, fw, so))
        if not rows:
            continue
        n = len(rows)
        gi = sum(r[0] for r in rows) / n
        fw = sum(r[1] for r in rows) / n
        so = sum(r[2] for r in rows) / n
        rank = int(Path(rel).stem.split("_")[-1])
        refs[rank] = (gi, gi + fw, gi + fw + so)
    return refs


def read_events(directory: Path):
    events = []
    rundir = str(directory.parent)
    rels = cmiviz_io.glob_csvs(rundir, f"{directory.name}/aix_p2p_timeline_rank_*.csv")
    rels += cmiviz_io.glob_csvs(rundir, f"{directory.name}/aix_p2p_solver_timeline_rank_*.csv")
    for rel in rels:
        with cmiviz_io.open_csv(rundir, rel) as stream:
            for row in csv.DictReader(stream):
                for key in (
                    "step",
                    "world_rank",
                    "workgroup_rank",
                    "is_controller",
                    "peer_workgroup_rank",
                    "range_first_rank",
                    "range_end_rank",
                    "sample_start",
                    "sample_count",
                ):
                    row[key] = int(row[key])
                row["time_s"] = float(row["time_s"])
                events.append(row)
    return events


def get_workgroup_mapping(events):
    """
    Map each workgroup controller world rank to the list of member world ranks.
    Returns: dict { controller_world_rank: [world_ranks in workgroup] }
    """
    controller_ranks = sorted({e["world_rank"] for e in events if e["is_controller"]})
    if not controller_ranks:
        # Fallback if no explicit controller tag
        all_world = sorted({e["world_rank"] for e in events})
        return {0: all_world}

    # Map workgroup_rank -> world_rank per controller
    # We find for each controller, which world_rank corresponds to which workgroup_rank
    wg_members = defaultdict(dict) # controller_rank -> { workgroup_rank: world_rank }

    for e in events:
        w_rank = e["world_rank"]
        wg_rank = e["workgroup_rank"]
        # Find controller world rank for this event's workgroup
        # Controller rank has is_controller == 1 and workgroup_rank == 0
        if e["is_controller"]:
            wg_members[w_rank][0] = w_rank

    # Associate worker ranks to their controller
    for e in events:
        if not e["is_controller"] and e["workgroup_rank"] > 0:
            # Find which controller has this worker
            # Look up peer events or matching timestamps/workgroups
            pass

    # Standard AIxeleratorService RoundRobin grouping:
    # Total world size N, K controllers. Controller c_idx is at controller_ranks[c_idx].
    # Workgroup c_idx contains controller + workers assigned to it.
    all_world_ranks = sorted({e["world_rank"] for e in events})
    num_controllers = len(controller_ranks)

    wg_map = {c: [] for c in controller_ranks}
    for w in all_world_ranks:
        if w in controller_ranks:
            wg_map[w].append(w)
    # Standard AIxeleratorService gpuAffineRR grouping: GPU controllers are
    # the lowest local rank per GPU NUMA node; all NON-controller ranks are
    # enumerated in world-rank order (the work-type communicator split in
    # gpuAffineRRDistribution.cpp) and assigned round-robin to the sorted
    # controller list. Modulo on the world rank is only equivalent when the
    # per-node controller count divides the device total (true for
    # 24c1g/96c4g/192c4g; at 384c16g, 4 controllers per node meet 16
    # devices, which shifts every GPU-node worker into the wrong group).
    non_controller_ranks = [w for w in all_world_ranks if w not in controller_ranks]
    for i, w in enumerate(non_controller_ranks):
        wg_map[controller_ranks[i % num_controllers]].append(w)

    for c in wg_map:
        wg_map[c] = sorted(list(set(wg_map[c])))
    return wg_map


def synchronize_step_clocks(step_events, wg_map, latency_s: float = 3e-6):
    """
    Per-step clock synchronization aligning worker timestamps to their assigned controller's
    timeline based on P2P causality.

    Anchor pairs (in order of reliability):
      1. worker `input_send_complete` == controller `input_ready` (both log message
         completion; implicit wire latency ~0, immune to controller Isend queue delay)
      2. worker `result_received` == controller `result_send_start` + latency
      3. worker `input_send_start` == controller `input_credit_send` + latency
         (unreliable: controller logs the Isend *posting*, which may be transmitted late)
    """
    controller_ranks = sorted({e["world_rank"] for e in step_events if e["is_controller"]})
    if not controller_ranks:
        return step_events

    worker_to_ctrl = {}
    for ctrl, workers in wg_map.items():
        for w in workers:
            if w != ctrl:
                worker_to_ctrl[w] = ctrl

    worker_deltas = {}
    for w, ctrl in worker_to_ctrl.items():
        ctrl_events = [e for e in step_events if e["world_rank"] == ctrl]
        w_events = [e for e in step_events if e["world_rank"] == w]
        w_wg_rank = next((e["workgroup_rank"] for e in w_events if e["workgroup_rank"] >= 0), -1)

        delta = None

        # Anchor 1 (primary): input message completion on both sides.
        w_comp = next((e["time_s"] for e in w_events if e["event"] == "input_send_complete"), None)
        c_ready = next((e["time_s"] for e in ctrl_events if e["event"] == "input_ready" and e["peer_workgroup_rank"] == w_wg_rank), None)
        if w_comp is not None and c_ready is not None:
            delta = w_comp - c_ready

        # Anchor 2: result transfer (includes real transfer latency).
        if delta is None:
            c_res = next((e["time_s"] for e in ctrl_events if e["event"] == "result_send_start" and e["peer_workgroup_rank"] == w_wg_rank), None)
            w_res = next((e["time_s"] for e in w_events if e["event"] == "result_received"), None)
            if c_res is not None and w_res is not None:
                delta = (w_res - c_res) - latency_s

        # Anchor 3 (fallback): credit posting vs worker send start.
        if delta is None:
            c_credit = next((e["time_s"] for e in ctrl_events if e["event"] == "input_credit_send" and e["peer_workgroup_rank"] == w_wg_rank), None)
            w_send = next((e["time_s"] for e in w_events if e["event"] == "input_send_start"), None)
            if c_credit is not None and w_send is not None:
                delta = (w_send - c_credit) - latency_s

        if delta is not None:
            worker_deltas[w] = delta

    synchronized_events = []
    for e in step_events:
        e_copy = dict(e)
        w = e_copy["world_rank"]
        if w in worker_deltas:
            e_copy["time_s"] -= worker_deltas[w]
        synchronized_events.append(e_copy)

    return synchronized_events


def render_step(events, step, output_dir: Path, model_name: str, solver_name: str = "OpenFOAM", x_limit_ms=None,
                overlays=None, output_name=None, collective_ref=None, fmt: str = "png"):
    """Render one ML step as a multi-workgroup timeline.

    overlays: optional {controller_world_rank: [(x_ms, label, linestyle, color)]}
    dict of vertical marker lines drawn on the corresponding workgroup panel
    (e.g. to compare against another run, times must already be on this
    figure's axis). output_name overrides the default filename. fmt selects the
    output format: png/pdf/svg/pgf (pgf needs a TeX installation).
    """
    step_events = [event for event in events if event["step"] == step]
    if not step_events:
        return

    wg_map = get_workgroup_mapping(step_events)
    step_events = synchronize_step_clocks(step_events, wg_map)

    start = min(event["time_s"] for event in step_events)

    def x_coordinate(time_s, origin=None):
        return (time_s - (origin if origin is not None else start)) * 1e3

    # x_limit_ms: common x-axis span (ms) shared across all rendered steps of a
    # run, so step figures remain directly comparable. Falls back to this
    # step's own span when not provided.
    step_max_x = max(x_coordinate(event["time_s"]) for event in step_events)
    max_x = max(step_max_x, x_limit_ms) if x_limit_ms else step_max_x

    controller_ranks = sorted({e["world_rank"] for e in step_events if e["is_controller"]})
    if not controller_ranks:
        controller_ranks = [0]
    min_gpu_rank = min(controller_ranks) if controller_ranks else 0

    # Widest x the figure must show: data range, collective-reference lines
    # and vline overlays can all exceed the events' own span -- track them so
    # the final set_xlim below does not clip the reference lines.
    x_right = max_x + 0.8
    if overlays:
        for lines in overlays.values():
            for x_ms, _, _, _ in lines:
                x_right = max(x_right, x_ms + 1.0)

    num_wgs = len(controller_ranks)
    fig_height = max(4.0, 1.2 + 0.28 * sum(len(wg_map[c]) for c in controller_ranks))

    figure, axes = plt.subplots(
        nrows=num_wgs,
        ncols=1,
        figsize=(16, fig_height),
        sharex=True,
        squeeze=False
    )

    legend_candidates = [
        ("input_send_start", Patch(facecolor="#4c9ed9", label="worker input send -> controller-ready (incl. ack)")),
        ("input_credit_wait_start", Patch(facecolor="#f0c040", label="worker waits for input credit")),
        ("result_send_start", Patch(facecolor="#f4a261", label="controller result-send -> worker output received")),
        ("range_inference_start", Patch(facecolor="#8e6bbd", label="selected ready-range inference")),
        ("controller_input_copy_start", Patch(facecolor="#6c757d", label="controller input-buffer copy")),
        ("controller_output_copy_start", Patch(facecolor="#f6bd60", label="controller output-buffer copy")),
        ("torch_controller_output_copy_start", Patch(facecolor="#d4a373", label="Torch staged output -> controller copy")),
        ("torch_input_stage_alloc_start", Patch(facecolor="#9b5de5", label="Torch input staging allocation")),
        ("torch_input_stage_copy_start", Patch(facecolor="#00bbf9", label="Torch input staging copy")),
        ("torch_output_stage_alloc_start", Patch(facecolor="#f15bb5", label="Torch output staging allocation")),
        ("torch_h2d_start", Patch(facecolor="#2a9d8f", label="H2D transfer")),
        ("torch_forward_start", Patch(facecolor="#151515", label="Torch forward execution")),
        ("torch_d2h_start", Patch(facecolor="#ff0033", label="D2H transfer")),
    ]

    for wg_idx, ctrl_rank in enumerate(controller_ranks):
        axis = axes[wg_idx, 0]
        member_world_ranks = wg_map[ctrl_rank]
        ctrl_events = [e for e in step_events if e["world_rank"] == ctrl_rank]

        # Per-panel x origin: this workgroup's own controller step start.
        # Controllers live on different nodes whose clocks are only
        # NTP-aligned; anchoring every panel at the global first event
        # shifted whole panels by the inter-node clock skew (up to ~60 ms
        # at 384c16g across the four GPU nodes).
        _panel_t0 = next((e["time_s"] for e in ctrl_events if e["event"] == "ml_step_start"), None)
        if _panel_t0 is None:
            _panel_t0 = min(e["time_s"] for e in step_events if e["world_rank"] in member_world_ranks)

        def _xpanel(t, _o=_panel_t0):
            return (t - _o) * 1e3

        # Map world rank to y-axis index in this subplot
        rank_to_y = {r: i for i, r in enumerate(member_world_ranks)}
        ctrl_y = rank_to_y[ctrl_rank]

        for r in member_world_ranks:
            axis.hlines(rank_to_y[r], -0.4, max_x + 0.8, color="0.9", linewidth=0.45, zorder=0)

        # Draw worker lanes
        for r in member_world_ranks:
            if r == ctrl_rank:
                continue
            r_events = [e for e in step_events if e["world_rank"] == r]
            y_pos = rank_to_y[r]

            send = [e["time_s"] for e in r_events if e["event"] == "input_send_start"]
            send_comp = [e["time_s"] for e in r_events if e["event"] == "input_send_complete"]
            res_recv = [e["time_s"] for e in r_events if e["event"] == "result_received"]

            # Workgroup rank of this worker, taken from a non-solver event (solver events store -1).
            worker_wg_rank = next((e["workgroup_rank"] for e in r_events if e["workgroup_rank"] >= 0), -1)

            res_send_start = [e["time_s"] for e in ctrl_events
                              if e["event"] == "result_send_start"
                              and e.get("peer_workgroup_rank") == worker_wg_rank]

            # Credit wait segment: worker blocked on credit receive, before it can send input.
            credit_wait = [e["time_s"] for e in r_events if e["event"] == "input_credit_wait_start"]
            if credit_wait and send and send[0] >= credit_wait[0]:
                axis.broken_barh([(_xpanel(credit_wait[0]), _xpanel(send[0]) - _xpanel(credit_wait[0]))],
                                 (y_pos + 0.31, 0.11), facecolors="#f0c040", edgecolors="none")

            if send and send_comp and send_comp[0] >= send[0]:
                axis.broken_barh([(_xpanel(send[0]), _xpanel(send_comp[0]) - _xpanel(send[0]))],
                                 (y_pos - 0.31, 0.27), facecolors="#4c9ed9", edgecolors="none")

            if res_send_start and res_recv and res_recv[-1] >= res_send_start[0]:
                axis.broken_barh([(_xpanel(res_send_start[0]), _xpanel(res_recv[-1]) - _xpanel(res_send_start[0]))],
                                 (y_pos + 0.04, 0.27), facecolors="#f4a261", edgecolors="none")

            # Per-rank solver entry marker (from the solver timeline): when this rank starts its ML step.
            for t in [e["time_s"] for e in step_events
                      if e["world_rank"] == r and e["event"] == "solver_ml_step_start"]:
                axis.plot(_xpanel(t), y_pos + 0.46, marker="^", color="#111111",
                          markersize=6, zorder=6, clip_on=False)

            # Controller credit-send tick targeting this worker's workgroup rank.
            for t in [e["time_s"] for e in ctrl_events
                      if e["event"] == "input_credit_send" and e["peer_workgroup_rank"] == worker_wg_rank]:
                axis.plot(_xpanel(t), y_pos - 0.43, marker="v", color="#f0c040",
                          markersize=6, zorder=6, clip_on=False)

        # Draw controller lane events on controller's y_pos
        for event in ctrl_events:
            if event["event"] == "range_inference_start":
                ends = [c for c in ctrl_events if c["event"] == "range_inference_end"
                        and c["range_first_rank"] == event["range_first_rank"]
                        and c["range_end_rank"] == event["range_end_rank"]
                        and c["time_s"] >= event["time_s"]]
                if ends:
                    begin = _xpanel(event["time_s"])
                    axis.broken_barh([(begin, _xpanel(ends[0]["time_s"]) - begin)],
                                     (ctrl_y - 0.24, 0.22), facecolors="#8e6bbd", alpha=0.9)
                    chunk_label = str(event["range_first_rank"]) if event["range_end_rank"] == event["range_first_rank"] + 1 \
                        else f"{event['range_first_rank']}-{event['range_end_rank'] - 1}"
                    axis.text(begin, ctrl_y - 0.48, chunk_label, ha="center", va="top",
                              fontsize=ts.ANNOT if _HAS_TS else 5.5, clip_on=False)

        for start_name, end_name, lane_offset, color in (
            ("controller_input_copy_start", "controller_input_copy_end", -0.40, "#6c757d"),
            ("controller_output_copy_start", "controller_output_copy_end", 0.40, "#f6bd60"),
            ("torch_controller_output_copy_start", "torch_controller_output_copy_end", 0.46, "#d4a373"),
            ("torch_input_stage_alloc_start", "torch_input_stage_alloc_end", 0.52, "#9b5de5"),
            ("torch_input_stage_copy_start", "torch_input_stage_copy_end", 0.60, "#00bbf9"),
            ("torch_output_stage_alloc_start", "torch_output_stage_alloc_end", 0.68, "#f15bb5"),
            ("torch_h2d_start", "torch_h2d_end", 0.04, "#2a9d8f"),
            ("torch_forward_start", "torch_forward_end", 0.16, "#151515"),
            ("torch_d2h_start", "torch_d2h_end", 0.28, "#ff0033"),
        ):
            for event in ctrl_events:
                if event["event"] != start_name:
                    continue
                ends = [c for c in ctrl_events if c["event"] == end_name
                        and c["sample_start"] == event["sample_start"]
                        and c["time_s"] >= event["time_s"]]
                if ends:
                    begin = _xpanel(event["time_s"])
                    axis.broken_barh([(begin, _xpanel(ends[0]["time_s"]) - begin)],
                                     (ctrl_y + lane_offset, 0.09), facecolors=color)

                    if start_name == "torch_forward_start":
                        axis.vlines(begin, ctrl_y + 0.14, ctrl_y + 0.27, colors="#00ffcc", linewidth=0.8, zorder=4)

        # Controller solver-entry marker (from the solver timeline).
        for t in [e["time_s"] for e in step_events
                  if e["world_rank"] == ctrl_rank and e["event"] == "solver_ml_step_start"]:
            axis.plot(_xpanel(t), ctrl_y - 0.43, marker="^", color="#111111",
                      markersize=6, zorder=6, clip_on=False)

        # Global start/end lines
        solver_starts = [e["time_s"] for e in step_events if e["event"] in ("solver_ml_step_start", "ml_step_start")]
        solver_ends = [e["time_s"] for e in step_events if e["event"] in ("solver_ml_step_end", "ml_step_end")]
        g_start = min(solver_starts) if solver_starts else start
        g_end = max(solver_ends) if solver_ends else max(e["time_s"] for e in step_events)
        axis.axvline(_xpanel(g_start), color="#2a9d8f", linestyle="--", linewidth=0.8)
        axis.axvline(_xpanel(g_end), color="#e76f51", linestyle="--", linewidth=0.8)

        # Overlay marker lines (e.g. collective-run reference points).
        # CLI --vline values are DURATIONS from the ML step start, so they
        # are anchored at this step's ml_step_start (g_start) -- not at the
        # axis origin, which may precede it (credit waits, early arrivals).
        for ov_x, ov_label, ov_ls, ov_color in (overlays or {}).get(ctrl_rank, []):
            ov_pos = ov_x
            axis.axvline(ov_pos, color=ov_color, linestyle=ov_ls, linewidth=1.0, alpha=0.75, zorder=5)
            axis.text(ov_pos, len(member_world_ranks) - 0.6, f" {ov_label}", rotation=90,
                      fontsize=ts.ANNOT if _HAS_TS else 5.5, color=ov_color, ha="right", va="top", alpha=0.9)

        # Collective reference phases (mini_app style): for each workgroup,
        # dashed lines at the collective run's gather end, inference end and
        # scatter end, anchored at this step's ml_step_start.
        if collective_ref and ctrl_rank in collective_ref:
            ref_ends = collective_ref[ctrl_rank]
            for value, color, label in zip(
                    ref_ends, ("#23764d", "#67508e", "#ad592b"),
                    ("Collective gather end", "Collective inference end",
                     "Collective scatter end")):
                xpos = value
                axis.axvline(xpos, color=color, ls="--", lw=0.65, zorder=5)
                axis.text(xpos, len(member_world_ranks) - 0.6, f" {label}", rotation=90,
                          fontsize=ts.ANNOT if _HAS_TS else 5.5, color=color,
                          ha="right", va="top", alpha=0.9)
            x_right = max(x_right, ref_ends[-1] * 1.02)

        # Y-axis formatting: show world_rank and color code Local vs Remote
        y_ticks = list(range(len(member_world_ranks)))
        y_labels = []
        tick_colors = []
        for r in member_world_ranks:
            if r == ctrl_rank:
                label = f"r{r} [GPU Ctrl]"
                color = "#d62728" # Red/Gold for Controller
            elif r >= min_gpu_rank:
                label = f"r{r} [Local (c23g)]"
                color = "#2ca02c" # Green for Local Intra-Node
            else:
                label = f"r{r} [Remote (c23mm)]"
                color = "#1f77b4" # Blue for Remote Inter-Node
            y_labels.append(label)
            tick_colors.append(color)

        axis.set_yticks(y_ticks)
        axis.set_yticklabels(y_labels, fontsize=ts.ANNOT if _HAS_TS else 6.5)
        for tick_label, col in zip(axis.get_yticklabels(), tick_colors):
            tick_label.set_color(col)
            if "Ctrl" in tick_label.get_text():
                tick_label.set_weight("bold")

        axis.set_ylabel(f"GPU Workgroup {wg_idx}\n(Controller r{ctrl_rank})",
                        fontsize=ts.TICK if _HAS_TS else 7.5, weight="bold")
        axis.set_ylim(-0.8, len(member_world_ranks) - 0.2)
        axis.set_xlim(-0.4, x_right)
        axis.tick_params(axis="x", labelsize=ts.TICK if _HAS_TS else 7)
        axis.grid(axis="x", alpha=0.15, linewidth=0.4)

    axes[-1, 0].set_xlabel("Time since this workgroup's ML step start (ms)",
                            fontsize=ts.AXIS_LABEL if _HAS_TS else 8)

    # Controller performance lines
    controller_lines = []
    for ctrl_rank in controller_ranks:
        c_events = [e for e in step_events if e["world_rank"] == ctrl_rank]
        f_starts = sorted(e["time_s"] for e in c_events if e["event"] == "torch_forward_start")
        f_ends = sorted(e["time_s"] for e in c_events if e["event"] == "torch_forward_end")
        f_sum_ms = sum((b - a) * 1e3 for a, b in zip(f_starts, f_ends))
        c_ends = [e["time_s"] for e in c_events if e["event"] == "solver_ml_step_end"]
        c_end = max(c_ends) if c_ends else max(e["time_s"] for e in step_events)
        first_f_ms = (f_starts[0] - start) * 1e3 if f_starts else float("nan")
        c_end_ms = (c_end - start) * 1e3
        controller_lines.append(
            f"ctrl r{ctrl_rank}: first fwd +{first_f_ms:.2f}ms; fwd sum {f_sum_ms:.2f}ms; end +{c_end_ms:.2f}ms"
        )

    present_events = {e["event"] for e in step_events}
    legend_handles = [p for name, p in legend_candidates if name in present_events]
    if collective_ref:
        legend_handles += [Line2D([], [], color=c, ls="--", lw=0.65, label=l)
                           for c, l in (("#23764d", "Collective gather end"),
                                        ("#67508e", "Collective inference end"),
                                        ("#ad592b", "Collective scatter end"))]

    if "solver_ml_step_start" in present_events:
        legend_handles.append(Line2D(
            [], [], color="#111111", marker="^", linestyle="None", markersize=6,
            label="solver ML step start (this rank enters AIx)"))
    if "input_credit_send" in present_events:
        legend_handles.append(Line2D(
            [], [], color="#f0c040", marker="v", linestyle="None", markersize=6,
            label="controller sends input credit to this worker"))

    # Add Tier badges to legend
    legend_handles.extend([
        Patch(facecolor="#2ca02c", label="Local Worker (c23g Intra-Node)"),
        Patch(facecolor="#1f77b4", label="Remote Worker (c23mm Inter-Node)"),
    ])

    # Compact title + legend band: size the reserved top area in *inches* so the
    # gaps between title, legend and the panels stay small and constant
    # regardless of figure height (large multi-workgroup figures previously
    # reserved ~12% of a very tall canvas as empty space).
    import math
    n_handles = len(legend_handles)
    ncol = min(5, max(1, n_handles))
    legend_rows = math.ceil(n_handles / ncol) if n_handles else 0
    title_band_in = 0.40
    legend_h_in = legend_rows * 0.16 + 0.08
    reserved_in = title_band_in + legend_h_in + 0.10
    rect_top = max(0.75, 1.0 - reserved_in / fig_height)

    figure.suptitle(
        f"{solver_name} $\\cdot$ AIx P2P ML step {step} $\\cdot$ model: {model_name} $\\cdot$ {num_wgs} GPU workgroups",
        fontsize=ts.FIGURE_TITLE if _HAS_TS else 11, y=1.0 - 0.02 / fig_height, va="top")
    figure.legend(
        handles=legend_handles, loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - title_band_in / fig_height),
        fontsize=ts.ANNOT if _HAS_TS else 6.0, frameon=False, ncol=ncol,
        columnspacing=1.0, handlelength=1.4)

    figure.tight_layout(rect=(0, 0, 1, rect_top))
    fmt = (fmt or "png").lower().lstrip(".")
    if output_name:
        png_name = output_name if output_name.lower().endswith("." + fmt) else f"{output_name}.{fmt}"
    else:
        png_name = f"p2p_timeline_step_{step:03d}.{fmt}"
    png_path = output_dir / png_name
    if _HAS_TS:
        # Default to raster, but allow vector/PDF/PGF export on request.
        import matplotlib
        matplotlib.rcParams.setdefault("savefig.dpi", 180)
        figure.savefig(png_path, dpi=180, format=fmt, bbox_inches="tight")
    else:
        figure.savefig(png_path, dpi=180, format=fmt)
    plt.close(figure)


def write_summary(events, output_dir: Path, selected_steps, model_name: str):
    rows = []
    for step in selected_steps:
        step_events = [event for event in events if event["step"] == step]
        if not step_events:
            continue
        wg_map = get_workgroup_mapping(step_events)
        step_events = synchronize_step_clocks(step_events, wg_map)
        starts = [e["time_s"] for e in step_events if e["event"] in ("solver_ml_step_start", "ml_step_start")]
        ends = [e["time_s"] for e in step_events if e["event"] in ("solver_ml_step_end", "ml_step_end")]
        ready = [e["time_s"] for e in step_events if e["event"] == "input_ready"]
        range_calls = sum(event["event"] == "range_inference_start" for event in step_events)
        forward_starts = sorted(e["time_s"] for e in step_events if e["event"] == "torch_forward_start")
        forward_ends = sorted(e["time_s"] for e in step_events if e["event"] == "torch_forward_end")
        forwards = len(forward_starts)
        forward_sum_ms = sum((end - begin) * 1e3 for begin, end in zip(forward_starts, forward_ends))
        rows.append({
            "step": step,
            "model": model_name,
            "first_start_s": min(starts) if starts else "",
            "last_end_s": max(ends) if ends else "",
            "step_span_ms": (max(ends) - min(starts)) * 1e3 if starts and ends else "",
            "first_input_ready_s": min(ready) if ready else "",
            "input_ready_span_ms": (max(ready) - min(ready)) * 1e3 if ready else "",
            "range_inference_calls": range_calls,
            "torch_forward_calls": forwards,
            "torch_forward_sum_ms": forward_sum_ms,
        })
    with (output_dir / "p2p_timeline_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys() if rows else ["step"])
        writer.writeheader()
        writer.writerows(rows)


def resolve_solver_name(timeline_dir: Path, metadata: Dict[str, Any]) -> str:
    if metadata.get("solver"):
        return metadata["solver"]
    for candidate in [timeline_dir / "run_metadata.json",
                      timeline_dir.parent / "run_metadata.json",
                      timeline_dir.parent.parent / "run_metadata.json"]:
        if candidate.exists():
            try:
                m = json.loads(candidate.read_text())
                if m.get("solver"):
                    return m["solver"]
            except Exception:
                pass
    path_str = str(timeline_dir.resolve()).lower()
    if "h2_camp" in path_str or "h2_full" in path_str:
        return "reactiveMLFoam"
    return "OpenFOAM"


def resolve_model_name(args_model: Optional[str], timeline_dir: Path, metadata: Dict[str, Any]) -> str:
    if args_model:
        return args_model
    if "model" in metadata and metadata["model"] != "unknown":
        return metadata["model"]
    
    # Check for run_metadata.json in timeline_dir, parent, or grand-parent
    for candidate in [timeline_dir / "run_metadata.json", timeline_dir.parent / "run_metadata.json", timeline_dir.parent.parent / "run_metadata.json"]:
        if candidate.exists():
            try:
                m = json.loads(candidate.read_text())
                if "model" in m:
                    return m["model"]
            except Exception:
                pass

    # Check environment
    for env_var in ["MODEL_NAME", "MODEL_NAME_ENV"]:
        if os.environ.get(env_var):
            return os.environ[env_var]

    # Heuristic based on directory path
    path_str = str(timeline_dir.resolve()).lower()
    if "watercnn" in path_str:
        return "watercnn"
    if "giant" in path_str:
        return "benchmark_giant_mlp"
    if "transformer" in path_str:
        return "transformer_mlp"
    if "perfect" in path_str:
        return "perfect_model"
    if "h2_camp" in path_str or "h2_full" in path_str:
        # reactingMLFoam H2 case, manifold chemistry surrogate (manifold FNN
        # over the reaction manifold, modelType H2_ML in constant/MLProperties)
        return "H2 manifold surrogate"

    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timeline_dir", type=Path)
    parser.add_argument("--step", type=int, action="append", help="Render only this step; repeat to select several.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", type=str, default=None, help="Model name override (e.g. watercnn)")
    parser.add_argument("--per-step-x", action="store_true",
                        help="Give every step its own x-axis span instead of one common span shared "
                             "by all rendered steps (default: common span for visual comparability).")
    parser.add_argument("--vline", type=str, action="append", default=[],
                        help="Vertical reference line drawn on every controller panel: "
                             "MS[:label[:dashed|dotted[:#rrggbb]]], e.g. "
                             "'893:collective mean:dashed:#e76f51'. Repeatable.")
    parser.add_argument("--collective-ref", type=Path, default=None,
                        help="aix_diagnostics directory of a collective run: draws, per "
                             "workgroup, dashed lines at that run's gather end, inference "
                             "end and scatter end (anchored at each step's ml_step_start).")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg", "pgf"],
                        help="Output format (default: png). pgf requires a TeX installation.")
    args = parser.parse_args()

    events = read_events(args.timeline_dir)
    if not events:
        raise SystemExit("No aix_p2p_timeline_rank_*.csv files found.")
    output_dir = args.output_dir or args.timeline_dir / "rendered"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.timeline_dir / "timeline_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    model_name = resolve_model_name(args.model, args.timeline_dir, metadata)
    solver_name = resolve_solver_name(args.timeline_dir, metadata)
    warmup_steps = metadata.get("warmup_steps", 0)
    selected_steps = args.step or [step for step in sorted({event["step"] for event in events}) if step >= warmup_steps]

    # Common x-axis across all rendered steps: take the widest clock-corrected
    # step span so every figure uses the same scale.
    common_x_limit = None
    if not args.per_step_x:
        spans = []
        for step in selected_steps:
            step_events = [e for e in events if e["step"] == step]
            if not step_events:
                continue
            step_events = synchronize_step_clocks(step_events, get_workgroup_mapping(step_events))
            start = min(e["time_s"] for e in step_events)
            spans.append((max(e["time_s"] for e in step_events) - start) * 1e3)
        common_x_limit = max(spans) if spans else None

    overlays = None
    if args.vline:
        controller_ranks = sorted({e["world_rank"] for e in events if e["is_controller"]}) or [0]
        lines = []
        for spec in args.vline:
            parts = spec.split(":")
            x = float(parts[0])
            label = parts[1] if len(parts) > 1 and parts[1] else f"{x:g} ms"
            style = parts[2] if len(parts) > 2 and parts[2] in ("dashed", "dotted") else "dashed"
            color = parts[3] if len(parts) > 3 else "#e76f51"
            lines.append((x, label, style, color))
        overlays = {r: lines for r in controller_ranks}

    for step in selected_steps:
        render_step(events, step, output_dir, model_name, solver_name=solver_name, x_limit_ms=common_x_limit,
                    overlays=overlays, fmt=args.format,
                    collective_ref=read_collective_ref(args.collective_ref)
                    if args.collective_ref else None)
    write_summary(events, output_dir, selected_steps, model_name)


if __name__ == "__main__":
    main()
