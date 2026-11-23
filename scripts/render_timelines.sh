#!/usr/bin/env bash
# Render one p2p timeline with the Cairo-safe dpi override and rename it.
# Usage: render_one.sh <run_dir> <ref_diag_dir> <out_png_name> <dpi>
set -euo pipefail
W=/hpcwork/ro092286/cmi_workspace
B=/hpcwork/ro092286/cmi_workspace/results/figures/h2_full/timelines
run="$1"; ref="$2"; out="$3"; dpi="$4"
mkdir -p "$B/.render_tmp" "$B"
cd "$W"
TMPDIR=/hpcwork/ro092286/smartsim/CPP-ML-Interface/tmp/opencode timeout 900 python3 - "$run" "$ref" "$dpi" <<'EOF' 2>&1 | tail -1
import sys
run, ref, dpi = sys.argv[1], sys.argv[2], int(sys.argv[3])
import matplotlib.figure
_orig = matplotlib.figure.Figure.savefig
def patched(self, fname, *a, **k):
    k["dpi"] = dpi
    return _orig(self, fname, *a, **k)
matplotlib.figure.Figure.savefig = patched
sys.argv = ["plot_p2p_timeline.py", run,
            "--step", "5", "--output-dir", "/hpcwork/ro092286/cmi_workspace/results/figures/h2_full/timelines/.render_tmp",
            "--collective-ref", ref]
exec(open("cmi/scripts/plot_p2p_timeline.py").read())
print("rendered", run)
EOF
mv "$B/.render_tmp/p2p_timeline_step_005.png" "$B/$out"
~/scripts/upload -n "$out" -q "$B/$out" >/dev/null && echo "uploaded $out"
