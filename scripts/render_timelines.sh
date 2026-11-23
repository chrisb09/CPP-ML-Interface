#!/usr/bin/env bash
# Render one p2p timeline with the Cairo-safe dpi override and rename it.
#
# Usage: render_timelines.sh <run_dir> <ref_diag_dir> <out_name> <dpi> [--format FMT] [--upload]
#
#   <run_dir>       results dir containing p2p_timeline/ (or the p2p_timeline/ dir itself)
#   <ref_diag_dir>  aix_diagnostics/ of a collective run, drawn as the reference line
#   <out_name>      output name under results/figures/h2_full/timelines/ (extension optional)
#   <dpi>           dpi for raster formats (png <=180; <=120 for 384c16g, Cairo 32767 px limit)
#   --format FMT    png (default) | pdf | svg | pgf   (pgf needs a TeX installation)
#   --upload        optional; publish the file. Requires an `upload` helper on PATH or at
#                   ~/scripts/upload. Off by default so the script works for any user.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
W="$(cd -- "${HERE}/../.." >/dev/null 2>&1 && pwd -P)"
B="${W}/results/figures/h2_full/timelines"

if [[ $# -lt 4 ]]; then
    echo "usage: $0 <run_dir> <ref_diag_dir> <out_name> <dpi> [--format FMT] [--upload]" >&2
    exit 2
fi
run="$1"; ref="$2"; out="$3"; dpi="$4"; shift 4

fmt="png"
upload=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --format) fmt="${2:?--format needs a value}"; shift 2 ;;
        --upload) upload=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$fmt" in
    png|pdf|svg|pgf) ;;
    *) echo "invalid --format '$fmt' (png|pdf|svg|pgf)" >&2; exit 2 ;;
esac

# normalise the output name to the chosen extension
stem="${out%.*}"
fname="${stem}.${fmt}"

mkdir -p "$B/.render_tmp" "$B" "${W}/tmp"

TMPDIR="${W}/tmp" timeout 900 python3 - "$run" "$ref" "$dpi" "$B/.render_tmp" "$fname" "$fmt" <<'EOF' 2>&1 | tail -1
import sys
run, ref, dpi, outdir, fname, fmt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
import matplotlib.figure
_orig = matplotlib.figure.Figure.savefig
def patched(self, path, *a, **k):
    k["dpi"] = dpi
    k["format"] = fmt
    return _orig(self, path, *a, **k)
matplotlib.figure.Figure.savefig = patched
sys.argv = ["plot_p2p_timeline.py", run,
            "--step", "5", "--output-dir", outdir,
            "--format", fmt,
            "--collective-ref", ref]
exec(open("cmi/scripts/plot_p2p_timeline.py").read())
print("rendered", run)
EOF

src="$B/.render_tmp/p2p_timeline_step_005.${fmt}"
mv "$src" "$B/$fname"
echo "wrote $B/$fname"

if [[ "$upload" == "1" ]]; then
    if command -v upload >/dev/null 2>&1; then
        upload_bin="$(command -v upload)"
    elif [[ -x "$HOME/scripts/upload" ]]; then
        upload_bin="$HOME/scripts/upload"
    else
        echo "upload requested but no 'upload' helper found on PATH or ~/scripts/upload" >&2
        exit 1
    fi
    "$upload_bin" -n "$fname" -q "$B/$fname" >/dev/null && echo "uploaded $fname"
fi
