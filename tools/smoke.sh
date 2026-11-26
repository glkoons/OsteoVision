#!/bin/bash
# ------------------------------------------------------------------------
# Reproducibility smoke test.
#
# Goal: a reviewer can clone the repo, run this, and verify the Python
# environment + test suite + figure generation work end-to-end without
# any cluster or WSI data. Exits non-zero on the first failure.
#
# Runtime: a few minutes on a modern laptop (step 3 is most of it).
#
# Usage:
#   bash tools/smoke.sh           # run everything
#   bash tools/smoke.sh --quick   # skip the figure tests (step 3)
# ------------------------------------------------------------------------
set -euo pipefail

quick=0
[[ "${1:-}" == "--quick" ]] && quick=1

cd "$(dirname "$0")/.."
echo "Repo: $(pwd)"

echo ""
echo "=== 1/3 Python + key imports ==="
python - <<'PY'
import sys, importlib
print(f"  Python      {sys.version.split()[0]}")
for mod in ("numpy", "scipy", "pandas", "matplotlib", "yaml", "sklearn",
            "statsmodels", "tifffile"):
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "n/a")
        print(f"  {mod:<12}{ver}")
    except ImportError as e:
        print(f"  {mod:<12}MISSING ({e})")
        sys.exit(1)
PY

echo ""
echo "=== 2/3 Offline test suite (step 2 / step 3 / step 5) ==="
python -m pytest -q \
    pipeline/step2_bone \
    pipeline/step3_cells \
    pipeline/step5_classification

if [[ "$quick" -eq 1 ]]; then
    echo ""
    echo "--quick: skipping the figure tests. Done."
    exit 0
fi

echo ""
echo "=== 3/3 Figure tests (synthetic fixtures, no data) ==="
# make_figures.py runs end to end on the labeled synthetic fixture in
# paper/figures/fixtures/ (never a paper figure), and the histology scripts on
# a synthetic slide. Outputs go to pytest's temporary folder and are
# discarded. Tests that compare with the published figures need the
# authors' canonical inputs and skip here.
python -m pytest -q \
    paper/figures/test_panel_data.py \
    paper/figures/test_plot_panels.py \
    paper/figures/test_histology_figures.py \
    paper/figures/test_make_figures.py

echo ""
echo "All 3 smoke steps passed."
