#!/bin/bash
# ------------------------------------------------------------------------
# Generate a browsable API reference from every stepX_utils.py module's
# docstrings, using `pdoc`. Output lands in docs/api/ so it can be
# browsed locally or hosted via GitHub Pages.
#
# Usage:
#   bash tools/gen_api_docs.sh
# ------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v pdoc >/dev/null 2>&1; then
    echo "pdoc not installed. Install with:  pip install pdoc" >&2
    exit 1
fi

rm -rf docs/api/
mkdir -p docs/api/

# pdoc wants importable names; add each stepX dir to PYTHONPATH.
pp=""
for d in pipeline/step*; do
    pp="${pp}:${d}"
done
export PYTHONPATH="${pp#:}${PYTHONPATH:+:$PYTHONPATH}"

modules=()
for d in pipeline/step*/step*_utils.py; do
    modules+=("$(basename "${d%.py}")")
done
# Include step 3 hovernet eval and step 6 top-level.
[[ -f pipeline/step3_cells/step3_hovernet_eval.py ]] && modules+=("step3_hovernet_eval")

echo "Modules: ${modules[*]}"
pdoc --output-directory docs/api/ --html --force "${modules[@]}"
echo "Wrote docs/api/ (open docs/api/index.html)"
