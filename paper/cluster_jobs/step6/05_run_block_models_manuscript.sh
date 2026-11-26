#!/bin/bash
# =============================================================================
# ADAPT TO YOUR CLUSTER
# =============================================================================
# This SLURM template was written for the compute cluster on which the
# OsteoVision cohort was processed. Its resource requests (--mem, --time,
# --gres), node selection, container image location and data mounts are
# specific to that cluster; site-specific values appear as placeholders
# (<your_nodes>, <your_registry>, /path/to/your/data/, /path/to/wsi/dataset).
#
# Before running on your cluster:
#   1. Replace the node include / exclude lines with nodes that have a
#      suitable GPU (bone segmentation needs a Turing, sm_75, or older GPU;
#      the other steps run on any GPU or on CPU).
#   2. Point --container-image= at the public image for this step (README.md).
#   3. Replace /path/to/your/data/ and /path/to/wsi/dataset with your paths.
#   4. Adjust --mem / --time / --cpus-per-task for your nodes.
#
# Without a SLURM cluster, use the Jupyter notebooks under pipeline/ instead:
# they run inside the same containers on a single machine.
# =============================================================================
# =============================================================================
# 05_run_block_models_manuscript.sh — manuscript outputs under model B
# =============================================================================
# 1. Figures 4 and 5 with the headline GEE (default path, unchanged code),
#    checked byte for byte against the published panel CSVs.
# 2. Figures 4 and 5 with --gee-model B.
# 3. Table 3, Table 4 and MANUSCRIPT_NUMBERS_B.md under model B.
# 4. Pixel comparison of the current and model B renders.
# Writes only into a new folder; never overwrites.
#
# Usage:  sbatch 05_run_block_models_manuscript.sh <repo_checkout_root>
# =============================================================================

#SBATCH --qos=idle
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --job-name=step6_block_models_ms
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg

REPO="${1:?usage: sbatch 05_run_block_models_manuscript.sh <repo_checkout_root>}"
IN="/path/to/your/data/osteovision/p3_rerun_310/inputs"
OUT="/path/to/your/data/osteovision/p3_rerun_310/block_models_2026-11-18/manuscript_outputs"
PUB="/path/to/your/data/dataset/public_310/figure_data"

if [[ -e "${OUT}" && -n "$(ls -A "${OUT}")" ]]; then echo "ERROR: ${OUT} is not empty; not overwriting"; exit 1; fi
mkdir -p "${OUT}"
echo "Node: $(hostname)  Started: $(date)  Repo: ${REPO}  HEAD: $(git -c safe.directory="${REPO}" -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo n/a)"
pip install --quiet statsmodels scikit-learn 2>&1 | tail -3

COMMON=(--donor-csv "${IN}/C/donor_metadata_310.csv" --counts-csv "${IN}/A/cell_counts_compiled_310.csv"
        --predicted-counts "${IN}/D/predicted_cell_counts_310.csv" --tag 310 --panels Fig4A,Fig4B,Fig5A,Fig5B)

echo "=== [1] headline (default) Figures 4 and 5"
python3 "${REPO}/paper/figures/make_figures.py" --out-dir "${OUT}/figures_current" "${COMMON[@]}"
echo "=== [2] model B Figures 4 and 5"
python3 "${REPO}/paper/figures/make_figures.py" --out-dir "${OUT}/figures_modelB" "${COMMON[@]}" --gee-model B
echo "=== [3] tables and numbers"
python3 "${REPO}/pipeline/step6_statistics/step6_block_models_manuscript.py" \
    --counts-csv "${IN}/A/cell_counts_compiled_310.csv" --pred-csv "${IN}/D/predicted_cell_counts_310.csv" \
    --out-dir "${OUT}"

echo "=== [4] checks"
python3 - "${OUT}" "${PUB}" <<'PY'
import hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
out, pub = Path(sys.argv[1]), Path(sys.argv[2])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
lines = ["# Figure check: current versus model B", ""]
lines.append("## Headline run reproduces the published panel CSVs")
for f in sorted((out / "figures_current/panel_data").glob("*.csv")):
    pf = pub / f.name
    lines.append(f"- {f.name}: {'identical to the deposit copy' if pf.exists() and sha(pf) == sha(f) else 'DIFFERS from the deposit copy'}")
lines += ["", "## Panel CSVs, current versus model B"]
for f in sorted((out / "figures_current/panel_data").glob("*.csv")):
    g = out / "figures_modelB/panel_data" / f.name
    lines.append(f"- {f.name}: {'identical' if sha(f) == sha(g) else 'values differ'}")
    if sha(f) != sha(g):
        a, b = f.read_text().splitlines(), g.read_text().splitlines()
        for x, y in zip(a, b):
            if x != y:
                lines.append(f"    - current `{x}`  ->  B `{y}`")
lines += ["", "## Rendered PNGs, current versus model B (pixel comparison)"]
for sub in ("panels", "figures"):
    for f in sorted((out / "figures_current" / sub).glob("*.png")):
        g = out / "figures_modelB" / sub / f.name
        if not g.exists():
            lines.append(f"- {sub}/{f.name}: missing in model B run"); continue
        A, B = np.asarray(Image.open(f).convert("RGB")), np.asarray(Image.open(g).convert("RGB"))
        if A.shape != B.shape:
            lines.append(f"- {sub}/{f.name}: SIZE differs {A.shape} vs {B.shape}"); continue
        d = np.any(A != B, axis=2)
        if not d.any():
            lines.append(f"- {sub}/{f.name}: pixel-identical ({A.shape[1]}x{A.shape[0]})"); continue
        ys, xs = np.nonzero(d)
        lines.append(f"- {sub}/{f.name}: same size {A.shape[1]}x{A.shape[0]}; {d.sum()} pixels differ "
                     f"({100 * d.mean():.3f}%), inside box x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")
for run in ("figures_current", "figures_modelB"):
    v = json.loads((out / run / "panel_data/VALUES.json").read_text())
    lines += ["", f"## {run}: Figure 4 annotations and Figure 5 model"]
    for k in ("Fig4A", "Fig4B"):
        a = v["panels"].get(k, {}).get("annotation") or {}
        lines.append(f"- {k}: {a.get('label')}  (p = {a.get('p')}; formula: {a.get('formula')})")
    lines.append(f"- Fig5A model: {v['panels'].get('Fig5A', {}).get('model')}")
(out / "FIGURE_CHECK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY
echo "Finished: $(date)"
