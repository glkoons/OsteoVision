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
# 04_run_step6_block_models.sh — headline GEE vs block-term alternatives
# =============================================================================
# Refits the Step 6 headline NB GEE (sex + age + C(block_id)) and two
# alternatives (A: no block term; B: nested block-within-donor working
# correlation) on ground-truth and classifier counts. step6_gee.py is not
# modified. Same container as 03_run_step6_gee.sh; idle QoS.
#
# Usage:  sbatch 04_run_step6_block_models.sh <repo_checkout_root>
# =============================================================================

#SBATCH --qos=idle
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=step6_block_models
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="${1:?usage: sbatch 04_run_step6_block_models.sh <repo_checkout_root>}"
BASE="/path/to/your/data/osteovision/p3_rerun_310"
OUT="${BASE}/block_models_2026-11-18"

echo "Node: $(hostname)   Started: $(date)   Repo: ${REPO_ROOT}"
pip install --quiet statsmodels 2>&1 | tail -3

python3 "${REPO_ROOT}/pipeline/step6_statistics/step6_gee_block_models.py" \
    --counts-csv    "${BASE}/inputs/A/cell_counts_compiled_310.csv" \
    --pred-csv      "${BASE}/inputs/D/predicted_cell_counts_310.csv" \
    --reference-csv "${BASE}/gee/results_gee_310.csv" \
    --output-dir    "${OUT}" 2>&1 | tee "${OUT}.stdout.tmp"
mv "${OUT}.stdout.tmp" "${OUT}/run_stdout.txt"
echo "Finished: $(date)"
