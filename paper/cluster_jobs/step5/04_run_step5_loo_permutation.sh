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
# 04_run_step5_loo_permutation.sh — full LOO-CV + permutation test
# =============================================================================
#
# Production pipeline's run_training does a single train/test split. The
# manuscript needs the 15-donor LOO-CV mean AUC, std, and a
# permutation-test p-value. This job fills the gap.
#
# Runs `paper/analyses/step6_loo_cv.py` with:
#   --model rf        (best performer in wave-2 exploration: 0.8825 mean)
#   --standardize (no-op for RF, harmless)
#   --n-perm 200      (200 × 15-fold LOO = 3000 fits; ~90-120 min total)
#
# Output dir: /path/to/your/data/osteovision/step5/loo_cv/
#   loo_cv_per_fold.csv  — 15 rows: held_out_donor, auc, balanced_acc
#   permutation_auc.csv  — 200 rows: permuted_auc
#   loo_cv_summary.csv   — 1 row: mean_auc, std_auc, permutation_p
#
# Usage:
#   sbatch paper/cluster_jobs/step5/04_run_step5_loo_permutation.sh
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=step5_loo
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
# Exclusion list: public slide IDs, matched through the internal
# mapping because production files carry internal names.
EXCLUDED_SLIDES="${REPO_ROOT}/pipeline/excluded_slides.csv"
SLIDE_ID_MAPPING_CSV="${REPO_ROOT}/pub/data/private_name_mapping.csv"
LABELED="/path/to/your/data/osteovision/step5/training/labeled_nuclei_filtered.csv"
OUTPUT_DIR="/path/to/your/data/osteovision/step5/loo_cv"
DONOR_CSV="/path/to/your/data/osteovision/donor_metadata.csv"  # slide_id -> donor_id (never derived from the slide name)

mkdir -p "${OUTPUT_DIR}"

echo "======================================================="
echo "  OsteoVision — Step 5 LOO-CV + permutation test"
echo "  Script: 04_run_step5_loo_permutation.sh"
echo "======================================================="
echo "Started: $(date)"

cd "${REPO_ROOT}"
python3 paper/analyses/step6_loo_cv.py \
    --labeled-csv "${LABELED}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --slide-id-mapping-csv "${SLIDE_ID_MAPPING_CSV}" \
    --donor-csv "${DONOR_CSV}" \
    --model rf \
    --n-perm 200 \
    --output-dir "${OUTPUT_DIR}"

echo "Finished: $(date)"
ls -lh "${OUTPUT_DIR}/"
