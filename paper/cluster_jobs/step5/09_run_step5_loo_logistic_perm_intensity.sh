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
# 09_run_step5_loo_logistic_perm_intensity.sh — logistic LOO + perm, 9 features
# =============================================================================
#
# Donor-level LOO-CV + 200-iteration permutation test for the retrain
# logistic classifier (9 features: 4 shipped + 5 unmixed H&E intensity).
#
# Rationale: 06_run_step5_loo_logistic_perm.sh (job 800113, 2026-04-16)
# produced p = 0.00498 for the 4-feature logistic on labeled_nuclei_
# filtered.csv. The intensity retrain (08_*) will ship a 9-feature
# logistic, so the manuscript needs a matching permutation p-value from
# the same model family on the retrain feature set before we promote
# the retrained classifier to the paper.
#
# Decision rule: if permutation p ≤ 0.005 (matching the 4-feature null),
# retrain is validated for publication. If p drifts upward, surface it
# in pub/alternatives.md before swapping.
#
# Also writes pooled per-nucleus predictions (--save-predictions) for
# the final fig3 panel A re-render at paper-ready time.
#
# Usage:
#   sbatch paper/cluster_jobs/step5/09_run_step5_loo_logistic_perm_intensity.sh
#
# Output: /path/to/your/data/osteovision/step5/loo_cv_logistic_intensity/
#   loo_cv_per_fold.csv, loo_cv_summary.csv, permutation_auc.csv,
#   loo_cv_predictions.csv.
#
# Runtime: ~20 min LOO + ~45-60 min for 200 permutations on 15 folds
# (slightly slower than 4-feature run due to wider feature matrix).
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=step5_loo_log_int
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
LABELED="/path/to/your/data/osteovision/p3_rerun_310/inputs/labeled_with_intensity_310.csv"  # 310-slide table
OUTPUT_DIR="/path/to/your/data/osteovision/step5/loo_cv_logistic_intensity_310"
DONOR_CSV="/path/to/your/data/osteovision/p3_rerun_310/inputs/C/donor_metadata_310.csv"  # slide_id -> donor_id (never derived from the slide name)

mkdir -p "${OUTPUT_DIR}"

echo "======================================================="
echo "  OsteoVision — Step 5 LOO + permutation (logistic, 9 features)"
echo "  Script: 09_run_step5_loo_logistic_perm_intensity.sh"
echo "======================================================="
echo "Started: $(date)"
echo "Input  : ${LABELED}"
echo "Output : ${OUTPUT_DIR}"

cd "${REPO_ROOT}"
python3 paper/analyses/step6_loo_cv.py \
    --labeled-csv "${LABELED}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --slide-id-mapping-csv "${SLIDE_ID_MAPPING_CSV}" \
    --donor-csv "${DONOR_CSV}" \
    --features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio \
    --model logistic \
    --standardize \
    --n-perm 200 \
    --save-predictions \
    --output-dir "${OUTPUT_DIR}"

echo "Finished: $(date)"
ls -lh "${OUTPUT_DIR}/"
