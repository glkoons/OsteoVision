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
# 06_run_step5_loo_logistic_perm.sh — logistic-regression LOO + permutation
# =============================================================================
#
# The manuscript quotes a logistic-regression-specific mean LOO AUC
# (0.8739) for the shipped classifier, but only has a permutation
# p-value from the random-forest run (`04_run_step5_loo_permutation.sh`
# → p=0.00498). This wrapper closes the gap: runs donor-level LOO-CV
# with the shipped model family (logistic, 4 features, standardize),
# plus a 200-iteration permutation null, so `pub/methods.md §8.5` can
# quote both the shipped-model LOO AUC and its own p-value rather than
# attributing RF's null distribution to the logistic model.
#
# Also writes pooled per-nucleus predictions (--save-predictions) so
# `paper/figures/fig3_classifier_roc.py` panel A renders from real
# logistic-LOO predictions instead of the current mock (AUC 0.977).
#
# Features (4): bone_surface_dist_um, area_px2, circularity,
# bbox_eccentricity — the shipped feature set.
#
# Usage:
#   sbatch paper/cluster_jobs/step5/06_run_step5_loo_logistic_perm.sh
#
# Output: /path/to/your/data/osteovision/step5/loo_cv_logistic/
#   loo_cv_per_fold.csv, loo_cv_summary.csv, permutation_auc.csv,
#   loo_cv_predictions.csv.
#
# Runtime: ~15 min LOO + ~30-45 min for 200 permutations on 15 folds.
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=step5_loo_log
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
OUTPUT_DIR="/path/to/your/data/osteovision/step5/loo_cv_logistic"
DONOR_CSV="/path/to/your/data/osteovision/donor_metadata.csv"  # slide_id -> donor_id (never derived from the slide name)

mkdir -p "${OUTPUT_DIR}"

echo "======================================================="
echo "  OsteoVision — Step 5 LOO + permutation (logistic, 4 features)"
echo "  Script: 06_run_step5_loo_logistic_perm.sh"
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
    --features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity \
    --model logistic \
    --standardize \
    --n-perm 200 \
    --save-predictions \
    --output-dir "${OUTPUT_DIR}"

echo "Finished: $(date)"
ls -lh "${OUTPUT_DIR}/"
