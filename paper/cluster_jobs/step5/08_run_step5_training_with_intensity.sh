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
# 08_run_step5_training_with_intensity.sh — retrain shipped classifier with intensity
# =============================================================================
#
# The sanity check (job 800166, 2026-04-16) confirmed the +0.096 AUC lift
# from adding intensity features is biological (Ruifrok-Johnston unmixed
# H/E summary statistics), NOT leakage via raw patch_mean_intensity:
# dropping the rawest feature held AUC at 0.9787 (≈ identical to the
# 10-feature 0.9786).
#
# This retrains the shipped single-split classifier on 9 features:
#   - bone_surface_dist_um
#   - area_px2, circularity, bbox_eccentricity   (shipped morphology set)
#   - H_mean, H_std, E_mean, E_std, HE_ratio     (unmixed H&E intensity)
#   - raw patch_mean_intensity DROPPED (leak-prone per sanity check)
#
# Reads `labeled_with_intensity.csv` (produced by paper/analyses/step6_add_intensity.py,
# fixed in session A today) rather than rebuilding, so the intensity
# columns survive the retrain.
#
# Outputs in /path/to/your/data/osteovision/step5/training_intensity/:
#   classifier_metrics.csv       (single-split AUC / bal-acc / κ / boundary)
#   classifier_coefficients.csv  (feature, coef — for fig3 panel D)
#   classifier_model.pkl         (fitted Pipeline, pickle)
#   roc_curve.png, confusion_matrix.png, feature_importance.png,
#   calibration_curve.png
#
# Usage:
#   sbatch paper/cluster_jobs/step5/08_run_step5_training_with_intensity.sh
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=step5_train_int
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
OUTPUT_DIR="/path/to/your/data/osteovision/step5/training_intensity_310"

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

echo "======================================================="
echo "  OsteoVision — Step 5 retrain (9 features, intensity + morphology)"
echo "  Script: 08_run_step5_training_with_intensity.sh"
echo "======================================================="
echo "Started: $(date)"
echo "Input  : ${LABELED}"
echo "Output : ${OUTPUT_DIR}"

cd "${REPO_ROOT}"
python3 paper/analyses/step6_train_with_features.py \
    --labeled-csv "${LABELED}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --slide-id-mapping-csv "${SLIDE_ID_MAPPING_CSV}" \
    --features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio \
    --output-dir "${OUTPUT_DIR}"

echo "Finished: $(date)"
ls -lh "${OUTPUT_DIR}/"
