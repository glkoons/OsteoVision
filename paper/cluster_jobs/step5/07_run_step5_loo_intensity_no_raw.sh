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
# 07_run_step5_loo_intensity_no_raw.sh — intensity LOO sanity check
# =============================================================================
#
# Context: 05_run_step5_loo_intensity.sh (job 800114, 2026-04-16) gave
# LOO mean AUC **0.9786 ± 0.0074** on 10 features, a +0.096 lift over
# the 4-feature RF baseline (0.8825) and a 10× reduction in per-donor
# variance. That magnitude is either:
#   (a) a real lift from H&E staining as a primary pathologist cue, OR
#   (b) a subtle label leak via the raw patch_mean_intensity feature,
#       which could encode slide-level staining/compression artefacts
#       that cluster with donor identity.
#
# This sanity check drops `patch_mean_intensity` — the rawest, most
# leak-prone feature — and keeps only the Ruifrok-Johnston unmixed
# H/E summary statistics. Decision rule:
#   • AUC stays ≥ 0.97   → signal is in the unmixed H/E space
#                          (biological interpretation holds;
#                           proceed to retrain the shipped classifier
#                           with intensity features).
#   • AUC collapses to
#     ~0.88              → raw mean was carrying leakage; revert to
#                          the shipped 4-feature model and log in
#                          pub/alternatives.md.
#
# Features (9 — 4 shipped + 5 unmixed H&E, raw patch_mean_intensity dropped):
#   bone_surface_dist_um, area_px2, circularity, bbox_eccentricity,
#   H_mean, H_std, E_mean, E_std, HE_ratio
#
# Usage:
#   sbatch paper/cluster_jobs/step5/07_run_step5_loo_intensity_no_raw.sh
#
# Output: /path/to/your/data/osteovision/step5/loo_cv_intensity_no_raw/
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=step5_loo_norw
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
LABELED="/path/to/your/data/osteovision/step5/training/labeled_with_intensity.csv"
OUTPUT_DIR="/path/to/your/data/osteovision/step5/loo_cv_intensity_no_raw"
DONOR_CSV="/path/to/your/data/osteovision/donor_metadata.csv"  # slide_id -> donor_id (never derived from the slide name)

mkdir -p "${OUTPUT_DIR}"

echo "======================================================="
echo "  OsteoVision — Step 5 LOO sanity check (9 features, no raw mean)"
echo "  Script: 07_run_step5_loo_intensity_no_raw.sh"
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
    --standardize \
    --skip-permutation \
    --save-predictions \
    --model rf \
    --output-dir "${OUTPUT_DIR}"

echo "Finished: $(date)"
ls -lh "${OUTPUT_DIR}/"
