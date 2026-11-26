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
# 02_run_roi_mask_full.sh — Generate ROI masks for the FULL OsteoVision dataset
# =============================================================================
#
# Processes all 310 slides from the OsteoVision public archive.
# Safe to resubmit: skips slides whose output already exists.
#
# Per-slide work is delegated to tools/make_roi_mask.py (a thin argparse
# layer over pipeline/step1_roi/step1_utils.generate_roi_mask). This
# script is just the batch orchestration: discover slides, stage to local
# tmp for fast I/O, invoke the CLI, copy the mask back.
#
# Pre-refactor this script carried an ~80-line Python HEREDOC; probe
# 802457 (2026-04-22) confirmed the refactored generate_roi_mask works
# unchanged inside the osteovision-analysis:v1.5.1 container,
# so the HEREDOC was trimmed to a single `python3 tools/make_roi_mask.py
# --slide ... --annotation ... --output ... --spacing ...` call.
#
# Input:
#   /path/to/wsi/dataset/images/{SLIDE_ID}/{SLIDE_ID}.mrxs
#   /path/to/wsi/dataset/annotations/{SLIDE_ID}.xml
#
# Output:
#   /path/to/your/data/osteovision/step1/roi_masks/{SLIDE_ID}_roi_mask.tif
#
# Usage:
#   sbatch paper/cluster_jobs/step1/02_run_roi_mask_full.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --job-name=roi_mask_full
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"
#SBATCH --output=/home/%u/logs/slurm-%j-%x.out
#SBATCH --error=/home/%u/logs/slurm-%j-%x.err

set -euo pipefail

# Prevent user site-packages (~/.local/lib/python3.10) from shadowing
# container-provided packages and causing GLIBC mismatches.
export PYTHONNOUSERSITE=1

# ===================== CONFIG =====================
REPO_ROOT="/path/to/your/data/claude"
DATASET_ROOT="/path/to/wsi/dataset"
IMAGE_DIR="${DATASET_ROOT}/images"
ANNOT_DIR="${DATASET_ROOT}/annotations"
OUTPUT_DIR="/path/to/your/data/osteovision/step1/roi_masks"

# Output spacing in um/px. "auto" picks the closest entry from the
# STANDARD_SPACINGS_UM ladder (0.25/0.5/1/2/4/8/16/32/64) to the WSI's
# native level-0 spacing. Override with a numeric value for a coarser mask.
OUTPUT_SPACING="auto"
# ==================================================

echo "======================================================="
echo "  OsteoVision — ROI Mask Generation (full dataset)"
echo "  Script: 02_run_roi_mask_full.sh"
echo "======================================================="
echo "Dataset  : ${DATASET_ROOT}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}"

# Discover all slides (each slide is a directory in images/)
mapfile -t SLIDE_DIRS < <(find "${IMAGE_DIR}" -maxdepth 1 -mindepth 1 -type d | sort)
TOTAL=${#SLIDE_DIRS[@]}

echo "Found ${TOTAL} slide(s) to process."
echo ""

DONE=0
SKIPPED=0
FAILED=0

for SLIDE_PATH in "${SLIDE_DIRS[@]}"; do
    SLIDE_ID=$(basename "${SLIDE_PATH}")
    COUNT=$((DONE + SKIPPED + FAILED + 1))

    WSI_PATH="${SLIDE_PATH}/${SLIDE_ID}.mrxs"
    XML_PATH="${ANNOT_DIR}/${SLIDE_ID}.xml"
    OUTPUT_MASK="${OUTPUT_DIR}/${SLIDE_ID}_roi_mask.tif"

    # --- Skip if output already exists ---
    if [[ -f "${OUTPUT_MASK}" ]]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    echo "-------------------------------------------------------"
    echo "[${COUNT}/${TOTAL}] ${SLIDE_ID}"
    echo "-------------------------------------------------------"

    # Verify inputs
    if [[ ! -f "${WSI_PATH}" ]]; then
        echo "  ERROR: WSI not found at ${WSI_PATH}"
        FAILED=$((FAILED + 1))
        continue
    fi
    if [[ ! -f "${XML_PATH}" ]]; then
        echo "  ERROR: XML not found at ${XML_PATH}"
        FAILED=$((FAILED + 1))
        continue
    fi

    # Use local tmp for fast I/O
    LOCAL_DIR="/tmp/roi_${SLIDE_ID}_$$"
    mkdir -p "${LOCAL_DIR}/input" "${LOCAL_DIR}/output"

    cp "${WSI_PATH}" "${LOCAL_DIR}/input/"
    # Copy MRXS companion directory
    if [[ -d "${SLIDE_PATH}/${SLIDE_ID}" ]]; then
        cp -r "${SLIDE_PATH}/${SLIDE_ID}" "${LOCAL_DIR}/input/"
    fi
    cp "${XML_PATH}" "${LOCAL_DIR}/input/"

    PYRC=0
    python3 "${REPO_ROOT}/tools/make_roi_mask.py" \
        --slide "${LOCAL_DIR}/input/${SLIDE_ID}.mrxs" \
        --annotation "${LOCAL_DIR}/input/${SLIDE_ID}.xml" \
        --output "${LOCAL_DIR}/output/${SLIDE_ID}_roi_mask.tif" \
        --spacing "${OUTPUT_SPACING}" \
        || PYRC=$?

    if [[ ${PYRC} -ne 0 ]]; then
        echo "  ERROR: Python failed for ${SLIDE_ID} (exit code ${PYRC})"
        FAILED=$((FAILED + 1))
        rm -rf "${LOCAL_DIR}"
        continue
    fi

    # Copy result back
    RESULT_FILE="${LOCAL_DIR}/output/${SLIDE_ID}_roi_mask.tif"
    if [[ -f "${RESULT_FILE}" ]]; then
        cp "${RESULT_FILE}" "${OUTPUT_MASK}"
        echo "  Written: ${OUTPUT_MASK}"
        DONE=$((DONE + 1))
    else
        echo "  ERROR: Output file not found at ${RESULT_FILE}"
        FAILED=$((FAILED + 1))
    fi

    rm -rf "${LOCAL_DIR}"
done

echo ""
echo "======================================================="
echo "ROI mask generation complete."
echo "  Processed : ${DONE}"
echo "  Skipped   : ${SKIPPED}"
echo "  Failed    : ${FAILED}"
echo "  Total     : ${TOTAL}"
echo "  Finished  : $(date)"
echo ""
echo "Output masks are at:"
echo "  ${OUTPUT_DIR}/{slide_id}_roi_mask.tif"
echo "======================================================="
