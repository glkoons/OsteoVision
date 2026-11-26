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
# 01_run_roi_mask.sh — Generate ROI masks for new slides
# =============================================================================
#
# Thin SBATCH wrapper around tools/make_roi_mask.py
# (itself a thin CLI over pipeline/step1_roi/step1_utils.generate_roi_mask).
# Runs inside the osteovision-analysis:v1.5.1 container, which
# ships Python 3.10.12 + wholeslidedata 0.1.0 + shapely 2.0.6 and provides
# the ASAP-backed pyramidal TIFF writer.
#
# History: pre-2026-04-22, this script carried an ~80-line Python HEREDOC
# that replicated the filter/annotate/write logic inline. The refactor at
# commit a96b4b6 hoisted that logic into step1_utils.generate_roi_mask, and
# probe 802457 confirmed the refactored path works unchanged inside
# an older analysis (byte-identical output to the v1.4 smoke test). Since
# then this script is a short loop over test/new/*.mrxs.
#
# Usage:
#   sbatch examples/slurm/step1_roi_mask.sh
# =============================================================================

#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --job-name=roi_mask_new
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"
#SBATCH --output=/home/%u/logs/slurm-%j-%x.out
#SBATCH --error=/home/%u/logs/slurm-%j-%x.err

set -ex

# Prevent user site-packages (~/.local/lib/python3.10) from shadowing
# container-provided packages and causing GLIBC mismatches.
export PYTHONNOUSERSITE=1

# ===================== ADAPT THIS SECTION =====================
REPO_ROOT="/path/to/your/data/claude"
NEW_DIR="${REPO_ROOT}/test/new"

# Output spacing in um/px. "auto" (default) picks the closest entry from
# the STANDARD_SPACINGS_UM ladder (0.25/0.5/1/2/4/8/16/32/64) to the WSI's
# native level-0 spacing — for these slides (~0.24 um/px) that's 0.25.
# Override with a numeric value (e.g. "0.5") if you need a coarser mask.
OUTPUT_SPACING="auto"
# ==============================================================

echo "======================================================="
echo "  ROI Mask Generation (tools/make_roi_mask.py)"
echo "  Script: 01_run_roi_mask.sh"
echo "======================================================="
echo "Slide dir : ${NEW_DIR}"
echo "Spacing   : ${OUTPUT_SPACING}"
echo "Started   : $(date)"
echo ""

# Process each slide
for WSI_PATH in "${NEW_DIR}"/*.mrxs; do
    SLIDE_ID=$(basename "${WSI_PATH}" .mrxs)
    XML_PATH="${NEW_DIR}/${SLIDE_ID}.xml"
    OUTPUT_MASK="${NEW_DIR}/${SLIDE_ID}_roi_mask.tif"

    if [[ ! -f "${XML_PATH}" ]]; then
        echo "SKIP: No XML for ${SLIDE_ID}"
        continue
    fi

    # Remove old broken mask if it exists
    if [[ -f "${OUTPUT_MASK}" ]]; then
        echo "Removing old mask: ${OUTPUT_MASK}"
        rm -f "${OUTPUT_MASK}"
    fi

    echo ""
    echo "--- Processing ${SLIDE_ID} ---"

    # Use local tmp for fast I/O on the compute node, then copy result back
    # to the shared /path/to/your/cluster_data filesystem.
    LOCAL_DIR="/tmp/${SLIDE_ID}"
    mkdir -p "${LOCAL_DIR}/input" "${LOCAL_DIR}/output"

    cp "${WSI_PATH}" "${LOCAL_DIR}/input/"
    # MRXS companion directory (tile data) must live next to the .mrxs
    if [[ -d "${NEW_DIR}/${SLIDE_ID}" ]]; then
        cp -r "${NEW_DIR}/${SLIDE_ID}" "${LOCAL_DIR}/input/"
    fi
    cp "${XML_PATH}" "${LOCAL_DIR}/input/"

    python3 "${REPO_ROOT}/tools/make_roi_mask.py" \
        --slide "${LOCAL_DIR}/input/${SLIDE_ID}.mrxs" \
        --annotation "${LOCAL_DIR}/input/${SLIDE_ID}.xml" \
        --output "${LOCAL_DIR}/output/${SLIDE_ID}_roi_mask.tif" \
        --spacing "${OUTPUT_SPACING}"

    # Copy result back to the shared filesystem
    RESULT_FILE="${LOCAL_DIR}/output/${SLIDE_ID}_roi_mask.tif"
    if [[ -f "${RESULT_FILE}" ]]; then
        cp "${RESULT_FILE}" "${OUTPUT_MASK}"
        echo "  Written: ${OUTPUT_MASK}"
        ls -la "${OUTPUT_MASK}"
    else
        echo "  ERROR: Output file not found at ${RESULT_FILE}"
        ls -la "${LOCAL_DIR}/output/"
    fi

    rm -rf "${LOCAL_DIR}"
    echo ""
done

echo "======================================================="
echo "ROI mask generation complete."
echo "Finished: $(date)"
echo "======================================================="
