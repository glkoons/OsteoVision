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
# 02_run_boneseg_full.sh — Bone segmentation for the FULL OsteoVision dataset
# =============================================================================
#
# Production boneseg using self-contained v4.1 Docker:
#   - Repos and model baked into the image (no runtime copy needed)
#   - Local I/O (/tmp/local/) for all file operations
#   - applynetwork_multiproc.py from pathology-fast-inference
#
# CRITICAL: Must run on Turing (sm_75) GPUs only. Ampere+ produces
# corrupted/pixelated output with PyTorch 1.2.
#
# Safe to resubmit: skips slides whose output already exists.
# Discovers slides from existing ROI masks, so it can run concurrently
# with step 1 — resubmit to pick up newly created ROI masks.
# With 310 slides at ~30-60 min each, expect to resubmit ~7-13 times
# (24h wall time per run, ~24-48 slides per run).
#
# Input:
#   WSI:  /path/to/wsi/dataset/images/{SLIDE_ID}/{SLIDE_ID}.mrxs
#   Mask: /path/to/your/data/osteovision/step1/roi_masks/{SLIDE_ID}_roi_mask.tif
#         (produced by 02_run_roi_mask_full.sh)
#
# Output:
#   /path/to/your/data/osteovision/step2/tissue_masks/{SLIDE_ID}_bone.tif
#
# Usage:
#   sbatch 02_run_boneseg_full.sh
#
# =============================================================================

#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=16G
#SBATCH --time=24:00:00
#SBATCH --job-name=bmseg_full
#SBATCH --output=/home/%u/logs/slurm-%j-%x.out
#SBATCH --error=/home/%u/logs/slurm-%j-%x.err
#SBATCH --exclude=<your_nodes>
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-boneseg:v4.1.1"

set -euo pipefail

# ===================== CONFIG =====================
DATASET_ROOT="/path/to/wsi/dataset"
IMAGE_DIR="${DATASET_ROOT}/images"
MASK_DIR="/path/to/your/data/osteovision/step1/roi_masks"
OUTPUT_DIR="/path/to/your/data/osteovision/step2/tissue_masks"

# Model baked into v4.1 Docker image
MODEL_PATH="/app/model/naturenet_level_1_128_dataset_2_best_model.net"
# ==================================================

# Suppress TensorFlow and skimage deprecation warnings (from base image).
# Partial — WARNING:tensorflow lines from Python's logging module still appear.
# For publication, Dockerfile adds a sitecustomize.py that silences the TF
# logger at import time. Rebuild v4.1 to pick that up.
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONWARNINGS="ignore::DeprecationWarning,ignore::UserWarning"

echo "======================================================="
echo "  OsteoVision — Bone Segmentation (full dataset)"
echo "  Script: 02_run_boneseg_full.sh"
echo "  Docker: osteovision-boneseg:v4.1.1"
echo "======================================================="
echo "Dataset  : ${DATASET_ROOT}"
echo "Masks    : ${MASK_DIR}"
echo "Output   : ${OUTPUT_DIR}"
echo "Model    : ${MODEL_PATH}"
echo "Node     : $(hostname)"
echo "GPU      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
                   2>/dev/null || echo 'nvidia-smi not available')"
echo "Started  : $(date)"
echo ""

# GPU-architecture check (Gerry's rule of 2026-11-11): Turing (7.5)
# and Pascal (6.x) are verified; newer than Turing writes corrupted masks without
# an error, so the job stops unless ALLOW_UNSUPPORTED_GPU=1; anything else warns.
GPU_BANNER=""
GPU_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ')"
if [[ -z "${GPU_CAPS}" ]]; then
    GPU_BANNER="CAUTION: could not read the GPU compute capability; check that the GPU is Turing or Pascal before using the masks."
else
    for cap in ${GPU_CAPS}; do
        if awk -v c="${cap}" 'BEGIN{exit !(c > 7.5)}'; then
            GPU_BANNER="WARNING: GPU newer than Turing (compute capability ${cap}): the model runs without an error but writes CORRUPTED bone masks."
            if [[ "${ALLOW_UNSUPPORTED_GPU:-0}" != "1" ]]; then
                echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
                echo "${GPU_BANNER}"
                echo "Step 2 stopped. Use a Turing or Pascal node, or the deposited masks."
                echo "Set ALLOW_UNSUPPORTED_GPU=1 to run anyway (do not use those masks)."
                echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
                exit 3
            fi
        elif ! awk -v c="${cap}" 'BEGIN{exit !(c == 7.5 || (c >= 6.0 && c < 6.3))}'; then
            GPU_BANNER="CAUTION: untested GPU architecture (compute capability ${cap}); compare a few masks with the deposited ones."
        fi
    done
fi
if [[ -n "${GPU_BANNER}" ]]; then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "${GPU_BANNER}"
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
else
    echo "GPU check: Turing or Pascal, verified architecture."
fi
echo ""

mkdir -p "${OUTPUT_DIR}"

# Discover slides from existing ROI masks (allows running while step 1 is still in progress)
mapfile -t ROI_MASKS < <(find "${MASK_DIR}" -maxdepth 1 -name "*_roi_mask.tif" | sort)
TOTAL=${#ROI_MASKS[@]}

echo "Found ${TOTAL} ROI mask(s) ready for bone segmentation."
echo ""

DONE=0
SKIPPED=0
FAILED=0

for ROI_MASK in "${ROI_MASKS[@]}"; do
    # Extract slide ID from mask filename: {SLIDE_ID}_roi_mask.tif
    MASK_BASENAME=$(basename "${ROI_MASK}")
    SLIDE_ID="${MASK_BASENAME%_roi_mask.tif}"
    COUNT=$((DONE + SKIPPED + FAILED + 1))

    SLIDE_DIR="${IMAGE_DIR}/${SLIDE_ID}"
    WSI_PATH="${SLIDE_DIR}/${SLIDE_ID}.mrxs"
    OUTPUT_PATH="${OUTPUT_DIR}/${SLIDE_ID}_bone.tif"

    # --- Skip if output already exists ---
    if [[ -f "${OUTPUT_PATH}" ]]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    echo "-------------------------------------------------------"
    echo "[${COUNT}/${TOTAL}] ${SLIDE_ID}  (done=${DONE} skip=${SKIPPED} fail=${FAILED})"
    echo "-------------------------------------------------------"

    # Verify WSI exists
    if [[ ! -f "${WSI_PATH}" ]]; then
        echo "  ERROR: WSI not found at ${WSI_PATH}"
        FAILED=$((FAILED + 1))
        continue
    fi

    echo "  WSI:  ${WSI_PATH}"
    echo "  Mask: ${ROI_MASK}"
    echo "  Out:  ${OUTPUT_PATH}"

    # --- Copy inputs to local storage ---
    LOCAL_DIR="/tmp/local"
    rm -rf "${LOCAL_DIR}"
    mkdir -p "${LOCAL_DIR}/input" "${LOCAL_DIR}/output"

    echo "  Copying to local storage..."
    cp "${WSI_PATH}" "${LOCAL_DIR}/input/"
    cp "${ROI_MASK}" "${LOCAL_DIR}/input/"

    # Copy MRXS companion directory
    if [[ -d "${SLIDE_DIR}/${SLIDE_ID}" ]]; then
        cp -r "${SLIDE_DIR}/${SLIDE_ID}" "${LOCAL_DIR}/input/"
    fi
    echo "  Copy done."

    LOCAL_WSI="${LOCAL_DIR}/input/${SLIDE_ID}.mrxs"
    LOCAL_MASK="${LOCAL_DIR}/input/${SLIDE_ID}_roi_mask.tif"
    LOCAL_OUTPUT="${LOCAL_DIR}/output/${SLIDE_ID}_bone.tif"
    WORK_DIR="/home/user/work"
    rm -rf "${WORK_DIR}"
    mkdir -p "${WORK_DIR}"

    # --- Run inference ---
    echo "  Starting inference..."
    INFER_START=$(date +%s)
    INFER_RC=0

    python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path="${MODEL_PATH}" \
        --input_wsi_path="${LOCAL_WSI}" \
        --mask_wsi_path="${LOCAL_MASK}" \
        --output_wsi_path="${LOCAL_OUTPUT}" \
        --work_directory="${WORK_DIR}" \
        --read_spacing=0.5 \
        --mask_spacing=3.88 \
        --write_spacing=0.5 \
        --gpu_count=1 \
        --tile_size 512 \
        --output_tile_size 512 \
        --batch_size 1 \
        --readers 2 \
        --writers 2 \
        --augment \
        --overwrite \
        --verbose \
    || INFER_RC=$?

    INFER_END=$(date +%s)
    INFER_MIN=$(( (INFER_END - INFER_START) / 60 ))

    if [[ ${INFER_RC} -eq 0 && -f "${LOCAL_OUTPUT}" ]]; then
        echo "  Inference complete (${INFER_MIN} min)."
        cp "${LOCAL_OUTPUT}" "${OUTPUT_PATH}"
        ls -lh "${OUTPUT_PATH}"

        # NOTE on postprocessing: previous versions of this script ran inline
        # bone-mask extraction + bone-area computation here. That code used
        # ASAP's writeBaseImagePartToLocation with list(tobytes()) which we
        # discovered (2026-04-09) silently writes empty tiles. The
        # bone-only-mask approach was abandoned in favour of the
        # get_bone_binary helper (see pipeline/step2_bone/step2_utils.py).
        # bone_area.csv is now computed separately by
        # paper/cluster_jobs/step2/04_compute_bone_area.sh, which reads the multi-class
        # tissue mask via ASAP's read API (which works correctly).

        DONE=$((DONE + 1))
    else
        echo "  FAILED (exit=${INFER_RC}, ${INFER_MIN} min)."
        FAILED=$((FAILED + 1))
    fi

    rm -rf "${LOCAL_DIR}" "${WORK_DIR}"
    echo ""
done

echo "======================================================="
echo "Bone segmentation complete."
echo "  Processed : ${DONE}"
echo "  Skipped   : ${SKIPPED}"
echo "  Failed    : ${FAILED}"
echo "  Total     : ${TOTAL}"
echo "  Finished  : $(date)"
echo ""
if [[ $((DONE + SKIPPED)) -lt ${TOTAL} ]]; then
    echo "  Not all slides finished — resubmit this script to continue."
fi
echo "  Resubmit to pick up any new ROI masks from step 1."
echo "  Completed bone masks will be skipped automatically."
echo ""
echo "Output masks are at:"
echo "  ${OUTPUT_DIR}/{slide_id}_bone.tif"
echo "======================================================="
if [[ -n "${GPU_BANNER}" ]]; then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "REMINDER: ${GPU_BANNER}"
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
fi
