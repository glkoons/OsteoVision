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
# 04_run_hovernet_full.sh — HoVerNet nuclear detection for FULL OsteoVision dataset
# =============================================================================
#
# Runs the ORIGINAL public HoVer-Net (Graham et al. 2019) on all 310 slides.
# Uses chunk_shape=5000 (validated on the slides of one donor).
#
# Safe to resubmit: skips slides whose JSON output already exists.
# Discovers slides from existing ROI masks, so it can run concurrently
# with step 1 — resubmit to pick up newly created ROI masks.
# With 310 slides at ~25-30 min each, expect to resubmit ~6-10 times
# (24h wall time per run, ~30-50 slides per run).
#
# Input:
#   WSI:  /path/to/wsi/dataset/images/{SLIDE_ID}/{SLIDE_ID}.mrxs
#   Mask: /path/to/your/data/osteovision/step1/roi_masks/{SLIDE_ID}_roi_mask.tif
#         (produced by 02_run_roi_mask_full.sh)
#
# Output:
#   /path/to/your/data/osteovision/step3/hovernet/{SLIDE_ID}/json/{SLIDE_ID}.json
#   /path/to/your/data/osteovision/step3/hovernet/{SLIDE_ID}/thumb/{SLIDE_ID}.png
#   /path/to/your/data/osteovision/step3/hovernet/{SLIDE_ID}/mask/{SLIDE_ID}.png
#
# Output JSON format (standard original HoVer-Net):
#   {"mag": ..., "nuc": {"1": {"centroid": [x, y], "type": 1, "contour": [...], ...}, ...}}
#   Centroids are [x, y] (col, row) in WSI level-0 pixel space.
#
# Step 3 config for downstream evaluation:
#   hovernet_json_root: /path/to/your/data/osteovision/step3/hovernet
#   hovernet_json_suffix: .json
#   hovernet_mpp: "wsi"
#   hovernet_flip_xy: false
#   hovernet_add_roi_offset: false
#
# Usage:
#   sbatch 04_run_hovernet_full.sh
#
# =============================================================================

#SBATCH --job-name=hovernet_full
#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-celldetect:v1.2"
#SBATCH --exclude=<your_nodes>
#SBATCH --output=/home/%u/logs/slurm-%j-%x.out
#SBATCH --error=/home/%u/logs/slurm-%j-%x.err

set -euo pipefail

# Prevent user site-packages from overriding container packages
export PYTHONNOUSERSITE=1

# ===================== CONFIG =====================
DATASET_ROOT="/path/to/wsi/dataset"
IMAGE_DIR="${DATASET_ROOT}/images"
MASK_DIR="/path/to/your/data/osteovision/step1/roi_masks"
OUTPUT_DIR="/path/to/your/data/osteovision/step3/hovernet"
# Structured per-slide timing log — used to compare original HoVerNet vs
# the optimized/trained method later. Each row: slide_id, gpu, copy_sec,
# infer_sec, copyback_sec, total_sec, n_nuclei, json_mb, status
TIMING_CSV="/path/to/your/data/osteovision/step3/timing_original_hovernet.csv"
# ==================================================

echo "======================================================="
echo "  OsteoVision — HoVer-Net (full dataset)"
echo "  Script: 04_run_hovernet_full.sh (chunk_shape=5000)"
echo "======================================================="
echo "Dataset  : ${DATASET_ROOT}"
echo "Masks    : ${MASK_DIR}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "GPU      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
                   2>/dev/null || echo 'nvidia-smi not available')"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}"

# Initialize timing CSV (header only, no overwrite)
if [[ ! -f "${TIMING_CSV}" ]]; then
    echo "slide_id,gpu,node,copy_sec,infer_sec,copyback_sec,total_sec,n_nuclei,json_mb,status,timestamp" > "${TIMING_CSV}"
fi

# Capture GPU name once per job (all slides in this job use the same GPU)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ',' ' ' || echo 'unknown')
NODE_NAME=$(hostname)

# Install tifffile for mask TIFF->PNG conversion (needed once per job)
pip install --quiet tifffile imagecodecs 2>/dev/null

# Discover slides from existing ROI masks (allows running while step 1 is still in progress).
# Shuffle the list so concurrent jobs immediately diverge instead of all colliding on the
# alphabetically-first un-done slide. The mkdir lock below is the correctness mechanism;
# shuffling is the parallelism mechanism.
mapfile -t ROI_MASKS < <(find "${MASK_DIR}" -maxdepth 1 -name "*_roi_mask.tif" | shuf)
TOTAL=${#ROI_MASKS[@]}

echo "Found ${TOTAL} ROI mask(s) ready for HoVer-Net (iteration order shuffled)."
echo ""

DONE=0
SKIPPED=0
FAILED=0

for ROI_MASK in "${ROI_MASKS[@]}"; do
    # Extract slide ID from mask filename: {SLIDE_ID}_roi_mask.tif
    MASK_BASENAME=$(basename "${ROI_MASK}")
    SLIDE_ID="${MASK_BASENAME%_roi_mask.tif}"
    COUNT=$((DONE + SKIPPED + FAILED + 1))

    WSI_PATH="${IMAGE_DIR}/${SLIDE_ID}/${SLIDE_ID}.mrxs"
    JSON_OUTPUT="${OUTPUT_DIR}/${SLIDE_ID}/json/${SLIDE_ID}.json"

    # --- Skip if JSON output already exists ---
    if [[ -f "${JSON_OUTPUT}" ]]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # --- Skip if another job is already working on this slide ---
    # Uses mkdir as an atomic lock (fails if dir already exists).
    # Lock is removed on completion or failure; stale locks from killed
    # jobs are cleared by the 3-hour timeout below.
    # Ensure parent dir exists first (mkdir -p is idempotent).
    mkdir -p "${OUTPUT_DIR}/${SLIDE_ID}"
    LOCK_DIR="${OUTPUT_DIR}/${SLIDE_ID}/.lock"
    if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
        # Lock exists — check if it's stale (older than 3 hours)
        if [[ -d "${LOCK_DIR}" ]]; then
            LOCK_AGE=$(( $(date +%s) - $(stat -c %Y "${LOCK_DIR}" 2>/dev/null || echo 0) ))
            if [[ ${LOCK_AGE} -gt 10800 ]]; then
                echo "  Stale lock for ${SLIDE_ID} (${LOCK_AGE}s old) — removing"
                rm -rf "${LOCK_DIR}" 2>/dev/null || true
                mkdir "${LOCK_DIR}" 2>/dev/null || { SKIPPED=$((SKIPPED + 1)); continue; }
            else
                SKIPPED=$((SKIPPED + 1))
                continue
            fi
        fi
    fi

    # Stamp the lock with our job ID + node so a stuck slide can be traced back
    # to the owning job. Best-effort, never fail the run on stamp errors.
    echo "job=${SLURM_JOB_ID:-unknown} node=${NODE_NAME} pid=$$ start=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        > "${LOCK_DIR}/owner" 2>/dev/null || true

    # Re-check JSON existence AFTER acquiring lock — closes the race where
    # another job finished this slide and released its lock between our
    # initial JSON check and our mkdir.
    if [[ -f "${JSON_OUTPUT}" ]]; then
        rmdir "${LOCK_DIR}" 2>/dev/null || rm -rf "${LOCK_DIR}" 2>/dev/null || true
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

    # --- Prepare local I/O ---
    LOCAL_DIR="/tmp/hovernet_${SLIDE_ID}_$$"
    rm -rf "${LOCAL_DIR}"
    mkdir -p "${LOCAL_DIR}/input/wsi" "${LOCAL_DIR}/input/mask" \
             "${LOCAL_DIR}/output" "${LOCAL_DIR}/cache"

    SLIDE_DIR="${IMAGE_DIR}/${SLIDE_ID}"

    SLIDE_START=$(date +%s)

    echo "  Copying WSI to local storage..."
    COPY_START=$(date +%s)
    cp "${WSI_PATH}" "${LOCAL_DIR}/input/wsi/"

    # Copy MRXS companion directory
    if [[ -d "${SLIDE_DIR}/${SLIDE_ID}" ]]; then
        cp -r "${SLIDE_DIR}/${SLIDE_ID}" "${LOCAL_DIR}/input/wsi/"
    fi

    # --- Convert ROI mask TIFF -> PNG for HoVer-Net ---
    python -c "
import tifffile, numpy as np, cv2, sys
mask_path, out_path = sys.argv[1], sys.argv[2]
tif = tifffile.TiffFile(mask_path)
level0 = tif.pages[0].shape
target_ds = 32
best_page, best_diff = 0, float('inf')
for i, page in enumerate(tif.pages):
    ds = level0[0] / page.shape[0]
    diff = abs(ds - target_ds)
    if diff < best_diff:
        best_diff, best_page = diff, i
img = tif.pages[best_page].asarray()
ds_actual = level0[0] / img.shape[0]
img = (img > 0).astype(np.uint8) * 255
cv2.imwrite(out_path, img)
print(f'Mask: page {best_page}/{len(tif.pages)}, {img.shape[1]}x{img.shape[0]} px, ds={ds_actual:.1f}x')
" "${ROI_MASK}" "${LOCAL_DIR}/input/mask/${SLIDE_ID}.png"
    MASK_ARGS="--input_mask_dir=${LOCAL_DIR}/input/mask"
    echo "  ROI mask converted: ${SLIDE_ID}.png"

    COPY_END=$(date +%s)
    COPY_SEC=$((COPY_END - COPY_START))
    echo "  Copy done (${COPY_SEC}s)."

    # --- Run HoVer-Net inference ---
    echo "  Running HoVer-Net inference (GPU)..."
    INFER_START=$(date +%s)
    INFER_RC=0

    cd /opt/hover_net
    python run_infer.py \
        --gpu='0' \
        --nr_types=6 \
        --type_info_path=/opt/hover_net/type_info.json \
        --batch_size=32 \
        --model_mode=fast \
        --model_path=/opt/hover_net/pretrained/hovernet_fast_pannuke_type_tf2pytorch.tar \
        --nr_inference_workers=2 \
        --nr_post_proc_workers=2 \
        wsi \
        --input_dir="${LOCAL_DIR}/input/wsi" \
        --output_dir="${LOCAL_DIR}/output" \
        --cache_path="${LOCAL_DIR}/cache" \
        --proc_mag=20 \
        --chunk_shape=5000 \
        --tile_shape=2048 \
        --save_thumb \
        --save_mask \
        ${MASK_ARGS} \
    || INFER_RC=$?

    INFER_END=$(date +%s)
    INFER_SEC=$((INFER_END - INFER_START))
    INFER_MIN=$(( INFER_SEC / 60 ))

    if [[ ${INFER_RC} -ne 0 ]]; then
        echo "  ERROR: HoVer-Net failed for ${SLIDE_ID} (exit=${INFER_RC}, ${INFER_MIN} min)"
        SLIDE_END=$(date +%s)
        TOTAL_SEC=$((SLIDE_END - SLIDE_START))
        TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        echo "${SLIDE_ID},${GPU_NAME},${NODE_NAME},${COPY_SEC},${INFER_SEC},0,${TOTAL_SEC},0,0,FAIL_INFER,${TIMESTAMP}" >> "${TIMING_CSV}"
        FAILED=$((FAILED + 1))
        rm -rf "${LOCAL_DIR}"
        rm -rf "${LOCK_DIR}" 2>/dev/null || true
        continue
    fi

    echo "  Inference complete (${INFER_MIN} min)."

    # --- Copy results back ---
    COPYBACK_START=$(date +%s)
    FINAL_OUTPUT="${OUTPUT_DIR}/${SLIDE_ID}"
    mkdir -p "${FINAL_OUTPUT}"

    for SUBDIR in json thumb mask; do
        if [[ -d "${LOCAL_DIR}/output/${SUBDIR}" ]]; then
            mkdir -p "${FINAL_OUTPUT}/${SUBDIR}"
            cp "${LOCAL_DIR}/output/${SUBDIR}/"* "${FINAL_OUTPUT}/${SUBDIR}/" 2>/dev/null || true
        fi
    done
    COPYBACK_END=$(date +%s)
    COPYBACK_SEC=$((COPYBACK_END - COPYBACK_START))

    SLIDE_END=$(date +%s)
    TOTAL_SEC=$((SLIDE_END - SLIDE_START))
    TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    # Verify JSON was produced and capture nucleus count + file size
    JSON_FILE="${FINAL_OUTPUT}/json/${SLIDE_ID}.json"
    if [[ -f "${JSON_FILE}" ]]; then
        echo "  Output: ${JSON_FILE}"
        ls -lh "${JSON_FILE}"
        JSON_MB=$(du -m "${JSON_FILE}" | cut -f1)
        # Quick nucleus count via python (cheap — just len(data['nuc']))
        N_NUCLEI=$(python -c "
import json
try:
    with open('${JSON_FILE}') as f:
        d = json.load(f)
    print(len(d.get('nuc', {})))
except:
    print(0)
" 2>/dev/null || echo 0)
        echo "${SLIDE_ID},${GPU_NAME},${NODE_NAME},${COPY_SEC},${INFER_SEC},${COPYBACK_SEC},${TOTAL_SEC},${N_NUCLEI},${JSON_MB},OK,${TIMESTAMP}" >> "${TIMING_CSV}"
        echo "  Timing: copy=${COPY_SEC}s, infer=${INFER_SEC}s, copyback=${COPYBACK_SEC}s, total=${TOTAL_SEC}s, nuclei=${N_NUCLEI}"
        DONE=$((DONE + 1))
    else
        echo "  ERROR: JSON output not found after inference"
        echo "${SLIDE_ID},${GPU_NAME},${NODE_NAME},${COPY_SEC},${INFER_SEC},${COPYBACK_SEC},${TOTAL_SEC},0,0,FAIL_NO_JSON,${TIMESTAMP}" >> "${TIMING_CSV}"
        FAILED=$((FAILED + 1))
    fi

    rm -rf "${LOCAL_DIR}"
    rmdir "${LOCK_DIR}" 2>/dev/null || true
    echo "  Done: ${SLIDE_ID}"
    echo ""
done

rm -rf "/tmp/hovernet_"*"_$$" 2>/dev/null || true

echo "======================================================="
echo "HoVer-Net inference complete."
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
echo "  Completed slides will be skipped automatically."
echo ""
echo "Output JSON files are at:"
echo "  ${OUTPUT_DIR}/{slide_id}/json/{slide_id}.json"
echo "======================================================="
