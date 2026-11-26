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
# 06_run_hovernet_backfill_timing.sh — Re-run slides missing timing CSV entries
# =============================================================================
#
# After 04_/05_ were updated to log per-slide timing to a structured CSV
# (timing_original_hovernet.csv), some slides processed before that change
# have JSONs on disk but no timing entry. This script re-runs ONLY those
# slides so the timing dataset is complete for the publication comparison
# (original HoVer-Net vs. trained replacement).
#
# How it works:
#   1. Scan step3/hovernet/ for all existing JSONs
#   2. For each slide, check if it appears in the timing CSV with status=OK
#   3. If NOT, back up the existing files, re-run HoVer-Net, log timing
#   4. On success: delete the .bak (new and old should be functionally equivalent)
#      On failure: restore the .bak so downstream steps still have the JSON
#
# Safe to resubmit: a slide that has been timed (CSV entry exists) is skipped.
# Run this AFTER 04_run_hovernet_full.sh has finished the full dataset, so
# every slide gets a timing row from the same code path.
#
# Output:
#   Re-runs JSONs at /path/to/your/data/osteovision/step3/hovernet/
#   Appends to:       /path/to/your/data/osteovision/step3/timing_original_hovernet.csv
#
# Usage:
#   sbatch 06_run_hovernet_backfill_timing.sh
#
# =============================================================================

#SBATCH --job-name=hovernet_backfill
#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-celldetect:v1.2"
#SBATCH --exclude=<your_nodes>   # sm_90 (Hopper) not in PyTorch 1.13 arch list
#SBATCH --output=/home/%u/logs/slurm-%j-%x.out
#SBATCH --error=/home/%u/logs/slurm-%j-%x.err

set -euo pipefail

export PYTHONNOUSERSITE=1

# ===================== CONFIG =====================
DATASET_ROOT="/path/to/wsi/dataset"
IMAGE_DIR="${DATASET_ROOT}/images"
MASK_DIR="/path/to/your/data/osteovision/step1/roi_masks"
OUTPUT_DIR="/path/to/your/data/osteovision/step3/hovernet"
TIMING_CSV="/path/to/your/data/osteovision/step3/timing_original_hovernet.csv"
# ==================================================

echo "======================================================="
echo "  OsteoVision — HoVer-Net timing backfill"
echo "  Script: 06_run_hovernet_backfill_timing.sh"
echo "======================================================="
echo "Output   : ${OUTPUT_DIR}"
echo "Timing   : ${TIMING_CSV}"
echo "Node     : $(hostname)"
echo "GPU      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
                   2>/dev/null || echo 'nvidia-smi not available')"
echo "Started  : $(date)"
echo ""

# Initialize timing CSV if missing
if [[ ! -f "${TIMING_CSV}" ]]; then
    echo "slide_id,gpu,node,copy_sec,infer_sec,copyback_sec,total_sec,n_nuclei,json_mb,status,timestamp" > "${TIMING_CSV}"
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ',' ' ' || echo 'unknown')
NODE_NAME=$(hostname)

pip install --quiet tifffile imagecodecs 2>/dev/null

# --- Discover slides that have JSONs but no timing entry ---
# Build set of slide_ids already in timing CSV with status=OK
TIMED_SLIDES=$(awk -F',' 'NR>1 && $10=="OK" {print $1}' "${TIMING_CSV}" | sort -u)

# Find all slides with existing JSONs
mapfile -t JSON_PATHS < <(find "${OUTPUT_DIR}" -mindepth 3 -maxdepth 3 -name "*.json" -path "*/json/*" | sort)
TOTAL_WITH_JSON=${#JSON_PATHS[@]}

# Filter to slides NOT yet timed
NEEDS_BACKFILL=()
for JSON_PATH in "${JSON_PATHS[@]}"; do
    SLIDE_ID=$(basename "${JSON_PATH}" .json)
    if ! echo "${TIMED_SLIDES}" | grep -qx "${SLIDE_ID}"; then
        NEEDS_BACKFILL+=("${SLIDE_ID}")
    fi
done

TOTAL=${#NEEDS_BACKFILL[@]}

echo "Slides with existing JSON: ${TOTAL_WITH_JSON}"
echo "Slides already timed     : $(echo "${TIMED_SLIDES}" | grep -c . || echo 0)"
echo "Slides needing backfill  : ${TOTAL}"
echo ""

if [[ ${TOTAL} -eq 0 ]]; then
    echo "Nothing to backfill — all existing JSONs have timing entries."
    exit 0
fi

DONE=0
FAILED=0

for SLIDE_ID in "${NEEDS_BACKFILL[@]}"; do
    COUNT=$((DONE + FAILED + 1))
    echo "-------------------------------------------------------"
    echo "[${COUNT}/${TOTAL}] ${SLIDE_ID}  (done=${DONE} fail=${FAILED})"
    echo "-------------------------------------------------------"

    WSI_PATH="${IMAGE_DIR}/${SLIDE_ID}/${SLIDE_ID}.mrxs"
    ROI_MASK="${MASK_DIR}/${SLIDE_ID}_roi_mask.tif"
    SLIDE_OUT="${OUTPUT_DIR}/${SLIDE_ID}"
    JSON_FILE="${SLIDE_OUT}/json/${SLIDE_ID}.json"

    if [[ ! -f "${WSI_PATH}" ]]; then
        echo "  ERROR: WSI not found at ${WSI_PATH}"
        FAILED=$((FAILED + 1))
        continue
    fi
    if [[ ! -f "${ROI_MASK}" ]]; then
        echo "  ERROR: ROI mask not found at ${ROI_MASK}"
        FAILED=$((FAILED + 1))
        continue
    fi

    # --- Back up existing outputs (so a failed re-run doesn't lose downstream data) ---
    echo "  Backing up existing outputs..."
    BACKUP_DIR="${SLIDE_OUT}.bak"
    rm -rf "${BACKUP_DIR}"
    cp -r "${SLIDE_OUT}" "${BACKUP_DIR}"

    # --- Prepare local I/O ---
    LOCAL_DIR="/tmp/hovernet_${SLIDE_ID}_$$"
    rm -rf "${LOCAL_DIR}"
    mkdir -p "${LOCAL_DIR}/input/wsi" "${LOCAL_DIR}/input/mask" \
             "${LOCAL_DIR}/output" "${LOCAL_DIR}/cache"

    SLIDE_DIR="${IMAGE_DIR}/${SLIDE_ID}"

    SLIDE_START=$(date +%s)
    COPY_START=$(date +%s)

    echo "  Copying WSI to local storage..."
    cp "${WSI_PATH}" "${LOCAL_DIR}/input/wsi/"
    if [[ -d "${SLIDE_DIR}/${SLIDE_ID}" ]]; then
        cp -r "${SLIDE_DIR}/${SLIDE_ID}" "${LOCAL_DIR}/input/wsi/"
    fi

    # --- Convert ROI mask TIFF -> PNG ---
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
    echo "  ROI mask converted."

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
        --input_mask_dir="${LOCAL_DIR}/input/mask" \
    || INFER_RC=$?

    INFER_END=$(date +%s)
    INFER_SEC=$((INFER_END - INFER_START))
    INFER_MIN=$(( INFER_SEC / 60 ))

    if [[ ${INFER_RC} -ne 0 ]]; then
        echo "  ERROR: HoVer-Net failed (exit=${INFER_RC}, ${INFER_MIN} min) — restoring backup"
        rm -rf "${SLIDE_OUT}"
        mv "${BACKUP_DIR}" "${SLIDE_OUT}"
        SLIDE_END=$(date +%s)
        TOTAL_SEC=$((SLIDE_END - SLIDE_START))
        TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        echo "${SLIDE_ID},${GPU_NAME},${NODE_NAME},${COPY_SEC},${INFER_SEC},0,${TOTAL_SEC},0,0,FAIL_INFER_BACKFILL,${TIMESTAMP}" >> "${TIMING_CSV}"
        FAILED=$((FAILED + 1))
        rm -rf "${LOCAL_DIR}"
        continue
    fi

    echo "  Inference complete (${INFER_MIN} min)."

    # --- Replace existing outputs with new ones ---
    COPYBACK_START=$(date +%s)
    rm -rf "${SLIDE_OUT}"
    mkdir -p "${SLIDE_OUT}"
    for SUBDIR in json thumb mask; do
        if [[ -d "${LOCAL_DIR}/output/${SUBDIR}" ]]; then
            mkdir -p "${SLIDE_OUT}/${SUBDIR}"
            cp "${LOCAL_DIR}/output/${SUBDIR}/"* "${SLIDE_OUT}/${SUBDIR}/" 2>/dev/null || true
        fi
    done
    COPYBACK_END=$(date +%s)
    COPYBACK_SEC=$((COPYBACK_END - COPYBACK_START))

    SLIDE_END=$(date +%s)
    TOTAL_SEC=$((SLIDE_END - SLIDE_START))
    TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    if [[ -f "${JSON_FILE}" ]]; then
        echo "  Output: ${JSON_FILE}"
        ls -lh "${JSON_FILE}"
        JSON_MB=$(du -m "${JSON_FILE}" | cut -f1)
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

        # New output validated — discard backup
        rm -rf "${BACKUP_DIR}"
        DONE=$((DONE + 1))
    else
        echo "  ERROR: JSON output not found after re-run — restoring backup"
        rm -rf "${SLIDE_OUT}"
        mv "${BACKUP_DIR}" "${SLIDE_OUT}"
        echo "${SLIDE_ID},${GPU_NAME},${NODE_NAME},${COPY_SEC},${INFER_SEC},${COPYBACK_SEC},${TOTAL_SEC},0,0,FAIL_NO_JSON_BACKFILL,${TIMESTAMP}" >> "${TIMING_CSV}"
        FAILED=$((FAILED + 1))
    fi

    rm -rf "${LOCAL_DIR}"
    echo "  Done: ${SLIDE_ID}"
    echo ""
done

echo "======================================================="
echo "Backfill complete: done=${DONE}, failed=${FAILED}, total=${TOTAL}"
echo "Finished: $(date)"
echo ""
if [[ $((DONE + FAILED)) -lt ${TOTAL} ]]; then
    echo "  Not all slides finished — resubmit this script to continue."
fi
echo "======================================================="
