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
# 04_compute_bone_area.sh — Compute bone area (mm²) from tissue masks
# =============================================================================
#
# Reads multi-class tissue masks (labels 0-6) at a coarse pyramid level and
# computes bone area (label 2) in mm². Writes results to bone_area.csv.
#
# This is the lightweight replacement for 03_extract_bone_area.sh, which
# attempted to also write full-resolution binary bone masks and OOM'd on
# large slides (ASAP writer accumulates the pyramid internally, >128G for
# 136K x 147K slides). Binary bone masks are NOT needed downstream — step
# 5/6 read tissue masks directly with mask == 2.
#
# Safe to resubmit: skips slides already in bone_area.csv.
# Does NOT need a GPU. Runs in ~5 min for 310 slides.
#
# Input:
#   /path/to/your/data/osteovision/step2/tissue_masks/{SLIDE_ID}_bone.tif
#
# Output:
#   /path/to/your/data/osteovision/step2/bone_area.csv
#
# Usage:
#   sbatch 04_compute_bone_area.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=bone_area
#SBATCH --output=/path/to/your/data/claude/debug/bone_label/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/bone_label/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-boneseg:v4.1.1"

set -euo pipefail

# ===================== CONFIG =====================
TISSUE_DIR="/path/to/your/data/osteovision/step2/tissue_masks"
OUTPUT_CSV="/path/to/your/data/osteovision/step2/bone_area.csv"
BONE_LABEL=2
# ==================================================

echo "======================================================="
echo "  OsteoVision — Bone Area Computation"
echo "  Script: 04_compute_bone_area.sh"
echo "======================================================="
echo "Input    : ${TISSUE_DIR}"
echo "CSV      : ${OUTPUT_CSV}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

export PYTHONNOUSERSITE=1

python3.7 -c "
import sys
sys.path.insert(0, '/opt/ASAP/bin')
import multiresolutionimageinterface as mir
import os
import glob

tissue_dir = '${TISSUE_DIR}'
csv_path   = '${OUTPUT_CSV}'
bone_label = ${BONE_LABEL}

# Initialize CSV if it doesn't exist
if not os.path.exists(csv_path):
    with open(csv_path, 'w') as f:
        f.write('slide_id,bone_area_mm2,bone_pixels,spacing_um_per_px,read_level\n')

# Load existing entries to skip
existing = set()
with open(csv_path) as f:
    for line in f:
        parts = line.strip().split(',')
        if parts[0] != 'slide_id':
            existing.add(parts[0])

# Discover tissue masks
masks = sorted(glob.glob(os.path.join(tissue_dir, '*_bone.tif')))
total = len(masks)
print(f'Found {total} tissue mask(s), {len(existing)} already in CSV.')
print()

done = 0
skipped = 0
failed = 0

reader = mir.MultiResolutionImageReader()

for i, mask_path in enumerate(masks):
    basename = os.path.basename(mask_path)
    slide_id = basename.replace('_bone.tif', '')

    if slide_id in existing:
        skipped += 1
        continue

    try:
        image = reader.open(mask_path)
        if image is None:
            raise RuntimeError(f'ASAP could not open {mask_path}')

        n_levels = image.getNumberOfLevels()
        w0, h0 = image.getLevelDimensions(0)
        spacing = image.getSpacing()
        um_per_px = spacing[0] if spacing and spacing[0] > 0 else 0.5

        # Read at coarse level (< 100M pixels) for speed
        area_level = 0
        for lvl in range(n_levels):
            lw, lh = image.getLevelDimensions(lvl)
            if lw * lh < 100000000:
                area_level = lvl
                break

        aw, ah = image.getLevelDimensions(area_level)
        area_patch = image.getUCharPatch(0, 0, aw, ah, area_level)
        bone_at_level = int((area_patch[:, :, 0] == bone_label).sum())

        ds = image.getLevelDownsample(area_level)
        bone_px_equiv = int(bone_at_level * ds * ds)
        mm_per_px = um_per_px / 1000.0
        area_mm2 = bone_px_equiv * mm_per_px * mm_per_px

        # Append to CSV
        with open(csv_path, 'a') as f:
            f.write(f'{slide_id},{area_mm2:.6f},{bone_px_equiv},{um_per_px:.4f},{area_level}\n')

        done += 1
        if done % 50 == 0 or done == 1:
            print(f'  [{done + skipped}/{total}] {slide_id}: {area_mm2:.4f} mm2 (level {area_level})')

        image.close()
        del area_patch

    except Exception as e:
        print(f'  FAILED: {slide_id} — {e}')
        failed += 1

print()
print(f'Done: {done}, Skipped: {skipped}, Failed: {failed}, Total: {total}')
"

echo ""
echo "Finished: $(date)"
echo "Output CSV: ${OUTPUT_CSV}"
