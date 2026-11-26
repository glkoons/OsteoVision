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
# 05_compute_label_areas.sh — Full label histogram from the tissue masks
# =============================================================================
#
# Companion to 04_compute_bone_area.sh. Where that script records only the
# label-2 (bone core) area, this one records the area of EVERY label class
# 0-6 for each section, so the analyzed bone area can be placed in context:
#
#   - how much of the region of interest carries any tissue class at all,
#   - how much area label 6 (ambiguous bone-like / trabecular edge) excludes,
#   - what fraction of tissue the analyzed bone represents.
#
# Written to answer the co-author query on the area referent (comment 103 on
# Table 1): the manuscript reports counts per unit area, so the denominator
# has to be stated explicitly and its relationship to the other candidate
# referents has to be quantified.
#
# The pixel-to-area conversion is deliberately identical to
# 04_compute_bone_area.sh: coarse-level pixel counts are rescaled to level-0
# pixel equivalents via the level downsample squared, then multiplied by the
# squared base-level pixel spacing. This guarantees the label-2 column here
# reproduces bone_area.csv exactly, which the analysis script asserts.
#
# Safe to resubmit: skips sections already present in the output CSV.
# Does NOT need a GPU. Runs in ~5 min for 310 sections.
#
# Input:
#   /path/to/your/data/osteovision/step2/tissue_masks/{SLIDE_ID}_bone.tif
#
# Output:
#   /path/to/your/data/osteovision/step2/label_areas.csv
#
# Usage:
#   sbatch 05_compute_label_areas.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=label_areas
#SBATCH --output=/path/to/your/data/claude/debug/bone_label/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/bone_label/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-boneseg:v4.1.1"

set -euo pipefail

# ===================== CONFIG =====================
TISSUE_DIR="/path/to/your/data/osteovision/step2/tissue_masks"
OUTPUT_CSV="/path/to/your/data/osteovision/step2/label_areas.csv"
# ==================================================

echo "======================================================="
echo "  OsteoVision — Per-label Area Histogram"
echo "  Script: 05_compute_label_areas.sh"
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
import numpy as np
import os
import glob

tissue_dir = '${TISSUE_DIR}'
csv_path   = '${OUTPUT_CSV}'

# One column per label 0-6, plus the level and spacing used, so the numbers
# are auditable without re-opening the masks.
header = ('slide_id,' +
          ','.join('label%d_mm2' % l for l in range(7)) +
          ',mask_total_mm2,spacing_um_per_px,read_level\n')

if not os.path.exists(csv_path):
    with open(csv_path, 'w') as f:
        f.write(header)

existing = set()
with open(csv_path) as f:
    for line in f:
        parts = line.strip().split(',')
        if parts[0] != 'slide_id':
            existing.add(parts[0])

masks = sorted(glob.glob(os.path.join(tissue_dir, '*_bone.tif')))
total = len(masks)
print('Found %d tissue mask(s), %d already in CSV.' % (total, len(existing)))
print()

done = 0
skipped = 0
failed = 0

reader = mir.MultiResolutionImageReader()

for mask_path in masks:
    slide_id = os.path.basename(mask_path).replace('_bone.tif', '')

    if slide_id in existing:
        skipped += 1
        continue

    try:
        image = reader.open(mask_path)
        if image is None:
            raise RuntimeError('ASAP could not open %s' % mask_path)

        n_levels = image.getNumberOfLevels()
        spacing = image.getSpacing()
        um_per_px = spacing[0] if spacing and spacing[0] > 0 else 0.5

        # Same coarse-level selection rule as 04_compute_bone_area.sh.
        area_level = 0
        for lvl in range(n_levels):
            lw, lh = image.getLevelDimensions(lvl)
            if lw * lh < 100000000:
                area_level = lvl
                break

        aw, ah = image.getLevelDimensions(area_level)
        patch = image.getUCharPatch(0, 0, aw, ah, area_level)[:, :, 0]

        ds = image.getLevelDownsample(area_level)
        mm_per_px = um_per_px / 1000.0
        px_to_mm2 = ds * ds * mm_per_px * mm_per_px

        areas = []
        for lab in range(7):
            n_px = int((patch == lab).sum())
            areas.append(int(n_px * ds * ds) * mm_per_px * mm_per_px)

        mask_total = aw * ah * px_to_mm2

        with open(csv_path, 'a') as f:
            f.write('%s,%s,%.6f,%.4f,%d\n' % (
                slide_id,
                ','.join('%.6f' % a for a in areas),
                mask_total, um_per_px, area_level))

        done += 1
        if done % 50 == 0 or done == 1:
            print('  [%d/%d] %s: bone(label2) %.4f mm2, level %d' % (
                done + skipped, total, slide_id, areas[2], area_level))

        image.close()
        del patch

    except Exception as e:
        print('  FAILED: %s - %s' % (slide_id, e))
        failed += 1

print()
print('Done: %d, Skipped: %d, Failed: %d, Total: %d' % (done, skipped, failed, total))
"

echo ""
echo "Finished: $(date)"
echo "Output CSV: ${OUTPUT_CSV}"
