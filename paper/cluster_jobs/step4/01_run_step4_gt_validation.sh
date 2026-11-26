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
# 01_run_step4_gt_validation.sh — Coordinate grid search on GT slides
# =============================================================================
#
# Runs Step 4 evaluation on three annotated slides to
# validate coordinate mapping between HoVerNet JSON, ASAP annotations,
# and mask pyramids.
#
# Two modes:
#   MODE=flat     — uses existing flat-format JSONs (Joey's) in test/structured/
#   MODE=original — uses original-format JSONs from production step 3
#
# MODE=original is the default. The flat-format JSONs come from an
# unpublished, group-internal HoVer-Net variant, so a reader cannot
# regenerate them. Every published number must trace back to the
# documented public container (osteovision-celldetect:v1.2), whose
# output is the original format. MODE=flat is retained only to replay
# the historical development-time validation.
#
# Input:
#   test/structured/xml/{SLIDE_ID}.xml
#   test/structured/masks/bone_segmentation/HE/{SLIDE_ID}_bone.tif
#   test/structured/masks/gt_masks/ROI/{SLIDE_ID}_roi_mask.tif
#   test/structured/masks/hovernet/HE/{SLIDE_ID}.json  (flat mode)
#   OR production step3/hovernet/{SLIDE_ID}/json/{SLIDE_ID}.json (original mode)
#   test/{SLIDE_ID}/{SLIDE_ID}.mrxs
#
# Output:
#   debug/step4_validation/{mode}/slide_results.csv
#   debug/step4_validation/{mode}/step4.log
#
# Usage:
#   sbatch 01_run_step4_gt_validation.sh              # original mode (default)
#   MODE=flat sbatch 01_run_step4_gt_validation.sh    # flat mode (internal, legacy)
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=step4_gt
#SBATCH --output=/path/to/your/data/claude/debug/step4_validation/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step4_validation/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

# Default to "original", the documented public container's JSON format.
# A bare `sbatch` of this script must never regenerate GT validation
# from the unpublished internal detector's flat JSONs. Set MODE=flat
# explicitly if you need the legacy development-time comparison.
MODE="${MODE:-original}"
REPO_ROOT="/path/to/your/data/claude"
OUTPUT_DIR="${REPO_ROOT}/debug/step4_validation/${MODE}"

echo "======================================================="
echo "  OsteoVision — Step 4 GT Validation (${MODE} format)"
echo "  Script: 01_run_step4_gt_validation.sh"
echo "======================================================="
echo "Mode     : ${MODE}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}"

# Write config YAML for this run
CONFIG_FILE="${OUTPUT_DIR}/config_gt_${MODE}.yaml"

if [[ "${MODE}" == "original" ]]; then
    # Original format: production HoVerNet output (nested layout)
    # GT slides need to exist in production step3 output
    cat > "${CONFIG_FILE}" <<'YAMLEOF'
# Step 4 GT validation — original HoVerNet format
xml_root: /path/to/wsi/dataset/annotations
masks_root: /path/to/your/data/claude/test/structured/masks
wsi_root: /path/to/wsi/dataset/images
bone_mask_subdir:
  - bone_segmentation
  - HE
bone_mask_suffix: _bone.tif
roi_mask_subdir:
  - gt_masks
  - ROI
roi_mask_suffix: _roi_mask.tif
# Point hovernet at production output (original format, nested layout)
hovernet_subdir:
  - /path/to/your/data/osteovision/step3/hovernet
hovernet_suffix: .json
wsi_suffix: .mrxs
roi_group_name: roi
dot_groups:
  - Osteocytes
  - Osteoblasts
bone_label: 2
target_mpp: 4.0
max_pages_to_scan: 16
max_dist_um_for_crop: 110.0
qc1_min_fraction: 0.80
qc2_min_fraction: 0.20
bands_um:
  - 20.0
  - 40.0
match_radius_um: 10.0
wsi_mpp_fallback: 0.2426
YAMLEOF
else
    # Flat format: test structured data (already validated)
    cat > "${CONFIG_FILE}" <<YAMLEOF
# Step 4 GT validation — flat HoVerNet format (re-validation)
xml_root: ${REPO_ROOT}/test/structured/xml
masks_root: ${REPO_ROOT}/test/structured/masks
wsi_root: ${REPO_ROOT}/test
output_dir: ${OUTPUT_DIR}
bone_mask_subdir:
  - bone_segmentation
  - HE
bone_mask_suffix: _bone.tif
roi_mask_subdir:
  - gt_masks
  - ROI
roi_mask_suffix: _roi_mask.tif
hovernet_subdir:
  - hovernet
  - HE
hovernet_suffix: .json
wsi_suffix: .mrxs
roi_group_name: roi
dot_groups:
  - Osteocytes
  - Osteoblasts
bone_label: 2
target_mpp: 4.0
max_pages_to_scan: 16
max_dist_um_for_crop: 110.0
qc1_min_fraction: 0.80
qc2_min_fraction: 0.20
bands_um:
  - 20.0
  - 40.0
match_radius_um: 10.0
wsi_mpp_fallback: 0.2426
donor_id_csv: ${REPO_ROOT}/test/structured/donor_slide_map.csv
split_train_frac: 0.34
split_val_frac: 0.33
split_random_seed: 42
YAMLEOF
fi

echo "Config written to: ${CONFIG_FILE}"
echo ""

# Run step 4 evaluation
python3 -c "
import sys
sys.path.insert(0, '${REPO_ROOT}/pipeline/step4_detection_eval')
import step4_utils
import yaml
from pathlib import Path

config_path = Path('${CONFIG_FILE}')
output_dir = Path('${OUTPUT_DIR}')

config = step4_utils.load_config(config_path)
config['output_dir'] = str(output_dir)

print('=== Running evaluation ===')
import logging
logging.basicConfig(level=logging.INFO)
summary = step4_utils.run_evaluation(config)

print()
print('=== Summary ===')
n = summary.get('n_slides', 0)
print(f'Slides processed: {n}')
if n > 0:
    step4_utils.print_dataset_summary(summary, bands_um=config.get('bands_um', [20.0, 40.0]))

    print()
    print('=== Per-slide results ===')
    for r in summary.get('rows_all', []):
        sid    = r.get('slide_id', '?')
        qc1    = r.get('qc1_exclude', '?')
        f1_20  = r.get('band20_f1', 0)
        f1_40  = r.get('band40_f1', 0)
        n_gt   = r.get('n_gt_total', 0)
        n_pred = r.get('n_pred_total', 0)
        n_in   = r.get('n_pred_used_in_crop', 0)
        print(f'  {sid}: qc1_exclude={qc1}, n_gt={n_gt}, '
              f'n_pred={n_pred} ({n_in} in crop), '
              f'F1@20um={f1_20:.3f}, F1@40um={f1_40:.3f}')

print()
print('Output dir:', output_dir)
"

echo ""
echo "Finished: $(date)"
