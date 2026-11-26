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
# 02_run_step4_full.sh — Step 4 production evaluation on the full dataset
# =============================================================================
#
# Runs Step 4 (HoVer-Net evaluation against GT dot annotations) on the
# full OsteoVision dataset using production output paths from steps 1-3.
#
# Reads config from pipeline/step4_detection_eval/config_production.yaml.
#
# All 310 slides have Osteocyte/Osteoblast GT dot annotations. Slides without
# a HoVer-Net JSON (step 3 not yet complete) are skipped automatically by
# discover_slides. Safe to resubmit as step 3 progresses — each run
# evaluates all slides that have JSONs at that point.
#
# Inputs (paths defined in config_production.yaml):
#   ROI masks:     /path/to/your/data/osteovision/step1/roi_masks/
#   Tissue masks:  /path/to/your/data/osteovision/step2/tissue_masks/
#   HoVerNet JSON: /path/to/your/data/osteovision/step3/hovernet/{SID}/json/
#   WSIs:          /path/to/wsi/dataset/images/
#   Annotations:   /path/to/wsi/dataset/annotations/
#
# Output:
#   /path/to/your/data/osteovision/step4/evaluation/
#     - hovernet_eval_ALL.csv
#     - hovernet_eval_FILTERED_QC1pass.csv
#     - hovernet_eval_EXCLUDED_QC1fail.csv
#     - qc1_slide_splits.csv  (for step 5, donor-level train/val/test)
#     - step4.log
#
# Usage:
#   sbatch 02_run_step4_full.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=step4_full
#SBATCH --output=/path/to/your/data/claude/debug/step4/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step4/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
CONFIG_FILE="${REPO_ROOT}/pipeline/step4_detection_eval/config_production.yaml"
OUTPUT_DIR="/path/to/your/data/osteovision/step4/evaluation"

echo "======================================================="
echo "  OsteoVision — Step 4 production evaluation (full dataset)"
echo "  Script: 02_run_step4_full.sh"
echo "======================================================="
echo "Config   : ${CONFIG_FILE}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step4

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: config not found at ${CONFIG_FILE}"
    exit 1
fi

python3 - <<PYEOF
import sys, logging
sys.path.insert(0, '${REPO_ROOT}/pipeline/step4_detection_eval')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)

import step4_utils
from pathlib import Path

config_path = Path('${CONFIG_FILE}')
output_dir  = Path('${OUTPUT_DIR}')

config = step4_utils.load_config(config_path)
config['output_dir'] = str(output_dir)

print('=== Config loaded ===')
print(f'  xml_root:       {config["xml_root"]}')
print(f'  masks_root:     {config["masks_root"]}')
print(f'  wsi_root:       {config["wsi_root"]}')
print(f'  donor_id_csv:   {config.get("donor_id_csv", "(not set)")}')
print(f'  match_radius:   {config["match_radius_um"]} um')
print(f'  bands:          {config["bands_um"]}')
print()

# All 310 slides have GT dots. discover_slides
# already skips slides without HoVer-Net JSONs, so no additional
# filtering is needed.
print('=== Discovering slides ===')
print('=== Running evaluation ===')
summary = step4_utils.run_evaluation(config)
print()

print('=== Summary ===')
n = summary.get('n_slides', 0)
print(f'Slides successfully evaluated: {n}')
if n > 0:
    step4_utils.print_dataset_summary(summary, bands_um=config.get('bands_um', [20.0, 40.0]))

    print()
    print('=== Per-slide F1 ===')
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
print(f'Outputs written to: {output_dir}')
PYEOF

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT_DIR}/" 2>/dev/null
