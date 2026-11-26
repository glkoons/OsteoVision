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
# 01_run_step5_training.sh — Step 5 classifier training (production)
# =============================================================================
#
# Trains the osteoblast/osteocyte logistic regression classifier on the
# QC1-passing slides from step 4. Reads config from
# pipeline/step5_classification/config_production.yaml.
#
# Pipeline:
#   1. Build labelled nucleus dataset (HoVerNet detections matched to GT dots)
#   2. Compute bone surface distance per nucleus
#   3. Apply surface band filter (±40 µm from bone)
#   4. Assemble feature matrix (bone_surface_dist + morphology)
#   5. Train logistic regression on the train split
#   6. Evaluate on the test split
#   7. Save model.pkl, metrics, and figures
#
# Inputs (from config_production.yaml):
#   splits_csv     /path/to/your/data/osteovision/step4/evaluation/qc1_slide_splits.csv
#   hovernet_root  /path/to/your/data/osteovision/step3/hovernet
#   xml_root       /path/to/wsi/dataset/annotations
#   masks_root     /path/to/your/data/osteovision  (step1, step2 subdirs)
#   wsi_root       /path/to/wsi/dataset/images
#
# Output:
#   /path/to/your/data/osteovision/step5/training/
#     - classifier_model.pkl
#     - labeled_nuclei.csv
#     - labeled_nuclei_filtered.csv
#     - metrics.json
#     - roc_curve.png
#     - confusion_matrix.png
#     - feature_importance.png
#
# Prerequisites:
#   - Step 4 has been run on the GT slides (qc1_slide_splits.csv exists)
#   - Steps 1, 2, 3 have been run for all GT slides
#
# Usage:
#   sbatch 01_run_step5_training.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=step5_train
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
CONFIG_FILE="${REPO_ROOT}/pipeline/step5_classification/config_production.yaml"
OUTPUT_DIR="/path/to/your/data/osteovision/step5/training"

echo "======================================================="
echo "  OsteoVision — Step 5 classifier training (production)"
echo "  Script: 01_run_step5_training.sh"
echo "======================================================="
echo "Config   : ${CONFIG_FILE}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

# An older analysis image did not ship scikit-learn or statsmodels.
# Install at runtime until the full osteovision-analysis image is built.
echo "Installing Python dependencies..."
pip install --quiet scikit-learn statsmodels 2>&1 | tail -3
echo ""

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: config not found at ${CONFIG_FILE}"
    exit 1
fi

# Sanity check: splits_csv must exist (produced by step 4)
SPLITS_CSV=$(python3 -c "
import yaml
with open('${CONFIG_FILE}') as f:
    print(yaml.safe_load(f).get('splits_csv', ''))
")
if [[ ! -f "${SPLITS_CSV}" ]]; then
    echo "ERROR: splits_csv not found at ${SPLITS_CSV}"
    echo "Run step 4 first: sbatch paper/cluster_jobs/step4/02_run_step4_full.sh"
    exit 1
fi
echo "splits_csv: ${SPLITS_CSV} ($(wc -l < ${SPLITS_CSV}) rows)"
echo ""

python3 - <<PYEOF
import sys, logging
sys.path.insert(0, '${REPO_ROOT}/pipeline/step5_classification')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)

import step5_utils
from pathlib import Path

config_path = Path('${CONFIG_FILE}')
config = step5_utils.load_config(config_path)
config['output_dir'] = '${OUTPUT_DIR}'

print('=== Config loaded ===')
print(f'  splits_csv      : {config["splits_csv"]}')
print(f'  hovernet_root   : {config["hovernet_root"]}')
print(f'  surface_band_um : {config["surface_band_um"]}')
print(f'  classifier_type : {config.get("classifier_type", "logistic")}')
print(f'  use_inst_size   : {config.get("use_inst_size", False)}')
print()

print('=== Running training pipeline ===')
result = step5_utils.run_training(config)
print()

metrics = result['metrics']
print('=== Final metrics ===')
print(f'  ROC-AUC          : {metrics["roc_auc"]:.4f}')
print(f'  Balanced acc     : {metrics["balanced_accuracy"]:.4f}')
print(f'  Train samples    : {metrics.get("n_train", "?")}')
print(f'  Test samples     : {metrics.get("n_test", "?")}')
print(f'  Features         : {result["feature_names"]}')
print()
print(f'Outputs in: ${OUTPUT_DIR}')
PYEOF

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT_DIR}/" 2>/dev/null
