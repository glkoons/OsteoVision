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
# 02_run_step5_predict.sh — Step 5 full-dataset prediction
# =============================================================================
#
# Applies the trained step 5 classifier to all slides with HoVerNet output.
# For each nucleus in each JSON, computes bone surface distance and predicts
# osteoblast vs osteocyte. Produces per-slide and per-nucleus prediction CSVs.
#
# This is the publishable output: cell counts and densities for all 310
# slides across 15 donors.
#
# Pipeline (per slide):
#   1. Load nucleus centroids from HoVerNet JSON (original format, [x, y])
#   2. Compute bone surface distance for each nucleus
#   3. Apply trained classifier → osteoblast/osteocyte/unclassified
#   4. Aggregate per-slide counts
#
# Inputs (from config_production.yaml):
#   model_path     /path/to/your/data/osteovision/step5/training/classifier_model.pkl
#   hovernet_root  /path/to/your/data/osteovision/step3/hovernet
#   masks_root, wsi_root, xml_root, etc.
#
# Output:
#   /path/to/your/data/osteovision/step5/predictions/
#     - predicted_cell_counts.csv  (one row per slide: counts, densities)
#     - predicted_nuclei.csv (one row per nucleus: x, y, dist, class)
#
# Prerequisites:
#   - Step 5 training has finished (classifier_model.pkl exists)
#   - Steps 1, 2, 3 have completed for slides to be predicted
#
# Long-running: ~1-3 minutes per slide for distance map computation × 310 slides
# = ~5-15 hours. `predict_full_dataset` does not currently implement
# slide-level skip-if-exists; to resume a partial run, either truncate
# the input slide list in config.yaml to the unfinished slides, or rerun
# the whole thing (idempotent — overwrites both output CSVs).
#
# Usage:
#   sbatch 02_run_step5_predict.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --job-name=step5_predict
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
CONFIG_FILE="${REPO_ROOT}/pipeline/step5_classification/config_production.yaml"
PREDICT_OUTPUT_DIR="/path/to/your/data/osteovision/step5/predictions"

echo "======================================================="
echo "  OsteoVision — Step 5 full-dataset prediction"
echo "  Script: 02_run_step5_predict.sh"
echo "======================================================="
echo "Config         : ${CONFIG_FILE}"
echo "Output         : ${PREDICT_OUTPUT_DIR}"
echo "Node           : $(hostname)"
echo "Started        : $(date)"
echo ""

mkdir -p "${PREDICT_OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

# An older analysis image did not ship scikit-learn.
# Install at runtime until the full osteovision-analysis image is built.
echo "Installing Python dependencies..."
pip install --quiet scikit-learn 2>&1 | tail -3
echo ""

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: config not found at ${CONFIG_FILE}"
    exit 1
fi

# Sanity check: trained model must exist
MODEL_PATH=$(python3 -c "
import yaml
with open('${CONFIG_FILE}') as f:
    print(yaml.safe_load(f).get('model_path', ''))
")
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: model not found at ${MODEL_PATH}"
    echo "Run training first: sbatch paper/cluster_jobs/step5/01_run_step5_training.sh"
    exit 1
fi
echo "Model: ${MODEL_PATH}"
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
config['predict_output_dir'] = '${PREDICT_OUTPUT_DIR}'

print('=== Config loaded ===')
print(f'  model_path        : {config["model_path"]}')
print(f'  hovernet_root     : {config["hovernet_root"]}')
print(f'  surface_band_um   : {config["surface_band_um"]}')
print(f'  hovernet_flip_xy  : {config.get("hovernet_flip_xy", False)}')
print()

print('=== Running full-dataset prediction ===')
df = step5_utils.predict_full_dataset(config)
print()

print('=== Summary ===')
print(f'Slides predicted: {len(df)}')
if len(df) > 0:
    total_n  = df['n_total'].sum()
    total_oc = df['n_osteocyte'].sum()
    total_ob = df['n_osteoblast'].sum()
    print(f'Total nuclei      : {total_n:,}')
    print(f'  osteocytes      : {total_oc:,}')
    print(f'  osteoblasts     : {total_ob:,}')
    print(f'  unclassified    : {total_n - total_oc - total_ob:,}')
    print()
    print('First 5 slides:')
    print(df.head().to_string(index=False))
print()
print(f'Outputs in: ${PREDICT_OUTPUT_DIR}')
PYEOF

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${PREDICT_OUTPUT_DIR}/" 2>/dev/null
