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
# 10_run_step5_predict_intensity.sh — Step 5 full-dataset prediction (9-feature)
# =============================================================================
#
# Same as 02_run_step5_predict.sh but uses the 9-feature intensity retrain
# model.  For each nucleus, this additionally extracts H&E stain-space
# features (Ruifrok & Johnston deconvolution) from a small WSI patch, adding
# ~1-2 ms per nucleus (~10-15 min overhead per slide with ~20k nuclei).
#
# Inputs (from config_production_intensity.yaml):
#   model_path     .../step5/training_intensity/classifier_model.pkl
#   hovernet_root  .../step3/hovernet
#   use_intensity  true  (triggers patch extraction)
#
# Output:
#   /path/to/your/data/osteovision/step5/predictions_intensity/
#     - predicted_cell_counts.csv  (one row per slide)
#     - predicted_nuclei.csv       (one row per nucleus)
#
# Expected runtime: ~15-24 hours (distance maps ~2 min/slide + intensity
# patch extraction ~10 min/slide × 310 slides).
#
# Usage:
#   sbatch 10_run_step5_predict_intensity.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --job-name=step5_predict_intensity
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
CONFIG_FILE="${REPO_ROOT}/pipeline/step5_classification/config_production_intensity.yaml"
PREDICT_OUTPUT_DIR="/path/to/your/data/osteovision/step5/predictions_intensity"

echo "======================================================="
echo "  OsteoVision — Step 5 full-dataset prediction"
echo "  (9-feature intensity retrain model)"
echo "  Script: 10_run_step5_predict_intensity.sh"
echo "======================================================="
echo "Config         : ${CONFIG_FILE}"
echo "Output         : ${PREDICT_OUTPUT_DIR}"
echo "Node           : $(hostname)"
echo "Started        : $(date)"
echo ""

mkdir -p "${PREDICT_OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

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
    echo "Run training first: sbatch paper/cluster_jobs/step5/08_run_step5_training_with_intensity.sh"
    exit 1
fi
echo "Model: ${MODEL_PATH}"

# Verify openslide is available (required for intensity features)
python3 -c "import openslide; print(f'openslide OK: {openslide.__library_version__}')"

echo ""

python3 - <<PYEOF
import sys, logging, time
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
print(f'  use_intensity     : {config.get("use_intensity", False)}')
print(f'  intensity_patch_px: {config.get("intensity_patch_px", 32)}')
print(f'  intensity_level   : {config.get("intensity_level", 1)}')
print()

t0 = time.time()
print('=== Running full-dataset prediction (9-feature intensity) ===')
df = step5_utils.predict_full_dataset(config)
elapsed = time.time() - t0
print()

print('=== Summary ===')
print(f'Slides predicted: {len(df)}')
print(f'Wall-clock time : {elapsed/3600:.1f} hours')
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
