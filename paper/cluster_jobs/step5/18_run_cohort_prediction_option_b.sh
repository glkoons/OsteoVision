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
# 18_run_cohort_prediction_option_b.sh — full-dataset prediction with the
# proposed v1.5 inference defaults (asymmetric_band + 5% H_mean lacuna
# filter).
# =============================================================================
#
# Mirrors paper/cluster_jobs/step5/10_run_step5_predict_intensity.sh but reads its
# config from pipeline/step5_classification/config_production_intensity_option_b.yaml,
# which sets the new defaults. The trained MODEL is unchanged — only
# inference filters differ.
#
# Output:
#   /path/to/your/data/osteovision/option_b_parallel/step5/
#     predicted_cell_counts.csv
#     predicted_nuclei.csv
#
# After this completes, run scripts/refit_gee_option_b.py locally
# (single-thread, ~5 min) to produce step7/gee_comparison.csv for
# the parallel folder.
#
# Pinned to <your_nodes> per the 812094 throughput finding (10x speedup
# on CPU-bound scipy.ndimage work). Fallback if <your_nodes> is busy:
# comment out --nodelist and accept the longer wall.
#
# REQUIRED CODE CHANGE before submission:
# `step5_utils.predict_full_dataset` must accept the new kwargs:
#   - cfg["asymmetric_band"]:  bool, default False
#   - cfg["min_h_mean_percentile"]:  float in [0, 100], default None
#   - cfg["lacuna_inst_size_max"]:  float, default None
# Mirror the logic from
# pub/poster/figures/asap/showcase_utils.classify_and_write_asap_xml
# (the asymmetric_band branch + the lacuna post-filter block).
# Default values preserve current behaviour.
#
# Once the kwargs land, build the option-(b) config (see
# config_production_intensity_option_b.yaml stub below) and submit:
#   sbatch paper/cluster_jobs/step5/18_run_cohort_prediction_option_b.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# 2026-04-30: bumped from 24h to 48h after job 813571 hit the 24h
# wall-clock limit before finishing the cohort (10 min/slide on <your_nodes>
# = ~52h needed; 48h is comfortable). The "missing JSON" + to_csv
# crash in 813571 were both symptoms of the SIGTERM teardown, not
# real Docker / data bugs (verified by sub-agent introspection of
# osteovision-analysis:v1.5.1 — pandas 2.3.3, csvs.py present).
#SBATCH --time=2-00:00:00
#SBATCH --job-name=step5_predict_option_b
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"
#SBATCH --nodelist=<your_nodes>

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
CONFIG_FILE="${REPO_ROOT}/pipeline/step5_classification/config_production_intensity_option_b.yaml"
PREDICT_OUTPUT_DIR="/path/to/your/data/osteovision/option_b_parallel/step5"

mkdir -p "${PREDICT_OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

echo "==============================================================="
echo "  OsteoVision — Step 5 cohort prediction (option-(b) defaults)"
echo "  Script: 18_run_cohort_prediction_option_b.sh"
echo "==============================================================="
echo "Config         : ${CONFIG_FILE}"
echo "Output         : ${PREDICT_OUTPUT_DIR}"
echo "Node           : $(hostname)"
echo "Started        : $(date)"
echo ""

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: config not found at ${CONFIG_FILE}"
    echo "       Build it from config_production_intensity.yaml + the new kwargs."
    exit 1
fi

cd "${REPO_ROOT}"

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
print('asymmetric_band       :', config.get('asymmetric_band'))
print('min_h_mean_percentile :', config.get('min_h_mean_percentile'))
print('lacuna_inst_size_max  :', config.get('lacuna_inst_size_max'))
print('surface_band_um       :', config.get('surface_band_um'))

step5_utils.predict_full_dataset(config)
PYEOF

echo ""
echo "Finished: $(date)"
echo "---"
ls -la "${PREDICT_OUTPUT_DIR}"
