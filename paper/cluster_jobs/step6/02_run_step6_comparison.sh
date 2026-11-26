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
# 02_run_step6_comparison.sh — Step 6 performance comparison
# =============================================================================
#
# Runs `step6_utils.run_comparison` against the full-cohort outputs from
# steps 4, 5, and 6. Fast: pure-pandas / GEE analysis on ~300-row CSVs,
# a few minutes end-to-end on a CPU node.
#
# Inputs (all from /path/to/your/data/osteovision/):
#   step6/cell_counts_compiled.csv
#   step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv
#   step5/predictions/predicted_nuclei.csv       (per-nucleus class + surface dist)
#   step5/predictions/predicted_cell_counts.csv  (per-slide OB/OC counts)
#   step3/timing_original_hovernet.csv           (per-GPU timing; optional)
#
# Output:
#   /path/to/your/data/osteovision/step6/
#     detection_summary.csv / detection_by_donor.csv / detection_by_cell_type.csv
#     classification_by_donor.csv
#     timing_summary.csv (if timing CSV is present)
#     density_comparison.csv
#     fp_rate_per_mm2.csv
#     gee_comparison.csv (if statsmodels converges)
#
# Usage:
#   sbatch paper/cluster_jobs/step6/02_run_step6_comparison.sh
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=step6_compare
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
PROD_ROOT="/path/to/your/data/osteovision"
OUTPUT_DIR="${PROD_ROOT}/step6"

mkdir -p "${OUTPUT_DIR}" "/path/to/your/data/claude/debug/step6"

echo "======================================================="
echo "  OsteoVision — Step 6 performance comparison"
echo "  Script: 02_run_step6_comparison.sh"
echo "======================================================="
echo "Node    : $(hostname)"
echo "Started : $(date)"
echo ""

cd "${REPO_ROOT}"

# Pre-step: build a per-nucleus CSV that has BOTH gt_label and
# predicted_label. step6_utils.classification_summary expects those
# together. The training CSV has gt_label; the prediction CSV has
# predicted_label (computed on all HoVer-Net detections). We load
# the model and score the labeled subset in-place so step 6 can
# directly compare.
# Use the 9-feature intensity retrain (the shipped classifier — matches
# the AUC numbers cited in the paper). Falls back to 4-feature if the
# intensity artefacts are missing.
LABELED_INT="${PROD_ROOT}/step5/training/labeled_with_intensity.csv"
MODEL_INT="${PROD_ROOT}/step5/training_intensity/classifier_model.pkl"
LABELED_4F="${PROD_ROOT}/step5/training/labeled_nuclei_filtered.csv"
MODEL_4F="${PROD_ROOT}/step5/training/classifier_model.pkl"
MERGED="${OUTPUT_DIR}/labeled_with_predictions.csv"

if [[ -f "${LABELED_INT}" && -f "${MODEL_INT}" ]]; then
    LABELED="${LABELED_INT}"
    MODEL="${MODEL_INT}"
    FEATS="bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio"
    echo "step6: using 9-feature intensity model"
else
    LABELED="${LABELED_4F}"
    MODEL="${MODEL_4F}"
    FEATS="bone_surface_dist_um,area_px2,circularity,bbox_eccentricity"
    echo "step6: falling back to 4-feature model (intensity artefacts not found)"
fi

python3 - <<PY
import pickle, pandas as pd
from pathlib import Path
labeled = pd.read_csv('${LABELED}')
model = pickle.loads(Path('${MODEL}').read_bytes())
feats = '${FEATS}'.split(',')
X = labeled[feats].to_numpy()
labeled['predicted_prob']  = model.predict_proba(X)[:, 1]
label_map = {0: 'osteocyte', 1: 'osteoblast'}
labeled['predicted_label'] = [label_map[int(p)] for p in model.predict(X)]
labeled.to_csv('${MERGED}', index=False)
print(f'Wrote {len(labeled):,} rows to ${MERGED} (features: {feats})')
PY

# step5_predictions_csv prefers the 9-feature intensity predictions when
# predict_full_dataset has been run; otherwise the 4-feature path; else "".
PREDS_INT="${PROD_ROOT}/step5/predictions_intensity/predicted_cell_counts.csv"
PREDS_4F="${PROD_ROOT}/step5/predictions/predicted_cell_counts.csv"
if   [[ -f "${PREDS_INT}" ]]; then PREDS_CSV="${PREDS_INT}"
elif [[ -f "${PREDS_4F}"  ]]; then PREDS_CSV="${PREDS_4F}"
else PREDS_CSV=""
fi

python3 - <<PY
import sys
sys.path.insert(0, 'pipeline/step6_statistics')
import step6_utils
from pathlib import Path

cfg = {
    'step6_counts_csv':       '${PROD_ROOT}/step6/cell_counts_compiled.csv',
    'step4_eval_csv':         '${PROD_ROOT}/step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv',
    'step5_nuclei_csv':       '${MERGED}',
    'step5_predictions_csv':  '${PREDS_CSV}',
    'timing_csv':             '${PROD_ROOT}/step3/timing_original_hovernet.csv',
    'output_dir':             '${OUTPUT_DIR}',
    # Exclusion list, matched through the internal mapping.
    'excluded_slides':        '${REPO_ROOT}/pipeline/excluded_slides.csv',
    'slide_id_mapping_csv':   '${REPO_ROOT}/pub/data/private_name_mapping.csv',
}
print('=== Config ===')
for k, v in cfg.items():
    exists = '[OK]' if Path(v).exists() else '[missing]'
    print(f'  {k:22s} {exists}  {v}')
print()
print('=== Running step6_utils.run_comparison ===')
results = step6_utils.run_comparison(cfg)
print()
print('=== Outputs ===')
for k, v in results.items():
    print(f'  {k:30s} {v}')
PY

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT_DIR}/"
