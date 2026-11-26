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
# 03_test_analysis_enroot.sh
# OsteoVision Pipeline — osteovision-analysis SLURM/enroot validation
# =============================================================================
#
# PURPOSE:
#   Validate that docker.io/glkoons/osteovision-analysis:v1.5.1
#   pulls correctly via pyxis/enroot on a Slurm compute node and runs the
#   offline pytest suite. This is the final gate before declaring the
#   analysis image production-ready on the cluster.
#
# USAGE:
#   sbatch examples/slurm/test_analysis_container.sh
#
# Output lands at:
#   /path/to/your/data/claude/debug/analysis_enroot/
#     test_analysis-<jobid>.out
#     test_analysis-<jobid>.err
# (a shared filesystem)
#
# Wall time is 30 min to absorb the first-time enroot image import
# (23 GB image; observed 10 min was insufficient on 2026-04-14 job 797361).
# =============================================================================

#SBATCH --job-name=test_analysis
#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"
#SBATCH --output=/path/to/your/data/claude/debug/analysis_enroot/test_analysis-%j.out
#SBATCH --error=/path/to/your/data/claude/debug/analysis_enroot/test_analysis-%j.err

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"

echo "======================================================="
echo "osteovision-analysis enroot validation"
echo "Script: 03_test_analysis_enroot.sh"
echo "Job ID: ${SLURM_JOB_ID:-n/a}    Node: $(hostname)"
echo "Date:   $(date -Iseconds)"
echo "======================================================="

echo ""
echo "=== Container identity ==="
cat /etc/os-release | grep -E '^(NAME|VERSION)='
python3 --version

echo ""
echo "=== Imports (all step utils) ==="
python3 - <<PYEOF
import sys
for p in ['${REPO_ROOT}/pipeline/step1_roi',
          '${REPO_ROOT}/pipeline/step3_cells',
          '${REPO_ROOT}/pipeline/step4_detection_eval',
          '${REPO_ROOT}/pipeline/step5_classification',
          '${REPO_ROOT}/pipeline/step6_statistics']:
    sys.path.insert(0, p)
import step1_utils, step3_utils, step4_utils, step5_utils, step6_utils
print("all step utils imported OK")
PYEOF

echo ""
echo "=== pytest (offline suites) ==="
python3 -m pytest -q \
    ${REPO_ROOT}/pipeline/step2_bone/test_step2.py \
    ${REPO_ROOT}/pipeline/step3_cells/test_step3.py \
    ${REPO_ROOT}/pipeline/step3_cells/test_step3_hovernet_eval.py \
    ${REPO_ROOT}/pipeline/step4_detection_eval/test_step4.py \
    ${REPO_ROOT}/pipeline/step5_classification/test_step5.py

echo ""
echo "======================================================="
echo "VALIDATION COMPLETE — $(date -Iseconds)"
echo "======================================================="
