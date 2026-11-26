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
# 13_run_radius_sensitivity.sh — Full matching radius sensitivity sweep
# =============================================================================
#
# Runs BOTH step 4 detection evaluation AND step 5 LOO-CV at 5 radii
# (5, 7.5, 10, 12.5, 15 um). Full robustness check for the manuscript.
#
# Expected runtime: ~25-75 hours (step 4 ~5-15h/radius × 5 + step 5
# ~10-30 min/radius × 5). Designed for a weekend batch job.
#
# Output: radius_sweep_summary.csv with micro-averaged detection
# P/R/F1 and LOO-CV AUC at each radius.
#
# Usage:
#   sbatch 13_run_radius_sensitivity.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=radius_sweep
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.4"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
STEP4_CONFIG="${REPO_ROOT}/pipeline/step4_detection_eval/config_production.yaml"
STEP5_CONFIG="${REPO_ROOT}/pipeline/step5_classification/config_production_intensity.yaml"
OUTPUT="/path/to/your/data/osteovision/step5/radius_sweep"
DONOR_CSV="/path/to/your/data/osteovision/donor_metadata.csv"  # slide_id -> donor_id (never derived from the slide name)

echo "======================================================="
echo "  OsteoVision — Matching radius sensitivity sweep"
echo "  (Step 4 detection + Step 5 classifier, 5 radii)"
echo "  Script: 13_run_radius_sensitivity.sh"
echo "======================================================="
echo "Step4 config: ${STEP4_CONFIG}"
echo "Step5 config: ${STEP5_CONFIG}"
echo "Output      : ${OUTPUT}"
echo "Node        : $(hostname)"
echo "Started     : $(date)"
echo ""

mkdir -p "${OUTPUT}" /path/to/your/data/claude/debug/step5

cd "${REPO_ROOT}"
python3 paper/analyses/radius_sensitivity_sweep.py \
    --step4-config "${STEP4_CONFIG}" \
    --step5-config "${STEP5_CONFIG}" \
    --output-dir "${OUTPUT}" \
    --donor-csv "${DONOR_CSV}" \
    --radii 5.0,7.5,10.0,12.5,15.0

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT}/"
echo ""
echo "Summary:"
cat "${OUTPUT}/radius_sweep_summary.csv"
