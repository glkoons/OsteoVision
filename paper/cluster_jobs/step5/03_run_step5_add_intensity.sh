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
# 03_run_step5_add_intensity.sh — per-nucleus H&E intensity features
# =============================================================================
#
# Reads the production labeled_nuclei_filtered.csv, opens each of the 310
# WSIs via OpenSlide, extracts a small patch around every nucleus
# centroid, runs fixed Ruifrok & Johnston H&E unmixing, and writes the
# augmented CSV with 6 new columns: H_mean, H_std, E_mean, E_std,
# HE_ratio, patch_mean_intensity.
#
# A diagnostic showed that one donor (the worst LOO-CV donor, AUC
# 0.76) has genuine biological overlap in distance-to-surface between
# osteoblasts and osteocytes — consistent with active bone remodeling.
# Intensity (basophilic OB vs eosinophilic OC) should still separate
# them even when distance does not.
#
# Expected runtime: ~2-4 h across 310 slides, CPU-only.
#
# Usage:
#   sbatch paper/cluster_jobs/step5/03_run_step5_add_intensity.sh
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=step5_intensity
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
# Exclusion list: public slide IDs, matched through the internal
# mapping because production files carry internal names.
EXCLUDED_SLIDES="${REPO_ROOT}/pipeline/excluded_slides.csv"
SLIDE_ID_MAPPING_CSV="${REPO_ROOT}/pub/data/private_name_mapping.csv"
INPUT_CSV="/path/to/your/data/osteovision/step5/training/labeled_nuclei_filtered.csv"
OUTPUT_CSV="/path/to/your/data/osteovision/step5/training/labeled_with_intensity.csv"
WSI_ROOT="/path/to/wsi/dataset/images"

echo "======================================================="
echo "  OsteoVision — Step 5 intensity-feature extraction"
echo "  Script: 03_run_step5_add_intensity.sh"
echo "======================================================="
echo "Input CSV      : ${INPUT_CSV}"
echo "WSI root       : ${WSI_ROOT}"
echo "Output CSV     : ${OUTPUT_CSV}"
echo "Node           : $(hostname)"
echo "Started        : $(date)"
echo ""

cd "${REPO_ROOT}"
python3 paper/analyses/step6_add_intensity.py \
    --labeled-csv "${INPUT_CSV}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --slide-id-mapping-csv "${SLIDE_ID_MAPPING_CSV}" \
    --wsi-root "${WSI_ROOT}" \
    --output "${OUTPUT_CSV}" \
    --patch-px 32 \
    --level 1

echo ""
echo "Finished: $(date)"
ls -lh "${OUTPUT_CSV}"
