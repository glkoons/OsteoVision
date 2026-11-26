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
# 01_osteoclast_spatial_summary.sh — Osteoclast descriptive spatial analysis
# =============================================================================
#
# Computes bone surface distances for osteoclast polygon centroids
# across all slides of the 310-slide dataset that carry osteoclast annotations. Produces a
# supplementary table for the manuscript.
#
# Expected runtime: ~30-60 min (52 slides × distance map computation)
#
# Usage:
#   sbatch paper/cluster_jobs/step6/02_osteoclast_spatial_summary.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=oc_spatial
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
# Runs on the published 310-slide dataset under its public slide IDs.
DATASET_310="/path/to/your/data/dataset/public_310"
XML_ROOT="${DATASET_310}/annotations"
WSI_ROOT="${DATASET_310}/images"
# Step 2 masks come from the deposit; the Step 1 ROI masks exist only under
# internal names, so make_public310_view.py links them under the public IDs.
VIEW_ROOT="/path/to/your/data/osteovision/public310_view"
EXCLUDED_SLIDES="${REPO_ROOT}/pipeline/excluded_slides.csv"   # shipped empty list
DONOR_CSV="/path/to/your/data/osteovision/p3_rerun_310/inputs/C/donor_metadata_310_public.csv"  # slide_id -> donor_id
OUTPUT_DIR="/path/to/your/data/osteovision/step6_310/osteoclast_summary"

echo "======================================================="
echo "  OsteoVision — Osteoclast spatial summary"
echo "  Script: 02_osteoclast_spatial_summary.sh"
echo "======================================================="
echo "Node   : $(hostname)"
echo "Started: $(date)"

mkdir -p "${OUTPUT_DIR}"
mkdir -p /path/to/your/data/claude/debug/step6

cd "${REPO_ROOT}"
python3 paper/cluster_jobs/step6/make_public310_view.py \
    --mapping "${REPO_ROOT}/pub/data/private_name_mapping.csv" \
    --deposit-masks "${DATASET_310}/precomputed_public/tissue_masks" \
    --roi-masks /path/to/your/data/osteovision/step1/roi_masks \
    --out "${VIEW_ROOT}"

python3 paper/analyses/osteoclast_spatial_summary.py \
    --xml-root "${XML_ROOT}" \
    --masks-root "${VIEW_ROOT}" \
    --wsi-root "${WSI_ROOT}" \
    --donor-csv "${DONOR_CSV}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --output-dir "${OUTPUT_DIR}"

echo ""
echo "Finished: $(date)"
