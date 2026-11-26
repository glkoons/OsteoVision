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
# 15_run_cohort_band_dropout_diag.sh — cohort dropout quantification for the
# symmetric versus asymmetric inference zone.
# =============================================================================
#
# Per slide, count how many HoVer-Net detections each filter stage drops:
#   - in-bone versus marrow side
#   - <= 40 µm versus > 40 µm of the bone surface
# and, for slides with expert osteocyte dots, measure how often the deep
# in-bone detections that a symmetric 40 µm zone would hide match a real
# osteocyte dot within 10 µm. This recovery rate is the cohort-level
# evidence for the asymmetric inference zone (manuscript Methods, Step 5).
#
# Inputs (set the paths below):
#   - manifest:  a CSV with the columns slide_id and donor_id (for example
#                the Step 6 cell_counts_compiled.csv)
#   - JSONs:     <json-root>/<slide_id>/json/<slide_id>.json or
#                <json-root>/<slide_id>.json (precomputed_public/hovernet_json)
#   - bone mask: <mask-root>/<slide_id>_bone.tif (precomputed_public/tissue_masks)
#   - WSI:       <wsi-root>/<slide_id>/<slide_id>.mrxs
#   - GT XML:    <gt-root>/<slide_id>.xml
#
# Output: one CSV row per slide, written incrementally; rows already in the
# output are skipped, so a timed-out job can be resubmitted.
#
# Runtime: about 40 s to 7 min per slide, dominated by the distance
# transform on the bone-mask page; about 1 to 36 h for 310 slides on one
# node, depending on the CPU.
#
# Usage:
#   sbatch paper/cluster_jobs/step5/15_run_cohort_band_dropout_diag.sh
#   sbatch --export=ALL,LIMIT=5 paper/cluster_jobs/step5/15_run_cohort_band_dropout_diag.sh   (5 slides)
# =============================================================================

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --job-name=step5_band_dropout_diag
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
DATASET="/path/to/your/data/dataset/public_310"

MANIFEST="/path/to/your/data/osteovision/step6/cell_counts_compiled_310_public.csv"
JSON_ROOT="${DATASET}/precomputed_public/hovernet_json"
MASK_ROOT="${DATASET}/precomputed_public/tissue_masks"
WSI_ROOT="${DATASET}/images"
GT_ROOT="${DATASET}/annotations"

OUT_DIR="/path/to/your/data/osteovision/step5/band_dropout_diag"
OUT_CSV="${OUT_DIR}/per_slide_dropouts.csv"

mkdir -p "${OUT_DIR}" "${REPO_ROOT}/debug/step5"

echo "==============================================================="
echo "  OsteoVision — Step 5 cohort band-dropout diagnostic"
echo "==============================================================="
echo "Node        : $(hostname)"
echo "Started     : $(date)"
echo "Manifest    : ${MANIFEST}"
echo "Output CSV  : ${OUT_CSV}"
echo "LIMIT       : ${LIMIT:-(none)}"
echo ""

cd "${REPO_ROOT}"

LIMIT_FLAG=""
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_FLAG="--limit ${LIMIT}"
fi

python3 paper/analyses/cohort_band_dropout_diag.py \
    --manifest "${MANIFEST}" \
    --json-root "${JSON_ROOT}" \
    --mask-root "${MASK_ROOT}" \
    --wsi-root "${WSI_ROOT}" \
    --gt-root "${GT_ROOT}" \
    --out "${OUT_CSV}" \
    ${LIMIT_FLAG}

echo ""
echo "Finished    : $(date)"
