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
# 14_run_band_sensitivity_sweep.sh — training-band sensitivity sweep
# =============================================================================
#
# Re-runs Step 5 LOO-CV + permutation test at 5 surface-band values
# (0, 5, 10, 20, 40 µm) for BOTH the 4-feature baseline and the shipped
# 9-feature intensity logistic. The output table anchors the 40 µm
# locked default against reviewer concerns of band cherry-picking.
#
# Rationale: `pub/to_do.md → Classifier band-sensitivity validation
# (reviewer defense)`. Short version — the published LOO AUC (9-feature
# 0.9693, 4-feature 0.874) was computed at the 40 µm training band.
# A reviewer can reasonably ask why 40. If the sweep shows AUC robust
# across bands, the 40 µm choice is defensible as a biologically
# motivated default (roughly one nucleus diameter above bone surface);
# if AUC peaks at 40 and collapses elsewhere, that's evidence of bias
# we'd need to flag in the manuscript.
#
# Expected output shape (filled in post-run):
#   | band_um | 4feat AUC | 9feat AUC |
#   |--------:|----------:|----------:|
#   | 0       | ???       | ???       |
#   | 5       | ???       | ???       |
#   | 10      | ???       | ???       |
#   | 20      | ???       | ???       |
#   | 40      | 0.874 ✓   | 0.969 ✓   |
#
# Runtime: ~80 min per band-feature combo (20 min LOO + 60 min 200-
# perm) × 10 combos ≈ 13 hours sequential. Submit as a weekend job or
# split across nodes by calling the Python driver 10 times with
# different --bands values on separate sbatch submissions.
#
# Usage:
#   sbatch paper/cluster_jobs/step5/14_run_band_sensitivity_sweep.sh
#
# Fast variant (LOO only, no permutations, ~3.5 hours):
#   sbatch --export=ALL,N_PERM=0 paper/cluster_jobs/step5/14_run_band_sensitivity_sweep.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --job-name=step5_band_sweep
#SBATCH --output=/path/to/your/data/claude/debug/step5/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step5/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
# Exclusion list: public slide IDs, matched through the internal
# mapping because production files carry internal names.
EXCLUDED_SLIDES="${REPO_ROOT}/pipeline/excluded_slides.csv"
SLIDE_ID_MAPPING_CSV="${REPO_ROOT}/pub/data/private_name_mapping.csv"
LABELED="/path/to/your/data/osteovision/step5/training/labeled_with_intensity.csv"
OUTPUT_DIR="/path/to/your/data/osteovision/step5/band_sensitivity"
BANDS="${BANDS:-0,5,10,20,40}"
N_PERM="${N_PERM:-200}"
DONOR_CSV="/path/to/your/data/osteovision/donor_metadata.csv"  # slide_id -> donor_id (never derived from the slide name)

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step5

echo "======================================================="
echo "  OsteoVision — Step 5 training-band sensitivity sweep"
echo "  Script: 14_run_band_sensitivity_sweep.sh"
echo "======================================================="
echo "Node        : $(hostname)"
echo "Started     : $(date)"
echo "Input CSV   : ${LABELED}"
echo "Output dir  : ${OUTPUT_DIR}"
echo "Bands (µm)  : ${BANDS}"
echo "Perms/combo : ${N_PERM}"
echo ""

cd "${REPO_ROOT}"
python3 paper/analyses/band_sensitivity_sweep.py \
    --labeled-csv "${LABELED}" \
    --excluded-slides "${EXCLUDED_SLIDES}" \
    --slide-id-mapping-csv "${SLIDE_ID_MAPPING_CSV}" \
    --donor-csv "${DONOR_CSV}" \
    --output-dir "${OUTPUT_DIR}" \
    --bands "${BANDS}" \
    --n-perm "${N_PERM}"

echo ""
echo "Finished: $(date)"
echo ""
echo "Summary:"
cat "${OUTPUT_DIR}/band_sensitivity_summary.csv"
