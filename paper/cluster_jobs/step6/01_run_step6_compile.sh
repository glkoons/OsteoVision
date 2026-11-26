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
# 01_run_step6_compile.sh — Compile cell counts CSV for Step 6 sex-age analysis
# =============================================================================
#
# Runs pipeline/step6_statistics/compile_cell_counts.py against the production
# annotations and bone area CSV. Produces cell_counts_compiled.csv which is
# the input for the GEE analysis in step6_statistics.ipynb.
#
# IMPORTANT: compile_cell_counts.py SKIPS slides that have no GT dot
# annotations (Osteocytes/Osteoblasts) — currently that means only the 3
# three annotated slides will produce rows. The full 15-donor analysis
# requires that the user manually annotate dots in the remaining slides
# (or that step 5 predictions feed into a separate per-slide cell density
# table downstream).
#
# Inputs:
#   xml_dir       /path/to/wsi/dataset/annotations
#   donor_csv     /path/to/your/data/osteovision/donor_metadata.csv
#   bone_area_csv /path/to/your/data/osteovision/step2/bone_area.csv
#
# Output:
#   /path/to/your/data/osteovision/step6/cell_counts_compiled.csv
#
# Usage:
#   sbatch 01_run_step6_compile.sh
#
# Prerequisites:
#   - Step 2 bone_area.csv exists (run paper/cluster_jobs/step2/04_compute_bone_area.sh first)
#   - donor_metadata.csv copied to the cluster
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=step6_compile
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
# Exclusion list: public slide IDs, matched through the internal
# mapping because production files carry internal names.
EXCLUDED_SLIDES="${REPO_ROOT}/pipeline/excluded_slides.csv"
SLIDE_ID_MAPPING_CSV="${REPO_ROOT}/pub/data/private_name_mapping.csv"
COMPILE_SCRIPT="${REPO_ROOT}/pipeline/step6_statistics/compile_cell_counts.py"

XML_DIR="/path/to/your/data/dataset/public_310/annotations"  # 310 public-ID annotations
DONOR_CSV="/path/to/your/data/osteovision/p3_rerun_310/inputs/C/donor_metadata_310_public.csv"  # 310-slide table
BONE_AREA_CSV="/path/to/your/data/osteovision/p3_rerun_310/inputs/C/bone_area_310_public.csv"
OUTPUT_DIR="/path/to/your/data/osteovision/step6_310"
OUTPUT_CSV="${OUTPUT_DIR}/cell_counts_compiled.csv"

echo "======================================================="
echo "  OsteoVision — Step 6 cell count compilation"
echo "  Script: 01_run_step6_compile.sh"
echo "======================================================="
echo "XML dir       : ${XML_DIR}"
echo "Donor CSV     : ${DONOR_CSV}"
echo "Bone area CSV : ${BONE_AREA_CSV}"
echo "Output        : ${OUTPUT_CSV}"
echo "Node          : $(hostname)"
echo "Started       : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step6

# Sanity checks
for F in "${COMPILE_SCRIPT}" "${DONOR_CSV}" "${BONE_AREA_CSV}"; do
    if [[ ! -f "${F}" ]]; then
        echo "ERROR: required file not found: ${F}"
        exit 1
    fi
done
if [[ ! -d "${XML_DIR}" ]]; then
    echo "ERROR: XML directory not found: ${XML_DIR}"
    exit 1
fi

python3 "${COMPILE_SCRIPT}" \
    --xml_dir "${XML_DIR}" \
    --donor_csv "${DONOR_CSV}" \
    --excluded_slides "${EXCLUDED_SLIDES}" \
    --slide_id_mapping_csv "${SLIDE_ID_MAPPING_CSV}" \
    --output "${OUTPUT_CSV}" \
    --bone_area_csv "${BONE_AREA_CSV}" \
    --bone_label 2 \
    --dot_groups Osteocytes Osteoblasts

echo ""
echo "Finished: $(date)"
echo ""
if [[ -f "${OUTPUT_CSV}" ]]; then
    echo "Output rows:"
    wc -l "${OUTPUT_CSV}"
    echo ""
    echo "First 5 rows:"
    head -5 "${OUTPUT_CSV}"
fi
