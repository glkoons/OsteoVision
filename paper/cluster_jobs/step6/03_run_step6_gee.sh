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
# 03_run_step6_gee.sh — Step 6 GEE analysis (sex/age effects)
# =============================================================================
#
# Runs the Negative Binomial GEE analysis on the compiled cell counts CSV
# from 01_run_step6_compile.sh. Produces effect_sizes.csv, publication
# figures (violin, heatmap, CLR scatter), and a processing log.
#
# This analysis uses GT annotations directly — it does NOT depend on
# step 3 (HoVer-Net) completion. Can be run as soon as step 6 compilation
# is done.
#
# Input:
#   /path/to/your/data/osteovision/step6/cell_counts_compiled.csv
#
# Output:
#   /path/to/your/data/osteovision/step6/analysis/
#     - effect_sizes.csv       (rate ratios for sex/age by cell type)
#     - violin_density.png     (cell density by sex)
#     - correlation_heatmap.png
#     - clr_scatter.png        (compositional analysis)
#     - step6_analysis.log
#
# Usage:
#   sbatch 03_run_step6_gee.sh
#
# =============================================================================

#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=step6_gee
#SBATCH --output=/path/to/your/data/claude/debug/step6/slurm-%j-%x.out
#SBATCH --error=/path/to/your/data/claude/debug/step6/slurm-%j-%x.err
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"

set -euo pipefail

export PYTHONNOUSERSITE=1

REPO_ROOT="/path/to/your/data/claude"
INPUT_CSV="/path/to/your/data/osteovision/p3_rerun_310/inputs/C/cell_counts_compiled_310.csv"  # 310-slide table
OUTPUT_DIR="/path/to/your/data/osteovision/step6_310/analysis"

echo "======================================================="
echo "  OsteoVision — Step 6 GEE analysis (sex/age effects)"
echo "  Script: 03_run_step6_gee.sh"
echo "======================================================="
echo "Input    : ${INPUT_CSV}"
echo "Output   : ${OUTPUT_DIR}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo ""

mkdir -p "${OUTPUT_DIR}" /path/to/your/data/claude/debug/step6

# Install missing Python dependencies
echo "Installing Python dependencies..."
pip install --quiet statsmodels scikit-learn 2>&1 | tail -3
echo ""

if [[ ! -f "${INPUT_CSV}" ]]; then
    echo "ERROR: input CSV not found at ${INPUT_CSV}"
    echo "Run 01_run_step6_compile.sh first."
    exit 1
fi

echo "Input rows: $(wc -l < ${INPUT_CSV})"
echo ""

python3 - <<PYEOF
import sys, logging
sys.path.insert(0, '${REPO_ROOT}/pipeline/step6_statistics')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)

import step6_gee as step6_utils

config = {
    "input_csv":       "${INPUT_CSV}",
    "output_dir":      "${OUTPUT_DIR}",
    "donor_col":       "donor_id",
    "sex_col":         "sex",
    "age_col":         "age",
    "block_col":       "block_id",
    "slide_col":       "slide_id",
    "bone_area_col":   "bone_area_mm2",
    "cell_type_cols":  ["Osteocytes", "Osteoblasts"],
    "nb_alpha":        1.0,
    "gee_maxiter":     200,
    "ci_multiplier":   1.96,
    "age_scale_years": 10,
    "figure_dpi":      300,
    # Figure-spec sex palette (paper/figures/figure_specs.md §Sex differences).
    "colors_sex":      {"F": "#009E73", "M": "#0072B2"},
    "clr_pseudocount": 0.5,
    # Exclusion list, matched through the internal mapping.
    "excluded_slides":      "${REPO_ROOT}/pipeline/excluded_slides.csv",
    "slide_id_mapping_csv": "${REPO_ROOT}/pub/data/private_name_mapping.csv",
}

print("=== Running GEE analysis ===")
results = step6_utils.run_analysis(config)
print()

print("=== Rate Ratios ===")
age_scale = int(config.get('age_scale_years', 10))
rr_age_key     = f"RR_age_{age_scale}y"
rr_age_lo_key  = f"RR_age_{age_scale}y_lo"
rr_age_hi_key  = f"RR_age_{age_scale}y_hi"
for r in results:
    ct = r.get('cell_type', '?')
    n  = r.get('n_obs', 0)
    ok = r.get('converged', False)
    print(f"\n{ct} (n={n}, converged={ok}):")
    if 'RR_sex_F' in r:
        print(f"  Sex (F vs M):     RR={r['RR_sex_F']:.3f} "
              f"({r['RR_sex_F_lo']:.3f}-{r['RR_sex_F_hi']:.3f})")
    if rr_age_key in r:
        print(f"  Age (per {age_scale}y):   RR={r[rr_age_key]:.3f} "
              f"({r[rr_age_lo_key]:.3f}-{r[rr_age_hi_key]:.3f})")

print()
print(f"Outputs written to: ${OUTPUT_DIR}")
PYEOF

echo ""
echo "Finished: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT_DIR}/" 2>/dev/null
