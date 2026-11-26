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
# De-identify the 310 cohort slides for the deposit.
# One array task per slide; scripts/release/p7_deidentify_batch.py does the work and the verification.
#
#   Pilot (no deletion):  sbatch --array=0,1 paper/cluster_jobs/p7/01_deidentify_310.sh
#   Batch:                DELETE_SOURCE=1 sbatch --array=0-309%10 paper/cluster_jobs/p7/01_deidentify_310.sh
#
# DELETE_SOURCE=1 removes each staging slide folder after its copy PASSED (the staging tree
# may then be replaced). The archive is mounted read-only in practice and never written.
#SBATCH --job-name=p7_deid
#SBATCH --qos=low
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/your/data/osteovision/private/p7_deid_310/logs/%A_%a.out
#SBATCH --container-image="<your_registry>#glkoons/osteovision-analysis:v1.5.1"
#SBATCH --container-mounts="/path/to/your/data:/path/to/your/data,/path/to/wsi/dataset:/path/to/wsi/dataset"
set -euo pipefail
export PYTHONNOUSERSITE=1
REPO=/path/to/your/data/claude
EXTRA=()
if [ "${DELETE_SOURCE:-0}" = "1" ]; then EXTRA+=(--delete-source); fi
python3 "${REPO}/scripts/release/p7_deidentify_batch.py" \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --mapping "${REPO}/pub/data/private_name_mapping.csv" \
    --staging-images /path/to/your/data/dataset/public/images \
    --archive-images /path/to/wsi/dataset/images \
    --out-images /path/to/your/data/dataset/public_310/images \
    --key-dir /path/to/your/data/osteovision/private/p7_deid_310 \
    ${EXTRA[@]+"${EXTRA[@]}"}
