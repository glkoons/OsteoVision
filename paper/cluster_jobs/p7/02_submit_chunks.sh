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
# Submit the remaining chunks of paper/cluster_jobs/p7/01_deidentify_310.sh within the account limits
# (MaxSubmitJobs 100, MaxJobs 8 per user, read with sacctmgr on 2026-10-05). Run on the cluster login node with nohup:
#   nohup bash paper/cluster_jobs/p7/02_submit_chunks.sh > /path/to/your/data/osteovision/private/p7_deid_310/logs/chain.log 2>&1 &
# Waits until no p7_deid task is queued or running, then submits the next chunk. Light: one squeue every 2 minutes.
set -u
cd /path/to/your/data/claude
for CHUNK in 100-199 200-299 300-309; do
    while [ "$(squeue -u <your_user> -h -n p7_deid | wc -l)" != "0" ]; do sleep 120; done
    echo "$(date -u +%FT%TZ) submitting ${CHUNK}"
    DELETE_SOURCE=1 sbatch --array="${CHUNK}%8" paper/cluster_jobs/p7/01_deidentify_310.sh
    sleep 30
done
echo "$(date -u +%FT%TZ) all chunks submitted"
