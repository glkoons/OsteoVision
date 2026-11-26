# =============================================================================
# Dockerfile — CPU Analysis Environment (with Jupyter)
# OsteoVision Pipeline — Steps 1, 3, 4, 5, 6
# =============================================================================
#
# Builds a self-contained image for all CPU-based analysis steps:
#   Step 1 — ROI alignment and coordinate mapping
#   Step 3 — HoVer-Net evaluation and bone-surface distance mapping
#   Step 4 — Detection evaluation against expert annotations
#   Step 5 — Cell-type classification (nine-feature logistic regression)
#   Step 6 — Statistics (cell counts, GEE models, comparison)
#
# The image includes Jupyter, all Python dependencies, and the pipeline code.
# Users mount their data folder, open Jupyter in a browser, and run notebooks.
# No conda, pip, or terminal commands required.
#
# This image does NOT include PyTorch or GPU libraries.
# Use osteovision-boneseg for Step 2 (bone segmentation).
#
# -----------------------------------------------------------------------------
# BUILD
# -----------------------------------------------------------------------------
# IMPORTANT: Run from the repository root, with pipeline/ as the context:
#
#   cd /path/to/osteovision-repo
#   docker build -f docker/step1_analysis/Dockerfile -t osteovision-analysis pipeline/
#
# This is needed so Docker can COPY the step directories into the image.
#
# PUSH (replace <registry> with your registry URL):
#   docker tag  osteovision-analysis <registry>/osteovision-analysis:<tag>
#   docker push <registry>/osteovision-analysis:<tag>
#
# -----------------------------------------------------------------------------
# RUN — Jupyter (recommended for interactive use)
# -----------------------------------------------------------------------------
# Mount your data folder and open Jupyter in a browser:
#
#   docker run --rm -p 8888:8888 \
#       -v /path/to/your/data:/data \
#       osteovision-analysis
#
# Then open the URL printed in the terminal (http://127.0.0.1:8888/...).
# The notebooks are in /app/step1_roi/, /app/step3_cells/, etc.
# Edit ONLY the first cell of each notebook (set paths to /data/...) and
# click Cell → Run All.
#
# -----------------------------------------------------------------------------
# RUN — CLI (for scripted / HPC use)
# -----------------------------------------------------------------------------
# Run a specific step's utility module directly:
#
#   docker run --rm \
#       -v /path/to/your/data:/data \
#       --entrypoint python \
#       osteovision-analysis \
#       /app/step5_classification/step5_utils.py --config /data/config.yaml
#
# On SLURM (Enroot/Pyxis):
#   #SBATCH --container-image="<registry>#osteovision-analysis:v1.5.1"
#   #SBATCH --container-mounts=/path/to/your/cluster_data:/path/to/your/cluster_data
#
# -----------------------------------------------------------------------------
# NOTES
# -----------------------------------------------------------------------------
#   - OpenSlide is installed via both apt (system fallback) and openslide-bin
#     (pip wheel, bundles OpenSlide 4.x, takes precedence).
#   - numpy pinned to <2 for ABI compatibility with pre-compiled packages.
#   - MPLBACKEND=Agg prevents matplotlib from opening display windows on
#     headless servers and HPC nodes.
# =============================================================================

# Base image digest-pinned 2026-04-16 for supply-chain hardening. The
# tag `python:3.11-slim` is mutable on Docker Hub; pinning by SHA-256
# guarantees bit-identical rebuilds for the paper's release tag.
# To re-pin after a legitimate upstream update:
#   bash scripts/pin_docker_bases.sh --apply
# (or resolve the digest via the Docker Hub registry API; see that
# script's comments for the curl recipe that works without a local
# docker daemon).
FROM python:3.11-slim@sha256:233de06753d30d120b1a3ce359d8d3be8bda78524cd8f520c99883bfe33964cf

LABEL maintainer="OsteoVision Pipeline"
LABEL description="CPU analysis environment with Jupyter for Steps 1, 3, 4, 5, 6"

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------
# libopenslide-dev: OpenSlide C library fallback (apt = 3.4.1).
# openslide-bin in requirements.txt bundles OpenSlide 4.x and takes
# precedence, so the apt package is a harmless fallback only.
# libgl1: indirect dependency of matplotlib/PIL on some base images.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide-dev \
        libgl1 \
        && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Python dependencies (install before code for better layer caching)
# ---------------------------------------------------------------------------
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ---------------------------------------------------------------------------
# Copy pipeline code into the image
# ---------------------------------------------------------------------------
# Each step directory contains the notebook (.ipynb), utility module, and
# config template. Users open the notebooks in Jupyter and only edit the
# first cell (paths). Build context is the pipeline/ directory.

# Six-step layout (v1.5.1). Test files and caches are dropped by
# pipeline/.dockerignore. The published image (docker.io/glkoons/
# osteovision-analysis:v1.5.1) was built on the Computational Pathology Group pathology base, which
# adds ASAP 2.2.0 and the trained classifier file; this generic image has
# neither. Without ASAP, code paths that need multiresolutionimageinterface
# (for example step2_utils) do not run; train the classifier with Step 5
# or pull the published image.
COPY slide_exclusion.py excluded_slides.csv notebook_paths.py /app/
COPY step1_roi/             /app/step1_roi/
COPY step2_bone/            /app/step2_bone/
COPY step3_cells/           /app/step3_cells/
COPY step4_detection_eval/  /app/step4_detection_eval/
COPY step5_classification/  /app/step5_classification/
COPY step6_statistics/      /app/step6_statistics/

# ---------------------------------------------------------------------------
# Runtime environment
# ---------------------------------------------------------------------------
# Use non-interactive matplotlib backend — no display available on HPC nodes
ENV MPLBACKEND=Agg

# Flush Python output immediately so progress lines appear in SLURM logs
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# ---------------------------------------------------------------------------
# Default entrypoint: launch Jupyter Lab
# ---------------------------------------------------------------------------
# --ip=0.0.0.0: listen on all interfaces (required for Docker port mapping)
# --no-browser: don't try to open a browser inside the container
# --allow-root: Docker runs as root by default
# --notebook-dir=/app: start in the pipeline code directory
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root", "--notebook-dir=/app"]
