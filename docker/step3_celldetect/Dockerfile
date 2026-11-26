# =============================================================================
# Dockerfile — Step 3: Nuclear Detection (Original Public HoVer-Net)
# OsteoVision Pipeline — osteovision-celldetect
# =============================================================================
#
# Wraps the ORIGINAL public HoVer-Net implementation (Graham et al. 2019,
# https://github.com/vqdang/hover_net) with PanNuke pretrained weights.
#
# This image is fully self-contained: no additional installs, no conda,
# no pip.  The user mounts their data folder and runs a single command.
#
# IMPORTANT: This uses the unmodified public HoVer-Net repo for
# transparency and reproducibility.  For the actual research, Joey
# Spronck's optimized scheduler version was used for computational
# efficiency.  Both produce equivalent detections (verified on test set).
#
# -----------------------------------------------------------------------------
# BUILD (on a Linux Docker host — NOT on Windows Docker Desktop, which
# has been observed to push 0-byte / digest-mismatched images to this
# private registry)
# -----------------------------------------------------------------------------
#   # 1. Prepare build context (see prepare_build_context.sh)
#   # 2. scp build context to the build host:
#   scp -r celldetect_build/ <user>@<build-host>:~/celldetect_build/
#
#   # 3. SSH to the build host and build:
#   ssh <user>@<build-host>
#   cd ~/celldetect_build
#   docker build -t <registry>/<namespace>/osteovision-celldetect:v1.2 .
#   docker push <registry>/<namespace>/osteovision-celldetect:v1.2
#
# RUN (SLURM):
#   See test/run_hovernet_original.sh for the full SLURM submission script.
#
# =============================================================================

# Base: PyTorch 1.13.1 + CUDA 11.6, needed for Ampere GPUs (sm_86).
# The original repo specifies torch==1.6.0, but the code is standard PyTorch
# and runs without modification on 1.13.x. Older bases (1.6.0, 1.9.0) use
# Ubuntu 18.04 whose GPG keys have expired, breaking apt-get.
# v1.2: pinned numpy<2.0 (imgaug uses removed np.sctypes)
# Base image digest-pinned 2026-04-16 for supply-chain hardening — see
# docker/step1_analysis/Dockerfile for the re-pin recipe.
FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime@sha256:1e26efd426b0fecbfe7cf3d3ae5003fada6ac5a76eddc1e042857f5d049605ee

LABEL maintainer="OsteoVision Pipeline"
LABEL description="HoVer-Net nuclear detection — original public repo (Graham et al. 2019)"
LABEL hover_net.source="https://github.com/vqdang/hover_net"
LABEL hover_net.license="MIT"

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    # OpenSlide for reading WSI formats (mrxs, svs, ndpi, tif)
    openslide-tools \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    # gcc + python headers needed to compile openslide-python C extension
    gcc \
    python3-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Clone original HoVer-Net repo (pinned to specific commit)
# ---------------------------------------------------------------------------
# Pin to a known commit for reproducibility.  Update this hash if a newer
# version is needed.  The repo has been stable since 2021.
# This is the exact commit baked into the published osteovision-celldetect:v1.2
# / :latest image (the `master` tip the v1.2 build resolved to on 2026-04-14;
# re-verified inside the live container 2026-07-10 via
# `git -C /opt/hover_net rev-parse HEAD`). It matches the commit cited in
# LICENSE and CHANGELOG.md. The git metadata is removed after checkout (it
# would ship in the image otherwise); the commit is kept in
# /opt/hover_net/HOVERNET_COMMIT. The published v1.2 on Docker Hub is the
# cleaned rebuild in clean_rebuild/, which also drops the base image's conda
# package cache. Do NOT revert to a bare
# `master` ref — that would let a rebuild drift to a newer upstream tip and
# break the byte-level-identical-to-upstream reproducibility claim.
ARG HOVERNET_COMMIT=67e2ce5e3f1a64a2ece77ad1c24233653a9e0901
RUN git clone https://github.com/vqdang/hover_net.git /opt/hover_net \
    && cd /opt/hover_net \
    && git checkout ${HOVERNET_COMMIT} \
    && git rev-parse HEAD > /opt/hover_net/HOVERNET_COMMIT \
    && rm -rf /opt/hover_net/.git

WORKDIR /opt/hover_net

# ---------------------------------------------------------------------------
# Python dependencies
# ---------------------------------------------------------------------------
# The repo's requirements.txt pins old versions (numpy==1.19.1 etc.) that
# are incompatible with Python 3.10.  Install unpinned versions instead —
# the HoVerNet code uses standard APIs and works with modern packages.
RUN pip install --no-cache-dir \
    openslide-python==1.1.2 \
    "numpy<2.0" \
    docopt \
    imgaug \
    matplotlib \
    opencv-python \
    pandas \
    psutil \
    scikit-image \
    scikit-learn \
    scipy \
    tensorboard \
    tensorboardX \
    termcolor \
    tqdm

# ---------------------------------------------------------------------------
# PanNuke pretrained weights
# ---------------------------------------------------------------------------
# The user must download the PanNuke checkpoint from the "PanNuke
# checkpoint" link in the "Checkpoints" section of the upstream README
# (https://github.com/vqdang/hover_net) and place it in the build context.
# Verify it against the SHA256 in LICENSES/weight_checksums.txt. The
# weights are CC BY-NC-SA 4.0 (see THIRD_PARTY_NOTICES), not MIT.
COPY hovernet_fast_pannuke_type_tf2pytorch.tar /opt/hover_net/pretrained/

# ---------------------------------------------------------------------------
# PanNuke type info (6 cell types: 0=nolabel, 1=neoplastic, 2=inflammatory,
# 3=connective, 4=necrosis, 5=non-neoplastic epithelial)
# ---------------------------------------------------------------------------
# The repo already includes type_info.json, but we overwrite with our copy
# to ensure consistency.  The types are not used in our downstream pipeline
# (we classify osteoblasts vs osteocytes by bone surface distance, not by
# HoVerNet's cell type prediction), but they're needed for inference.
COPY type_info.json /opt/hover_net/type_info.json

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
ENV PYTHONUNBUFFERED=1

# Default working directory
WORKDIR /opt/hover_net
