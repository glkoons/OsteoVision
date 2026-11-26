# =============================================================================
# Dockerfile — Step 2: Bone Segmentation (fixed bake-in approach)
# =============================================================================
# Build iteration: v4 (renamed 2026-04-30 from Dockerfile.v4 for public-release
# clarity). Tag: v4.1.
#
# v3.1 merged pathology-common contents into the base image's copy, which
# created version conflicts that corrupted TIFF output on most slides.
#
# This version replicates what boneseg_previous.sh does at runtime:
#   cp -rf /data/.../pathology-common/ /home/user/source/
# which copies the ENTIRE directory as /home/user/source/pathology-common/,
# fully REPLACING the base image's copy.
#
# But the base image has modules (e.g. digitalpathology/generator/) that
# our local pathology-common copy lacks. The old script's cp -rf also
# preserved those because cp -rf merges — it adds new files and overwrites
# existing ones but does NOT delete files only in the destination.
#
# So the correct approach is: cp -rf, same as the old script. The key
# difference from v3.1 is WHERE the source files come from. v3.1 used
# COPY (which stages to /tmp/build) then cp -rf from there. But COPY
# only brings what's in the build context — if the build context copy
# of pathology-common has different files than the cluster filesystem
# copy, the merge result differs.
#
# This version ensures we use the SAME source files that work at runtime
# by copying them with rsync --exclude=.git from the cluster filesystem
# during prepare_build_context.sh.
#
# BUILD (on the Docker build host that has cluster-filesystem
# visibility for the bake-in source — pushes from Docker Desktop on
# Windows have been observed to land 0-byte / digest-mismatched
# images on this private registry, so use a Linux build host):
#   cd ~/boneseg_build
#   docker build -t docker.io/glkoons/osteovision-boneseg:v4.1.1 .
#   docker push docker.io/glkoons/osteovision-boneseg:v4.1.1
#
# =============================================================================

FROM docker.io/glkoons/osteovision-boneseg:johnmelle-pathologybase

LABEL maintainer="OsteoVision Pipeline"
LABEL description="NatureNet bone segmentation — fixed bake-in (Python 3.7, PyTorch 1.2)"

# ---------------------------------------------------------------------------
# Replicate the EXACT runtime copy from boneseg_previous.sh:
#
#   cp -rf .../pathology-common/ /home/user/source/
#   rm -rf /home/user/source/diag-models/
#   cp -rf .../diag-models/ /home/user/source/
#   rm -rf /home/user/source/pathology-fast-inference/
#   cp -rf .../pathology-fast-inference/ /home/user/source/
#
# Docker COPY replaces directories entirely, so we stage to /tmp/build
# and then use the same cp -rf commands as the old script.
# ---------------------------------------------------------------------------
COPY pathology-common/          /tmp/build/pathology-common/
COPY diag-models/               /tmp/build/diag-models/
COPY pathology-fast-inference/   /tmp/build/pathology-fast-inference/

# This is the EXACT sequence from boneseg_previous.sh lines 79-83:
RUN cp -rf /tmp/build/pathology-common/ /home/user/source/ && \
    rm -rf /home/user/source/diag-models/ && \
    cp -rf /tmp/build/diag-models/ /home/user/source/ && \
    rm -rf /home/user/source/pathology-fast-inference/ && \
    cp -rf /tmp/build/pathology-fast-inference/ /home/user/source/ && \
    rm -rf /tmp/build

# ---------------------------------------------------------------------------
# Bake in the NatureNet model
# ---------------------------------------------------------------------------
COPY naturenet_level_1_128_dataset_2_best_model.net /app/model/naturenet_level_1_128_dataset_2_best_model.net

# ---------------------------------------------------------------------------
# Environment — matches line 34 of the old script
# ---------------------------------------------------------------------------
ENV PYTHONPATH="/home/user/source/pathology-common:/home/user/source/pathology-fast-inference:/home/user/source/diag-models:/opt/ASAP/bin"
ENV PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# Suppress deprecation warnings from base image's old packages (TF 1.x, skimage)
# for publication — users should see clean output, not upstream library warnings.
# ---------------------------------------------------------------------------
ENV TF_CPP_MIN_LOG_LEVEL=3
ENV PYTHONWARNINGS="ignore::DeprecationWarning,ignore::UserWarning"
# Create a sitecustomize.py that silences the TF Python logger at import time.
# This is the only reliable way with TF 1.x — env vars alone don't suppress
# WARNING:tensorflow lines that go through Python's logging module.
RUN echo 'import logging; logging.getLogger("tensorflow").setLevel(logging.ERROR)' \
    > /usr/local/lib/python3.7/sitecustomize.py

RUN mkdir -p /home/user/work

WORKDIR /home/user/source
