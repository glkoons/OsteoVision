# Security Policy

## Purpose and scope

This repository contains research code accompanying a manuscript in
preparation on automated bone cell identification in human histology
images. It is not a live service, hosted application, or supported product. However,
the pipeline ships Docker images that wrap third-party deep-learning
tools (HoVer-Net, NatureNet) and whole-slide image libraries (OpenSlide,
ASAP), and it processes histology data that may be linked to donor
metadata. Vulnerabilities in these chains can matter to users who deploy
the images, so we accept responsible disclosures.

## What counts as a security issue

In scope:

- Remote code execution, privilege escalation, or container escape in
  any Docker image we publish (`osteovision-analysis`,
  `osteovision-boneseg`, `osteovision-celldetect`).
- Privacy or re-identification leaks in donor metadata handling
  (e.g. donor codes, age, sex fields in any donor-manifest CSV
  or derived outputs).
- Authentication, credential-handling, or registry-path issues
  (e.g. exposure of `~/.config/enroot/.credentials` or container
  registry tokens in scripts or logs).
- Path-traversal, deserialization, or injection issues in pipeline
  scripts that accept user-supplied paths or configs.

Out of scope (please use GitHub Issues or Discussions instead):

- Model accuracy, false positives/negatives, or segmentation quality.
- Scientific reproducibility disputes or disagreements about
  methodology (see the manuscript,
  in preparation; preprint forthcoming on bioRxiv).
- Feature requests, usability issues, or documentation gaps.
- Bugs in upstream dependencies that we merely re-package
  (see "Third-party upstream" below).

## How to report

Preferred: open a **private GitHub Security Advisory** on this
repository. This keeps the report confidential until a fix is ready.

Alternative: email the corresponding author, Gerry L. Koons (Radboudumc;
see [`docs/AUTHORS.md`](../docs/AUTHORS.md)).

Please include:

- A description of the issue and its impact.
- Steps to reproduce, or a minimal proof-of-concept.
- Affected image tag(s) or script path(s).
- Your preferred credit / attribution (or request for anonymity).

## Response time

This is a research project maintained by a small academic group, not a
paid-support product. We aim for a best-effort initial response within
**30 days**. Fixes for confirmed issues will be released as new image
tags and documented in [`CHANGELOG.md`](../CHANGELOG.md).

## Supported versions

We maintain the following container tags, which are the tags cited in
the manuscript. Older tags are unsupported; see
[`CHANGELOG.md`](../CHANGELOG.md) for the release history.

| Image | Supported tag | Status |
|-------|---------------|--------|
| `osteovision-analysis` | `v1.5.1` | Supported |
| `osteovision-boneseg` | `v4.1.1` | Supported |
| `osteovision-celldetect` | `v1.2` | Supported |
| Any older tag of the above | — | Unsupported |

Security fixes will be released as new tags.
We do not backport fixes to unsupported tags.

## Third-party upstream

This pipeline depends on several third-party components that we do not
maintain:

- **HoVer-Net** (Graham et al. 2019,
  https://github.com/vqdang/hover_net) — nuclear detection model and
  inference code.
- **PanNuke pretrained weights** — distributed by the HoVer-Net
  authors.
- **ASAP** (https://github.com/computationalpathologygroup/ASAP) —
  whole-slide image reader and mask writer.
- **OpenSlide** (https://openslide.org/) — slide-format library
  underlying ASAP.
- **PyTorch**, **CUDA**, and base Docker images from NVIDIA / PyTorch.

For vulnerabilities in these components, please report to the upstream
project. When we rebuild our Docker images, we pass through upstream
fixes available at build time; we do not patch upstream code
independently.
