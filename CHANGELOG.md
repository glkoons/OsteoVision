# Changelog

All notable changes to OsteoVision are recorded in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
releases use [semantic versioning](https://semver.org/). Each release is
a git tag (`v1.0.0`, `v1.1.0`, ...) with a matching GitHub Release, so
any two releases can be compared with a compare link such as
`v1.0.0...v1.1.0`.

## [Unreleased]

Changes made in response to peer review will be listed here and
released as `v1.1.0` and later.

- Python 3.11 is the minimum supported version (`requires-python =
  ">=3.11"`): the required zarr 3 does not install on Python 3.10. The
  continuous-integration tests now run on Python 3.11 only, and the
  documentation says so. No code or container changes.
- `LICENSE` now holds only the MIT License text, so GitHub recognizes it.
  The citation request and the third-party notices moved to
  `THIRD_PARTY_NOTICES`, with their references to "the MIT license above"
  changed to point to `LICENSE`.
- `.gitignore` no longer hides the Figure C.1 source micrographs in
  `paper/figures/figC1_sources/`.

## [1.0.0] - 2026-11-26

First public release. This is the version described in the
OsteoVision manuscript (in preparation; preprint forthcoming on
bioRxiv). Development before this release
took place in a private repository whose history is not part of this
release.

### Pipeline

A six-step pipeline for osteoblast and osteocyte quantification in
hematoxylin and eosin (H&E) whole-slide images of human trabecular bone.
Each step is one Jupyter notebook under `pipeline/stepN_*/`, which calls
a companion `stepN_utils.py` module. The first cell of every notebook
holds two folders, `/data` for the input and `/output` for the results;
with the input folder laid out like the dataset on the Radboud Data
Repository, nothing needs editing. `pipeline/notebook_paths.py` writes
each step's settings file from these two folders.

1. Region-of-interest (ROI) alignment and coordinate mapping.
2. Bone tissue segmentation with NatureNet, the segmentation tool of
   van Eekelen et al. (2022) adapted to H&E (GPU).
3. Cell detection with the unmodified upstream HoVer-Net and
   PanNuke-pretrained weights (GPU), then bone-surface distance mapping
   and per-slide detection scoring (CPU).
4. Detection evaluation against expert dot annotations: quality-control
   filtering and precision, recall and F1.
5. Cell-type classification (osteoblast versus osteocyte) with a
   nine-feature standardized logistic regression.
6. Statistics: cell-count compilation, donor-level negative-binomial
   generalized estimating equation (GEE) models of sex and age, and a
   ground-truth-versus-classifier comparison.

### Containers

Three containers on Docker Hub, under `docker.io/glkoons/`
(https://hub.docker.com/u/glkoons):

- `osteovision-boneseg:v4.1.1`: Step 2. GPU, Turing architecture or older
  (compute capability sm_75 or below). PyTorch 1.2.0, CUDA 10.0,
  Python 3.7, ASAP 1.9.0. The NatureNet model and its inference code are
  included.
- `osteovision-celldetect:v1.2`: Step 3 detection. GPU, Ampere (sm_86)
  or older. PyTorch 1.13.1, CUDA 11.6. Built from the public HoVer-Net
  repository at the pinned commit
  `67e2ce5e3f1a64a2ece77ad1c24233653a9e0901`, with no source changes.
  The commit is recorded in `/opt/hover_net/HOVERNET_COMMIT` and in the
  image label `hover_net.commit`.
- `osteovision-analysis:v1.5.1`: Steps 1, 4, 5 and 6 and the Step 3
  evaluation notebook. Runs on a CPU. Python 3.11, Jupyter Lab,
  ASAP 2.2.0, wholeslidedata 0.0.15, scikit-learn 1.7.2,
  statsmodels 0.14.6. Ships the nine-feature classifier, with the
  inference zone and the 5th-percentile hematoxylin
  filter as defaults. The image is built on the Computational Pathology Group's pathology base
  image, which also contains PyTorch and CUDA libraries that OsteoVision
  does not use.

Earlier container tags were internal development builds and are not
published. `boneseg:v4.1.1` is the internal `v4.1` with
development-environment files removed and a safe default command; the
model, its weights, and the inference code are unchanged.
`celldetect:v1.2` is the earlier `v1.2` with the HoVer-Net git metadata
and the conda package cache removed; the HoVer-Net code, the weights,
and the Python packages are unchanged. Every image
passed a whole-image secret scan (`docker/scan_image_secrets.sh`) before
publication. `analysis:v1.5.1` is rebuilt from this
release's source tree in the six-step layout, with the package versions
of the internal development build (`requirements-frozen.txt`)
and the same classifier file.

### Classifier

- `pipeline/step5_classification/model/classifier_parameters.yaml`: a
  plain-text record of the trained classifier. It gives the nine feature
  names in fitted order, their standardization means and standard
  deviations, the coefficients, the intercept, the decision rule, a
  provenance block, and two self-test cases. This file is the
  authoritative description of the classifier in the manuscript.
  Step 5 applies it directly (`model_path` in the Step 5
  configuration), selecting features by name.

### Without a GPU

- `tools/run_cpu_path.py` (in the analysis container,
  `/app/scripts/run_cpu_path.py`): on the dataset as downloaded, runs
  Step 1 (ROI masks), Step 4 and the released classifier on a CPU, using
  the deposited Step 2 and Step 3 outputs.
- `pipeline/step2_bone/export_bone_mask.py`: writes a bone-only
  pyramidal TIFF (1 = bone, tissue-mask label 2) for each tissue mask,
  and can check each one against `bone_area.csv`.

### Also included

- Dockerfiles under `docker/`. The published analysis image is built
  on the Computational Pathology Group's pathology base image, which is not public;
  `docker/step1_analysis/Dockerfile` is a CPU environment on a public
  Python base and was not used to build the published image.
- Figure-generation scripts under `paper/figures/`, with the figure style
  specification, including Supplementary Figure S5
  (`figS5_hematoxylin_histogram.py`).
- Optional Slurm job templates under `examples/slurm/`.
- `tools/export_to_asap.py` (in the analysis container,
  `/app/scripts/export_to_asap.py`): writes the Step 5 predictions as three
  ASAP annotation files per slide, so the classifier predictions can
  be viewed on the slide in ASAP.
- A `pytest` suite for each pipeline step.
- Documentation: `README.md`, `docs/quickstart.md`,
  `docs/architecture.md`, `docs/troubleshooting.md`, the per-step
  `README.md` files, and `LICENSES/third_party.md`.

### Locked parameters

These values are fixed in this release and should not be changed without
full re-validation: bone-matrix label 2; 10 µm ground-truth matching
radius; 40 µm distance limit of the training set; inference zone of all
segmented bone plus marrow within 40 µm;
quality-control threshold of at least 80% of ground-truth nuclei within
100 µm of segmented bone; 110 µm distance-transform crop margin;
4.0 µm/pixel distance-transform resolution; 0.2426 µm/pixel
native-resolution fallback; random seeds 42 and 1337. The 5th-percentile
hematoxylin filter is an adjustable default.

### Known constraints

- Step 2 needs a Turing-generation or older NVIDIA GPU. Newer
  architectures produce corrupted output with the PyTorch 1.2.0 and
  CUDA 10.0 runtime that the NatureNet weights require. Pre-computed
  Step 2 and Step 3 outputs are deposited with the dataset, so the
  analysis can be reproduced on a CPU: Step 1 (CPU), then Steps 4 and 5
  with the released classifier; Step 6 also needs the donor table.
- The data deposit carries no donor ages and no slide-to-donor key. Donor sex and age for
  the Step 6 models are entered by the user in `donor_metadata.csv` in
  the input folder, one row per slide; a header-only template ships at
  `pipeline/step6_statistics/donor_metadata.csv`.

### Data

The annotated whole-slide image dataset is available under a data use
agreement (`RUMC-RA-DUA-1.0`) from the Radboud Data Repository
(DOI 10.34973/qr4n-5x28). The MIT license of
the code does not apply to the dataset.

### Licensing

OsteoVision code is released under the MIT License (`LICENSE`).
Third-party components keep their own licenses; see
`LICENSES/third_party.md`, with the full license texts in `LICENSES/`.

[Unreleased]: https://github.com/glkoons/OsteoVision/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/glkoons/OsteoVision/releases/tag/v1.0.0
