# Third-Party Attributions

Licenses and upstream sources for every external component the
OsteoVision pipeline ships or depends on. The OsteoVision code itself
is MIT-licensed — see `LICENSE` at the repo root.

The histology images in this repository and in the paper's figures (the micrographs in `paper/figures/figC1_sources/` and the slide fields rendered in Figure 1, Supplementary Figure S4, and the graphical abstract) are not covered by the MIT License; they are reused under the terms of the published article and of the dataset's data use agreement.

Use this file as the legal and attribution block for the release. Entries are grouped by category. For each, we give the
upstream name, version / pinned commit, license type, and source URL.

---

## Models and weights

| Name | Version / Commit | License | Source |
|------|------------------|---------|--------|
| **HoVer-Net** (Graham et al. 2019) | pinned upstream SHA `67e2ce5e3f1a64a2ece77ad1c24233653a9e0901` | MIT (full text: `LICENSES/HoVer-Net_MIT.txt`) | https://github.com/vqdang/hover_net |
| **PanNuke pretrained weights** (`hovernet_fast_pannuke_type_tf2pytorch.tar`) | v1.0 | CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/; full text: `LICENSES/PanNuke-weights_CC-BY-NC-SA-4.0.txt`). The upstream HoVer-Net README (section "License") states that the weights derived from PanNuke are shared under the PanNuke license. Not included in this repository; baked into the `osteovision-celldetect` image. | https://github.com/vqdang/hover_net#license |
| **NatureNet** bone-segmentation weights (`naturenet_level_1_128_dataset_2_best_model.net`) | Computational Pathology Group, Radboudumc (internal, pre-publication) | Proprietary. Distributed inside the `osteovision-boneseg` Docker image with the permission of the Computational Pathology Group; not included in this repository and not available as a separate download. SHA-256 in `LICENSES/weight_checksums.txt`. | Computational Pathology Group, Radboudumc |

Zero source-code modifications to upstream HoVer-Net: the
`osteovision-celldetect` image clones the pinned commit above and
changes only how it is packaged and invoked. The git metadata is
removed after checkout; the commit is recorded in
`/opt/hover_net/HOVERNET_COMMIT` and in the image label
`hover_net.commit`.

---

## Whole-slide image I/O

| Name | Version | License | Source |
|------|---------|---------|--------|
| **ASAP** | 1.9.0 in `osteovision-boneseg` and 2.2.0 in `osteovision-analysis` (each read from `/opt/ASAP/cmake/ASAPConfigVersion.cmake` in the image, 2026-11-11); not present in `osteovision-celldetect` | GPL-2.0-or-later (Copyright (C) 2015 Geert Litjens). Full text: `LICENSES/ASAP_GPL-2.0.txt`, notice: `LICENSES/ASAP_COPYRIGHT.txt`. Source code: https://github.com/computationalpathologygroup/ASAP, with every released version at https://github.com/computationalpathologygroup/ASAP/releases | https://github.com/computationalpathologygroup/ASAP |
| **OpenSlide** (C library) | 4.x | LGPL-2.1 (full text: `LICENSES/OpenSlide_LGPL-2.1.txt`) | https://openslide.org |
| **openslide-python** | ≥ 1.3 | LGPL-2.1 | https://github.com/openslide/openslide-python |
| **openslide-bin** | latest | LGPL-2.1 | https://github.com/openslide/openslide-bin |
| **wholeslidedata** | 0.0.15 (in `osteovision-analysis:v1.5.1`) | Apache-2.0 (full text: `LICENSES/wholeslidedata_Apache-2.0.txt`) | https://github.com/DIAGNijmegen/pathology-whole-slide-data |
| **tifffile** | ≥ 2022.5 | BSD-3-Clause | https://github.com/cgohlke/tifffile |
| **imagecodecs** | ≥ 2022.2 | BSD-3-Clause | https://github.com/cgohlke/imagecodecs |

---

## Core scientific stack (Python)

All standard permissive-license projects. Versions reflect the
`requirements.txt` lower bounds.

| Name | License | Source |
|------|---------|--------|
| numpy ≥ 1.24, < 2 | BSD-3-Clause | https://numpy.org |
| scipy ≥ 1.7 | BSD-3-Clause | https://scipy.org |
| pandas ≥ 1.3 | BSD-3-Clause | https://pandas.pydata.org |
| matplotlib ≥ 3.5 | PSF-based matplotlib license | https://matplotlib.org |
| Pillow ≥ 9.0 | HPND (MIT-like) | https://python-pillow.org |
| scikit-learn ≥ 1.0 | BSD-3-Clause | https://scikit-learn.org |
| statsmodels ≥ 0.13 | BSD-3-Clause | https://www.statsmodels.org |
| PyYAML ≥ 6.0 | MIT | https://pyyaml.org |
| tqdm ≥ 4.60 | MIT + MPLv2 | https://github.com/tqdm/tqdm |

---

## Notebook / reviewer tooling

| Name | License | Source |
|------|---------|--------|
| JupyterLab ≥ 3.0 | BSD-3-Clause | https://jupyter.org |
| nbconvert ≥ 6.0 | BSD-3-Clause | https://github.com/jupyter/nbconvert |
| pytest ≥ 7.0 | MIT | https://pytest.org |
| ruff (CI lint) | MIT | https://github.com/astral-sh/ruff |

---

## Docker base images

| Image | Purpose | License |
|-------|---------|---------|
| Computational Pathology Group internal base image `diag/base-images:pathology-pt2.7.1` (not publicly available) | Base of the published `osteovision-analysis:v1.5.1` image (built from `Dockerfile.sol`, which does not ship) | Proprietary (Computational Pathology Group, Radboudumc). The shipped `docker/step1_analysis/Dockerfile` uses the public `python:3.11-slim` base instead. |
| Computational Pathology Group internal legacy base image `pathology_base_cuda_10:3` (not publicly available) | Base of `osteovision-boneseg` (NatureNet requires PyTorch 1.2) | Proprietary (Computational Pathology Group, Radboudumc) |
| Computational Pathology Group libraries `pathology-common`, `diag-models`, `pathology-fast-inference` | Bone segmentation inference inside `osteovision-boneseg` | Proprietary (Computational Pathology Group, Radboudumc). Redistributed inside the `osteovision-boneseg` image with the permission of the Computational Pathology Group; source not included in this repository. |
| `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime` | Base for osteovision-celldetect | BSD-3-Clause (PyTorch) |

---

## Data

| Dataset | License / terms | Source |
|---------|-----------------|--------|
| OsteoVision dataset (310 sections, 15 donors) | Restricted access under data use agreement RUMC-RA-DUA-1.0. Not covered by the MIT code license. | Radboud Data Repository, DOI 10.34973/qr4n-5x28 |
| PanNuke (training data for HoVer-Net weights used at inference) | CC BY-NC-SA 4.0 | https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke |

---

## License texts in this folder

| File | Component |
|------|-----------|
| `ASAP_GPL-2.0.txt`, `ASAP_COPYRIGHT.txt` | ASAP (copied from the ASAP repository, `License.txt` and `Copyright.txt`) |
| `HoVer-Net_MIT.txt` | HoVer-Net (upstream `LICENSE` at the pinned commit) |
| `wholeslidedata_Apache-2.0.txt` | wholeslidedata (upstream `LICENSE`) |
| `OpenSlide_LGPL-2.1.txt` | OpenSlide, openslide-python, openslide-bin (GNU LGPL 2.1 text from gnu.org) |
| `PanNuke-weights_CC-BY-NC-SA-4.0.txt` | PanNuke-pretrained HoVer-Net weights (Creative Commons legal code) |
| `weight_checksums.txt` | SHA-256 of the model weights shipped in the images |

---

## Generating a machine-readable attribution list

From inside the `osteovision-analysis` container:

```bash
pip install pip-licenses
pip-licenses --format=markdown \
    --with-urls --with-license-file \
    --output-file /tmp/pip_licenses.md
```

Compare the generated list against this file to catch drift as
requirements.txt evolves.
