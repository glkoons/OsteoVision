# OsteoVision

**An open-source AI toolkit for automated bone cell identification in human histology images.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Manuscript in preparation; preprint forthcoming on bioRxiv.* The release described in the manuscript is tagged `v1.0.0`. Later versions may change in response to review; see [`CHANGELOG.md`](CHANGELOG.md) and the Releases page.

OsteoVision segments bone tissue in hematoxylin and eosin (H&E) whole-slide images of human trabecular bone, detects cell nuclei with HoVer-Net, and classifies each detected nucleus as an osteoblast or an osteocyte with an interpretable nine-feature logistic-regression classifier. The pipeline ships as three Docker containers and six Jupyter notebooks, so that researchers without programming experience can run it: each notebook's first cell holds only the input and output folders, which match the `docker run` command.

OsteoVision runs as six steps. Step 1 locates the region of interest (ROI). Step 2 segments the bone. Step 3 detects every nucleus and measures its distance to the bone surface. Step 4 compares the detections with the expert annotations. Step 5 classifies each nucleus as an osteoblast or an osteocyte. Step 6 runs the statistics. The table in [Pipeline steps and outputs](#pipeline-steps-and-outputs) lists each step's notebook, GPU need, and key output.

---

## Contents

- [Installation](#installation)
- [Running OsteoVision](#running-osteovision)
- [GPU compatibility](#gpu-compatibility)
- [Start without a GPU](#start-without-a-gpu-pre-computed-outputs)
- [Pipeline steps and outputs](#pipeline-steps-and-outputs)
- [Released classifier and model weights](#released-classifier-and-model-weights)
- [Data](#data)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [FAQ](#faq)
- [License and terms of use](#license-and-terms-of-use)
- [Acknowledgements](#acknowledgements)
- [Issues](#issues)
- [How to cite](#how-to-cite)

---

## Installation

You need Docker Desktop (or another container runtime); no Python or environment setup. The two GPU steps (2 and 3) also need an NVIDIA GPU driver and the NVIDIA Container Toolkit, which lets Docker use the GPU. The containers were validated with Docker and, on a high-performance computing (HPC) cluster, with the Enroot runtime launched through the Slurm Pyxis plugin.

Pull the three containers once, from Docker Hub (https://hub.docker.com/u/glkoons). No login is needed.

```bash
docker pull docker.io/glkoons/osteovision-analysis:v1.5.1     # CPU: Steps 1, 4, 5, 6 and the Step 3 evaluation
docker pull docker.io/glkoons/osteovision-boneseg:v4.1.1      # GPU: Step 2 bone segmentation
docker pull docker.io/glkoons/osteovision-celldetect:v1.2     # GPU: Step 3 nuclear detection
```

Use these pinned tags for reproducible results. A `latest` tag can move to a newer build. The Dockerfiles are in [`docker/`](docker/).

For a local installation without Docker, [`requirements-frozen.txt`](requirements-frozen.txt) pins every package to the version in the analysis container; [`requirements.txt`](requirements.txt) and [`environment.yml`](environment.yml) give looser lower bounds.

---

## Running OsteoVision

**1. Start the analysis container**, replacing the two paths with your input and output folders:

```bash
docker run --rm -it -p 8888:8888 \
  -v /path/to/your/wsi/data:/data \
  -v /path/to/your/output:/output \
  docker.io/glkoons/osteovision-analysis:v1.5.1 \
  jupyter lab --no-browser --ip=0.0.0.0 --allow-root
```

**2. Open Jupyter Lab.** Copy the address the terminal prints (it begins with `http://localhost:8888/lab?token=`) into your web browser.

**3. Run each step's notebook in order.** Open the notebook (for example `step1_roi/step1_roi.ipynb`; in this repository these folders are under `pipeline/`), check that the first cell reads `/data` and `/output`, and choose "Run All Cells". There is nothing to edit if your input folder is laid out like the dataset on the Radboud Data Repository (`images/<SLIDE>/<SLIDE>.mrxs`, `annotations/<SLIDE>.xml`, and, for Steps 4 and 6, `donor_metadata.csv`). Each step writes to its own folder under `/output` and reads the earlier steps' results from there. If a folder or file is missing, the notebook stops and names it.

- Steps 1, 4, 5 and 6 run inside the analysis container's Jupyter Lab.
- Step 2 runs on a machine with Docker and a compatible GPU. The `step2_bone` notebook launches the bone-segmentation container for you.
- Step 3 detection runs once in the cell-detection container, with a single `docker run` command or the cluster job template [`examples/slurm/step3_hovernet.sh`](examples/slurm/step3_hovernet.sh) (see [`pipeline/step3_cells/README.md`](pipeline/step3_cells/README.md)). The `step3_cells` notebook then evaluates the detection files without a GPU.

**4. Fill in the donor metadata (the one manual action).** Steps 4 and 6 read a small donor table. Copy the header-only template [`pipeline/step6_statistics/donor_metadata.csv`](pipeline/step6_statistics/donor_metadata.csv) (columns `slide_id, donor_id, sex, age, block_id, section_id`), fill in one row per slide, and save it as `donor_metadata.csv` directly in your input folder, next to the `images` and `annotations` folders.

Every analysis parameter has a validated default. You set no paths inside the notebooks. [`docs/quickstart.md`](docs/quickstart.md) walks through a first run in more detail, and [`notebooks/`](notebooks/) holds a single-slide demo and a classifier-retraining walkthrough.

---

## GPU compatibility

Only Steps 2 and 3 need a graphics processing unit (GPU). Steps 1, 4, 5 and 6 run on a CPU.

**Step 2 (bone segmentation)** uses NatureNet, the segmentation tool of van Eekelen et al. (2022) adapted to H&E, built on PyTorch 1.2 and CUDA 10. It needs a **Turing-generation or older NVIDIA GPU (compute capability sm_75 or below)**. On Ampere (sm_80, sm_86) and newer GPUs the container runs to completion but writes corrupted, pixelated bone masks. Step 2 therefore reads the GPU's compute capability before it starts: on a GPU newer than Turing it stops with a warning (set `allow_unsupported_gpu: true` in the Step 2 config to run anyway, and do not use those masks); Turing and Pascal, on which correct masks were measured, run without a warning; any other GPU gets a caution and the run continues. Without a suitable GPU, use the pre-computed Step 2 masks deposited with the dataset.

**Step 3 (cell detection)** uses HoVer-Net on PyTorch 1.13.1 and CUDA 11.6. It runs on Ampere (sm_86) or older GPUs. Hopper (sm_90) GPUs are incompatible.

| GPU model | Architecture | Step 2 (bone segmentation) | Step 3 (cell detection) |
|---|---|:---:|:---:|
| RTX 2080 Ti | Turing, sm_75 | OK (validated) | OK |
| RTX 3080 Ti | Ampere, sm_86 | **corrupted output** | OK |
| A100 | Ampere, sm_80 | **corrupted output** | OK |
| H100, H200 | Hopper, sm_90 | **corrupted output** | **incompatible** |

---

## Start without a GPU (pre-computed outputs)

The outputs of the two GPU steps are deposited with the dataset (see [Data](#data)), so Steps 4 and 5 can run without a GPU. Two inputs are not in the pre-computed folder:

- **ROI masks from Step 1.** Step 1 runs on a CPU. Run it first: Step 4 skips, with a warning, any slide whose ROI mask is missing.
- **Donor sex and age.** The Step 6 models use them, and the deposit does not contain them. The sex and age estimates reported in the paper therefore cannot be regenerated from the deposit alone.

The deposit folder `precomputed_public/` contains:

| Path | Contents |
|---|---|
| `precomputed_public/tissue_masks/` | Step 2 tissue masks, one `{slide_id}_bone.tif` per slide (multi-class pyramidal TIFF; label 2 = bone). 310 files. |
| `precomputed_public/hovernet_json/` | Step 3 HoVer-Net detections, one `{slide_id}.json` per slide (centroids, contours, type predictions). 310 files. |
| `precomputed_public/bone_area.csv` | Per-slide analyzed bone area in mm². |

One command runs Step 1, Step 4 and Step 5 on a CPU, with the published inference settings. Rename the downloaded collection folder to `collection`, change nothing inside it, put it in an empty working folder, and run from that working folder:

```bash
docker run --rm -v "$PWD:/work" -e PYTHONNOUSERSITE=1 \
  docker.io/glkoons/osteovision-analysis:v1.5.1 \
  python3 /app/scripts/run_cpu_path.py \
    --collection /work/collection --output /work/output \
    --slides BONE_0001 BONE_0010
```

Leave out `--slides` to run all 310 slides (about seven hours on one CPU, most of it Step 1). The command writes the ROI masks to `output/step1_roi/roi_masks/`, the Step 4 evaluation to `output/step4_detection_eval/`, and the Step 5 counts to `output/step5_classification/predictions/predicted_cell_counts.csv`, the same folders the notebooks use. Inside the container the script is at `/app/scripts/`; in this repository it is [`tools/run_cpu_path.py`](tools/run_cpu_path.py).

To work through the notebooks instead, mount the collection as `/data` and the output folder as `/output`; the notebooks use `precomputed_public/` automatically. The Step 5 notebook retrains on the donor-level split that Step 4 writes from your donor table; reproducing the released coefficients exactly needs the slide-to-donor key, which is available on request.

The tissue masks can be viewed as overlays on the slides in [ASAP](https://computationalpathologygroup.github.io/ASAP/); see [`docs/asap_bone_overlay_guide.md`](docs/asap_bone_overlay_guide.md).

---

## Pipeline steps and outputs

Each step is one Jupyter notebook backed by a `step*_utils.py` module. Each step's `README.md` explains prerequisites, configuration, and outputs.

| Step | Notebook | What it does | GPU | Key output |
|---|---|---|:---:|---|
| 1 | [`pipeline/step1_roi/step1_roi.ipynb`](pipeline/step1_roi/) | Region-of-interest (ROI) alignment and coordinate mapping | No | `roi_alignment.csv` |
| 2 | [`pipeline/step2_bone/step2_bone.ipynb`](pipeline/step2_bone/) | Bone tissue segmentation with NatureNet (label 2 = bone) | Yes, Turing or older | `{slide_id}_bone.tif` |
| 3 | [`pipeline/step3_cells/step3_cells.ipynb`](pipeline/step3_cells/) | Cell detection with HoVer-Net (GPU container), then bone-surface distance mapping and detection scoring (notebook, CPU) | Yes, for detection | `GT_nucdistmap.csv`, `hovernet_eval.csv` |
| 4 | [`pipeline/step4_detection_eval/step4_evaluation.ipynb`](pipeline/step4_detection_eval/) | Detection evaluation: quality-control (QC) filtering and performance metrics | No | `hovernet_eval_FILTERED_QC1pass.csv` |
| 5 | [`pipeline/step5_classification/step5_training.ipynb`](pipeline/step5_classification/) | Cell-type classification: train and validate the nine-feature classifier | No | `classifier_metrics.csv`, `classifier_model.pkl` |
| 6 | [`pipeline/step6_statistics/step6_statistics.ipynb`](pipeline/step6_statistics/) | Statistics: compile cell counts, generalized estimating equation (GEE) models of sex and age, ground-truth-versus-classifier comparison | No | `effect_sizes.csv`, `gee_comparison.csv` |

**Slides without expert dot annotations.** Your `.xml` needs only the ROI rectangle. Run Step 1, Step 2, and the Step 3 detection container; skip the Step 3 evaluation notebook, Step 4, and the Step 5 training notebook; apply the released classifier as described in [`pipeline/step5_classification/README.md`](pipeline/step5_classification/README.md) ("Apply the released classifier").

---

## Released classifier and model weights

**Classifier.** The trained nine-feature logistic-regression classifier is provided as a plain-text parameter file, [`pipeline/step5_classification/model/classifier_parameters.yaml`](pipeline/step5_classification/model/classifier_parameters.yaml). It gives the nine feature names, their standardization means and standard deviations, the nine coefficients, and the intercept, together with a self-test. Match features by name, not by position, and standardize each feature before applying the coefficients. Step 5 applies this file directly: set `model_path` to it in the Step 5 configuration.

**HoVer-Net (nuclear detection).** The PanNuke-pretrained HoVer-Net weights (`hovernet_fast_pannuke_type_tf2pytorch.tar`) are included, unmodified, in the `osteovision-celldetect` container, with the unmodified HoVer-Net code at commit `67e2ce5e3f1a64a2ece77ad1c24233653a9e0901`. To download the weights separately, use the PanNuke checkpoint link in the "Checkpoints" section of the upstream README (https://github.com/vqdang/hover_net).

**NatureNet (bone segmentation).** The trained NatureNet weights are included in the `osteovision-boneseg` container. There is no standalone public download at the time of this release.

[`LICENSES/weight_checksums.txt`](LICENSES/weight_checksums.txt) gives the SHA-256 checksum of each weight file, measured inside the published containers.

---

## Data

The dataset used in the manuscript (310 H&E-stained whole-slide images from 15 adult donors, with expert osteoblast and osteocyte dot annotations in ASAP XML format) is available under a data use agreement from the **Radboud Data Repository** (DOI 10.34973/qr4n-5x28). The collection is a restricted-access Data Sharing Collection, and access is granted under the Radboudumc data use agreement `RUMC-RA-DUA-1.0`. The same deposit holds the pre-computed Step 2 and Step 3 outputs described above.

The tissue is trabecular bone from femoral heads obtained as surgical waste at total hip arthroplasty. The deposited image and annotation files use randomized slide identifiers (`BONE_0001` to `BONE_0310`) and do not include the donor of a slide; no file in the deposit gives a donor's age. A slide-to-donor key is retained by the authors, so the dataset is pseudonymous rather than anonymous; this is why access is restricted. The key and per-donor age are not part of the deposit.

---

## Reproducing the paper

Run the six notebooks in order, or use the pre-computed outputs: Step 1 (CPU), then Steps 4 and 5 with the released classifier; Step 6 also needs the donor table. Step 6 writes `effect_sizes.csv` (the GEE sex and age models) and `gee_comparison.csv` (ground truth versus classifier).

Everything that reproduces the manuscript, and is not needed to use the toolkit, is in [`paper/`](paper/): [`paper/README.md`](paper/README.md) maps each figure, table, and Supplementary Information section to its script.

One command makes every figure of the paper from a pipeline run, the authors' or your own:

```bash
python paper/figures/make_figures.py \
    --pipeline-root <output> \
    --donor-csv <donor table> \
    --out-dir <figures_out>
```

It writes one CSV per data panel to `<figures_out>/panel_data/`, draws every panel of Figures 2 to 5 and S2 to S4, and assembles them. A missing input stops the run with its name; nothing is filled in.

- **This cohort.** Run Steps 1, 4, 5 and 6 on the deposit (see [Start without a GPU](#start-without-a-gpu-pre-computed-outputs)), then add `--tag 310`. The deposit has no donor table. Figures 3 to 5 and S3 need one; Figures 2 and S2 can be made without one ([`paper/figures/README.md`](paper/figures/README.md) shows how).
- **Figure 1, S4 and the graphical abstract.** Copy [`paper/figures/histology_config.example.yaml`](paper/figures/histology_config.example.yaml), set its folders, and add `--histology-config my_histology.yaml` (or run with `--histology-only`). The example holds the published render settings; the slide and field of Supplementary Figure S4 are left as placeholders.
- **Choosing fields on your own slides.** Use the field scans in [`paper/analyses/`](paper/analyses/) (`fig1_field_scan.py`, `gabstract_field_scan.py`, `gabstract_field_refine.py`, `gabstract_contact_sheet.py`).

[`paper/figures/PROVENANCE_public.md`](paper/figures/PROVENANCE_public.md) lists, for each published figure, its inputs, command, key numbers and checksum.

---

## Repository layout

```
OsteoVision/
├── README.md                  you are here
├── CHANGELOG.md  CITATION.cff  LICENSE  LICENSES/
├── requirements.txt  requirements-frozen.txt  environment.yml  pyproject.toml
├── pipeline/                  the six steps: notebooks, modules, configs, tests
│   ├── step1_roi/  step2_bone/  step3_cells/
│   └── step4_detection_eval/  step5_classification/  step6_statistics/
├── notebooks/                 single-slide demo, pipeline overview, classifier retraining
├── tools/                     command-line tools: ROI masks, slide de-identification, CPU path
├── examples/slurm/            cluster job templates for Steps 1, 2, and 3
├── docker/                    Dockerfiles for the three containers
├── docs/                      quickstart, architecture, troubleshooting, sharing slides
├── paper/                     reproduces the manuscript (not needed to use the toolkit)
│   ├── analyses/              sensitivity and diagnostic analyses
│   ├── cluster_jobs/          the cluster jobs run for the paper
│   └── figures/               figure code and test fixtures
└── .github/                   CI, contributing guide, code of conduct, security policy
```

---

## FAQ

**Do I need a GPU?** Only for Steps 2 and 3, and the deposit holds their outputs; see [Start without a GPU](#start-without-a-gpu-pre-computed-outputs).

**My GPU is newer than Turing. Can I run Step 2?** It will run but write corrupted masks; Step 2 stops with a warning. Use a Turing or older GPU, or the pre-computed masks. See [GPU compatibility](#gpu-compatibility).

**I am on Windows.** Type the `docker run` command on one line without the backslashes, and give folders as `C:/path/to/folder`. Inside the notebooks the folders are always `/data` and `/output`.

**I use Singularity or Apptainer.** The containers can be converted, but that route was not independently validated. The templates in [`examples/slurm/`](examples/slurm/) show the Enroot and Pyxis route that was validated.

**Something failed.** See [`docs/troubleshooting.md`](docs/troubleshooting.md).

---

## License and terms of use

Code: [MIT](LICENSE).

Data (separately, on the Radboud Data Repository): available under the data use agreement `RUMC-RA-DUA-1.0`; DOI 10.34973/qr4n-5x28. The code license does not apply to the dataset.

The histology images in this repository and in the paper's figures (the micrographs in `paper/figures/figC1_sources/` and the slide fields rendered in Figure 1, Supplementary Figure S4, and the graphical abstract) are not covered by the MIT License; they are reused under the terms of the published article and of the dataset's data use agreement.

Third-party components keep their own licenses. HoVer-Net (Graham et al. 2019) is used unmodified under its MIT license. The PanNuke-pretrained weights are CC BY-NC-SA 4.0 (non-commercial). NatureNet, ASAP and OpenSlide are covered in [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES) and [`LICENSES/third_party.md`](LICENSES/third_party.md).

---

## Acknowledgements

OsteoVision builds on HoVer-Net (Graham et al., *Medical Image Analysis* 2019) with PanNuke-pretrained weights, the segmentation tool of van Eekelen et al. (*Pathology* 2022), ASAP, OpenSlide, and wholeslidedata.

---

## Issues

For technical questions about the pipeline, please [open an issue](https://github.com/glkoons/OsteoVision/issues). For questions about the research methodology, contact the corresponding author, Gerry L. Koons (Radboudumc). Contributions are welcome; see [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md).

---

## How to cite

> Koons, G. L. (1,2)\*, van Eekelen, L. (1), Dammak, S. (1), Maljaars, T. (2),
> Wang, P. (2), Diba, M. (2), Leeuwenburgh, S. C. G. (2),
> van den Beucken, J. J. J. P. (2), Litjens, G. (1). (2026).
> *OsteoVision: an open-source AI toolkit for automated bone cell
> identification in human histology images.*
> Manuscript in preparation; preprint forthcoming on bioRxiv.
>
> Affiliations: (1) Computational Pathology Group, Department of
> Pathology, Radboudumc, Nijmegen, the Netherlands; (2) Regenerative
> Biomaterials Research Group, Radboudumc, Nijmegen, the Netherlands.
> \*Corresponding author.

```bibtex
@unpublished{koons2026osteovision,
  title={OsteoVision: an open-source AI toolkit for automated bone cell identification in human histology images},
  author={Koons, Gerry L. and van Eekelen, Leander and Dammak, Salma and Maljaars, Thijs and Wang, Peng and Diba, Mani and Leeuwenburgh, Sander C. G. and van den Beucken, Jeroen J. J. P. and Litjens, Geert},
  year={2026},
  note={Manuscript in preparation; preprint forthcoming on bioRxiv}
}
```

GitHub also reads [`CITATION.cff`](CITATION.cff): use the "Cite this repository" button. Nuclear detection uses HoVer-Net; please also cite Graham et al., *Medical Image Analysis* 58 (2019) 101563, https://doi.org/10.1016/j.media.2019.101563.
