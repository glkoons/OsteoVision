# OsteoVision Pipeline

Computational pathology pipeline for tissue segmentation and nuclear detection
in H&E-stained whole-slide images (WSIs) of human trabecular bone.

The pipeline processes slides from raw scanner output to trained cell-type
classifier in six sequential steps.  Each step is delivered as a Jupyter
notebook (primary user interface) backed by a Python utility module.
No programming knowledge is required to run the notebooks.

---

## Pipeline overview

```
WSI (.mrxs)
    │
    ▼
Step 1 — ROI Alignment          Extract the region-of-interest rectangle and
                                 compute WSI ↔ mask coordinate mapping.
    │
    ▼
Step 2 — Bone Segmentation      Run a pre-trained NatureNet model to produce
    [Docker / GPU]               a pixel-level bone mask (label 2 = bone core).
    │
    ▼
Step 3 — Cell Detection         HoVer-Net inference in its own GPU
    [Docker / GPU]               container, then step3_cells.ipynb (CPU):
                                 (A) map GT dot annotations into bone mask
                                 space and compute bone-proximity distances;
                                 (B) evaluate the HoVer-Net predictions
                                 against the GT dots (per-slide F1).
    │
    ▼
Step 4 — Detection Evaluation   Quality-control (QC) filtering and
                                 precision / recall / F1 across all slides;
                                 donor-level train/val/test split output.
    │
    ▼
Step 5 — Classification         Expert labels (10 µm matching) + nine-feature
                                 logistic regression to classify osteocytes
                                 vs osteoblasts from bone-surface distance,
                                 nucleus morphology and H&E stain intensity.
    │
    ▼
Step 6 — Statistics              Compile per-slide cell counts and bone
                                 area; GEE models for sex/age effects;
                                 compare HoVer-Net + classifier against
                                 GT.
```

---

## Repository structure

```
pipeline/
├── environment.yml             Shared conda environment (CPU steps)
├── requirements.txt            Pip alternative to environment.yml
├── step1_roi/
│   ├── step1_roi.ipynb         ← run this
│   ├── step1_utils.py
│   ├── config_template.yaml
│   └── README.md
├── step2_bone/
│   ├── step2_bone.ipynb        ← run this (drives Docker automatically)
│   ├── step2_utils.py
│   ├── config_template.yaml
│   ├── test_step2.py
│   └── README.md
├── step3_cells/
│   ├── step3_cells.ipynb       ← run this
│   ├── step3_utils.py
│   ├── step3_hovernet_eval.py
│   ├── config_template.yaml
│   ├── test_step3.py
│   ├── test_step3_hovernet_eval.py
│   └── README.md
├── step4_detection_eval/
│   ├── step4_evaluation.ipynb  ← run this
│   ├── step4_utils.py
│   ├── config_template.yaml
│   ├── test_step4.py
│   └── README.md
├── step5_classification/
│   ├── step5_training.ipynb    ← run this
│   ├── step5_utils.py
│   ├── config_template.yaml
│   ├── test_step5.py
│   └── README.md
└── step6_statistics/
    ├── step6_statistics.ipynb  ← run this
    ├── step6_gee.py
    ├── step6_utils.py
    ├── compile_cell_counts.py
    ├── donor_metadata.csv      ← template: fill in one row per slide
    ├── config_template.yaml
    ├── test_step6.py
    └── README.md
```

---

## Quick start

> First-time users: [docs/quickstart.md](../docs/quickstart.md) is a
> simpler three-command tutorial for running the pipeline on a single
> slide before tackling the full six-step protocol below.

### Option A — Docker (recommended, no local setup)

Three Docker images are provided. Users need Docker installed, and no
Python, conda, or dependency management. The two GPU steps (2 and 3) also
need an NVIDIA GPU driver and the NVIDIA Container Toolkit.

Pinned container tags, on Docker Hub under the account `glkoons`
(https://hub.docker.com/u/glkoons). Earlier container tags (v1.5, v4.1)
were internal development builds and were never published; use the
pinned tags v1.5.1, v4.1.1, and v1.2.

| Container | Tag | Purpose |
|-------|-----|---------|
| `docker.io/glkoons/osteovision-analysis` | `v1.5.1` | CPU: Jupyter Lab for Steps 1, 4, 5 and 6 and the Step 3 evaluation notebook |
| `docker.io/glkoons/osteovision-boneseg` | `v4.1.1` | GPU: Step 2 bone segmentation (Turing GPUs or older only) |
| `docker.io/glkoons/osteovision-celldetect` | `v1.2` | GPU: Step 3 HoVer-Net nuclear detection |

```bash
docker pull docker.io/glkoons/osteovision-boneseg:v4.1.1
docker pull docker.io/glkoons/osteovision-celldetect:v1.2
docker pull docker.io/glkoons/osteovision-analysis:v1.5.1
```

**CPU analysis (Steps 1, 4, 5, 6 and the Step 3 evaluation notebook):**
```bash
docker run --rm -it -p 8888:8888 \
  -v /path/to/your/wsi/data:/data \
  -v /path/to/your/output:/output \
  docker.io/glkoons/osteovision-analysis:v1.5.1 \
  jupyter lab --no-browser --ip=0.0.0.0 --allow-root
```
Open the Jupyter URL printed in the terminal. Edit only the first cell of
each notebook (set paths to `/data/...`) and click **Cell → Run All**.

**GPU bone segmentation (Step 2):**
The step 2 notebook calls the Docker container automatically. See
`step2_bone/README.md` for details. Requires a Turing-generation NVIDIA
GPU (e.g. RTX 20-series); Ampere and newer architectures produce
corrupted output with the underlying model's PyTorch 1.2 build.

**GPU nuclear detection (Step 3 inference):**
```bash
docker run --gpus all \
    -v /path/to/slides:/input/wsi:ro \
    -v /path/to/output:/output \
    docker.io/glkoons/osteovision-celldetect:v1.2 \
    bash -c "python run_infer.py ... "
```
See `step3_cells/README.md` for the full command.

### Option B — Local environment

```bash
# Conda (recommended)
conda env create -f environment.yml
conda activate osteovision

# Or pip
pip install -r requirements.txt
```

> **Step 2 requires Docker** for bone segmentation inference (the
> notebook calls Docker via subprocess). See `step2_bone/README.md`.

### Configure and run

Each step has a `config_template.yaml`. Copy it to `config.yaml`, fill in
your data paths, and run the notebook:

```bash
cp step1_roi/config_template.yaml step1_roi/config.yaml
# edit config.yaml — set your paths
jupyter lab step1_roi/step1_roi.ipynb
# Cell → Run All
```

The only cell you edit in any notebook is the first cell (`config_path`).

---

## Hardware requirements

| Step | GPU? | Typical runtime |
|------|------|-----------------|
| Step 1 — ROI alignment | No | Minutes |
| Step 2 — Bone segmentation | **Yes (Docker)** | 5–20 min/slide on GPU |
| Step 3 — Cell detection (inference) | **Yes (Docker)** | 30–50 min/slide |
| Step 3 — Cell detection (evaluation) | No | ~15 sec/slide |
| Step 4 — Detection evaluation | No | ~15 sec/slide |
| Step 5 — Classifier training | No | < 1 min |
| Step 6 — Statistics | No | < 1 min |

---

## Data requirements

| Data | Used by |
|------|---------|
| Whole-slide images (`.mrxs`) | Steps 1, 2, 3, 5 |
| ASAP XML annotations (ROI rectangles + GT dot annotations) | Steps 1, 3, 4, 5, 6 |
| Donor metadata CSV (`slide_id`, `donor_id`, `sex`, `age`, `block_id`, `section_id`; template in `step6_statistics/donor_metadata.csv`) | Steps 4, 6 |
| HoVer-Net JSON predictions (produced by Step 3) | Steps 4, 5, 6 |

NatureNet weights and HoVer-Net PanNuke weights are bundled in the
containers, so no separate download is required. The top-level README
("Pretrained model weights") gives the model references and license
notes.

---

## Key design decisions

### Coordinate system

All coordinates are in **WSI level-0 pixel space**. HoVer-Net JSON
centroids are `[x, y]` (column, row) in WSI pixel space — no axis flip
is needed. The mapping from WSI coordinates to mask pixel coordinates is:

```
x_mask = (x_wsi - x0_wsi) * scale_x
y_mask = (y_wsi - y0_wsi) * scale_y
```

where the transform parameters come from `roi_alignment.csv` (Step 1).

### Donor-level data splitting

Train/val/test splits are assigned at the **donor level** (Step 4), so all
slides from the same donor always go to the same partition.  This prevents
data leakage even when donors contribute multiple slides.

### Label assignment (Step 5)

Nucleus labels are assigned by proximity to expert GT dots: any HoVerNet
detection within 10 µm of a GT dot inherits that dot's label.  This is a
locked parameter — changing it alters the composition of the labeled dataset.

### Bone label

Only label 2 (bone core) is used from the multi-class tissue segmentation.
Label 6 (ambiguous trabecular edge) is excluded. See `step2_bone/README.md`.

---

## Running tests

```bash
# From the pipeline/ directory
python -m pytest step1_roi/ -v
python -m pytest step2_bone/ -v
python -m pytest step3_cells/ -v
python -m pytest step4_detection_eval/ -v
python -m pytest step5_classification/ -v      # needs scikit-learn
python -m pytest step6_statistics/ -v          # needs pandas, statsmodels
```

---

## Dataset

The OsteoVision dataset comprises **310 H&E-stained whole-slide images
of trabecular bone from 15 adult donors**, with ROI rectangles and
osteocyte / osteoblast dot annotations in ASAP XML format. The tissue
is femoral-head bone obtained as surgical waste at total hip
arthroplasty. All 310 slides carry expert dot annotations. The dataset
is available under a data use agreement from the Radboud Data
Repository (DOI 10.34973/qr4n-5x28).

---

## Citation

If you use this pipeline, please cite:

> Koons G. L., van Eekelen L., Dammak S., Maljaars T., Wang P.,
> Diba M., Leeuwenburgh S. C. G., van den Beucken J. J. J. P.,
> Litjens G. *OsteoVision: an open-source AI toolkit for automated bone
> cell identification in human histology images.*
> Manuscript in preparation; preprint forthcoming on bioRxiv.

The nuclear-detection step uses HoVer-Net; please additionally cite:

> Graham S., Vu Q. D., Raza S. E. A., Azam A., Tsang Y. W.,
> Kwak J. T., Rajpoot N. *HoVer-Net: Simultaneous segmentation and
> classification of nuclei in multi-tissue histology images.*
> Medical Image Analysis 58 (2019): 101563.
> Upstream repository: https://github.com/vqdang/hover_net

---

## License

Released under the MIT License; see [LICENSE](../LICENSE) at the
repository root for the full text. HoVer-Net is used unmodified under
its original MIT License; see
[../LICENSES/third_party.md](../LICENSES/third_party.md) for the pinned
upstream commit and the other third-party components. Machine-readable
citation metadata is in [../CITATION.cff](../CITATION.cff).
