# OsteoVision Pipeline Architecture

High-level data-flow reference for reviewers and external
computational-pathology researchers. The scientific rationale for every
parameter is in the manuscript and its Supplementary Information
(preprint forthcoming on bioRxiv). Per-step operational
detail is in each step's README under [../pipeline/](../pipeline/).

---

## 1. Pipeline at a glance

The OsteoVision pipeline ingests **H&E-stained whole-slide images
(`.mrxs`) and their companion ASAP XML annotations** (a region-of-interest
(ROI) rectangle plus expert osteocyte and osteoblast dot annotations).
The manuscript dataset has 310 slides of trabecular bone from 15 adult
donors (femoral heads obtained as surgical waste at total hip
arthroplasty). Per slide, the pipeline produces a **bone segmentation
mask**, a **HoVer-Net nucleus JSON** (centroids, contours, class), a
**bone-surface distance** per nucleus, and an **osteoblast-versus-osteocyte
classification** per nucleus. At the dataset level it produces
**detection metrics** against the expert dots, **generalized estimating
equation (GEE) models** of donor sex and age effects on cell density,
and a **ground-truth-versus-classifier comparison**.

The pipeline has six steps:

1. ROI alignment
2. Bone segmentation
3. Cell detection
4. Detection evaluation
5. Classification
6. Statistics

---

## 2. Data-flow diagram

```
  MRXS WSI + ASAP XML (ROI rectangle + GT dots)
                 |
                 v
        +------------------------+
        |  Step 1: ROI alignment |  [osteovision-analysis, CPU]
        +------------------------+
                 | roi_masks/{SLIDE}_roi_mask.tif
                 | roi_alignment.csv (WSI <-> mask transform)
                 |
           +-----+-------------------------------+
           |                                     |
           v                                     v
  +------------------------+        +---------------------------+
  | Step 2: Bone           |        | Step 3: Cell detection    |
  | segmentation           |        |  (a) HoVer-Net inference  |
  | NatureNet inference    |        |      [celldetect, GPU]    |
  | [boneseg, GPU,         |        |  (b) step3_cells notebook |
  |  Turing or older]      |        |      [analysis, CPU]:     |
  +------------------------+        |      GT distance mapping, |
           |                        |      detection scoring    |
           | tissue_masks/          +---------------------------+
           |  {SLIDE}_bone.tif                 |
           |  (label 2 = bone)                 | hovernet/{SLIDE}/json/{SLIDE}.json
           | bone_area.csv                     | GT_nucdistmap.csv, hovernet_eval.csv
           |                                   |
           +-----------------+-----------------+
                             |
                             v
               +-----------------------------+
               | Step 4: Detection evaluation|  [analysis, CPU]
               | QC filter, precision /      |
               | recall / F1, donor-level    |
               | train / val / test split    |
               +-----------------------------+
                             |
                             v
               +-----------------------------+
               | Step 5: Classification      |  [analysis, CPU]
               | nine-feature logistic       |
               | regression, LOO-CV,         |
               | permutation test            |
               +-----------------------------+
                             |
                             v
               +-----------------------------+
               | Step 6: Statistics          |  [analysis, CPU]
               | compile counts, GEE sex/age |
               | models, GT vs classifier    |
               +-----------------------------+
                             |
                             v
               effect_sizes.csv, gee_comparison.csv
```

All arrows between steps are files on disk. The pipeline is file-based,
so any step can be re-run in isolation given its upstream outputs.
Step 5 reads the HoVer-Net JSON directly (for contour morphology) and the
tissue mask (for bone-surface distance and the stain features); it does
not only consume Step 4 files.

---

## 3. Per-step table

| Step | What it does | Primary input | Primary output | Container | Locked parameters |
|------|--------------|---------------|----------------|-----------|-------------------|
| 1 | ROI alignment and coordinate mapping; rasterize the ROI rectangle | `.mrxs`, ROI `.xml` | `roi_masks/{SLIDE}_roi_mask.tif`, `roi_alignment.csv` | osteovision-analysis (CPU) | None |
| 2 | NatureNet multi-class tissue segmentation | `.mrxs`, Step 1 ROI mask | `tissue_masks/{SLIDE}_bone.tif` (uint8 labels), `bone_area.csv` | osteovision-boneseg (GPU, Turing sm_75 or older) | `bone_label = 2` (bone matrix only) |
| 3 | (a) HoVer-Net nuclear detection, whole-slide mode; (b) ground-truth distance mapping and per-slide detection scoring | `.mrxs`, Step 1 ROI mask; GT XML, HoVer-Net JSON, bone mask | `hovernet/{SLIDE}/json/{SLIDE}.json`; `GT_nucdistmap.csv`, `hovernet_eval.csv` | (a) osteovision-celldetect (GPU); (b) osteovision-analysis (CPU) | `proc_mag = 20`, PanNuke weights; `flip_xy = false`, `add_roi_offset = false` |
| 4 | Quality-control (QC) filter, detection precision, recall and F1, donor-level data split | HoVer-Net JSONs, GT dots, bone masks, donor table | `hovernet_eval_FILTERED_QC1pass.csv`, donor split | osteovision-analysis (CPU) | 10 µm matching radius; QC: at least 80% of GT nuclei within 100 µm of bone; split seed 42 |
| 5 | Expert labels (10 µm matching) and nine-feature logistic-regression classifier | HoVer-Net JSON (contours), tissue mask, WSI, GT XML, Step 4 split | `classifier_metrics.csv`, `classifier_model.pkl`, per-nucleus predictions | osteovision-analysis (CPU) | 10 µm matching radius, 40 µm distance limit of the training set, seed 1337 |
| 6 | Compile cell counts; negative-binomial GEE of sex and age with a log bone-area offset; GT-versus-classifier comparison | Step 4 and 5 outputs, `bone_area.csv`, donor table | `effect_sizes.csv`, `gee_comparison.csv` | osteovision-analysis (CPU) | log link, exchangeable within-donor correlation |

The nine classifier features are `bone_surface_dist_um`, `area_px2`,
`circularity`, `bbox_eccentricity`, `H_mean`, `H_std`, `E_mean`,
`E_std` and `HE_ratio`. The fitted parameters are in
[../pipeline/step5_classification/model/classifier_parameters.yaml](../pipeline/step5_classification/model/classifier_parameters.yaml).

---

## 4. Coordinate systems

Three coordinate spaces appear in the pipeline. Confusing them is the
single most common source of bugs.

1. **WSI level-0 pixel space**: the native pixel grid of the `.mrxs`
   at full resolution. HoVer-Net `run_infer.py` upscales its internal
   predictions before writing the JSON, so the centroids in
   `hovernet/{SLIDE}/json/{SLIDE}.json` are in this space. ASAP XML
   coordinates (ROI rectangles, GT dots) are also in this space.
2. **ROI-local pixel space**: a translated subset of WSI level-0,
   offset by the ROI top-left `(x0_wsi, y0_wsi)`.
3. **Tissue-mask pyramid space**: the multi-class TIFF from Step 2 is
   pyramidal and is read at a coarse level to keep per-nucleus
   bone-surface-distance queries fast. The transform from WSI level-0
   is `(x_wsi - x0_wsi) * scale_x`, where `scale_x` comes from
   `roi_alignment.csv`.

### Centroid order: `[x, y]`, not `[y, x]`

The original public HoVer-Net repository writes centroids as **`[x, y]`
(column, row)**. An earlier version of `load_hovernet_centroids_wsi`
swapped them to `[y, x]`, and its unit test was written against the
same wrong assumption, so it passed. The symptom was zero matched
predictions on every slide. A diagnostic showed that `c[0]` spans the
ROI x-extent and `c[1]` the ROI y-extent. The swap was reverted, the
test was rewritten to assert the correct order, and a regression test
was added to `pipeline/step3_cells/test_step3.py`. The Step 3 config
pins `hovernet_flip_xy: false` and `hovernet_add_roi_offset: false`.

---

## 5. The three containers

The pinned tags used in the manuscript are
`docker.io/glkoons/osteovision-analysis:v1.5.1`,
`docker.io/glkoons/osteovision-boneseg:v4.1.1` and
`docker.io/glkoons/osteovision-celldetect:v1.2`, on Docker Hub
(https://hub.docker.com/u/glkoons).
See [../CHANGELOG.md](../CHANGELOG.md) for the release history.

### `osteovision-analysis` (CPU, Jupyter)

- **Runs**: Steps 1, 4, 5 and 6, and the Step 3 evaluation notebook.
- **Contents**: Python 3.11, ASAP Python bindings, wholeslidedata,
  `openslide-python`, `scikit-learn`, `statsmodels` (GEE), `pandas`,
  `shapely`, `jupyterlab`.
- **Not inside**: NatureNet weights (Step 2), HoVer-Net source or
  PanNuke weights (Step 3 inference), CUDA runtime.
- **Entrypoint**: Jupyter Lab on port 8888. The first cell of each
  notebook holds two folders, `/data` and `/output`, matching the
  `docker run` mounts; users check them and run all cells.

### `osteovision-boneseg` (GPU)

- **Runs**: Step 2 only (NatureNet inference), PyTorch 1.2 and CUDA 10.
- **Contents**: the NatureNet model and the inference code it needs,
  so the only mount required is your data directory.
- **Not inside**: HoVer-Net, Jupyter, the CPU analysis code.
- **Hardware constraint**: Turing GPUs or older (sm_75 and below).
  Ampere (sm_80, sm_86) and Hopper (sm_90) GPUs produce silently
  corrupted TIFFs, because PyTorch 1.2 lacks those compute-capability
  targets. On Slurm clusters, exclude Ampere-or-newer nodes (adapt the
  node names to your site).

### `osteovision-celldetect` (GPU)

- **Runs**: Step 3 inference only (HoVer-Net whole-slide inference).
- **Base**: `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`.
- **Contents**: the original public HoVer-Net
  (https://github.com/vqdang/hover_net), unmodified, plus the PanNuke
  pretrained weights (`hovernet_fast_pannuke_type_tf2pytorch.tar`).
- **Not inside**: Jupyter, CPU analysis modules, NatureNet.
- **Hardware constraint**: Ampere (sm_86) or older; Hopper (sm_90) is
  incompatible with this PyTorch version.
- **Pinned invocation**: `run_infer.py --proc_mag=20`. At 40x the
  upstream code runs out of memory on these slides, because it caches
  the full slide in NumPy.

---

## 6. Parallel versus serial

| Stage | Parallelism |
|-------|-------------|
| Step 1 | Per slide, independent. |
| Step 2 | Per slide, independent; needs a Turing GPU. |
| Step 3 inference | Per slide, independent; skip-if-exists guards re-runs. |
| Step 3 evaluation | Per slide, fast. |
| Step 4 | Per-slide scoring, then one donor-level split that must see every slide. |
| Step 5 | **Once per dataset.** Trains one classifier on all QC-passing nuclei. |
| Step 6 | **Once per dataset.** Fits the GEE models and the comparison. |

Steps 2 and 3 inference are the time-consuming steps and suit a Slurm
array job. The templates in [../examples/slurm/](../examples/slurm/) show one way to do this.
Steps 4 to 6 run in the analysis container's Jupyter Lab.

---

## 7. Where the locked parameters live

1. The manuscript's Methods and the Supplementary Information list the
   locked parameters and their rationale.
2. Each step's `config_template.yaml` holds the machine-readable
   defaults that the notebooks read:
   [step 1](../pipeline/step1_roi/config_template.yaml),
   [step 2](../pipeline/step2_bone/config_template.yaml),
   [step 3](../pipeline/step3_cells/config_template.yaml),
   [step 4](../pipeline/step4_detection_eval/config_template.yaml),
   [step 5](../pipeline/step5_classification/config_template.yaml),
   [step 6](../pipeline/step6_statistics/config_template.yaml).
   Each notebook fills its template with the folders derived from its
   first cell (`pipeline/notebook_paths.py`) and writes the result to
   `settings.yaml` in its output folder; users do not edit it.

---

## 8. See also

- [./quickstart.md](./quickstart.md): tutorial for running the
  pipeline on a single slide.
- [../pipeline/README.md](../pipeline/README.md): per-step operational
  detail, test commands, and hardware notes.
- [../LICENSES/third_party.md](../LICENSES/third_party.md): third-party
  components, their licenses, and the pinned HoVer-Net commit.
