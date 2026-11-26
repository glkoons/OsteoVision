# Step 5: Post-hoc Cell-Type Classifier Training

Builds a labeled per-nucleus dataset by matching HoVerNet detections to
expert GT dot annotations (10 µm greedy 1:1 matching), then trains and
evaluates a logistic regression classifier to distinguish osteocytes from
osteoblasts.

This step answers: **Can a simple, interpretable classifier applied after
generic nucleus detection reproduce expert cell-type labeling?**

---

## What this notebook reproduces

The notebook first **applies the released classifier** to every slide,
then optionally **retrains it**.

The released classifier is the **9-feature published classifier**
(single-split AUC 0.9697, LOO 0.9693 ± 0.011, permutation p = 0.00498):
bone surface distance, three HoVer-Net contour-morphology features, and
five Ruifrok–Johnston H&E stain-space intensity features. It is published
as the plain-text parameter file `model/classifier_parameters.yaml`, which
`predict_full_dataset(cfg)` applies directly (see
[Apply the released classifier](#apply-the-released-classifier)). The same
fit is also bundled as a pickle,
`/app/step5_classification/model/classifier_model.pkl`, inside
`osteovision-analysis:v1.5.1` (sha256 `434cf506...0b61f`). Training is
not needed to apply it.

The retrain fits the nine features by default (this notebook's default,
`use_intensity: true`), on the donor-level split that Step 4 writes from
your donor table. Reproducing the released coefficients exactly needs the
split of the released classifier, which follows from the slide-to-donor
key; the key is available on request (see the dataset's data availability
statement). The intensity
extraction takes several hours on the full dataset on one CPU; the
production retrain ran on HPC for parallelism (see
`paper/cluster_jobs/step5/08_run_step5_training_with_intensity.sh` and
`paper/cluster_jobs/step5/09_run_step5_loo_logistic_perm_intensity.sh`).

With `use_intensity: false` the retrain fits the **4-feature
hypothesis-validation classifier** (bone surface distance + three
HoVer-Net contour-morphology features: `area_px2`, `circularity`,
`bbox_eccentricity`). On the full 15-donor cohort this gives single-split
ROC-AUC ≈ 0.87, LOO mean AUC 0.8739 ± 0.066.

---

## Before you start

### Prerequisites
- Step 1 must have completed (the ROI masks). For a retrain, Step 4
  must also have completed with `donor_metadata.csv` in your input
  folder: it writes the donor-level split, `qc1_slide_splits.csv`.
- Steps 2 and 3 must also have completed for the 9-feature
  intensity path (bone mask TIFFs + HoVer-Net JSONs are read during
  Ruifrok–Johnston patch extraction).
- External: ASAP XML annotation files with the `Osteocytes` and
  `Osteoblasts` dot groups, plus the matching WSI files (used to
  read µm/px metadata and, in the intensity path, the patch pixels).

### Folders
The notebook's first cell holds two folders: `/data` for your input and
`/output` for the results. They match the folders in the `docker run`
command, so there is nothing to edit if your input folder follows the
layout of the dataset on the Radboud Data Repository:

```
/data/images/<SLIDE>/<SLIDE>.mrxs     (with its <SLIDE>/ data folder)
/data/annotations/<SLIDE>.xml         (one ROI rectangle; expert dots optional)
/data/donor_metadata.csv              (only for Steps 4 and 6; one row per slide)
/data/precomputed_public/             (optional: deposited Step 2 and Step 3 outputs)
```

The donor table is `donor_metadata.csv` in your input folder; Step 4
reads it. The notebook writes its own settings file,
`/output/step5_classification/settings.yaml`, from `config_template.yaml`;
you never edit it. If a folder or file is missing, the notebook stops and
names it.

### Run
1. Check that the first cell reads `/data` and `/output`, then run all
   cells top to bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

---

## Inputs required

| File | Source | Description |
|------|--------|-------------|
| `/data/precomputed_public/hovernet_json/{slide_id}.json`, else `/output/step3_cells/hovernet/` | Step 3 (osteovision-celldetect) | HoVerNet nucleus detections |
| `/data/annotations/{slide_id}.xml` | Expert annotations | ASAP XML with GT osteocyte/osteoblast dots |
| `/data/precomputed_public/tissue_masks/{slide_id}_bone.tif`, else `/output/step2_bone/` | Step 2 (osteovision-boneseg) | Bone segmentation TIFFs for surface distance |
| `/output/step1_roi/roi_masks/{slide_id}_roi_mask.tif` | Step 1 | ROI masks |
| `/data/images/{slide_id}/{slide_id}.mrxs` | Scanner | WSI files for mpp and the intensity features |
| Training split (retrain only) | Step 4 (`qc1_slide_splits.csv`) | Train/val/test assignments (columns: `slide_id`, `split`) |

### The training split

Required columns: `slide_id`, `split ∈ {train, val, test}`.

Step 4 writes `/output/step4_detection_eval/qc1_slide_splits.csv`
when `donor_metadata.csv` is in your input folder, and the notebook uses
it. Splits are **donor-level**: all slides from the same donor go to the
same partition, preventing data leakage. Without it, the notebook
applies the classifier and stops before training.

---

## How to run

1. **Arrange the input folder** as shown under "Folders" above, and run
   Steps 1 to 4 first (Steps 2 and 3 are not needed when
   `precomputed_public/` is present).

2. **Open `step5_training.ipynb`** in JupyterLab and run all cells.

   Or from the command line:
   ```bash
   cd step5_classification
   jupyter nbconvert --to notebook --execute step5_training.ipynb
   ```

---

## Apply the released classifier

To count osteoblasts and osteocytes with the published classifier, no
training and no `qc1_slide_splits.csv` are needed. `predict_full_dataset`
reads the released parameter file `model/classifier_parameters.yaml`
(also in the dataset's `precomputed_public/` folder), selects the nine
features by name, standardizes them with the file's means and scales,
and applies the coefficients. It needs, per slide, the HoVer-Net JSON,
the tissue mask, the Step 1 ROI mask, the ASAP XML and the WSI (the
WSI supplies the five intensity features). No GPU is used.

On the published dataset, `tools/run_cpu_path.py` does all of this
(see "Without a GPU: the published dataset" in `docs/quickstart.md`).
By hand, in the analysis container:

1. Copy `config_template.yaml` to `config.yaml` and set the paths:
   `hovernet_root`, `xml_root`, `wsi_root`, `masks_root` with
   `bone_mask_subdir` and `roi_mask_subdir`, `output_dir`, and
   `predict_output_dir`. Set `model_path` to
   `classifier_parameters.yaml`. Keep `asymmetric_band: true` and
   `min_h_mean_percentile: 5.0`, the inference settings behind the
   published counts. On the published dataset also set
   `excluded_slides: null`.
2. Run:
   ```bash
   cd /app/step5_classification
   python3 -c "
   import yaml, step5_utils
   cfg = yaml.safe_load(open('config.yaml'))
   print(step5_utils.predict_full_dataset(cfg))"
   ```

Outputs in `predict_output_dir`: `predicted_cell_counts.csv` (one row
per slide: `n_total`, `n_in_band`, `n_osteocyte`, `n_osteoblast`,
`n_outside_band`, `n_lacuna_filtered`) and `predicted_nuclei.csv` (one
row per nucleus inside the inference zone with its label, its probability,
and `H_mean`, the mean hematoxylin the filter tests; the nuclei the filter
removes stay in the table, labeled `lacuna_filtered`). A slide without a ROI
mask is skipped with a warning. `model_path` may also point at a
`classifier_model.pkl` from your own training run.

---

## Output

| File | Description |
|------|-------------|
| `labeled_nuclei.csv` | All matched nuclei (before surface filter) |
| `labeled_nuclei_filtered.csv` | Within the distance limit of the training set (≤ 40 µm) |
| `classifier_metrics.csv` | ROC-AUC, balanced accuracy, confusion matrix, feature coefficients |
| `roc_curve.png` | ROC curve with AUC annotation |
| `confusion_matrix.png` | Confusion matrix on test slides |
| `feature_importance.png` | Logistic regression coefficient magnitudes |

### Key columns in `labeled_nuclei.csv`

| Column | Description |
|--------|-------------|
| `slide_id`, `batch`, `split` | Slide identity and split |
| `pred_id` | HoVerNet instance ID |
| `x_wsi`, `y_wsi` | Nucleus centroid in WSI pixels |
| `gt_label` | `osteocyte` or `osteoblast` |
| `match_dist_um` | Distance to matched GT dot (µm) |
| `bone_surface_dist_um` | Distance to bone surface (µm; NaN if masks not configured) |
| `area_px2`, `circularity`, `bbox_eccentricity` | Morphology (if contours in JSON) |

---

## Statistical / algorithmic design

### Label assignment (locked)

Each HoVerNet-detected nucleus is matched to its nearest GT dot in WSI
coordinates (converted to µm using `mpp_um_per_px`).  If the nearest dot is
within **10 µm**, the nucleus is assigned that dot's label.  Otherwise it is
discarded.  Matching is **greedy 1:1** (each GT dot can match at most one
prediction, and vice versa).

### Coordinate system

Both HoVerNet centroids and ASAP GT dots are in **WSI pixel coordinates**.
Distances are computed in µm: `dist_µm = dist_px × mpp_um_per_px`.

The configuration uses `mpp_um_per_px: 0.24`, the native pixel size of the scans (0.2426 µm/px; 3DHISTECH Pannoramic 1000, 20× objective, MIRAX .mrxs files) rounded as in the published runs.

### Bone surface distance (locked from Step 4)

Uses the same Mapping B + bone-surface EDT pipeline as Step 4:
1. Select pyramid page near 4 µm/px with a matching bone page.
2. Compute the outer bone surface ring (bone ∩ ~eroded_bone).
3. Run Euclidean distance transform on the crop.
4. Map each nucleus WSI coord to the working grid and look up the distance.

Surface distance = 0 for nuclei on the surface ring; increases inward and
outward.  QC and bone-proximity zone definitions are identical to Step 4.

### Classifier

**Logistic regression** with `class_weight="balanced"`:
- Balances the unequal numbers of osteocytes and osteoblasts (class_weight = balanced).
- Features are standardized, so each coefficient is the change in the log-odds of an osteoblast prediction per standard deviation of that feature.
- Donor-level splits prevent data leakage between train and test.

Positive class = osteoblast (the surface-lining cell type, typically the
minority class).  ROC-AUC > 0.7 indicates useful classification.

### Features

The **shipped 9-feature classifier** (trained via the HPC
`paper/cluster_jobs/step5/08_run_step5_training_with_intensity.sh` wrapper + bundled as
`classifier_model.pkl` in `osteovision-analysis:v1.5.1`; the same fit is
published in plain text as `model/classifier_parameters.yaml`, which
gives the nine feature names, standardization means and standard
deviations, coefficients and intercept) uses:

| Feature | Source | Biological rationale |
|---------|--------|---------------------|
| `bone_surface_dist_um` | EDT pipeline | Osteoblasts line bone surface (low distance); osteocytes are embedded (higher distance) |
| `area_px2` | HoVerNet contour | Osteoblasts are typically larger than osteocytes |
| `circularity` | HoVerNet contour | Osteocytes in lacunae are more elongated |
| `bbox_eccentricity` | HoVerNet contour | Osteocyte lacunae are more ellipsoidal |
| `H_mean`, `H_std` | Ruifrok–Johnston H-channel of the WSI patch | Hematoxylin stains nuclear chromatin; the patch around an osteoblast gives a stronger mean hematoxylin signal than the patch around a matrix-embedded osteocyte |
| `E_mean`, `E_std` | Ruifrok–Johnston E-channel | Eosin stains cytoplasm/matrix; osteocyte lacunae sit in eosin-dense bone matrix |
| `HE_ratio` | derived | Normalized chromatin-to-cytoplasm balance |

In the parameter file, `bbox_eccentricity` is the bounding-box aspect ratio (the shorter side of the nucleus's axis-aligned bounding box divided by the longer side). The five stain features are the deconvolved channel values of the OsteoVision implementation (fixed Ruifrok–Johnston matrix, `step5_utils._od_to_he`), which can be negative. Features from another deconvolution tool must be recomputed with the OsteoVision code before the released parameters are applied.

The **4-feature baseline** (`bone_surface_dist_um` + 3 morphology) is the
hypothesis-validation run and is what this notebook reproduces when you
run `Cell → Run All`; see the notebook intro for why the 9-feature
retrain runs via the HPC scripts instead.

---

## Interpretation notes

- **Shipped 9-feature model**: LOO-CV AUC 0.969 ± 0.011, single-split
  AUC 0.970, Cohen's κ 0.84.
- **4-feature baseline (this notebook's default)**: LOO-CV AUC
  0.8739 ± 0.066, single-split AUC 0.865.
- **Without surface distance** (morphology only): ROC-AUC drops
  substantially (spatial position is the dominant cue at the baseline
  level).
- **Wide confidence intervals** are expected with small test sets; report
  slide-count alongside metrics.
- The classifier cannot recover nuclei that HoVer-Net missed. It does not remove detections: every detection in the inference zone is labeled an osteoblast or an osteocyte.

---

## Dependencies

```
pandas >= 1.3
numpy >= 1.24
scipy >= 1.7
scikit-learn >= 1.0
matplotlib >= 3.5
tifffile >= 2022.5
pyyaml >= 6.0
openslide-python >= 1.3  (optional, for bone surface distances)
```

**Recommended: run in the `osteovision-analysis` Docker image** — it
bundles OpenSlide, all Python dependencies (pandas, scikit-learn, etc.)
and Jupyter. No local install is required.

For development or local environments, install via conda:
```bash
conda install -c conda-forge pandas numpy scipy scikit-learn matplotlib tifffile pyyaml
conda install -c conda-forge openslide-python  # optional
```

---

## HPC / SLURM notes

Step 5 is CPU-only and fast (seconds to minutes).  The main bottleneck is
bone surface distance computation (if enabled), which is parallelisable by
slide.

```bash
#!/bin/bash
# ---- ADAPT THESE LINES FOR YOUR CLUSTER ----
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
# --------------------------------------------

cd /path/to/step5_classification
conda activate your_env
jupyter nbconvert --to notebook --execute step5_training.ipynb \
    --output step5_training_executed.ipynb
```
