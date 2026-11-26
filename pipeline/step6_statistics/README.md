# Step 6: Statistical Analysis

The final step of the OsteoVision pipeline, covering two analyses in a
single notebook (`step6_statistics.ipynb`):

**Section A — The manuscript's models** first compiles the per-slide
counts (expert dots, bone area, and the donor table), then fits model B
of the manuscript (`step6_block_models_manuscript.py`): a negative-binomial
GEE (alpha 1, log link) with log(bone area) as offset, sex and age as
fixed effects, slides clustered by donor with tissue blocks nested within
donors (nested-exchangeable working correlation), and robust standard
errors with t(14) small-sample intervals. The same model is fitted to the
expert counts and to the Step 5 classifier counts. Results go to a
timestamped `model_B_<date>_<time>/` folder (`Table3_modelB.csv`,
`MANUSCRIPT_NUMBERS_B.md`).

**Section B — Performance comparison** evaluates HoVer-Net detection
and the Step 5 classifier against GT.

---

## What this step produces

| Output file | Description |
|---|---|
| `detection_summary.csv` | Micro-averaged and median P/R/F1 per bone-proximity zone |
| `detection_by_donor.csv` | Per-donor detection metrics |
| `classification_by_donor.csv` | Per-donor classification accuracy |
| `classifier_metrics.json` | Single-split AUC, LOO mean AUC, balanced accuracy, Cohen's κ |
| `gee_comparison.csv` | GEE rate ratios (sex, age) for OB and OC under both labelings |
| `labeled_with_predictions.csv` | All step-5 nuclei plus the classifier's hard predictions |
| `timing_summary.csv` | HoVer-Net inference time by GPU type |
| `density_comparison.csv` | HoVer-Net detection count vs GT count per slide |

---

## Before you start

### Prerequisites
- Steps 4 and 5 must have completed: this step reads
  `/output/step4_detection_eval/hovernet_eval_ALL.csv`,
  `/output/step5_classification/labeled_nuclei_filtered.csv`, and
  `/output/step5_classification/predictions/predicted_cell_counts.csv`.
- `donor_metadata.csv` in your input folder, one row per slide
  (`slide_id`, `donor_id`, `sex`, `age`, `block_id`, `section_id`).
- External: Docker (for the `osteovision-analysis` image) and a
  Jupyter-capable browser.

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

The notebook writes its own settings file,
`/output/step6_statistics/settings.yaml`, from `config_template.yaml`; you
never edit it. If a folder or file is missing, the notebook stops and
names it.

### Run
1. Check that the first cell reads `/data` and `/output`, then run all
   cells top to bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

### Output verification

After the notebook finishes, confirm each of the following before
treating the run as successful:

- `/output/step6_statistics/gee_comparison.csv` exists and has 4 rows — one each
  for OB (GT-labeled), OB (classifier-labeled), OC (GT-labeled), and
  OC (classifier-labeled).
- `/output/step6_statistics/classifier_metrics.json` reports the same single-split
  ROC-AUC (0.9697) and LOO mean AUC (0.9693 ± 0.0109) as the upstream
  step-5 retrain on the 15-donor cohort. A
  mismatch indicates a stale input CSV or a config-pinned
  `bone_label`/`band_um` that does not match step 5.
- `/output/step6_statistics/labeled_with_predictions.csv` row count matches the
  cohort total nuclei within the 40 µm distance limit of the training set (i.e. the row
  count of step 5's `labeled_nuclei_filtered.csv`).

---

## How to run

### 1. Pull the Docker image

The published Docker image bundles every Python dependency, ASAP, and
Jupyter Lab. No conda or pip installs are needed on the host.

```bash
docker pull docker.io/glkoons/osteovision-analysis:v1.5.1
```

Earlier container tags (v1.5, v4.1) were internal development builds
and were never published; use the pinned tags v1.5.1, v4.1.1, and v1.2.
`v1.5.1` is rebuilt from the public source tree with the same package
versions as the internal development build.

### 2. Mount your input and output folders and launch Jupyter

```bash
docker run --rm -it \
    -p 8888:8888 \
    -v /path/to/your/input:/data \
    -v /path/to/your/output:/output \
    docker.io/glkoons/osteovision-analysis:v1.5.1
```

The image starts JupyterLab in `/app`. Open the URL printed in the
terminal in your browser.

### 3. Open and run the notebook

In JupyterLab, open `step6_statistics/step6_statistics.ipynb`, check that
the first cell reads `/data` and `/output`, and select
`Run → Run All Cells`. The notebook prints a per-section summary and
writes every output to `/output/step6_statistics/`.

---

## Analyses

### 1. Detection performance

How well does HoVer-Net detect nuclei near bone? Reported as precision,
recall, and F1 at bone-proximity bands of 20 µm and 40 µm. Only
QC1-passing slides are included.

### 2. Classification performance

How well does the step 5 classifier distinguish osteoblasts from
osteocytes? Reports accuracy, per-class metrics, and per-donor
breakdown. Also shows the distribution of HoVer-Net's PanNuke type
predictions for comparison (generic histopathology types, not
bone-specific).

### 3. Detection density

Compares total HoVer-Net detection counts to expert annotation counts.
HoVer-Net detects all nuclei, not just osteoblasts/osteocytes, so the
ratio indicates how many "extra" detections the generic model produces.

### 4. Timing

Per-slide HoVer-Net inference time by GPU type. Useful for estimating
compute requirements for new datasets.

---

## Dependencies

**Recommended: run in the `osteovision-analysis` Docker image** — it
bundles all required Python packages and Jupyter. No local install is
required.

For development or local environments:
```bash
pip install pandas numpy matplotlib scikit-learn pyyaml statsmodels
```

---

## End of pipeline

This completes the OsteoVision pipeline. The OsteoVision manuscript (preprint
forthcoming on bioRxiv) gives the interpretation of these
results, including the comparison of GT-derived versus
sex and age effects estimated from the classifier counts on osteoblast and osteocyte
density.
