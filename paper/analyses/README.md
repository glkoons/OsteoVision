# paper/analyses/: validation and sensitivity analyses

The scripts behind the manuscript's cross-validation, sensitivity analyses,
and supplementary diagnostics. Each script's docstring gives its inputs,
outputs, and options (`--help`). The cluster jobs that ran them for the
paper are in [`../cluster_jobs/step5/`](../cluster_jobs/step5/). They run in
the analysis container or any Python with `requirements.txt`, from
the repository root.

## Input: the labeled nucleus table

The validation scripts read the table of HoVer-Net detections matched to
the expert dots (one-to-one, within 10 µm), with their features. Step 5
training writes it as `labeled_nuclei_filtered.csv` (nuclei within 40 µm of
the bone surface; with `use_intensity: true` it carries the five
stain-intensity features). The donor of each slide comes from the donor
table (`--donor-csv`, the layout of
`pipeline/step6_statistics/donor_metadata.csv`), never from the slide name.

## Leave-one-donor-out cross-validation

The released nine-feature classifier, with the 200-permutation test and the
pooled out-of-fold predictions that Figure 3A and 3C use:

```bash
python3 paper/analyses/step6_loo_cv.py \
    --labeled-csv labeled_nuclei_filtered.csv --donor-csv donor_metadata.csv \
    --features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio \
    --model logistic --standardize --n-perm 200 --save-predictions \
    --output-dir loo_cv_9feature
```

The four-feature reference model (Supplementary Figure S3) is the same
command with
`--features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity`
and `--n-perm 0`. Each run writes `loo_cv_per_fold.csv`,
`loo_cv_summary.csv`, and, with `--save-predictions`,
`loo_cv_predictions.csv`; the permutation test adds `permutation_auc.csv`.
These are the `--loo-main-dir` and `--loo-ref-dir` folders that
`paper/figures/make_figures.py` reads.

## Sensitivity of the training zone

Repeats the cross-validation at training-zone widths of 0, 5, 10, 20, and
40 µm, for the four- and the nine-feature model, and writes
`band_sensitivity_summary.csv`:

```bash
python3 paper/analyses/band_sensitivity_sweep.py \
    --labeled-csv labeled_nuclei_filtered.csv --donor-csv donor_metadata.csv \
    --output-dir band_sensitivity --bands 0,5,10,20,40 --n-perm 200
```

With `--n-perm 200` this takes about 13 hours on one CPU; `--n-perm 0` runs
the cross-validation only (about 3.5 hours).

## Sensitivity of the matching radius

Repeats the Step 4 detection evaluation and the Step 5 classifier
cross-validation with the expert-dot matching radius at 5, 7.5, 10, 12.5,
and 15 µm, and writes `radius_sweep_summary.csv`:

```bash
python3 paper/analyses/radius_sensitivity_sweep.py \
    --step4-config <output>/step4_detection_eval/settings.yaml \
    --step5-config <output>/step5_classification/settings.yaml \
    --donor-csv donor_metadata.csv --output-dir radius_sweep
```

The two settings files are the ones the notebooks write; the Step 5 file
needs `splits_csv` (the donor-level split Step 4 writes). Each radius
reruns the full detection evaluation and rebuilds the labeled dataset with
its intensity features, so the full cohort takes about a day;
`--skip-step4` runs the classifier part only. The paper's run is
`../cluster_jobs/step5/13_run_radius_sensitivity.sh`.

## Detection recall per cell type

Step 4 scores the HoVer-Net detections against the expert dots without
regard to the dot's cell type. `pertype_recall.py` repeats the Step 4
geometry and its one-to-one matching (10 µm, bone-proximity zones of 20 and
40 µm) and keeps the type of each matched dot, so recall can be split into
osteoblasts and osteocytes. It checks itself against Step 4: per slide and
zone, its matches, dot counts, and detection counts must equal those in the
Step 4 table, and it stops on any difference. With `--predicted-nuclei` it
also follows each matched dot to its Step 5 label (osteoblast, osteocyte,
removed by the hematoxylin filter, or outside the inference zone).

```bash
python3 paper/analyses/pertype_recall.py \
    --step4-csv <step 4 output>/hovernet_eval_ALL.csv \
    --predicted-nuclei <step 5 output>/predicted_nuclei.csv \
    --out-dir pertype_recall --workers 4
```

It writes `pertype_pooled.csv` and `summary.txt` (pooled over slides),
`pertype_per_slide.csv` (one row per slide, zone, and dot type, keyed by
slide ID), and, with `--predicted-nuclei`, `filter_per_slide.csv`. It writes
no value per donor. The Step 4 modules are found in the repository's
`pipeline/` folder; `--pipeline-dir` points to another copy.

## Other analyses

| Script | What it does |
|---|---|
| `cohort_band_dropout_diag.py`, `analyze_cohort_band_dropout.py` | Symmetric versus asymmetric inference zone across the cohort |
| `diagnose_lacuna_features.py`, `analyze_lacuna_features.py` | Lacuna false positives and the hematoxylin filter on one slide |
| `investigate_ob_age_discordance.py` | Classifier versus expert osteoblast density by donor age |
| `step6_donor_diagnostic.py` | Per-donor feature and count diagnostics |
| `osteoclast_spatial_summary.py` | Distance of the osteoclast annotations to the bone surface |
| `analyzed_area_profile.py` | The analyzed bone area behind the per-area densities |
| `step6_train_with_features.py`, `step6_add_intensity.py`, `step6_add_type_prob.py` | Retraining with a chosen feature set, and adding features to a labeled table |
| `fig1_*.py`, `gabstract_*.py`, `measure_pdf_text.py` | Field selection for the histology figures, and the figure lettering check |

`_donor_table.py` and `_showcase_utils.py` are helper modules the scripts
import.
