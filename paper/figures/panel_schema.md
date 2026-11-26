# Panel data files: schema

`paper/figures/panel_data.py` writes one CSV per data panel of the OsteoVision
figures (Figures 2 to 5, Supplementary Figures S2 and S3) plus
`VALUES.json`, from the outputs of a pipeline run. This file lists each CSV's
columns and units, and the pipeline file and computation it comes from.

Abbreviations: AUC, area under the receiver operating characteristic (ROC)
curve; LOO-CV, leave-one-donor-out cross-validation; GEE, generalized
estimating equations; RR, rate ratio; CI, 95% confidence interval; RDP,
Ramer-Douglas-Peucker line simplification; GPU, graphics processing unit.

## Conventions (all files)

- UTF-8 without byte-order mark, comma separator, period decimal point, LF
  line ends, no index column. A blank cell means "no value in this column on
  this row" (stacked layouts, unequal group sizes).
- No panel prints a donor label or a result per donor (since 2026-11-26,
  to protect the slide-to-donor key). `--donor-labels` and
  `--donor-label-csv` are still accepted and only checked.
- No current panel prints slide IDs; `--slide-label-csv` (columns `old_name`,
  `new_name`) is still accepted.
- No file carries a per-donor sex or age next to a donor label. Figure 4
  splits donor points by sex without donor labels.
- `--tag 310` appends `_310` to every file name (the published exports).
- Decimals are fixed per column (stated below); they match the published
  exports byte for byte.

## Inputs

| Key | Pipeline output | Written by | Default path under `--pipeline-root` |
| --- | --- | --- | --- |
| eval | `hovernet_eval_FILTERED_QC1pass.csv` | step 4 (`step4_utils`) | `step4/evaluation/` |
| counts | `cell_counts_compiled.csv` | step 6 (`compile_cell_counts.py`) | `step6/` |
| predicted counts | `predicted_cell_counts.csv` | step 5 prediction (`step5_utils`) | `step5_predictions/` |
| LOO main | `loo_cv_predictions.csv`, `loo_cv_per_fold.csv`, `permutation_auc.csv`, `loo_cv_summary.csv` | `paper/analyses/step6_loo_cv.py --save-predictions` (nine features, logistic, standardized) | `step6/loo_cv_9feature/` |
| LOO reference | `loo_cv_predictions.csv`, `loo_cv_per_fold.csv` | `paper/analyses/step6_loo_cv.py --save-predictions --skip-permutation` (four features) | `step6/loo_cv_4feature/` |
| classifier | `classifier_parameters.yaml` | `tools/export_classifier_parameters.py` | the shipped `pipeline/step5_classification/model/` copy |
| timing | `timing_original_hovernet.csv` | step 3 HPC wrappers (`examples/slurm/`) | `step3/` (optional) |
| donor table | `donor_metadata.csv` layout | the user | `--donor-csv` (required) |

Every input has its own flag (`--eval-csv`, `--counts-csv`,
`--predicted-counts`, `--loo-main-dir` or `--loo-main-predictions` and so on,
`--classifier-params`, `--timing-csv`). The exclusion list and the
internal-name mapping are applied with the pipeline's own flags
(`--excluded-slides`, `--slide-id-mapping-csv`; `pipeline/slide_exclusion.py`,
mode `all_or_none`, so already-filtered tables pass).

A panel whose input is absent is skipped and listed under `skipped` in
`VALUES.json`. Without a `sex` column in the donor table, Figures 4A, 4B, 5A
and 5B are skipped. Without `age`, Figures 5A and 5B and the Figure 4 RR
annotation are skipped (the Figure 4 points are still written).

## Files

### `Fig2A_DetectionPRF.csv`: pooled detection precision, recall, F1

- Columns: `Metric` (`Precision`, `Recall`, `F1`), then one column per
  bone-proximity zone found in the eval file (`20 µm zone`, `40 µm zone`).
  Unitless, 6 decimals.
- Source: eval. TP, FP and FN summed over all slides per band; precision
  TP/(TP+FP), recall TP/(TP+FN), F1 2PR/(P+R). Cross-checked against
  `step6_utils.detection_summary` (4 decimals).

### `Fig2B_PerSlideF1.csv`: per-slide F1 (histogram source)

- One column, `Per-slide F1 score (20 µm zone)` (first zone of the eval
  file); one row per slide, sorted ascending, 6 decimals.
- Source: eval, `band20_f1`.

### `Fig3A_ROC.csv`: pooled ROC of the main model

- Columns: `X` (false-positive rate), `Classifier` (true-positive rate),
  `Chance` (filled on the first and last rows only). 6 decimals.
- Source: LOO main predictions, all held-out nuclei pooled. Vertices from
  `sklearn.metrics.roc_curve(drop_intermediate=True)`, thinned by RDP with
  tolerance 0.0001 ROC units (`--rdp-pooled`; reproduces the published
  panel tables), rounded to 6 decimals.

### `Fig3B_PerFoldROC.csv`: per-fold mean ROC with ± 1 SD, pooled curve, chance

- Columns: `X`, `Per-fold mean`, `Per-fold mean - SD`, `Per-fold mean + SD`,
  `Pooled`, `Chance`. The first 101 rows hold the three per-fold columns on
  the false-positive-rate grid 0, 0.01, ..., 1; then the pooled rows (value
  in `Pooled` only), then `Chance` (0, 0) and (1, 1). 6 decimals.
- Source: LOO main predictions grouped by held-out fold. Each fold's ROC
  curve (sklearn `roc_curve`, full resolution) is interpolated onto the
  grid; the columns are the pointwise mean and the mean ± 1 SD (ddof 1),
  clipped to 0 to 1. No single fold's curve or AUC is written. `Pooled`
  is the Figure 3A curve. The fold count, mean and SD of the fold AUCs are
  in `VALUES.json` (`n_folds`, `mean_fold_auc`, `sd_fold_auc`).

### `Fig3C_PermNull.csv` and `Fig3C_PermNull_raw.csv`: permutation null

- Binned: `Bin start`, `Bin end` (3 decimals), `Bin center` (4 decimals),
  `Count`. Bins 0.001 wide (`--perm-bin-width`) on multiples of 0.001,
  spanning the null.
- Raw: one column, `Permuted AUC`, 8 decimals, file order.
- Source: LOO main `permutation_auc.csv` (mean per-fold AUC of each
  donor-stratified label shuffle). The observed value is the mean of
  `loo_cv_per_fold.csv`; p = (k + 1)/(n + 1) with k permutations at or above
  it, checked against `loo_cv_summary.csv`.

### `Fig3D_SignedCoef.csv`: classifier coefficients

- Columns: `Feature` (display label), `Osteoblast (+)`, `Osteocyte (−)`
  (class names from the parameter file; positive class first). Each row
  has its standardized coefficient in the column of its sign, 4 decimals.
  Rows sorted by descending absolute value.
- Source: `classifier_parameters.yaml` through
  `model_io.load_classifier_parameters` (shipped model: SLURM job 800546).
  Not refit by this script.

### `Fig4A_OsteoblastDensityBySex.csv`, `Fig4B_OsteocyteDensityBySex.csv`

- Columns: `<Cell> F`, `<Cell> M` (other sex codes after these). One value
  per donor, sorted descending within each column, whole numbers (since
  2026-11-26; key protection), cells per
  mm² of bone. Unequal column lengths leave blank cells. No donor label.
- Source: counts with the donor table's `donor_id` and `sex`. Each point is
  one donor's pooled density: summed dots over summed bone area.
  Group lines are the medians of the donor points (`VALUES.json`).
- Annotation (`VALUES.json`): Set A GEE from `step6_gee`
  (`prepare_long_format`, `run_all_models`, `run_gee_model`): cell count by
  sex + age (+ C(block_id) when more than one block), negative binomial,
  exchangeable correlation, donor clusters, log bone-area offset; RR female
  vs male, written as `RR 1.45 (1.08–1.93) *` (`*` for p < 0.05,
  `--alpha`).

### `Fig5A_SexForest.csv`, `Fig5B_AgeForest.csv`: GEE forest plots

- Columns: `Order (top to bottom)`, `Cell type`, `Source` (`Ground truth`,
  `Classifier`), `Marker` (`filled`, `open`), `RR`, `CI low`, `CI high`,
  `ln RR`, `ln half-width`. RR and CI at the pipeline's 4 decimals; ln
  values computed from those, 4 decimals. 5A: female vs male; 5B: per 10
  years of age.
- Source: `step6_utils.gee_comparison` on the counts (ground truth) and the
  predicted counts (classifier): cell count by sex + age, negative binomial,
  exchangeable, donor clusters, log bone-area offset. A model without a
  finite estimate writes empty cells and a warning.

### `FigS3_ROC.csv`: pooled ROC of the reference and main models

- Columns: `X`, `4-feature`, `9-feature`, `Chance` (labels set by
  `--ref-label`, `--main-label`). Reference rows first (value in column 2
  only), then main rows (column 3 only), then `0,,,0` and `1,,,1`.
  6 decimals; same vertex rule as Figure 3A.

### `FigS2_GPUtiming.csv`: HoVer-Net wall-clock time per run

- One column per GPU type (vendor and memory size dropped from the name,
  e.g. `RTX 3080 Ti`), ordered from the fastest to the slowest median run;
  each column holds that GPU's runs in file order as `total_sec / 60`
  (copy, inference, copy-back), minutes, 2 decimals. Unequal lengths leave
  blank cells. Runs of excluded slides and runs whose `status` is not `OK`
  are dropped (counts in `VALUES.json`).

## `VALUES.json`

One object per written panel under `panels`, with the unrounded values
behind every number figure text prints and the label strings themselves
(for example `Fig3A.label` = `Pooled AUC = 0.96`, `Fig3B.label_mean`,
`Fig3C.label_p`, `Fig4A.annotation.label`, `Fig5A.rows[i].label`,
`S3.label`, `S2.median_minutes_from_2dp_values`). Also:
`skipped` (panel: reason), `files` (name: sha256, lines), `inputs` (path,
sha256), `exclusion` (public IDs excluded, slides and rows in and out per
input), `design_parameters`, `donor_labels`.

## Tests

`paper/figures/test_panel_data.py`: on the authors' workstation, every file
generated from the canonical 310-slide inputs must be byte-identical to
the published 310-slide panel files
(skipped elsewhere); everywhere, a synthetic fixture
(`paper/figures/fixtures/tree/`, written by `fixtures/make_fixture.py`,
generic IDs, never used for a paper figure) runs every panel end to end.
