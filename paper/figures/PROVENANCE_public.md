# Figure provenance

This file records, for every figure of the OsteoVision paper, the script
that makes it, its inputs, the command, the key numbers and a checksum.
Every figure can be regenerated from the pipeline's own outputs with
`paper/figures/make_figures.py` (see "Regenerate every figure" in
[`README.md`](README.md)).

Slides are named by their public IDs (`BONE_0001` to `BONE_0310`) and
donors by their public numbers (1 to 15). Pipeline files are named as in
the default output layout of `panel_data.py` (paths under a pipeline
output root). Coordinates are level-0 pixels.

Abbreviations: AUC, area under the receiver operating characteristic
(ROC) curve; CI, confidence interval; GEE, generalized estimating
equations; GPU, graphics processing unit; LOO-CV, leave-one-donor-out
cross-validation; SD, standard deviation.

## Cohort

The figures use the 310 deposited slides from 15 donors.

## Data figures: Figures 2 to 5, S2 and S3

**How the published versions are made.** The published Figures 2 to 5,
S2 and S3 are drawn by `plot_panels.py` and assembled by
`compose_figures.py` from the panel CSV files listed below.

**Command** (one run writes every panel CSV, every Python panel and every
composite):

```
python paper/figures/make_figures.py \
    --pipeline-root <output> \
    --donor-csv <donor table> \
    --tag 310 \
    --out-dir <figures_out>
```

The panel CSVs land in `<figures_out>/panel_data/`, the panels in
`panels/` and Figures 2, 3, 4 and 5 in `figures/`. The donor table
has the columns `slide_id`, `donor_id`, `sex`, `age` and `block_id` (the
layout of `pipeline/step6_statistics/donor_metadata.csv`). The deposit
does not contain it. Without a donor table, Figure 2
and S2 can still be made (see the README).

**Inputs** (under `<output>`):

| Input | Pipeline file | Used by |
| --- | --- | --- |
| Detection evaluation | `step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv` | Figure 2 |
| Compiled counts | `step6/cell_counts_compiled.csv` | Figures 4, 5 |
| Classifier counts | `step5_predictions/predicted_cell_counts.csv` | Figure 5 |
| Nine-feature LOO-CV | `step6/loo_cv_9feature/` (`loo_cv_predictions.csv`, `loo_cv_per_fold.csv`, `permutation_auc.csv`, `loo_cv_summary.csv`) | Figure 3, S3 |
| Four-feature LOO-CV | `step6/loo_cv_4feature/` (`loo_cv_predictions.csv`, `loo_cv_per_fold.csv`) | S3 |
| HoVer-Net timing | `step3/timing_original_hovernet.csv` | S2 |
| Classifier parameters | `pipeline/step5_classification/model/classifier_parameters.yaml` (shipped) | Figure 3D |

The rate ratios of Figures 4 and 5 come from the pipeline's GEE models
(`pipeline/step6_statistics/step6_gee.py` and
`step6_utils.gee_comparison`).

**Panel CSV files at 310 slides.** The sha256 checksums are those of the
panel files of the published figures, written on 2026-11-26 by
`panel_data.py` (as run by `make_figures.py` with the command above) from
the authors' pipeline outputs, with `--gee-model B`. The same run's
`figure_data` folder holds these files and the Supplementary Figure S5
panel (`FigS5_OsteocyteHematoxylin_310.csv`, written with `--panels S5`).
No file holds a result per donor: Figure 3B holds the per-fold mean and
SD curves, and the Figure 4 densities are whole numbers.

| Figure, panel | File | Lines | sha256 |
| --- | --- | --- | --- |
| 2A | `Fig2A_DetectionPRF_310.csv` | 4 | `0bf15088503cb0b77ca578e1ab0e39a113faa64a78ca0c518c846dd66a4cbdba` |
| 2B | `Fig2B_PerSlideF1_310.csv` | 311 | `74638b3a174bb771d943eccba7a9980a79627d948a5a9f1243898302d58f5155` |
| 3A | `Fig3A_ROC_310.csv` | 124 | `07676e54cc2356d2203c3f3d9933ddb1e28b97deb6cadc253323c4802713718c` |
| 3B | `Fig3B_PerFoldROC_310.csv` | 227 | `ea615ccbcbe7451740096b2aba9e71d4a218c5a713fccea8c69588f0fbdfa86a` |
| 3C | `Fig3C_PermNull_310.csv` | 9 | `fc4b0564d950707a7226d5600d99420e9b3f5200acb5a7eff1d9f6ef367303aa` |
| 3C (raw values) | `Fig3C_PermNull_raw_310.csv` | 201 | `b98947043de2aa1a59459ae15be48011ef84cfc46957d423965e31ac0de649f1` |
| 3D | `Fig3D_SignedCoef_310.csv` | 10 | `dbee2953e55a714741ec36a3ec13115329fee34aeef79863e41ec622a610f3a4` |
| 4A | `Fig4A_OsteoblastDensityBySex_310.csv` | 9 | `92b9d996556d900c4a47ebb3b21c628bd11f3ac4e830995a6a1fcd994a2bd509` |
| 4B | `Fig4B_OsteocyteDensityBySex_310.csv` | 9 | `9f0ab761a18038de1283706ccb444c0e9f4148aa308db05f25e8d96328e2b808` |
| 5A | `Fig5A_SexForest_310.csv` | 5 | `921496712c12809b59a2b03c6c3185bb317ef09aaf1b6cf6190a01e4c1a3d98f` |
| 5B | `Fig5B_AgeForest_310.csv` | 5 | `e306aeaa00ee50ba37ba2332af4e09faeb32278d0bc48abd268d4bda5edbd8be` |
| S2 | `FigS2_GPUtiming_310.csv` | 148 | `144a5a7cd09e4476a5a0974c5ef4336c27e61c8c95f8c2a6d4e632d4bf36f98b` |
| S3 | `FigS3_ROC_310.csv` | 422 | `70fc70e581afc4700c5634089f241befcce6a28707a2e0310ef97c5da26527bd` |
| S5 | `FigS5_OsteocyteHematoxylin_310.csv` | 8808 | `6dfbb516b16393889e50a821f0ad0422f23f6f6eb5f2b80722c0724d2a22e179` |

The column layouts are documented in [`panel_schema.md`](panel_schema.md).

**Key numbers at 310 slides** (from `VALUES.json` of the same run):

- **Figure 2.** Pooled detection precision, recall and F1 in the 20 µm
  zone: 0.114, 0.611 and 0.193. In the 40 µm zone: 0.115, 0.654 and
  0.195. Per-slide F1 (20 µm zone) in bins centered on 0.00 to 0.55: 7,
  21, 23, 44, 46, 46, 46, 34, 19, 14, 8 and 2 slides; median 0.246.
- **Figure 3.** Pooled AUC 0.963 over 332,389 nuclei. Mean per-fold AUC
  0.969 (SD 0.011) over 15 donor folds. Permutation
  null: 200 permutations between 0.4967 and 0.5033, none at or above the
  observed 0.969, so p = 1/201 = 0.005. Largest coefficients:
  hematoxylin intensity (mean) +2.270, eosin intensity (SD) +2.020,
  distance to bone surface -1.184 (positive class osteoblast; parameter
  file of SLURM job 800546).
- **Figure 4.** One point per donor (8 female, 7 male): summed dots over
  summed bone area. Osteoblast medians 84.2 (female) and 65.0 (male)
  cells/mm². Osteocyte medians 126.2 and 157.7. GEE rate ratio, female
  versus male: osteoblasts 1.45 (95% CI 1.08 to 1.93, p = 0.012),
  osteocytes 1.08 (0.75 to 1.56, not significant).
- **Figure 5.** Female versus male: osteoblasts 1.43 (1.07 to 1.90)
  ground truth and 1.37 (0.73 to 2.58) classifier; osteocytes 1.03 (0.74
  to 1.44) and 0.96 (0.66 to 1.39). Per 10 years of age: osteoblasts
  1.02 (0.91 to 1.15) and 1.53 (1.08 to 2.17); osteocytes 1.06 (0.89 to
  1.26) and 1.16 (0.94 to 1.44).
- **S3.** Pooled AUC 0.860 (four features) and 0.963 (nine features).
  Mean per-fold AUC 0.874 and 0.969.
- **S2.** 401 HoVer-Net runs on five GPU types. Median minutes per run:
  A100-SXM4 22.24, A100-PCIE 24.37, RTX 3080 Ti 30.43, RTX 2080 Ti 46.58,
  GTX 1080 Ti 63.47.

**Python versions** (vector PDF, 1000 dpi PNG and TIFF):

| Figure | Size | PNG |
| --- | --- | --- |
| Figure 2 | 155.0 x 74.5 mm | 6102 x 2933 px |
| Figure 3 | 196.0 x 161.0 mm | 7716 x 6338 px |
| Figure 4 | 127.0 x 65.5 mm | 5000 x 2578 px |
| Figure 5 | 137.0 x 86.5 mm | 5393 x 3405 px |
| Figure S3 (single panel) | 80.0 x 70.0 mm | 3149 x 2755 px |
| Figure S2 (single panel) | 76.0 x 80.0 mm | 2992 x 3149 px |

The PNG checksums of the Python versions are not recorded. They depend on
the installed fonts and Matplotlib version, while the panel CSVs above do
not.

## Histology figures: Figure 1, S4 and the graphical abstract

These three figures are drawn by Python scripts.
`histology_config.example.yaml` holds the three commands below as a
configuration for `make_figures.py --histology-config`.

Input roots: `<dataset>` is the dataset deposit (`images/`,
`annotations/`); `<step2>` and `<step3>` are the step 2 tissue masks and
the step 3 HoVer-Net JSON files; `<predictions>` and `<verified>` hold
per-nucleus prediction tables written by
`paper/analyses/fig1_extract_real_predictions.py`; `<results>` holds the step 6
compiled count table.

The checksums are MD5 of the published PNG. On 2026-10-02 each was
reproduced byte for byte by `make_figures.py` with the fields and flags
below, on the authors' working copies of the same inputs
(`test_make_figures.py`). The slide regions were served from a recorded
copy, and the Arial font was installed, since the checksum covers the
rasterized text.

### Figure 1: pipeline overview

- **Script:** `paper/figures/fig1_pipeline_overview.py`
- **Slide:** `BONE_0235`.
- **Fields:** whole-slide view (panel A), the region of interest with a
  6 % border (9.3 mm); region (panels B, D) at (53778, 70134), 9000 px
  (2.18 mm); detail (panels C, E, F, G, H) at (57866, 74222), 825 px
  (200.1 µm).
- **Command:**

```
python paper/figures/fig1_pipeline_overview.py \
    --wsi <dataset>/images/BONE_0235/BONE_0235.mrxs \
    --xml <dataset>/annotations/BONE_0235.xml \
    --bone-mask <step2>/tissue_masks/BONE_0235_bone.tif \
    --hovernet-json <step3>/hovernet/BONE_0235.json \
    --predictions <predictions>/fig1_BONE_0235_predictions.csv \
    --wide-xy 53778 70134 --wide-size 9000 \
    --tight-xy 57866 74222 --tight-size 825 \
    --output fig1_pipeline_overview.png
```

- **Key numbers** (printed by the script): pixel spacing 0.2425 µm; bone
  fraction 0.569 (detail) and 0.395 (wide); 24 detections in the detail
  field, of which 21 are classified (9 osteoblasts, 12 osteocytes) and 3
  are not classified; 7 expert osteoblasts and 11 expert osteocytes in
  the detail field; no region-of-interest edge in the wide field.
- **Render:** 190.0 x 196.3 mm, 3747 x 3872 px at 501 dpi; rendered
  2026-10-23 as the nine-panel grid (input, pipeline, output). Panel I
  prints 9 osteoblasts and 12 osteocytes, 0.026 mm² of bone in the
  field. The six-panel render of 2026-10-09 on the same fields had PNG
  MD5 `d6f46cfbacf3975a7b16f0f8752963fb`.
- **Published PNG MD5:** `e5cf09a5f477d9f6a8f72ae9fa8d21fb` (2026-11-26: detected nuclei in panel E as plus signs, row titles Input, Pipeline and Output, scale bars drawn over their label boxes, legend "Inference zone edge (40 µm into marrow)", and "Predicted osteoblast" and "Predicted osteocyte" in both legends). Before: `cc609ebf9ddfc024d9e5a24c30fbcf24` (2026-11-06: panel A scale bar "2 mm" at the bottom right; titles "B.  Region, 2.2 × 2.2 mm" and "C.  Detail, 200 × 200 µm"; the 2026-10-23 render was `b31f5c3f32f9fc2097fd9a8bb646a2a3`)

### Supplementary Figure S4

- **Script:** `paper/figures/figS4_field.py`
- **Slide and field:** not part of the public release. The field is
  2400 x 2400 px (582 µm), read at pyramid level 0 (the script's
  automatic choice).
- **Command:**

```
python paper/figures/figS4_field.py \
    --wsi <dataset>/images/your_slide/your_slide.mrxs \
    --xml <dataset>/annotations/your_slide.xml \
    --crop-x your_x --crop-y your_y --crop-size 2400 \
    --scalebar-um 100 \
    --output figS4_field.png
```

- **Render:** 190.0 x 117.8 mm, 3747 x 2324 px at 501 dpi; rendered
  2026-11-26.
- **Published PNG MD5:** `64c8d40ee9a17d9f7460f077a05b46d3` (2026-11-26 render). Before: `31e2a021aeb31728b6037ed3acbf668a` (2026-10-08)

### Graphical abstract

- **Script:** `paper/figures/graphical_abstract.py`
- **Slide:** `BONE_0230`.
- **Field:** (232228, 94096), 1030 x 1030 px (249.8 µm).
- **Command:**

```
python paper/figures/graphical_abstract.py \
    --wsi <dataset>/images/BONE_0230/BONE_0230.mrxs \
    --predictions <verified>/ga_BONE_0230_predictions.csv \
    --crop-xy 232228 94096 --crop-size 1030 1030 \
    --result-block field \
    --counts-csv <results>/cell_counts_compiled.csv --headline-kind expert \
    --output graphical_abstract.png
```

- **Key numbers** (printed by the script): 26 detections in the field,
  none outside the band or removed by the lacuna filter, 26 drawn (10
  osteoblasts, 16 osteocytes), shown as the field's result; the dataset
  line is the sum of expert-annotated cells in the 310-slide compiled
  count table (754,042; 310 slides, 15 donors). Scale bars in the top-left
  corner, the one covering no drawn marker.
- **Render:** 130.0 x 50.0 mm, 2559 x 984 px at 500 dpi; rendered
  2026-11-25. The field was chosen 2026-10-09 and replaces an earlier field.
- **Published PNG MD5:** `860091c6de07bb607983ac3b29bfd240` (2026-11-25 render). Before: `ba357c09b6cd4f880fd0dc7295f61487` (2026-10-09)

## Workflow figure: training and validation of the classifier

This flow chart is drawn by a Python script from the pipeline's own
outputs. Under the 2026-11-06 renumbering of the supplementary figures by
first citation it is Supplementary Figure S1. Since 2026-11-26 the
supplementary figures are S1 (this workflow), S2 (GPU timing), S3 (pooled
ROC of the nine- and four-feature models), S4 (one histology field) and
S5 (hematoxylin of the osteocyte predictions on one slide); the per-donor
AUC figure and panel were dropped.

- **Script:** `paper/figures/figS1_training_workflow.py`
- **Inputs** (under `<output>`, the 310-slide outputs): the labeled
  nucleus table of Step 5 (`labeled_with_intensity.csv`, columns
  `slide_id`, `split`, `gt_label`), the compiled count table
  (`step6/cell_counts_compiled.csv`), the detection evaluation
  (`step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv`), the classifier
  counts (`step5_predictions/predicted_cell_counts.csv`), the nine-feature
  LOO-CV folder (`step6/loo_cv_9feature/`), and the configuration files
  `pipeline/step4_detection_eval/config_production.yaml`,
  `pipeline/step5_classification/config_production_intensity.yaml` and
  `pipeline/step5_classification/model/classifier_parameters.yaml`. Each
  path is a command-line option (`--labeled`, `--counts`, `--detection`,
  `--predicted`, `--loo-dir`, `--step4-config`, `--step5-config`,
  `--classifier`).
- **Command:**

```
python paper/figures/figS1_training_workflow.py     --output figS1_training_workflow.png
```

- **Key numbers** (read by the script, none typed): 310 slides from 15
  donors; 268,490 expert osteoblast dots and 485,552 osteocyte dots
  (754,042); 6.09 million HoVer-Net nuclei; 332,389 ground-truth-matched
  nuclei (152,246 osteoblasts, 180,143 osteocytes); training 10 donors,
  207 slides, about 230,000 nuclei; validation 2 donors, 46 slides, about
  63,000 nuclei, not used for fitting; hold-out test 3 donors, 57 slides,
  about 39,000 nuclei (partition nucleus counts are printed to the nearest
  thousand, to protect the slide-to-donor key); LOO-CV mean per-fold AUC
  0.97 (SD 0.01), pooled AUC 0.96, 200 permutations; hold-out evaluation
  of the released classifier (the parameter file applied to the test
  nuclei): AUC 0.97, kappa 0.84, balanced accuracy 92%.
- **Render:** 190.0 x 210.0 mm, 3747 x 4142 px at 501 dpi; rendered
  2026-11-06 (re-rendered the same day after the author's review).
- **Published PNG MD5:** `ca56a92776aff6288a130a242c2788f4` (2026-11-26:
  partition nucleus counts to the nearest thousand). Before:
  `5a9a2791c5c17fb8a07c754eddab0a91` (2026-11-26: "Released classifier"
  for "Reported model", and the classification box reads "nuclei in bone
  or ≤ 40 µm into marrow"; before that: `8ac9b68596ca5c581c29fd8eba5feddc`)
