# paper/: reproducing the manuscript

This folder holds everything that reproduces the OsteoVision manuscript and is not needed to use the toolkit. To run OsteoVision on your own slides, start from the top-level [`README.md`](../README.md) instead.

| Folder | What it holds |
|---|---|
| [`figures/`](figures/) | The code that draws every figure, its test fixtures, and the provenance record of each published figure |
| [`analyses/`](analyses/) | The cross-validation, sensitivity, diagnostic, and supplementary analyses, and the field scans used to choose the histology fields; [`analyses/README.md`](analyses/README.md) gives the commands |
| [`cluster_jobs/`](cluster_jobs/) | The Slurm jobs run for the paper, by pipeline step. Each starts with an "ADAPT TO YOUR CLUSTER" header |

## Figures

| Figure | Script |
|---|---|
| Figures 2 to 5, S2 and S3 | [`figures/make_figures.py`](figures/make_figures.py), which runs [`figures/panel_data.py`](figures/panel_data.py), [`figures/plot_panels.py`](figures/plot_panels.py), and [`figures/compose_figures.py`](figures/compose_figures.py) |
| Figure 1 | [`figures/fig1_pipeline_overview.py`](figures/fig1_pipeline_overview.py), with predictions from [`analyses/fig1_extract_real_predictions.py`](analyses/fig1_extract_real_predictions.py) |
| Figure S1 | [`figures/figS1_training_workflow.py`](figures/figS1_training_workflow.py) |
| Figure S4 | [`figures/figS4_field.py`](figures/figS4_field.py) |
| Figure S5 | [`figures/figS5_hematoxylin_histogram.py`](figures/figS5_hematoxylin_histogram.py), from the Step 5 per-nucleus table (`predicted_nuclei.csv`) of BONE_0163 |
| Figure C.1 (Supplementary Information) | [`figures/figC1_annotation_protocol.py`](figures/figC1_annotation_protocol.py), from the micrographs in [`figures/figC1_sources/`](figures/figC1_sources/) |
| Graphical abstract | [`figures/graphical_abstract.py`](figures/graphical_abstract.py) |

[`figures/README.md`](figures/README.md) gives the commands, and [`figures/PROVENANCE_public.md`](figures/PROVENANCE_public.md) lists the inputs, command, key numbers and checksum of each published figure.

## Analyses

| Topic | Script |
|---|---|
| Donor-level leave-one-out cross-validation and permutation test | [`analyses/step6_loo_cv.py`](analyses/step6_loo_cv.py) |
| Retraining with a chosen feature set | [`analyses/step6_train_with_features.py`](analyses/step6_train_with_features.py) |
| Stain intensity and HoVer-Net type-probability features | [`analyses/step6_add_intensity.py`](analyses/step6_add_intensity.py), [`analyses/step6_add_type_prob.py`](analyses/step6_add_type_prob.py) |
| Per-donor classifier diagnostics | [`analyses/step6_donor_diagnostic.py`](analyses/step6_donor_diagnostic.py) |
| Detection recall per cell type (osteoblasts and osteocytes) in the bone-proximity zone | [`analyses/pertype_recall.py`](analyses/pertype_recall.py) |
| Osteoblast discordance between classifier and expert counts versus donor age | [`analyses/investigate_ob_age_discordance.py`](analyses/investigate_ob_age_discordance.py) |
| Lacuna false positives of the asymmetric inference zone | [`analyses/diagnose_lacuna_features.py`](analyses/diagnose_lacuna_features.py), [`analyses/analyze_lacuna_features.py`](analyses/analyze_lacuna_features.py) |
| Symmetric versus asymmetric inference zone across the cohort | [`analyses/cohort_band_dropout_diag.py`](analyses/cohort_band_dropout_diag.py), [`analyses/analyze_cohort_band_dropout.py`](analyses/analyze_cohort_band_dropout.py) |
| Sensitivity to the matching radius and the training zone | [`analyses/radius_sensitivity_sweep.py`](analyses/radius_sensitivity_sweep.py), [`analyses/band_sensitivity_sweep.py`](analyses/band_sensitivity_sweep.py) |
| Analyzed bone area behind the per-area densities | [`analyses/analyzed_area_profile.py`](analyses/analyzed_area_profile.py) |
| Osteoclast spatial summary | [`analyses/osteoclast_spatial_summary.py`](analyses/osteoclast_spatial_summary.py) |
| Histology field selection | [`analyses/fig1_field_scan.py`](analyses/fig1_field_scan.py), [`analyses/gabstract_field_scan.py`](analyses/gabstract_field_scan.py), [`analyses/gabstract_field_refine.py`](analyses/gabstract_field_refine.py), [`analyses/gabstract_contact_sheet.py`](analyses/gabstract_contact_sheet.py) |
| Figure lettering check | [`analyses/measure_pdf_text.py`](analyses/measure_pdf_text.py) |

`_donor_table.py` and `_showcase_utils.py` are helper modules the scripts above import. Each script's docstring gives its inputs, outputs, and command.

## Cluster jobs

[`cluster_jobs/`](cluster_jobs/) holds the Slurm jobs that ran Steps 1 to 6 on the full cohort, the sensitivity sweeps, and the de-identification of the 310 slides (`p7/`). The jobs a new user needs for Steps 1 to 3 are in [`../examples/slurm/`](../examples/slurm/).
