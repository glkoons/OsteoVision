# tools/: command-line tools

Tools that run outside the notebooks. Each script's docstring gives its options; run any Python tool with `--help`.

| Tool | What it does |
|---|---|
| [`make_roi_mask.py`](make_roi_mask.py) | Step 1 from the command line: rasterizes a slide's ASAP XML region of interest (ROI) to a pyramidal TIFF mask |
| [`extract_roi_extents.py`](extract_roi_extents.py) | Lists the ROI extent of every section from its ASAP XML |
| [`export_to_asap.py`](export_to_asap.py) | Writes the Step 5 predictions as ASAP annotation files, three per slide (groups: predicted osteoblasts, predicted osteocytes, and predicted osteocytes removed by the hematoxylin filter), to view the calls on the slide in ASAP. Per slide it writes `<slide_id>_predictions.xml` (all three groups), `<slide_id>_osteoblasts.xml`, and `<slide_id>_osteocytes.xml` (both osteocyte groups). Inside the analysis container it is `/app/scripts/export_to_asap.py`. Detections outside the inference zone are not in Step 5's table: they are the HoVer-Net JSON detections whose id (the key under `"nuc"`) is not a `pred_id` in `predicted_nuclei.csv` |
| [`run_cpu_path.py`](run_cpu_path.py) | Runs Step 1, then Steps 4 and 5, on the dataset's pre-computed GPU outputs, on a CPU. Inside the analysis container it is `/app/scripts/run_cpu_path.py` |
| [`deidentify_mrxs.py`](deidentify_mrxs.py) | De-identifies a MIRAX (`.mrxs`) slide before it is shared, and checks the result; see [`../docs/sharing_slides.md`](../docs/sharing_slides.md) |
| [`convert_mrxs_to_tiff.py`](convert_mrxs_to_tiff.py) | Writes a pyramidal TIFF copy of a slide for tools that cannot read MIRAX |
| [`export_classifier_parameters.py`](export_classifier_parameters.py) | Writes the released classifier as the plain-text parameter file in `pipeline/step5_classification/model/` |
| [`smoke.sh`](smoke.sh) | Reproducibility smoke test: environment, test suite, and figure generation; see [`../docs/smoke_test.md`](../docs/smoke_test.md) |
| [`check_config_placeholders.py`](check_config_placeholders.py) | Continuous-integration check that no real config file still holds a placeholder |
| [`check_exclusion_dry_run.py`](check_exclusion_dry_run.py) | Dry run of the slide exclusion list at every Step 4 to 6 entry point |
| [`gen_api_docs.sh`](gen_api_docs.sh) | Builds a browsable API reference from the step modules' docstrings with `pdoc` |

`_shapely2_shim.py` is a helper module that lets wholeslidedata 0.0.15 run with shapely 2.

The scripts that reproduce the manuscript's analyses are in [`../paper/analyses/`](../paper/analyses/).
