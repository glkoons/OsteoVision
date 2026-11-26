# Step 4: Detection Evaluation (Pretrained HoVer-Net Baseline)

Evaluates a generic pretrained HoVerNet nucleus detector against expert
ground-truth (GT) ASAP XML annotations in bone histology ROIs.  Computes
QC metrics, core/surface distance maps, and detection precision/recall/F1
within 20 µm and 40 µm surface bands.

This step establishes the **baseline detection performance** before any
bone-specific adaptation. Baseline on the manuscript dataset
(15 donors; every slide passed distance-based QC1):

| Zone | Precision | Recall | F1 (pooled / micro) | Median slide F1 |
|------|-----------|--------|---------------------|-----------------|
| 20 µm | 0.115 | 0.612 | 0.194 | 0.247 |
| 40 µm | 0.115 | 0.655 | 0.196 | 0.248 |

---

## Before you start

### Prerequisites
- Steps 1, 2, and 3 must have completed: the Step 1 ROI masks, the
  Step 2 tissue masks, and the Step 3 HoVer-Net JSONs are required
  inputs. Without a GPU, take the Step 2 and Step 3 outputs from the
  published dataset (`precomputed_public/`) and run Step 1 on a CPU;
  `tools/run_cpu_path.py` does this and runs this notebook (see
  "Without a GPU: the published dataset" in `docs/quickstart.md`).
  A slide without all of its inputs is skipped with a warning.
- External: ASAP XML annotation files (with ROI rectangle and
  Osteocyte/Osteoblast dot groups) and the matching WSI files
  (used only to read µm/px metadata via OpenSlide).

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

The donor table is `donor_metadata.csv` in your input folder; this step
uses it to write the donor-level train, validation, and test split for
Step 5. The notebook writes its own settings file,
`/output/step4_detection_eval/settings.yaml`, from `config_template.yaml`;
you never edit it. If a folder or file is missing, the notebook stops and
names it.

### Run
1. Check that the first cell reads `/data` and `/output`, then run all
   cells top to bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

---

## Inputs required

| File | Pattern | Description |
|------|---------|-------------|
| GT XML | `/data/annotations/{slide_id}.xml` | ASAP annotation with ROI rectangle + GT dots |
| ROI mask | `/output/step1_roi/roi_masks/{slide_id}_roi_mask.tif` | Pyramid TIFF of ROI footprint (Step 1) |
| Bone mask | `/data/precomputed_public/tissue_masks/{slide_id}_bone.tif`, else `/output/step2_bone/` | Pyramid TIFF of bone labels |
| HoVerNet JSON | `/data/precomputed_public/hovernet_json/{slide_id}.json`, else `/output/step3_cells/hovernet/` | HoVerNet nucleus detections |
| WSI | `/data/images/{slide_id}/{slide_id}.mrxs` | Whole-slide image (for µm/px metadata) |
| Donor table | `/data/donor_metadata.csv` | One row per slide: `slide_id`, `donor_id`, `sex`, `age`, `block_id`, `section_id` |

The settings file records every path the notebook used; no path is
hardcoded in the code.

### ASAP XML format

- **ROI rectangle**: `<Annotation Type="Rectangle" PartOfGroup="roi">`
- **GT dots**: `<Annotation Type="Dot" PartOfGroup="Osteocytes">` or `"Osteoblasts"`
- All coordinates are in full-slide WSI pixel units.

### HoVerNet JSON format

Standard HoVer-Net output produced by the published `osteovision-celldetect`
Docker image (Graham et al. 2019, unmodified). A top-level `"nuc"` dict is
keyed by instance id; each entry stores the centroid as `[x, y]` plus
contour polygon, type and bounding box:

```json
{
  "mag": 20,
  "nuc": {
    "1": {"centroid": [47476.0, 49195.0], "type": 1, "contour": [...], "bbox": [...]},
    "2": {"centroid": [47522.0, 49201.0], "type": 2, "contour": [...], "bbox": [...]}
  }
}
```

Centroids are in **WSI level-0 pixel coordinates**, ordered `[x, y]`
(col, row). No axis flip and no ROI offset are needed — the step 3
HoVer-Net config (see `pipeline/step3_cells/config_template.yaml`)
pins `hovernet_mpp: "wsi"`, `hovernet_flip_xy: false`, and
`hovernet_add_roi_offset: false` for the published Docker, and the
Step 4 loader honors those values directly (they are NOT separate
Step 4 config keys).

A legacy flat-format JSON structure is also supported (produced by older
internal HoVer-Net implementations); both flat-format and standard-format
JSON resolve to the same WSI pixel space via
`step3_utils.load_hovernet_centroids_wsi`.

---

## How to run

1. **Arrange the input folder** as shown under "Folders" above.

2. **Open `step4_evaluation.ipynb`** in JupyterLab and run all cells.

   Or from the command line:
   ```bash
   cd step4_detection_eval
   jupyter nbconvert --to notebook --execute step4_evaluation.ipynb
   ```

---

## Output

| File | Description |
|------|-------------|
| `hovernet_eval_ALL.csv` | One row per processed slide (all slides) |
| `hovernet_eval_FILTERED_QC1pass.csv` | QC1-passing slides only |
| `hovernet_eval_EXCLUDED_QC1fail.csv` | QC1-excluded slides |

### Key columns in the output CSVs

| Column | Description |
|--------|-------------|
| `batch`, `slide_id` | Slide identity |
| `mask_spacing_um_per_px` | Working grid resolution (should be ~4 µm/px) |
| `qc1_frac_gt_within_100um_core` | Fraction of GT within 100 µm of bone core |
| `qc1_exclude` | True if slide fails QC1 |
| `qc2_frac_gt_on_bone_label2` | Fraction of GT landing directly on bone |
| `qc2_flag` | True if slide fails QC2 (soft flag only) |
| `gt_core_frac_le_20um` | Fraction of GT within 20 µm of bone core |
| `band20_tp`, `band20_fp`, `band20_fn` | Matching counts in the 20 µm bone-proximity zone |
| `band20_precision`, `band20_recall`, `band20_f1` | Metrics at 20 µm |
| `band40_*` | Same metrics in the 40 µm bone-proximity zone |

---

## Statistical / algorithmic design

### QC definitions (locked)

- **QC1** (exclusion): fewer than 80% of GT dots are within 100 µm of the
  nearest bone-core pixel (Euclidean distance to label-2 region).
  *Core distance* is used — all pixels inside bone have distance 0 µm.

- **QC2** (flag only): fewer than 20% of GT dots land directly on a
  bone-core pixel.  QC2 does not exclude slides; it flags potential
  annotation placement issues.

### Bone-proximity zone definition (locked)

20 µm and 40 µm bands use *surface distance*: distance to the outer 1-pixel
ring of the bone core (bone pixels that are removed by a single erosion).
This correctly captures the peri-surface zone where osteoblasts and surface
osteocytes reside, without excluding nuclei deep inside thick trabeculae from
the QC and coverage statistics.

**Important:** core distance and surface distance are kept separate.  Using
core distance for banding would give distance 0 for all in-bone nuclei,
making the bands meaningless.

### Coordinate mapping (Mapping B, locked)

Both GT dots and HoVerNet centroids are in WSI coordinates.  They are mapped
onto the selected mask pyramid page via Mapping B:

```
source box = ROI rectangle in WSI coords (from ASAP XML)
target box = nonzero bounding box of ROI mask at selected page
scale_x    = bbox_width_px  / roi_width_wsi
scale_y    = bbox_height_px / roi_height_wsi
```

### Working page selection

The ROI mask is a whole-slide pyramid TIFF.  Selecting the wrong page can
cause the "identical 20 vs 40 µm" bug (all slides land on a ~128 µm/px
page where the two thresholds are indistinguishable).  Page selection:

1. Compute effective µm/px for each page: `mpp_k = wsi_mpp × (W₀ / Wₖ)`
2. Require a shape-matching bone page at the same pyramid level.
3. Select the page closest to `target_mpp = 4.0 µm/px`.

OpenSlide is required to read `wsi_mpp`.  If OpenSlide is unavailable,
a fallback mpp (configurable, default 0.2426 µm/px) is used.

### Detection matching

Greedy 1:1 nearest-neighbour matching within 10 µm (in µm on the working
grid).  Pairs are accepted in order of increasing distance.  This threshold
is reused in Step 5 for assigning GT labels to HoVer-Net detections.

---

## Interpretation notes

- **High recall, low precision** is expected at baseline: generic HoVerNet
  finds many nuclei but cannot distinguish bone-cell types from non-target
  nuclei.  This motivates the add-on classifier in Step 5.
- **Near-identical 20/40 µm F1** indicates correct behavior (a slight recall
  gain from widening the zone).  If they are identical, check page selection.
- **QC1 exclusion > 5%** suggests a data path or coordinate-mapping issue.
- **OpenSlide not installed**: use a conda environment with OpenSlide, or set
  `wsi_mpp_fallback` to your scanner's nominal mpp.  Incorrect mpp causes
  wrong page selection.

---

## Dependencies

```
numpy >= 1.24
scipy >= 1.7
tifffile >= 2022.5
pyyaml >= 6.0
openslide-python >= 1.3  (optional but recommended)
tqdm >= 4.0              (optional, for progress bar)
```

**Recommended: run in the `osteovision-analysis` Docker image** — it
bundles OpenSlide, all Python dependencies, and Jupyter. No local
install is required.

For development or local environments, install via conda:
```bash
conda install -c conda-forge numpy scipy tifffile pyyaml tqdm
conda install -c conda-forge openslide-python
```

---

## HPC / SLURM notes

Step 4 is CPU-only.  EDT on ~4 µm/px crops is fast per slide but benefits
from parallel workers (one per slide is efficient).

```bash
#!/bin/bash
# ---- ADAPT THESE LINES FOR YOUR CLUSTER ----
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=50G
#SBATCH --time=2:00:00
# --------------------------------------------

cd /path/to/step4_detection_eval
conda activate your_env
jupyter nbconvert --to notebook --execute step4_evaluation.ipynb \
    --output step4_evaluation_executed.ipynb
```
