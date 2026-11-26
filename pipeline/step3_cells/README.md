# Step 3: Cell Detection

A single notebook (`step3_cells.ipynb`) covering two analyses:

**Section A — GT Distance Mapping** maps ground-truth osteoblast and
osteocyte annotations into bone mask pixel space, computes the Euclidean
distance from each nucleus to the nearest bone pixel (label 2), and writes
per-slide statistics to `GT_nucdistmap.csv`.

**Section B — HoVer-Net Evaluation** evaluates pretrained HoVer-Net nuclear
detection against the GT annotations and writes per-slide TP/FP/FN,
precision, recall, and F1 to `hovernet_eval.csv`.

---

## Before you start

### Prerequisites
- Step 1 must have completed (`roi_alignment.csv` is required).
- Step 2 must have completed (bone mask TIFFs are required).
- For Section B: HoVer-Net must have been run on each slide (see
  `osteovision-celldetect` Docker image and `examples/slurm/` SLURM
  scripts). Section A can run without HoVer-Net JSONs.
- External: ASAP XML annotation files containing the `Osteocytes`
  and `Osteoblasts` dot groups.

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

The notebook writes its own settings file, `/output/step3_cells/settings.yaml`,
from `config_template.yaml`; you never edit it. If a folder or file is
missing, the notebook stops and names it. HoVer-Net itself runs on a GPU
machine outside the analysis container (`osteovision-celldetect`); there
the two folders are folders on that machine, arranged in the same way.

### Run
1. Check that the first cell reads `/data` and `/output`, then run all
   cells top to bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

---

## Inputs required

| File | Location | Description |
|------|----------|-------------|
| `roi_alignment.csv` | `/output/step1_roi/` (Step 1) | Coordinate-mapping parameters per slide |
| ASAP XML annotations | `/data/annotations/{slide_id}.xml` | GT osteoblast and osteocyte dot annotations |
| Bone mask TIFFs | `/data/precomputed_public/tissue_masks/`, else `/output/step2_bone/` | Pyramidal label TIFFs from Step 2 (label 2 = bone) |
| HoVer-Net JSONs (Section B) | `/data/precomputed_public/hovernet_json/`, else `/output/step3_cells/hovernet/` | Nucleus detections |

---

## How to run

1. **Complete Steps 1 and 2** first, or use the deposited Step 2 outputs
   in `precomputed_public/`.

2. **Open `step3_cells.ipynb`** in JupyterLab and run all cells. Section A
   of the notebook is the distance mapping described here.

   Or from the command line:
   ```bash
   cd step3_cells
   jupyter nbconvert --to notebook --execute step3_cells.ipynb
   ```

---

## Output

| File | Description |
|------|-------------|
| `GT_nucdistmap.csv` | One row per slide; see column table below |
| `step3_distance.log` | Processing log with per-slide results |

### Columns in `GT_nucdistmap.csv`

| Column | Description |
|--------|-------------|
| `slide_id` | Unique slide identifier |
| `batch` | Batch folder name |
| `n_ob` | Total GT osteoblasts |
| `n_ocy` | Total GT osteocytes |
| `n_total` | Total GT nuclei (ob + ocy) |
| `bone_area_mm2` | Bone area in the ROI (label-2 pixels × pixel area) |
| `frac_within_100um` | Fraction of all nuclei within 100 µm of bone |
| `qc1_pass` | True if frac_within_100um ≥ qc1_min_fraction (default 0.8) |
| `dist_ob_p50_um` | Median osteoblast distance to bone (µm) |
| `dist_ob_p90_um` | 90th percentile osteoblast distance (µm) |
| `dist_ob_p95_um` | 95th percentile osteoblast distance (µm) |
| `dist_ocy_p{50,90,95}_um` | Same for osteocytes |
| `dist_total_p{50,90,95}_um` | Same for all nuclei combined |
| `n_ob_within_20um` | Osteoblasts within 20 µm of bone |
| `n_ob_within_40um` | Osteoblasts within 40 µm of bone |
| `n_ocy_within_{20,40}um` | Same for osteocytes |
| `n_total_within_{20,40}um` | Same for all nuclei |

---

## Quality control

### QC1 — slide exclusion

A slide **fails** QC1 if fewer than 80% of its GT nuclei are within
100 µm of bone. This most likely indicates that the bone segmentation
mask is poor or that the coordinate mapping has failed.

Slides with `qc1_pass = False` should be excluded from downstream analysis.
The threshold (80%, 100 µm) can be adjusted via `qc1_min_fraction` and
`qc1_max_dist_um` in config.yaml.

---

## Bone-proximity zone thresholds

Two distance bands are computed by default:

| Zone | Biological interpretation |
|------|---------------------------|
| **20 µm** | Primary analysis — conservative bone-surface proximity |
| **40 µm** | Sensitivity analysis — includes cells slightly farther from bone |

The 20 µm threshold retains approximately 82% of osteoblasts while
excluding most marrow and non-bone-associated nuclei (empirical result
from this dataset; see the paper for details).

---

## How the distance transform works

For each slide, the distance transform proceeds as follows:

1. The bone mask is loaded at a pyramid level close to 4 µm/px (configurable).
   Working at this resolution rather than full resolution (0.5 µm/px) makes
   the computation ~64× faster with negligible loss of precision.

2. The mask is **cropped to the annotated ROI region**, which avoids
   computing an unnecessary full-slide transform.

3. `scipy.ndimage.distance_transform_edt` computes, for every pixel, the
   Euclidean distance (in pixels) to the nearest bone pixel (label == 2).
   Bone pixels themselves have distance 0.

4. Each annotated nucleus is mapped to a crop pixel and its distance value
   is read out and multiplied by the pixel size (bone_mpp) to give µm.

---

## Dependencies

For publication, step 3 runs inside the `osteovision-analysis` Docker
image — no local install is required. Launch Jupyter inside the
container and open this step's notebooks.

For development or if you need a local environment:

```
scipy >= 1.7
tifffile >= 2021.0
numpy >= 1.24
pyyaml >= 6.0
```

```bash
pip install scipy tifffile numpy pyyaml
```

The HoVer-Net evaluation (Section B of `step3_cells.ipynb`) only
reads JSON output files produced by `osteovision-celldetect` — it
does not run HoVer-Net itself and has no GPU/PyTorch dependency.

---

## HPC / SLURM notes

Step 3 is CPU-only. The distance transform is the most compute-intensive
operation; it typically completes in 1–5 seconds per slide at 4 µm/px.
The full slide set (~300 slides) typically finishes in under 30 minutes.

```bash
#!/bin/bash
# ---- ADAPT THESE LINES FOR YOUR CLUSTER ----
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
# --------------------------------------------

cd /path/to/step3_cells
conda activate your_env
jupyter nbconvert --to notebook --execute step3_cells.ipynb \
    --output step3_cells_executed.ipynb
```

---

## Part 2: HoVer-Net Detection Evaluation (Section B of `step3_cells.ipynb`)

Section B of the same notebook evaluates the pretrained HoVer-Net
nucleus detector against the same GT dot annotations.

### Purpose

HoVerNet is a generic nucleus detector not fine-tuned on bone histology.
This notebook:
1. **Diagnoses coordinate alignment** — runs a brute-force grid search over
   8 transformation combinations (2 mpp candidates × flip × roi-offset) and
   ranks by F1. Use this on one diagnostic slide before running the full cohort.
2. **Evaluates detection performance** — computes TP/FP/FN and F1 for each
   slide in the bone-proximity zone (default 20 µm from surface).

### Additional inputs

| File | Location | Description |
|------|----------|-------------|
| HoVerNet JSON predictions | `hovernet_json_root/slide_id.json` | Nucleus centroids from HoVerNet |
| `roi_alignment.csv` | Output of Step 1 | Coordinate-mapping parameters |
| Bone mask TIFFs | `bone_root/slide_id_bone.tif` | Output of Step 2 |

### Coordinate system note

JSONs produced by the published `osteovision-celldetect` Docker image
(the original public HoVer-Net, Graham et al. 2019) store centroids as
`[x, y]` in **WSI level-0 pixel space** and require no axis flip and no
ROI offset.  The canonical transformation is:

```
x_mask = x_wsi * scale_x
y_mask = y_wsi * scale_y
```

The `config_template.yaml` ships with the correct defaults for this
format:

```yaml
hovernet_mpp: "wsi"          # auto-derive from roi_alignment.csv
hovernet_flip_xy: false
hovernet_add_roi_offset: false
```

If you are evaluating JSONs produced by a different HoVer-Net build
(e.g. one that writes ROI-local coordinates), run the coordinate grid
search in Section 2 of the notebook to identify the correct
transformation before running the full cohort.

### Additional outputs

| File | Description |
|------|-------------|
| `hovernet_eval.csv` | Per-slide TP, FP, FN, F1 (one row per slide × bone-proximity zone) |
| `hovernet_eval_summary.csv` | Macro-averaged F1 across slides |

### How to run

```bash
cd step3_cells
jupyter nbconvert --to notebook --execute step3_cells.ipynb \
    --output step3_cells_executed.ipynb
```

Or open in JupyterLab and run all cells. The first cell holds only the
two folders; the Section B options (`diagnostic_slide_id` and
`run_grid_search`) are in the Section B settings cell.
