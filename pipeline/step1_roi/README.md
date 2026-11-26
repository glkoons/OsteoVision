# Step 1: ROI Alignment

Extracts the region-of-interest (ROI) rectangle from each slide's ASAP
XML annotation file and computes the spatial mapping between annotation
coordinates and ROI mask pixel space. Outputs `roi_alignment.csv`, which
is used by all downstream pipeline steps.

> **Looking for ROI mask generation (rasterising ASAP XML polygons into
> a pyramidal TIFF)?** That is handled by `tools/make_roi_mask.py`
> (workstation / publication CLI) and by the Python `HEREDOC` inside
> `examples/slurm/step1_roi_mask.sh` / `paper/cluster_jobs/step1/02_run_roi_mask_full.sh` on a Slurm
> cluster. This folder (`step1_utils.py` + the notebook) covers only the
> **alignment** half — computing the WSI↔mask coordinate transform
> between ASAP annotations and the rasterised ROI mask.

---

## Before you start

### Prerequisites
- None — Step 1 is the first notebook in the pipeline.
- External: OpenSlide-readable WSI files (e.g. `.mrxs`, `.svs`) and
  matching ASAP XML annotation files containing a `roi` rectangle. The
  notebook makes the ROI mask TIFFs from the XMLs itself (the same code
  as `tools/make_roi_mask.py` and the Slurm wrapper in `examples/slurm/`).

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

The notebook writes its own settings file, `/output/step1_roi/settings.yaml`,
from `config_template.yaml`; you never edit it. If a folder or file is
missing, the notebook stops and names it.

### Run
1. Check that the first cell reads `/data` and `/output`, then run all
   cells top to bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

---

## Inputs required

| File | Location | Description |
|------|----------|-------------|
| ASAP XML annotations | `/data/annotations/{slide_id}.xml` | Contains the ROI rectangle and cell dots |
| WSI files | `/data/images/{slide_id}/{slide_id}.mrxs` | Used to size the ROI mask and read microns-per-pixel metadata |

The notebook writes the ROI masks to
`/output/step1_roi/roi_masks/{slide_id}_roi_mask.tif` (binary pyramidal
TIFFs; slides whose mask exists are skipped) and `roi_alignment.csv` to
`/output/step1_roi/`.

---

## How to run

1. **Arrange the input folder** as shown under "Folders" above.

2. **Open `step1_roi.ipynb`** in JupyterLab and run all cells top to bottom.

   Alternatively, run from the command line:
   ```bash
   cd step1_roi
   jupyter nbconvert --to notebook --execute step1_roi.ipynb
   ```

---

## Output

| File | Description |
|------|-------------|
| `roi_alignment.csv` | One row per slide; contains all Mapping B parameters |
| `step1_roi.log` | Full processing log with software versions and per-slide results |

### Columns in `roi_alignment.csv`

| Column | Description |
|--------|-------------|
| `slide_id` | Unique slide identifier |
| `batch` | Batch folder name |
| `x0_wsi`, `y0_wsi` | Top-left corner of the ROI rectangle in WSI level-0 pixels |
| `x1_wsi`, `y1_wsi` | Bottom-right corner of the ROI rectangle in WSI level-0 pixels |
| `x0_mask`, `y0_mask` | Top-left corner of the ROI nonzero region in mask pixels |
| `scale_x`, `scale_y` | Scale factors converting WSI pixels to mask pixels |
| `mask_width`, `mask_height` | Dimensions of the ROI in mask pixels |
| `mask_page_index` | Pyramid level index selected from the ROI mask TIFF |
| `mask_mpp` | Effective resolution of the selected level (µm/px) |

To map any WSI-space coordinate `(x_wsi, y_wsi)` to mask pixel space:
```
x_mask = x0_mask + (x_wsi - x0_wsi) * scale_x
y_mask = y0_mask + (y_wsi - y0_wsi) * scale_y
```

---

## Dependencies

```
openslide-python >= 1.3
tifffile >= 2021.0
numpy >= 1.24
pyyaml >= 6.0
```

**Recommended: run in the `osteovision-analysis` Docker image** — it
bundles OpenSlide, all Python dependencies, and Jupyter. No local
install is required. See the top-level `docker/step1_analysis/` folder
for image tags and usage.

For development or local environments, install via conda:
```bash
conda install -c conda-forge openslide-python tifffile numpy pyyaml
```

Or via pip:
```bash
pip install openslide-python tifffile numpy pyyaml
```

> **Note:** `openslide-python` requires the OpenSlide C library to be
> installed separately. On Linux: `apt install openslide-tools`. On
> macOS: `brew install openslide`. On Windows: download the binaries
> from https://openslide.org/download/ and add to `PATH`.

---

## HPC / SLURM notes

This step is CPU-only and lightweight (reads small mask pages, no GPU
needed). It typically completes in a few minutes for ~300 slides.

To run on a cluster, adapt the resource request to your scheduler:

```bash
#!/bin/bash
# ---- ADAPT THESE LINES FOR YOUR CLUSTER ----
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
# --------------------------------------------

cd /path/to/step1_roi
conda activate your_env
jupyter nbconvert --to notebook --execute step1_roi.ipynb \
    --output step1_roi_executed.ipynb
```

---

## Notes on coordinate system

All coordinates in `roi_alignment.csv` are in **WSI level-0 pixel units**.
To convert to physical distances in micrometres, multiply by the
scanner's microns-per-pixel value (MPP). For the scanner used in this
study, MPP = 0.24 µm/px; read it from your own WSI files via OpenSlide
(`openslide.mpp-x` property) for full generality.
