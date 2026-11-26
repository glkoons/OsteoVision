# Step 2: Bone Segmentation Inference

Runs a pre-trained fully convolutional network (NatureNet) on each whole-slide
image to produce a pixel-level bone segmentation mask.  The output is a
multi-level pyramidal TIFF with integer class labels, where **label 2 = bone
core**.  These masks are used in all downstream steps to measure
cell-to-bone distances.

---

## Overview

The segmentation model is a 7-layer fully convolutional network trained on
bone marrow trephine biopsy slides (see the training-data row below; this
describes NatureNet's training data, not the OsteoVision cohort).  It classifies each pixel into one of six
tissue classes at 0.5 µm/px resolution.

| Property | Value |
|---|---|
| Architecture | Fully convolutional network (NatureNet, valid-padding) |
| Input resolution | 0.5 µm/px (WSI level ~2×) |
| Output labels | 6 classes, stored as uint8 (see table below) |
| Output format | Pyramidal TIFF, 9 levels, LZW compressed |
| Training data | 14 H&E bone marrow trephine biopsy WSIs (van Eekelen et al. 2022, training split of 21 development WSIs from 130 total biopsies) |

### Label encoding

| Label in TIFF | Meaning |
|---|---|
| 0 | Outside ROI — not processed |
| 1–6 | Tissue class (model argmax + 1 offset) |
| **2** | **Bone core** ← used by all downstream steps |

---

## Before you start

### Prerequisites
- External: a container runtime. Validated here are Docker (with the
  NVIDIA Container Toolkit for GPU inference) locally, and the Enroot
  runtime via the SLURM Pyxis plugin on HPC. The image can also be
  converted to Singularity/Apptainer (see "HPC / SLURM usage" below),
  a path that is not independently validated.
- Docker image: pull
  `docker.io/glkoons/osteovision-boneseg:v4.1.1`
  from Docker Hub (https://hub.docker.com/u/glkoons), or build locally from
  `docker/step2_boneseg/Dockerfile`.
- GPU: a Turing-or-older NVIDIA GPU (compute capability sm_75 or
  below — e.g. RTX 2080 Ti, T4, V100). Ampere and newer GPUs
  silently produce corrupted output with the bundled PyTorch 1.2
  (the masks visibly pixelate but no error is raised). Restrict
  scheduling to Turing-class hosts.
- Inputs: WSI files plus the matching ROI mask TIFFs from Step 1.

### Folders
The notebook's first cell holds two folders: `/data` for your input and
`/output` for the results. This step runs on a GPU machine outside the
analysis container, so there the two folders are folders on that machine,
arranged like the dataset on the Radboud Data Repository
(`images/<SLIDE>/<SLIDE>.mrxs` and `annotations/<SLIDE>.xml` in the input
folder; the Step 1 ROI masks in `step1_roi/roi_masks/` in the output
folder). The notebook writes its own settings file,
`step2_bone/settings.yaml` in the output folder, from
`config_template.yaml`; you never edit it. If a folder or file is missing,
the notebook stops and names it.

### Run
1. Check the two folders in the first cell, then run all cells top to
   bottom (`Run → Run All Cells` in JupyterLab).
2. Check the output summary at the end of the notebook.

---

## Hardware requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | Any NVIDIA GPU with ≥ 4 GB VRAM | NVIDIA RTX 2080 Ti / V100 or equivalent Turing-class GPU (≥ 11 GB). **Ampere and newer GPUs (A100, RTX 3080 Ti, H200) produce corrupted output** — see the GPU compatibility constraint in the "Before you start" section above. |
| GPU driver | CUDA-compatible, driver ≥ 450 | Driver ≥ 525 (for CUDA 12.x images) |
| CPU RAM | 16 GB | 32 GB |
| Disk space | 10 GB per slide (input + output) | SSD recommended for faster tile reads |

> **No GPU available?** The Docker image will fall back to CPU automatically
> (`--device cpu`), but expect **30–60× slower** inference.  A slide that
> takes 10 minutes on a GPU may take 8–12 hours on CPU.

---

## Getting GPU access (for wet-lab researchers)

You do not need to own a GPU server.  Three options are available, from
easiest to most powerful:

### Option A — AWS (Amazon Web Services): pay-as-you-go cloud GPU

Suitable for: small numbers of slides, no IT support needed.
Cost: approximately **$0.50–$3 per slide** depending on instance type.

1. Create an AWS account at https://aws.amazon.com (credit card required).
2. In the AWS Console, go to **EC2 → Launch Instance**.
3. Choose **Deep Learning Base AMI (Ubuntu)** from the AMI catalogue.
4. Select instance type:
   - `g4dn.xlarge` — NVIDIA T4 (16 GB), ~$0.53/hr — good for single slides
   - `p3.2xlarge` — NVIDIA V100 (16 GB), ~$3.06/hr — faster for large batches
5. Set storage to at least **50 GB** (more if you have many slides).
6. Launch the instance, connect via SSH.
7. Install Docker (already included in the Deep Learning AMI) and
   install the NVIDIA Container Toolkit:
   ```bash
   # Run once after connecting to the instance
   sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```
8. Transfer your slides and ROI masks to the instance (e.g. via `scp` or
   AWS S3), then follow the **Quick start** steps below.
9. **Stop the instance when done** — you are charged per hour while it runs.

### Option B — ACCESS (formerly XSEDE): free US academic HPC

Suitable for: US academic researchers with large datasets.
Cost: **free** (funded by the US National Science Foundation).

1. Register at https://access-ci.org using your institutional email.
2. Apply for an **Explore ACCESS** allocation (small-scale, approved quickly,
   no review panel needed).  This gives enough compute credits for hundreds
   of slides.
3. Log in to a GPU-equipped system such as:
   - **Bridges-2** (Pittsburgh Supercomputing Center)
   - **Expanse** (San Diego Supercomputer Center)
   - **Delta** (NCSA, University of Illinois)
4. These systems use **Singularity** instead of Docker (see
   [HPC / SLURM usage](#hpc--slurm-usage) below).

### Option C — Your institution's HPC cluster

Most universities have an HPC cluster accessible to researchers.  Contact
your research computing helpdesk and ask for:
- Access to a GPU-enabled partition
- Instructions for submitting a Singularity container job

Provide them with the Singularity usage commands from the
[HPC / SLURM usage](#hpc--slurm-usage) section below and they should be able
to help you submit your first job.

---

## Quick start

There are two ways to run bone segmentation:

1. **Jupyter notebook** (recommended for most users) — set two folders, run
   all cells. The notebook calls Docker automatically via `step2_utils.run_inference_docker()`.
2. **Command line** — run the Docker container directly (useful on HPC or for
   scripting).

Both produce identical ASAP-compatible output.

### 1. Obtain the Docker image

```bash
docker pull docker.io/glkoons/osteovision-boneseg:v4.1.1
```

Earlier container tags (v1.5, v4.1) were internal development builds
and were never published; use the pinned tags v1.5.1, v4.1.1, and v1.2.
`v4.1.1` is the internal v4.1 with development-environment files
removed and a safe default command; the model and its weights are unchanged.

The image (about 8 GB unpacked, 4.3 GB to download) includes the NatureNet model, PyTorch, CUDA, and ASAP.
No conda environment or manual dependency installation is needed.

> **Model weights are bundled in the image.** You do not need to download
> them separately. There is no standalone public download of the NatureNet
> weights at the time of this release. The model reference (van Eekelen
> et al. 2022, https://doi.org/10.1016/j.pathol.2021.07.011) and the
> SHA-256 checksum of the bundled weight file are in
> `LICENSES/weight_checksums.txt`.

### 2a. Jupyter notebook (recommended)

1. Open `step2_bone.ipynb` in JupyterLab.
2. Set the two folders in the first cell to your input and output
   folders on this machine (see "Folders" above).
3. Run all cells (*Run → Run All Cells*).

The notebook discovers your slides, calls the Docker container for each one,
and reports results. No coding knowledge is needed.

### 2b. Command line

```bash
docker run --gpus all \
    -v /path/to/slides/SLIDE_ID:/input/wsi:ro \
    -v /path/to/output:/output \
    docker.io/glkoons/osteovision-boneseg:v4.1.1 \
    bash -c "python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
        --input_wsi_path=/input/wsi/SLIDE_ID.mrxs \
        --output_wsi_path=/output/SLIDE_ID_bone.tif \
        --work_directory=/tmp/work \
        --read_spacing=0.5 --write_spacing=0.5 \
        --gpu_count=1 --tile_size 512 --output_tile_size 512 \
        --batch_size 1 --readers 2 --writers 2 \
        --augment --overwrite --verbose"
```

Replace `SLIDE_ID` with your slide name and `/path/to/...` with your actual paths.

---

## Configuring the CUDA / PyTorch version

> **Note**: This section describes a clean-rewrite Dockerfile approach that was shelved. The production image uses `johnmelle-pathologybase` with PyTorch 1.2. See the GPU compatibility table in the "Before you start" section above for node constraints.

The Dockerfile accepts a `PYTORCH_IMAGE` build argument so you can match the
CUDA version to your hardware without editing any code.

**Check your driver version first** (run on any GPU node):

```bash
nvidia-smi
# Look for "CUDA Version: XX.X" — this is the maximum supported toolkit version.
# Any PyTorch image with a CUDA version at or below this value will work.
```

| Your max CUDA | Build command |
|---|---|
| **11.8 or higher** (default) | `docker build -t osteovision-boneseg .` |
| 12.1 or higher | `docker build --build-arg PYTORCH_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime -t osteovision-boneseg .` |
| 12.4 or higher | `docker build --build-arg PYTORCH_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime -t osteovision-boneseg .` |

The default (`pytorch/pytorch:2.4.0-cuda11.8-cudnn9-runtime`) requires
**driver ≥ 450**, which covers the vast majority of clusters.

For a full list of available base image tags, see:
https://hub.docker.com/r/pytorch/pytorch/tags

---

## HPC / SLURM usage

Most HPC clusters do not allow Docker directly. Two common alternatives are
covered below. **Pyxis/Enroot** (Option A) is the path used and validated on
this pipeline's development cluster: Pyxis is the SLURM plugin that launches
the Enroot container runtime. **Singularity/Apptainer** (Option B) is the
standard on most US academic clusters (such as ACCESS); the images are
standard OCI/Docker images and convert cleanly, but the authors validated only
the Docker and Pyxis/Enroot paths.

### Step 1 — Push the image to a registry (do this once, from your local machine)

After building the image locally (`docker build -t osteovision-boneseg .`),
push it to a Docker registry that is accessible from the HPC:

```bash
# Tag with your registry path, then push
docker tag osteovision-boneseg:v4.1.1 your-registry.example.com/osteovision-boneseg:v4.1.1
docker push your-registry.example.com/osteovision-boneseg:v4.1.1
```

If you do not have a private registry, Docker Hub is free for public images:

```bash
docker tag osteovision-boneseg:v4.1.1 yourdockerhubusername/osteovision-boneseg:v4.1.1
docker push yourdockerhubusername/osteovision-boneseg:v4.1.1
```

---

### Option A — Pyxis / Enroot (clusters with `--container-image` in SLURM)

Pyxis is a SLURM plugin that pulls and runs Docker images directly via
`#SBATCH --container-image`.  No separate conversion step is needed.

```bash
#!/bin/bash
#SBATCH --job-name=boneseg
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/boneseg_%j.out
#SBATCH --error=logs/boneseg_%j.err
# Tell Pyxis which image to use — replace with your registry path
#SBATCH --container-image=your-registry.example.com/osteovision-boneseg:v4.1.1
# Mount your data directory into the container
#SBATCH --container-mounts=/path/to/your/data:/data

mkdir -p logs

python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
    --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
    --input_wsi_path=/data/${SLIDE_ID}/${SLIDE_ID}.mrxs \
    --mask_wsi_path=/data/${SLIDE_ID}_roi_mask.tif \
    --output_wsi_path=/data/${SLIDE_ID}_bone.tif \
    --work_directory=/tmp/work \
    --read_spacing=0.5 --write_spacing=0.5 \
    --gpu_count=1 --tile_size 512 --output_tile_size 512 \
    --batch_size 1 --readers 2 --writers 2 \
    --augment --overwrite --verbose
```

Submit with: `SLIDE_ID=SLIDE_001 sbatch submit_boneseg_pyxis.sh`

Or hardcode the slide ID in the script and submit with `sbatch submit_boneseg_pyxis.sh`.

---

### Option B — Singularity / Apptainer (ACCESS, most university clusters)

> **Note:** This path is provided for convenience. The images are standard
> OCI/Docker images and convert cleanly to `.sif`, but the authors validated
> only the Docker and Pyxis/Enroot paths (Option A). Treat the commands below
> as a starting template and verify outputs against the pre-computed reference
> data before relying on them.

Singularity is the standard on most US academic HPC systems (Bridges-2,
Expanse, Delta, etc.). Convert the Docker image once, then submit jobs
pointing at the `.sif` file.

#### Convert once

```bash
# On a machine with internet access (login node or local machine)
singularity pull osteovision-boneseg.sif \
    docker://yourdockerhubusername/osteovision-boneseg:v4.1.1
```

#### Submit jobs

```bash
singularity exec --nv \
    --bind /path/to/your/data:/data \
    osteovision-boneseg.sif \
    python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
        --input_wsi_path=/data/SLIDE_ID/SLIDE_ID.mrxs \
        --mask_wsi_path=/data/SLIDE_ID_roi_mask.tif \
        --output_wsi_path=/data/SLIDE_ID_bone.tif \
        --work_directory=/tmp/work \
        --read_spacing=0.5 --write_spacing=0.5 \
        --gpu_count=1 --tile_size 512 --output_tile_size 512 \
        --batch_size 1 --readers 2 --writers 2 \
        --augment --overwrite --verbose
```

### Example SLURM script

Two versions are provided: one for **Pyxis** clusters (uses `--container-image`)
and one for **Singularity** clusters.  Fill in the variables at the top of
whichever matches your cluster, then submit with `sbatch <script_name>.sh`.

#### Pyxis version (`submit_boneseg_pyxis.sh`)

```bash
#!/bin/bash
# =============================================================================
# submit_boneseg_pyxis.sh — Bone segmentation using Pyxis (--container-image)
# =============================================================================

# =============================================================================
# CLUSTER SETTINGS
# =============================================================================
#SBATCH --job-name=boneseg
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/boneseg_%j.out
#SBATCH --error=logs/boneseg_%j.err

# =============================================================================
# USER SETTINGS — fill these in
# =============================================================================
#SBATCH --container-image=your-registry.example.com/osteovision-boneseg:v4.1.1
#SBATCH --container-mounts=/path/to/your/data:/data

SLIDE_ID="SLIDE_001"   # <-- set the slide to process
# =============================================================================

mkdir -p logs
echo "Job ${SLURM_JOB_ID} | Node: ${SLURMD_NODENAME} | Slide: ${SLIDE_ID}"
nvidia-smi

python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
    --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
    --input_wsi_path=/data/${SLIDE_ID}/${SLIDE_ID}.mrxs \
    --mask_wsi_path=/data/${SLIDE_ID}_roi_mask.tif \
    --output_wsi_path=/data/${SLIDE_ID}_bone.tif \
    --work_directory=/tmp/work \
    --read_spacing=0.5 --write_spacing=0.5 \
    --gpu_count=1 --tile_size 512 --output_tile_size 512 \
    --batch_size 1 --readers 2 --writers 2 \
    --augment --overwrite --verbose
```

#### Singularity version (`submit_boneseg.sh`)

Save the following as `submit_boneseg.sh`, fill in the three variables at the
top, and submit with `sbatch submit_boneseg.sh`.

```bash
#!/bin/bash
# =============================================================================
# submit_boneseg.sh — Bone segmentation for ONE slide on an HPC cluster
# OsteoVision Pipeline, Step 2
# =============================================================================
#
# HOW TO USE:
#   1. Fill in the three paths/variables in the "USER SETTINGS" section below.
#   2. Submit this script with:
#        sbatch submit_boneseg.sh
#   3. Check progress in the log file:  logs/boneseg_<jobid>.out
#
# To process MULTIPLE slides, see the job array section at the bottom.
# =============================================================================

# =============================================================================
# CLUSTER SETTINGS — ask your HPC helpdesk if unsure what to put here
# =============================================================================
#SBATCH --job-name=boneseg
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4          # 4 CPU cores is sufficient
#SBATCH --mem=32G                  # 32 GB RAM
#SBATCH --time=02:00:00            # 2-hour time limit per slide; increase if needed
#SBATCH --gres=gpu:1               # 1 GPU — change "gpu:1" to match your cluster's syntax
#SBATCH --output=logs/boneseg_%j.out
#SBATCH --error=logs/boneseg_%j.err
#
# --- Common alternatives (uncomment the line that matches your cluster) ---
# For named GPU types:
##SBATCH --gres=gpu:v100:1         # Request a V100 specifically
##SBATCH --gres=gpu:a100:1         # Request an A100 specifically
# For clusters using a GPU partition instead of --gres:
##SBATCH --partition=gpu
# =============================================================================

# =============================================================================
# USER SETTINGS — fill these in before submitting
# =============================================================================

# Slide ID to process (without file extension)
SLIDE_ID="SLIDE_001"

# Directory containing your slides and masks.
# This folder will be mounted as /data inside the container.
DATA_DIR="/path/to/your/data"

# Path to the Singularity image file (built from the Docker image).
# See README for instructions on converting the Docker image to Singularity.
SIF_PATH="/path/to/osteovision-boneseg.sif"

# =============================================================================
# END OF USER SETTINGS — you should not need to change anything below
# =============================================================================

mkdir -p logs

echo "============================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURMD_NODENAME"
echo "Slide:    $SLIDE_ID"
echo "Started:  $(date)"
echo "============================================"

# Print GPU information for the log
nvidia-smi

singularity exec --nv \
    --bind "${DATA_DIR}:/data" \
    "${SIF_PATH}" \
    python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
        --input_wsi_path="/data/${SLIDE_ID}/${SLIDE_ID}.mrxs" \
        --mask_wsi_path="/data/${SLIDE_ID}_roi_mask.tif" \
        --output_wsi_path="/data/${SLIDE_ID}_bone.tif" \
        --work_directory=/tmp/work \
        --read_spacing=0.5 --write_spacing=0.5 \
        --gpu_count=1 --tile_size 512 --output_tile_size 512 \
        --batch_size 1 --readers 2 --writers 2 \
        --augment --overwrite --verbose

EXIT_CODE=$?
echo "============================================"
echo "Finished: $(date)   Exit code: ${EXIT_CODE}"
echo "============================================"
exit ${EXIT_CODE}
```

### Processing multiple slides (SLURM job array)

To run all slides in one submission, save a plain text file `slide_ids.txt`
with one slide ID per line, then use this script instead:

```bash
#!/bin/bash
#SBATCH --job-name=boneseg
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-99              # <-- change 99 to (number of slides - 1)
#SBATCH --output=logs/boneseg_%A_%a.out
#SBATCH --error=logs/boneseg_%A_%a.err

DATA_DIR="/path/to/your/data"
SIF_PATH="/path/to/osteovision-boneseg.sif"
SLIDE_LIST="slide_ids.txt"         # one slide ID per line

mkdir -p logs

# Pick this task's slide ID from the list
SLIDE_ID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${SLIDE_LIST}")
echo "Array task ${SLURM_ARRAY_TASK_ID} -> slide: ${SLIDE_ID}"

singularity exec --nv \
    --bind "${DATA_DIR}:/data" \
    "${SIF_PATH}" \
    python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
        --input_wsi_path="/data/${SLIDE_ID}/${SLIDE_ID}.mrxs" \
        --mask_wsi_path="/data/${SLIDE_ID}_roi_mask.tif" \
        --output_wsi_path="/data/${SLIDE_ID}_bone.tif" \
        --work_directory=/tmp/work \
        --read_spacing=0.5 --write_spacing=0.5 \
        --gpu_count=1 --tile_size 512 --output_tile_size 512 \
        --batch_size 1 --readers 2 --writers 2 \
        --augment --overwrite --verbose
```

---

## Inference parameters

All parameters have sensible defaults; most users will not need to change them.
These are arguments to `applynetwork_multiproc.py` inside the Docker container.

| Parameter | Default | Description |
|---|---|---|
| `--output_tile_size` | 512 | Output tile side length in pixels. Reduce to 256 if you see GPU out-of-memory errors. |
| `--read_spacing` | 0.5 | WSI reading resolution in µm/px. Must match training resolution. |
| `--mask_spacing` | 3.88 | ROI mask pyramid level to use for ROI checking in µm/px. |
| `--write_spacing` | 0.5 | Output bone mask resolution in µm/px. |
| `--gpu_count` | 1 | Number of GPUs. Set to 0 for CPU-only (very slow). |
| `--augment` | (on) | Enable test-time augmentation. Improves accuracy at the cost of longer inference. |

### GPU memory requirements

| `--output_tile_size` | Input patch | Approx. GPU memory |
|---|---|---|
| 512 (default) | 4216 × 4216 px | ~220 MB — fits any GPU ≥ 4 GB |
| 256 | 2168 × 2168 px | ~55 MB |

---

## Output

| File | Description |
|---|---|
| `{slide_id}_bone.tif` | Pyramidal TIFF, 9 levels, uint8 labels 0–6, LZW compressed |

Level 0 is at `write_spacing` (0.5 µm/px by default).  Each subsequent level
is half the resolution of the previous.  The file can be opened in Fiji /
ImageJ with the Bio-Formats plugin, or read programmatically with `tifffile`.

> **ASAP compatibility**: this multi-class tissue mask IS readable in
> [ASAP](https://computationalpathologygroup.github.io/ASAP/) because it
> is written by `applynetwork_multiproc.py` which uses ASAP's own writer
> internally.  Reading the same file with `tifffile` is also supported.

---

## Postprocessing — bone area and binary bone-only mask

After running inference for all slides, two helper steps extract per-slide
metrics from the multi-class tissue masks.  Both run on CPU (no GPU needed)
and use the `osteovision-analysis` Docker image (or any environment with
ASAP + OpenCV + wholeslidedata installed).

### `bone_area.csv` — per-slide bone area in mm²

The script `paper/cluster_jobs/step2/04_compute_bone_area.sh` reads each tissue mask via
ASAP at a coarse pyramid level, counts label 2 (bone core) pixels, and
writes a row to `step2/bone_area.csv`:

```csv
slide_id,bone_area_mm2,bone_pixels,spacing_um_per_px,read_level
SLIDE_001,12.198674,51845376,0.4851,4
...
```

This CSV is the canonical bone-area input for Step 6 (density
normalization) and any other downstream analysis that needs total bone
area.
Runtime: ~5 minutes for 310 slides on a single CPU.

### Bone label as a binary numpy array — `get_bone_binary` helper

For users who want a binary "bone vs everything else" view of the
multi-class tissue mask, `step2_utils.get_bone_binary()` returns the
bone label as a numpy bool array at any pyramid level:

```python
from step2_utils import get_bone_binary

# Returns a 2D bool array (True = bone, False = everything else)
bone = get_bone_binary("SLIDE_001_bone.tif", level=2)
print(bone.shape)            # (34016, 36768) for a typical slide
print(bone.sum())            # number of bone pixels at this level

# Compute bone area in mm² without going through the CSV
spacing_um = 1.94            # level 2 of 0.485 µm/px input
area_mm2 = bone.sum() * (spacing_um / 1000) ** 2
```

The helper just opens the multi-class tissue mask via ASAP and applies
`(patch == 2)` — there is no separate file to manage and no risk of the
output drifting out of sync with the source.

### Bone-only mask files — `export_bone_mask.py`

To get a bone-only mask as a file, for example to overlay the bone in
ASAP or to use it in other software, run `export_bone_mask.py`. It writes
one `{slide_id}_bone_only.tif` per tissue mask: a tiled pyramidal TIFF
with the same levels, size and pixel spacing as the tissue mask, where 1
is bone (label 2, the bone matrix) and 0 is everything else. Every level
equals `tissue_mask == 2` pixel for pixel. It runs on a CPU, in the
analysis container or any Python with numpy and tifffile, in about one
minute and about 30 MB per slide.

```bash
docker run --rm -v "$PWD:/work" -e PYTHONNOUSERSITE=1 \
    docker.io/glkoons/osteovision-analysis:v1.5.1 \
    python3 /app/step2_bone/export_bone_mask.py \
        --tissue-masks /work/collection/precomputed_public/tissue_masks \
        --output-dir /work/bone_only_masks \
        --bone-area-csv /work/collection/precomputed_public/bone_area.csv \
        --workers 4
```

From a clone of this repository, the script is
`pipeline/step2_bone/export_bone_mask.py`. `--tissue-masks` takes a
folder or individual `{slide_id}_bone.tif` files. With
`--bone-area-csv`, each output is checked against `bone_area.csv`: the
bone pixels in the output at the CSV's `read_level` must reproduce the
CSV's `bone_pixels` exactly, and the command exits with status 1 if any
slide fails. Existing outputs are kept unless `--overwrite` is given.

The earlier attempts to write a bone-only TIFF went through ASAP or
wholeslidedata writers, which wrote empty tiles or lost about 73% of the
bone pixels in a polygon round-trip. `export_bone_mask.py` avoids both: it
thresholds the tissue mask tile by tile and writes with tifffile. Its
outputs open in ASAP and match the tissue mask's label 2 exactly.

### Verifying tissue mask output

`bone_area.csv` from stage 4 is the canonical numerical check — every
slide should have a positive `bone_area_mm2` value. If a slide has zero
bone area, the segmentation likely failed for that slide.

For visual inspection, open the multi-class tissue mask
(`{slide_id}_bone.tif`) in [ASAP](https://computationalpathologygroup.github.io/ASAP/)
and use the label color overlay to confirm that label 2 (bone) aligns
with the mineralized bone in the H&E image.

---

## Files in this step

```
pipeline/step2_bone/
  step2_bone.ipynb         Jupyter notebook — primary user interface
  step2_utils.py           Python utilities (config, discovery, Docker inference, bone helpers)
  export_bone_mask.py      Bone-only mask files from the tissue masks (CPU)
  test_export_bone_mask.py Unit tests for export_bone_mask.py (pytest)
  config_template.yaml     Template config — copy to config.yaml and fill in paths
  test_step2.py            Unit tests (pytest)
  test_boneseg_hpc.sh      Example SLURM script for HPC
  README.md                This file
```

Docker build files are maintained separately in `docker/step2_boneseg/`
(see the `Dockerfile` there for build instructions, and the top-level
`CHANGELOG.md` for the released tag).
