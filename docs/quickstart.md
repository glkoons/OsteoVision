# OsteoVision Quickstart

The absolute minimum to run the pipeline on a single H&E bone whole-slide
image and see results. For the full protocol, see
[pipeline/README.md](../pipeline/README.md); for the science, see the
manuscript (preprint forthcoming on bioRxiv).

## What you'll get

From one `.mrxs` slide plus a one-rectangle ROI annotation, you'll
produce: (1) an ROI mask, (2) a multi-class tissue mask including a bone
label, and (3) a JSON of nuclear centroids with per-cell type predictions
from HoVer-Net. Optional: osteoblast-vs-osteocyte classification via the
Step 5 notebook.

## Prerequisites

- Docker Engine >= 20.10 (Linux, macOS, or Windows with WSL2).
- About 43 GB of free disk for the three images, unpacked (24 GB to
  download), plus the output of one slide.
- ~8 GB RAM.
- Optional but strongly recommended: NVIDIA GPU with **Turing** architecture
  (RTX 20-series, T4, Quadro RTX). Step 2's bone-segmentation container is
  built on PyTorch 1.2 / CUDA 10 and silently produces corrupted output on
  Ampere (RTX 30-series) or newer GPUs. See [Troubleshooting](#troubleshooting).
- For the GPU steps (2 and 3): the NVIDIA GPU driver and the NVIDIA
  Container Toolkit, so that `docker run --gpus all` works.
- One WSI in a format OpenSlide can read: `.mrxs` (preferred), `.tif`,
  `.ndpi`, `.svs`.
- No registry login: the three containers are public images on Docker
  Hub under the account `glkoons` (https://hub.docker.com/u/glkoons).

## Step 1 - Pull the images

```bash
docker pull docker.io/glkoons/osteovision-boneseg:v4.1.1
docker pull docker.io/glkoons/osteovision-celldetect:v1.2
docker pull docker.io/glkoons/osteovision-analysis:v1.5.1
```

Image-tag notes:

- `osteovision-analysis:v1.5.1` is the Jupyter-bundled CPU container.
  It runs Steps 1, 4, 5 and 6 and the Step 3 evaluation notebook, ships
  the nine-feature classifier, and also writes the Step 1 ROI mask used
  below. `v1.5.1` is rebuilt from the public source tree with the same
  package versions as the internal development build.
- Earlier container tags (v1.5, v4.1) were internal development builds
  and were never published; use the pinned tags v1.5.1, v4.1.1, and v1.2.
  A `latest` tag on Docker Hub can move to a newer build.
- `osteovision-boneseg:v4.1.1` is the self-contained bone-segmentation
  image — the pathology repos, the NatureNet weights, and `PYTHONPATH`
  are all baked in, so you only need to mount your data directory.
  Requires a Turing GPU (see
  [pipeline/step2_bone/README.md](../pipeline/step2_bone/README.md)).
  `v4.1.1` is the internal v4.1 with development-environment files
  removed and a safe default command; all other files are identical.
- `osteovision-celldetect:v1.2` wraps the unmodified upstream HoVer-Net
  repo (https://github.com/vqdang/hover_net) with PanNuke weights baked in.

## Step 2 - Drop your data in

Create this layout on the host. Replace `MY_SLIDE` with your slide's
basename (the filename without `.mrxs`).

```
data/
  images/
    MY_SLIDE/
      MY_SLIDE.mrxs          <-- the WSI file
      MY_SLIDE/              <-- .mrxs companion directory (auto-created
                                  by scanner; keep it next to the .mrxs)
  annotations/
    MY_SLIDE.xml             <-- ASAP XML with one ROI rectangle
  output/                    <-- leave empty; pipeline fills it
```

### Minimum ASAP XML (one ROI rectangle)

Open your slide in [ASAP](https://computationalpathologygroup.github.io/ASAP/)
and draw a rectangle around the tissue you want analysed. Save as
`MY_SLIDE.xml`. A hand-written minimum example:

```xml
<?xml version="1.0"?>
<ASAP_Annotations>
  <Annotations>
    <Annotation Name="ROI_0" Type="Rectangle" PartOfGroup="ROI" Color="#F4FA58">
      <Coordinates>
        <Coordinate Order="0" X="10000"  Y="10000"/>
        <Coordinate Order="1" X="40000"  Y="10000"/>
        <Coordinate Order="2" X="40000"  Y="30000"/>
        <Coordinate Order="3" X="10000"  Y="30000"/>
      </Coordinates>
    </Annotation>
  </Annotations>
  <AnnotationGroups>
    <Group Name="ROI" PartOfGroup="None" Color="#F4FA58"/>
  </AnnotationGroups>
</ASAP_Annotations>
```

Coordinates are in WSI level-0 pixels.

## Step 3 - Run the pipeline

From the folder containing `data/`, run the three commands below. Each
mounts your `data/` directory into the container at `/data` and writes
outputs to `data/output/`.

Set one shell variable first:

```bash
export SLIDE=MY_SLIDE
```

### 3a. ROI mask (CPU, ~1 min)

```bash
docker run --rm \
    -v "$PWD/data:/data" \
    -e PYTHONNOUSERSITE=1 \
    docker.io/glkoons/osteovision-analysis:v1.5.1 \
    python3 /app/scripts/make_roi_mask.py \
        --slide "/data/images/${SLIDE}/${SLIDE}.mrxs" \
        --annotation "/data/annotations/${SLIDE}.xml" \
        --output "/data/output/${SLIDE}_roi_mask.tif"
```

This writes `data/output/MY_SLIDE_roi_mask.tif`, a pyramidal TIFF whose
label 1 marks the ROI rectangle. From a clone of this repository, the same
script is `tools/make_roi_mask.py`. Step 1 runs on a CPU.

### 3b. Bone segmentation (GPU, about 4 min per slide on an RTX 2080 Ti)

The `v4.1.1` image is self-contained — the pathology repos
(`pathology-common`, `pathology-fast-inference`, `diag-models`), the
NatureNet `.net` weight file, and `PYTHONPATH` are all baked in — so
the only mount required is your data directory. The first `docker run`
checks the GPU and stops if it is newer than Turing (compute capability
above 7.5), where the model runs without an error but writes corrupted
masks; the second runs the segmentation only if the check passed:

```bash
docker run --rm --gpus all \
    docker.io/glkoons/osteovision-boneseg:v4.1.1 \
    python3.7 -c "import sys, torch; cc = torch.cuda.get_device_capability(0); print('GPU compute capability %d.%d' % cc); sys.exit(0 if cc <= (7, 5) else 'Stop: this GPU is newer than Turing (7.5); Step 2 would write corrupted masks. Use a Turing or older GPU, or the deposited masks.')" \
&& docker run --rm --gpus all \
    -v "$PWD/data:/data" \
    docker.io/glkoons/osteovision-boneseg:v4.1.1 \
    python3.7 /home/user/source/pathology-fast-inference/scripts/applynetwork_multiproc.py \
        --model_path=/app/model/naturenet_level_1_128_dataset_2_best_model.net \
        --input_wsi_path=/data/images/${SLIDE}/${SLIDE}.mrxs \
        --mask_wsi_path=/data/output/${SLIDE}_roi_mask.tif \
        --output_wsi_path=/data/output/${SLIDE}_bone.tif \
        --work_directory=/tmp/work \
        --read_spacing=0.5 --mask_spacing=3.88 --write_spacing=0.5 \
        --gpu_count=1 --tile_size 512 --output_tile_size 512 \
        --batch_size 1 --readers 2 --writers 2 --augment --overwrite
```

If you do not have a Turing GPU, skip this step and supply a
pre-computed bone mask (label 2 = bone core) in the same path. For the
310 manuscript slides, the pre-computed masks are deposited with the
dataset; see [Without a GPU: the published dataset](#without-a-gpu-the-published-dataset)
below.

### 3c. Nuclear detection (GPU, about 20 to 80 min per slide)

HoVer-Net expects the ROI mask as a PNG matching the WSI basename. Create
one first (any low-res downsample works):

```bash
docker run --rm \
    -v "$PWD/data:/data" \
    docker.io/glkoons/osteovision-analysis:v1.5.1 \
    python3 -c "
import os, tifffile, numpy as np
from PIL import Image
tif = tifffile.TiffFile('/data/output/${SLIDE}_roi_mask.tif')
page = tif.pages[min(range(len(tif.pages)),
    key=lambda i: abs(tif.pages[0].shape[0] / tif.pages[i].shape[0] - 32))]
img = (page.asarray() > 0).astype(np.uint8) * 255
os.makedirs('/data/output/mask_png', exist_ok=True)
Image.fromarray(img).save('/data/output/mask_png/${SLIDE}.png')
"
```

Then run inference:

```bash
mkdir -p data/images_only && cp -r "data/images/${SLIDE}" "data/images_only/"

docker run --rm --gpus all \
    -v "$PWD/data:/data" \
    docker.io/glkoons/osteovision-celldetect:v1.2 \
    bash -c "cd /opt/hover_net && python run_infer.py \
        --gpu=0 --nr_types=6 \
        --type_info_path=/opt/hover_net/type_info.json \
        --batch_size=32 --model_mode=fast \
        --model_path=/opt/hover_net/pretrained/hovernet_fast_pannuke_type_tf2pytorch.tar \
        --nr_inference_workers=2 --nr_post_proc_workers=2 \
        wsi \
        --input_dir=/data/images_only/${SLIDE} \
        --input_mask_dir=/data/output/mask_png \
        --output_dir=/data/output/hovernet \
        --cache_path=/tmp/cache \
        --proc_mag=20 --chunk_shape=5000 --tile_shape=2048 \
        --save_thumb --save_mask"
```

Use `--proc_mag=20` (not 40) - 40x OOMs on typical nodes and PanNuke
supports 20x. See
[pipeline/step3_cells/README.md](../pipeline/step3_cells/README.md)
for the rationale.

## Step 4 - Look at the output

After all three steps finish, `data/output/` contains:

```
data/output/
  MY_SLIDE_roi_mask.tif                     # pyramidal TIFF, ROI rectangle
  MY_SLIDE_bone.tif                         # multi-class tissue mask (label 2 = bone)
  hovernet/
    MY_SLIDE/
      json/MY_SLIDE.json                    # nuclear centroids, types, contours
      thumb/MY_SLIDE.png                    # overlay thumbnail - open this first
      mask/MY_SLIDE.png                     # tissue mask HoVer-Net actually used
```

Open `thumb/MY_SLIDE.png` in any image viewer for a quick sanity check
(you should see coloured dots on nuclei). Open the TIFFs side-by-side
with the WSI in [ASAP](https://computationalpathologygroup.github.io/ASAP/)
to verify alignment. The JSON is plain text: each entry under `"nuc"`
has `centroid: [x, y]` in WSI level-0 pixels, a `type` integer (PanNuke
classes), and a `contour` polygon.

For cell-type classification (osteoblast vs osteocyte), apply the
released classifier to this JSON; see
[pipeline/step5_classification/README.md](../pipeline/step5_classification/README.md),
section "Apply the released classifier".

## Without a GPU: the published dataset

The dataset on the Radboud Data Repository (DOI 10.34973/qr4n-5x28)
includes the outputs of the two GPU steps in `precomputed_public/`: the
Step 2 tissue masks and the Step 3 HoVer-Net detections. Start at Step 1,
which runs on a CPU, skip Steps 2 and 3, and continue at Step 4. One
command runs Step 1, Step 4 and Step 5 (the released classifier) on a CPU.
Put the downloaded collection folder, unchanged, in your working folder
(here named `collection`), then run from that working folder:

```bash
docker run --rm \
    -v "$PWD:/work" \
    -e PYTHONNOUSERSITE=1 \
    docker.io/glkoons/osteovision-analysis:v1.5.1 \
    python3 /app/scripts/run_cpu_path.py \
        --collection /work/collection \
        --output /work/output \
        --slides BONE_0001 BONE_0010
```

Leave out `--slides` to run all 310 slides (about seven hours on one CPU,
most of it Step 1 at about 80 seconds per slide). Outputs in `output/`:

```
output/
  step1_roi/roi_masks/BONE_0001_roi_mask.tif                 # Step 1
  step4_detection_eval/hovernet_eval_FILTERED_QC1pass.csv    # Step 4 detection evaluation
  step4_detection_eval/settings.yaml                         # the settings used
  step5_classification/predictions/predicted_cell_counts.csv # Step 5 counts per slide
  step5_classification/predictions/predicted_nuclei.csv      # Step 5 label per nucleus
  step5_classification/settings.yaml                         # the settings used
```

These are the folders the notebooks use, so you can continue in the
notebooks with the collection mounted as `/data` and this `output/`
folder as `/output`. A slide whose ROI mask already exists is not redone,
so an interrupted run restarts with the same command. Step 6 also needs
donor sex and age, which the dataset does not contain.

## Troubleshooting

- **Step 2 output looks blocky or "pixelated".** You are running on an
  Ampere or newer GPU (RTX 30-series, A100, H100, H200). The PyTorch 1.2
  build in the boneseg container silently produces corrupted TIFFs on
  compute capability `sm_80` and above. Move to a Turing GPU (RTX
  20-series, T4) or use pre-computed bone masks. See the GPU notes in
  [docs/architecture.md](architecture.md).
- **`docker pull` fails with "unauthorized" / "denied" or "not found".**
  The images are public and need no login. Check the image name and tag
  against the three lines in Step 1. If you logged in to Docker Hub earlier with an expired token, run
  `docker logout` and pull again. Anonymous pulls from Docker Hub are
  rate-limited per IP address; if you hit the limit, wait and retry.
- **`ImportError` or `GLIBC_*` version errors inside the analysis
  container.** On clusters that mount your home directory into the
  container (for example Enroot with Pyxis), your
  `~/.local/lib/python3.*/` can shadow the container's packages. Pass
  `-e PYTHONNOUSERSITE=1` (already included in the commands above).

## Next

- [pipeline/README.md](../pipeline/README.md) - full six-step walk-through
  with Jupyter notebooks and config templates.
- The manuscript (preprint forthcoming on bioRxiv) and its
  Supplementary Information - biological rationale, locked parameters,
  validation results, and a step-by-step user guide (Appendix B).
- [LICENSES/third_party.md](../LICENSES/third_party.md) - HoVer-Net is
  shipped unmodified from the pinned upstream commit.
- [CHANGELOG.md](../CHANGELOG.md) - release history and the pinned
  container tags for each release.

## Attribution

If you use the pipeline, please cite the manuscript - see
[CITATION.cff](../CITATION.cff) for machine-readable citation metadata
(GitHub "Cite this repository" button), [LICENSE](../LICENSE) for
the MIT License text, and [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES)
for the third-party attributions (HoVer-Net, PanNuke weights).
