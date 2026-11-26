# Reproducibility Smoke Test

Goal: verify that a fresh clone of this repository can run the offline
test suite and the whole figure chain, without any WSI data or cluster
access. This is the minimum a reviewer needs to see that the code runs.

The figure step runs `paper/figures/make_figures.py` end to end on a labeled
synthetic fixture (`paper/figures/fixtures/`), and the three histology
scripts on a synthetic slide. These outputs are never paper figures. To
regenerate the paper's figures from real pipeline outputs, see "Regenerate
every figure" in [`paper/figures/README.md`](../paper/figures/README.md).

Expected runtime: **a few minutes** on a modern laptop (no GPU required).

## Prerequisites

- Python 3.11 (the version CI tests and the analysis container uses; zarr 3, a
  requirement, needs Python 3.11 or newer)
- OpenSlide system library (only for the full test suite; not strictly
  needed for figure rendering). See [openslide.org/download](https://openslide.org/download/).

## Steps

```bash
# 1. Clone
git clone https://github.com/glkoons/OsteoVision.git
cd OsteoVision

# 2. Install Python deps
python -m pip install -r requirements.txt

# 3. Run the smoke test
bash tools/smoke.sh
```

Expected output:

```
=== 1/3 Python + key imports ===
  Python      3.11.x
  numpy       1.26.x
  scipy       1.x.x
  pandas      2.x.x
  matplotlib  3.x.x
  yaml        ...
  sklearn     1.x.x
  statsmodels 0.14.x
  tifffile    20xx.x.x

=== 2/3 Offline test suite (step 2 / step 3 / step 5) ===
... passed, ... skipped

=== 3/3 Figure tests (synthetic fixtures, no data) ===
... passed, ... skipped

All 3 smoke steps passed.
```

## What the smoke test does NOT cover

- **Steps 1, 4, and 7** pytest collection requires `openslide` /
  full-pandas / full-statsmodels and runs only inside the
  `osteovision-analysis` Docker image. See [quickstart.md](quickstart.md).
- **Actual inference** (steps 2 and 3 on real slides) requires GPUs and
  the `osteovision-boneseg` and `osteovision-celldetect` Docker images.
- **Whole-slide data**. The test suite uses synthetic pyramidal TIFFs
  and small numpy arrays generated in-memory.
- **The published figures**. The figure tests that compare with the
  published panel data (sha256) and renders (md5) need the authors'
  canonical inputs, named by environment variables, and skip otherwise.

## If something fails

Check [troubleshooting.md](troubleshooting.md) first.

The three most common failures on a fresh box:

1. `No module named openslide` — install the OpenSlide C library or use
   the `osteovision-analysis` Docker instead (all deps pre-installed).
2. `No module named sklearn` — `pip install scikit-learn` (listed in
   `requirements.txt`).
3. Windows path errors when running pytest — run from Git Bash or WSL,
   not PowerShell / cmd.exe.
