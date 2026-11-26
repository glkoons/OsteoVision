# Troubleshooting

Common gotchas and their fixes. If you hit one, search this page first.
For background and deeper context, see the per-step pipeline READMEs
under [pipeline/](../pipeline/) and [docs/quickstart.md](quickstart.md).

Sections:
- [Build-time (Docker)](#build-time-docker)
- [Container registry](#container-registry)
- [Runtime (inference / pipeline)](#runtime-inference--pipeline)
- [Git](#git)
- [SLURM / cluster](#slurm--cluster)
- [Notebooks / dev](#notebooks--dev)
- [CI](#ci)

---

## Build-time (Docker)

### `docker build` hangs on "load build definition"
- **Symptom**: `docker build` stalls on
  `=> [internal] load build definition from Dockerfile` for hours.
- **Cause**: BuildKit can have intermittent issues with networked /
  shared filesystems and hangs indefinitely on context load.
- **Fix**: Disable BuildKit for the build:
  ```bash
  DOCKER_BUILDKIT=0 docker build -t <tag> .
  ```

### Docker layer rebuilds are slow after small code edits
- **Symptom**: Every code change triggers a full `pip install` re-run
  during `docker build`, adding 5-20 minutes per build.
- **Cause**: `COPY . /app` appears before `pip install -r requirements.txt`,
  so editing any source file busts the pip-install cache layer.
- **Fix**: Reorder the Dockerfile so dependency install comes first:
  ```dockerfile
  COPY requirements.txt /tmp/
  RUN pip install -r /tmp/requirements.txt
  COPY . /app
  ```

---

## Container registry

### `docker pull` returns "denied" or "unauthorized"
- **Symptom**: `Error response from daemon: denied` on pull.
- **Cause**: A misspelled image name or tag, or a stale login. The
  three containers are public packages and need no login:
  `docker.io/glkoons/osteovision-analysis:v1.5.1`,
  `docker.io/glkoons/osteovision-boneseg:v4.1.1` and
  `docker.io/glkoons/osteovision-celldetect:v1.2`.
- **Fix**: Copy the image name exactly. If you logged in to Docker Hub
  earlier with a token that has since expired, run
  `docker logout` and pull again.

### `docker push` fails with "access denied"
- **Symptom**: `denied: access forbidden` when pushing an image you
  built yourself.
- **Cause**: You cannot push to the project's namespace.
- **Fix**: Tag the image for a registry you control (for example
  `docker.io/<your-account>/osteovision-analysis:<tag>`), log in to that
  registry, and push there.

---

## Runtime (inference / pipeline)

### Step 2 bone segmentation produces pixelated / corrupted TIFF
- **Symptom**: Bone mask looks blocky or ~4x larger than expected when
  opened in ASAP. No crash, no error message.
- **Cause**: The `johnmelle-pathologybase` image (PyTorch 1.2, CUDA 10)
  only supports Turing GPUs (sm_75). On Ampere (sm_86) or
  Hopper (sm_90) it silently emits corrupt output.
- **Fix**: Pin the SLURM job to Turing nodes:
  ```bash
  #SBATCH --exclude=<your-Ampere-or-newer-nodes>   # adapt to your cluster's nodes
  # or
  #SBATCH --nodelist=<your-Turing-nodes>           # adapt to your cluster's nodes
  ```
  Pin sm_75 (Turing, e.g. RTX 20-series, T4) GPUs explicitly; older
  Pascal also works in principle but is slower. See
  [docs/architecture.md](architecture.md) for the GPU-compatibility
  rationale.

### HoVer-Net produces `n_pred=0` for every slide
- **Symptom**: Step 3 or Step 4 evaluation reports 0 predictions
  matched for all slides; Step 5 training has no positive examples.
- **Cause**: Wrong coordinate-mapping config for the JSON format. The
  original public HoVer-Net (`osteovision-celldetect:v1.2`) writes
  centroids as `[x, y]` in WSI level-0 pixel space. An earlier,
  unpublished flat JSON format used a different layout.
- **Fix**: For original-format JSONs, keep the defaults in the Step 3
  config (and `hovernet_flip_xy: false` in the Step 5 config):
  ```yaml
  hovernet_mpp: "wsi"
  hovernet_flip_xy: false
  hovernet_add_roi_offset: false
  ```
  See [pipeline/step3_cells/README.md](../pipeline/step3_cells/README.md)
  for the locked coordinate settings.

### Bone mask looks thinned / trabeculae smaller than expected
- **Symptom**: Rendered bone mask in ASAP shows bone where it should,
  but thinner than the source; downstream bone_area is ~27% of expected.
- **Cause**: The polygon round-trip via `wholeslidedata.write_mask`
  silently loses ~73% of bone pixels at the base level on every slide
  we've tested. Intermediate pyramid levels hide this (downsampling
  masks the loss). Verified on one cohort slide: 1,898,588 → 504,437 px
  retained (26.6%).
- **Fix**: Don't build a standalone bone-only TIFF. Read the multi-class
  tissue mask directly and filter to `label == 2`. Use
  `step2_utils.get_bone_binary(tissue_mask_path, level=2)`. See
  [pipeline/step2_bone/README.md](../pipeline/step2_bone/README.md) for
  the bone-label convention.

### Distance maps are all zero / bone mask appears empty
- **Symptom**: Every GT dot has distance 0, or bone_core_in_roi_page
  is all-False even though the mask clearly has bone.
- **Cause**: Using `mask > 0` or `mask != 0` instead of `mask == 2`.
  The multi-class bone segmentation emits labels 0-6; only label 2 is
  bone core. Label 6 (trabecular edge) is intentionally excluded.
- **Fix**: Always use `bone_mask = (mask == 2)` (or the configured
  `bone_label`). See
  [pipeline/step2_bone/README.md](../pipeline/step2_bone/README.md)
  for the full label-mapping table.

### HoVerNet job OOMs partway through a slide
- **Symptom**: `CUDA out of memory` or container exits at ~50% slide
  progress with no useful diagnostic.
- **Cause**: `run_infer.py` with `--proc_mag=40` caches the entire WSI
  in a numpy array at 40× magnification; our bone slides exceed the
  available VRAM. PanNuke was trained at 0.25 µm/px (20×).
- **Fix**: Use `--proc_mag=20`. This is already the setting in
  `examples/slurm/step3_hovernet.sh`; copy that pattern for new
  scripts.

### SLURM job fails importing numpy / scipy / openslide with GLIBC error
- **Symptom**: `ImportError: /lib/x86_64-linux-gnu/libc.so.6: version
  'GLIBC_2.xx' not found` inside a Python 3.10+ container.
- **Cause**: Your user site-packages (e.g. `~/.local/lib/python3.10/`)
  are being picked up inside the container, overriding the container's
  own copies. The host's GLIBC doesn't match.
- **Fix**: Set `PYTHONNOUSERSITE=1` in every SLURM script that uses a
  Python 3.10+ container. See the `examples/slurm/*.sh` scripts for the
  pattern.

### ASAP cannot open our pyramidal TIFF
- **Symptom**: ASAP reports "unable to open image" or shows a blank
  viewer on a TIFF we just wrote with `tifffile`.
- **Cause**: `tifffile` output (including our `write_pyramidal_tiff`
  helper) is technically valid but not structured the way ASAP expects.
- **Fix**: Write masks via `wholeslidedata.write_mask` (the
  `osteovision-analysis` container includes it). For reading bone
  masks into Python without a round-trip, use:
  ```python
  from pipeline.step2_bone.step2_utils import get_bone_binary
  mask = get_bone_binary(tissue_mask_path, level=2)  # numpy bool array
  ```
  See [pipeline/step2_bone/README.md](../pipeline/step2_bone/README.md)
  for the TIFF format compatibility rationale.

---

## Git

### `git push origin main` prompts for a password
- **Symptom**: GitHub rejects authentication after entering password.
- **Cause**: GitHub removed password auth for git operations in August
  2021. You need a Personal Access Token (PAT).
- **Fix**: Create a PAT at https://github.com/settings/tokens with
  `repo` scope, then use it as the password at the prompt. See
  [CONTRIBUTING](../.github/CONTRIBUTING.md) for the full setup.

### `git pull` on the cluster errors with "dubious ownership"
- **Symptom**:
  `fatal: detected dubious ownership in repository at '/path/to/shared/repo'`
- **Cause**: Shared-filesystem repos have a different owner UID (e.g.
  1101) than your login UID; recent git treats this as a security risk.
- **Fix**:
  ```bash
  git config --global --add safe.directory \
      /path/to/shared/repo
  ```

### `git remote set-url` fails with "chmod: Operation not permitted"
- **Symptom**:
  `error: chmod on /data/.../.git/config.lock failed: Operation not permitted`
  followed by `fatal: could not set 'remote.origin.url' ...`.
- **Cause**: Same UID mismatch as above. `safe.directory` lets git *read*
  the repo but git's internal `chmod` on its lock file still fails when
  the filesystem owner isn't you, even with 0777 mode bits.
- **Fix**: Edit `.git/config` in place (`sed`, `nano`, etc.) rather than
  going through `git config` / `git remote set-url`. Example:
  ```bash
  sed -i 's|https://github.com/|git@github.com:|' .git/config
  ```

### `git pull` on cluster prompts for GitHub credentials forever
- **Symptom**:
  `could not read Username for 'https://github.com': No such device or address`
  — SSH batch sessions have no tty to prompt on.
- **Cause**: HTTPS remote with no cached credential helper.
- **Fix**: Add a read-only SSH deploy key to the GitHub repo (not your
  account) and switch the cluster remote to SSH. One-time setup:
  ```bash
  # On the cluster:
  ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519
  cat ~/.ssh/id_ed25519.pub   # add to GitHub: Settings → Deploy keys
  # Then in the repo:
  sed -i 's|https://github.com/|git@github.com:|' .git/config
  GIT_SSH_COMMAND='ssh -o StrictHostKeyChecking=accept-new' git pull
  ```
  Use a *deploy key* (repo-scoped) rather than a user-account key so
  the cluster can't push. Cluster should pull only; humans push from
  laptops.

---

## SLURM / cluster

### First-run SLURM job times out before inference starts
- **Symptom**: Job exits at `TIME LIMIT` while the `.out` file only
  shows enroot image import progress; no inference output.
- **Cause**: The first pull of the analysis container (tens of GB)
  onto a fresh node can take 10 minutes or more. If `#SBATCH --time=00:10:00` you hit the
  wall clock before inference starts.
- **Fix**: For the first run per node, bump:
  ```bash
  #SBATCH --time=00:30:00
  ```
  Subsequent runs on the same node use the cached image and are fast.

### SLURM output files are missing after the job finishes
- **Symptom**: `#SBATCH --output=/tmp/myjob.out` — the file does not
  exist on the login node after the job completes.
- **Cause**: `/tmp` is node-local and is wiped (or simply invisible)
  from the login node after the job releases the allocation.
- **Fix**: Route outputs to a shared filesystem path:
  ```bash
  #SBATCH --output=/home/%u/logs/%x-%j.out
  #SBATCH --error=/home/%u/logs/%x-%j.err
  ```
  Or use any directory on your cluster's shared filesystem.

---

## Notebooks / dev

### `import pandas` / `import openslide` fails on Windows
- **Symptom**: `ImportError: DLL load failed` or
  `ModuleNotFoundError: No module named 'openslide'` when running the
  notebooks from a local Windows Python.
- **Cause**: OpenSlide (and several scientific dependencies) require
  platform-specific C libraries that don't install cleanly on Windows.
- **Fix**: Run the notebooks inside the `osteovision-analysis` Docker
  image instead of a local venv. See [quickstart.md](quickstart.md)
  for the `docker run` command that launches Jupyter.

### `nbstripout` removed my cell outputs on commit
- **Symptom**: After `git commit` the notebook in the commit has no
  cell outputs; your local copy still shows them.
- **Cause**: Intentional. A repo-level `nbstripout` filter strips
  outputs so notebook diffs stay small and reviewable, which is our
  publication convention.
- **Fix**: No fix needed — this is by design. If you want to share
  outputs, either export an HTML copy or re-run the notebook after
  cloning.

---

## CI

### CI fails on `openslide-python` import
- **Symptom**: GitHub Actions job errors with
  `ImportError: Could not import openslide` on a fresh `ubuntu-latest`
  runner.
- **Cause**: The `openslide-python` pip package is a thin wrapper; the
  C library `libopenslide0` must be installed at the OS level first.
- **Fix**: In the workflow, install the system package before pip:
  ```yaml
  - run: sudo apt-get update && sudo apt-get install -y openslide-tools libopenslide0
  - run: pip install -r requirements.txt
  ```

### Tests pass locally but fail on the Docker matrix
- **Symptom**: `pytest` is green locally; CI red on one or more Python
  versions in the matrix.
- **Cause**: Usually a Python 3.10 vs 3.11 difference — dict ordering
  edge cases, `typing` module changes, or a dependency with different
  resolved versions across interpreters.
- **Fix**: Reproduce against the failing version explicitly:
  ```bash
  docker run --rm -v "$PWD:/app" -w /app python:3.11-slim \
      bash -c "pip install -r requirements.txt && pytest"
  ```
  Our CI runs both 3.10 and 3.11; changes should pass on both before
  merging.
