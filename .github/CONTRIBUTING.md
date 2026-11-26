# Contributing to OsteoVision

## Welcome

Thank you for considering a contribution to the OsteoVision pipeline. This
project is an open-source AI toolkit for automated bone cell
identification in human histology images,
developed alongside a manuscript. We welcome bug fixes, documentation improvements, and new
features from the computational-pathology community.

Before contributing, please read the [README.md](../README.md) for a project
overview and [quickstart.md](../docs/quickstart.md) for a first-run walkthrough.

## Reporting issues

- **Bug reports** and **feature requests** belong in GitHub Issues.
- **Usage questions** and **methodological discussion** belong in GitHub
  Discussions (if the tab is enabled on this repo; otherwise open an issue
  tagged `question`).

When filing a bug, include the slide ID or a minimal reproducer, the exact
command you ran, the Docker image tag (if any), and the full error output.

## Development setup

### Option A — local Python environment

```
git clone https://github.com/glkoons/OsteoVision.git
cd OsteoVision
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

See [pipeline/README.md](../pipeline/README.md) for the per-step dependency
notes and expected Python version (3.10 or 3.11).

### Option B — work inside the analysis Docker container

If you already have the `osteovision-analysis` image, mount the repo into
the container and run tests directly:

```
docker run --rm -it \
  -v "$(pwd)":/workspace \
  -w /workspace \
  docker.io/glkoons/osteovision-analysis:v1.5.1 \
  bash
```

This is the recommended path on Windows because it sidesteps the
openslide / pandas wheel situation.

### Windows caveat

A handful of tests exercise `pandas` and `openslide` at import time. On a
bare Windows Python install without those packages, those tests are
auto-skipped by markers — the remaining suite still runs cleanly. If you
want the full suite locally, use Option B.

## Running tests locally

Each step has its own offline test files, one per step directory:

```
pytest pipeline/step1_roi/
pytest pipeline/step2_bone/
pytest pipeline/step3_cells/
pytest pipeline/step4_detection_eval/
pytest pipeline/step5_classification/
pytest pipeline/step6_statistics/
```

Tests that need pandas, OpenSlide or ASAP are skipped automatically
when those packages are missing, so report the pass and skip counts
you saw in your pull request.

If your change drops the pass count or adds new skips, please explain why
in the PR description.

### Notebook checks

The eight pipeline notebooks under `pipeline/step*/*.ipynb` are the
user-facing interface. CI runs a parse-level check on them
(`jupyter nbconvert --to script` + `python -m py_compile`) which catches
syntax errors, malformed notebook JSON, and stale `stepX_utils` imports
without needing real slide data.

CI does **not** execute the notebooks. From cell ~4 onward every
notebook reads real MRXS/TIFF/CSV inputs that GitHub Actions has no
access to, and we do not maintain mock fixtures large enough to cover
them. If your PR touches a notebook (edits a markdown cell, changes a
function call, renames a config key), please also do a local manual
check:

1. Launch the `osteovision-analysis` Docker image locally with your
   data folder mounted.
2. Open each notebook you touched in Jupyter.
3. Run at least the first three cells (config load, setup, imports)
   and confirm no errors.
4. If your change affects downstream cells, run those too against a
   single test slide.

Describe in the PR what you manually verified. Notebook-execution CI
is not yet in place.

## Code style

- **PEP 8** for Python. We do not enforce a formatter (no `black`, no
  `ruff format`) — keep diffs small and consistent with surrounding code.
- **Type hints** are encouraged on new code, not required.
- **No emojis** anywhere in code, comments, docs, or commit messages.
  This is a consistency rule across the project.
- **Docstrings** on every function: what it does, arguments, and return
  values.
- **Comments in plain language**. The target reader is a computational
  pathologist, not a senior Python engineer. Explain the "why" (biology,
  coordinate conventions, locked parameters), not just the "what".

## Commit and PR conventions

- Commit messages are conventional-ish but not strictly enforced. A
  type prefix helps scanning: `fix:`, `feat:`, `docs:`, `test:`, `refactor:`.
  Example: `fix: step 5 coordinate handling for wsi_mpp`.
- Pull requests target the `main` branch.
- Continuous integration ([.github/workflows/ci.yml](../.github/workflows/ci.yml))
  runs the offline test suites on both **Python 3.10** and
  **Python 3.11**. Both matrix jobs must pass before a PR can merge.
- If your change affects container contents, say in the PR whether it
  needs a new container tag, and add a [CHANGELOG.md](../CHANGELOG.md)
  entry.

## Things to discuss before opening a PR

Please open an issue first (not a PR) for any of the following. These
either touch validated parameters or the publication audit trail, and
a drive-by change is hard to review without context.

- **Locked parameters** (validated in prior work; see the per-step
  pipeline README for context):
  - GT matching radius (10 µm)
  - Bone label (2 in the multi-class mask)
  - `hovernet_mpp` ("wsi" for original-format JSONs)
  - `hovernet_flip_xy` (false), `hovernet_add_roi_offset` (false)
  - Step 5 classifier feature set (the nine features in
    `pipeline/step5_classification/model/classifier_parameters.yaml`)
- **Docker image layer changes** — base image updates, new system
  packages, Python pins. Propose the motivation as an issue so we can
  weigh it against reproducibility.
- **New publication-facing documents**: `paper/figures/` holds only the
  figure-generation scripts and their specification. Please discuss
  before adding documents there.

Bug fixes, test additions, documentation clarifications, and
non-methodological refactors do not need a pre-PR discussion — just open
the PR.

## Publication reproducibility

The published containers are on Docker Hub (https://hub.docker.com/u/glkoons):

- `docker.io/glkoons/osteovision-analysis:v1.5.1`
- `docker.io/glkoons/osteovision-boneseg:v4.1.1`
- `docker.io/glkoons/osteovision-celldetect:v1.2`

`analysis:v1.5.1` and `boneseg:v4.1.1` replace the internal `v1.5` and
`v4.1` builds named in the first preprint; neither of those was published
(see [CHANGELOG.md](../CHANGELOG.md)).

Those tags are immutable in the published record (see
[CHANGELOG.md](../CHANGELOG.md)). PRs that would change the output of any of those
tagged images must ship under a new tag — never by republishing an
existing tag. The CI suite guards against accidental drift in the
pure-Python layers.

## Extending the pipeline

Three recipes for the most common contributor tasks. Each one can be
implemented as a single PR without touching the rest of the pipeline.

### Recipe A — adding a new step

The pipeline is file-based: each step reads inputs from disk and
writes outputs to disk. Adding a new step is a matter of dropping a
new directory alongside the existing `pipeline/stepN_*/`.

1. Create `pipeline/stepN_<name>/` with:
   - `stepN_utils.py` — module with the step's pure-Python logic.
     Mirror the structure of an existing step (e.g. `step5_utils.py`).
   - `test_stepN.py` — pytest file; aim for ≥ 80% coverage of the
     utility module. Use synthetic pyramidal TIFFs / JSONs via the
     patterns in `test_step5.py`.
   - `config_template.yaml` — every user-editable parameter, with a
     comment explaining its units and valid range.
   - `stepN_<name>.ipynb` — user-facing notebook; first cell only
     carries `config_path`; subsequent cells import `stepN_utils` and
     call its functions.
   - `README.md` — what the step does, inputs, outputs, how to run.
2. Extend `docs/architecture.md` (the ASCII diagram and per-step
   table) and document every new output column in the step README.
3. Add a SLURM wrapper under `examples/slurm/stepN_*.sh` mirroring
   the existing step wrappers.
4. Add the test file to the CI pytest command in `.github/workflows/ci.yml`.

### Recipe B — swapping HoVer-Net weights

PanNuke-pretrained weights are the default. To swap in a differently
trained HoVer-Net (e.g. CoNSeP, or fine-tuned on bone):

1. Re-build `osteovision-celldetect` with the new weights baked in
   under `/weights/` inside the image. See
   `docker/step3_celldetect/Dockerfile`.
2. Update `docker/step3_celldetect/type_info.json` to match the new
   weights' class IDs. OsteoVision's JSON loader handles the extra
   classes without code changes, but downstream features that refer
   to `hovernet_type == 3` (PanNuke "connective") need re-interpretation.
3. Bump the `osteovision-celldetect` tag (don't overwrite an existing
   tag; see `CHANGELOG.md`) and update the
   `examples/slurm/*.sh --container-image=` lines.
4. Re-run Steps 4 and 5, including the leave-one-donor-out
   cross-validation; expect different coefficient magnitudes.

### Recipe C — porting NatureNet to a newer GPU architecture

The NatureNet bone-segmentation model is built against PyTorch 1.2
(CUDA 10), which supports Turing (sm_75) and older GPUs only. Ampere
and newer GPUs silently corrupt the output. A proper port needs an upstream retrain; an
interim workaround is to:

1. Build a new `osteovision-boneseg` on top of a current PyTorch base
   (2.x + CUDA 12) and retrain/convert the NatureNet weights against
   the new runtime. The original `.net` weight file alone is not
   sufficient — the model graph is partly defined in code that
   depends on PyTorch 1.2 APIs.
2. Validate bit-exact output on the preserved Turing-compatible build
   before trusting the new image. The pixelation bug is silent —
   unit tests pass but TIFF pyramids are corrupted.
3. Document the GPU-architecture mapping in
   [docs/architecture.md](../docs/architecture.md) and update the Dockerfile
   comment.

## License and CLA

This project is released under the MIT License; see [LICENSE](../LICENSE).
By submitting a pull request you agree that your contribution is
licensed under the same terms. There is no separate CLA to sign.
