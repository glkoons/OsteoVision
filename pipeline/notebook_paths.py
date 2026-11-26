"""Folder layout and settings files for the six OsteoVision notebooks.

Each notebook's first cell holds two folders, and everything else follows
from them:

    DATA_DIR = "/data"      # your input folder, as mounted in the docker run command
    OUTPUT_DIR = "/output"  # where every step writes its results

Expected input layout, the same as the dataset on the Radboud Data
Repository::

    DATA_DIR/images/<SLIDE>/<SLIDE>.mrxs     (with its <SLIDE>/ data folder)
    DATA_DIR/annotations/<SLIDE>.xml         (one ROI rectangle; expert dots optional)
    DATA_DIR/donor_metadata.csv              (only for Steps 4 and 6; one row per slide)
    DATA_DIR/precomputed_public/             (optional: deposited Step 2 and 3 outputs)

Step N writes to ``OUTPUT_DIR/stepN_<name>/`` and reads earlier results from
there. If ``DATA_DIR/precomputed_public/tissue_masks`` or ``.../hovernet_json``
exists, Steps 3 to 5 use it instead of the Step 2 and Step 3 output folders.
Step 5 applies the released classifier (``classifier_parameters.yaml``) unless
``OUTPUT_DIR/step5_classification/classifier_model.pkl`` (your own training
run) exists.

``write_settings(step, DATA_DIR, OUTPUT_DIR)`` fills the step's
``config_template.yaml`` with these folders and writes it to
``OUTPUT_DIR/stepN_<name>/settings.yaml``; the user never edits it. A missing
input stops with a message that names the folder or file.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent
STEP_DIRS = {
    1: "step1_roi",
    2: "step2_bone",
    3: "step3_cells",
    4: "step4_detection_eval",
    5: "step5_classification",
    6: "step6_statistics",
}
RELEASED_CLASSIFIER = PIPELINE_DIR / "step5_classification" / "model" / "classifier_parameters.yaml"
BONESEG_IMAGE = "docker.io/glkoons/osteovision-boneseg:v4.1.1"


class MissingInput(SystemExit):
    """Raised (as a clean stop in a notebook) when an input is missing."""


def step_dir(output_dir, step: int) -> Path:
    return Path(output_dir) / STEP_DIRS[step]


def need(path, what: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise MissingInput(f"Missing {what}: {path}\n"
                           "Check the folder layout in the first cell's description, "
                           "or run the earlier steps first.")
    return path


def roi_mask_dir(output_dir) -> Path:
    return step_dir(output_dir, 1) / "roi_masks"


def tissue_mask_dir(data_dir, output_dir) -> Path:
    pre = Path(data_dir) / "precomputed_public" / "tissue_masks"
    return pre if pre.is_dir() else step_dir(output_dir, 2)


def hovernet_dir(data_dir, output_dir) -> Path:
    pre = Path(data_dir) / "precomputed_public" / "hovernet_json"
    return pre if pre.is_dir() else step_dir(output_dir, 3) / "hovernet"


def donor_csv(data_dir):
    p = Path(data_dir) / "donor_metadata.csv"
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as fh:
        rows = sum(1 for line in fh if line.strip())
    return p if rows > 1 else None   # the shipped template holds only a header


def classifier_path(output_dir) -> Path:
    own = step_dir(output_dir, 5) / "classifier_model.pkl"
    return own if own.is_file() else RELEASED_CLASSIFIER


def training_split(data_dir, output_dir):
    """The slide-level train/validation/test split for Step 5 training: the
    donor-level split that Step 4 writes when ``donor_metadata.csv`` is in the
    input folder, or None."""
    own = step_dir(output_dir, 4) / "qc1_slide_splits.csv"
    return own if own.is_file() else None


def _common_root(*paths) -> Path:
    return Path(os.path.commonpath([str(Path(p).resolve()) for p in paths]))


def _rel(path, root) -> list:
    return list(Path(os.path.relpath(Path(path).resolve(), root)).parts)


def _template(step: int) -> dict:
    return yaml.safe_load((PIPELINE_DIR / STEP_DIRS[step] / "config_template.yaml").read_text(encoding="utf-8"))


def settings(step: int, data_dir, output_dir) -> dict:
    """The filled-in settings of one step (not written)."""
    data, out = Path(data_dir), Path(output_dir)
    cfg = _template(step)
    images, ann = need(data / "images", "image folder"), need(data / "annotations", "annotation folder")
    common = {"excluded_slides": None, "slide_id_mapping_csv": None}
    if step == 1:
        cfg.update(xml_root=str(ann), mask_root=str(roi_mask_dir(out)), wsi_root=str(images),
                   output_dir=str(step_dir(out, 1)))
    elif step == 2:
        cfg.update(wsi_root=str(images), roi_mask_dir=str(need(roi_mask_dir(out), "Step 1 ROI masks")),
                   output_dir=str(step_dir(out, 2)), docker_image=BONESEG_IMAGE)
    elif step == 3:
        cfg.update(xml_root=str(ann), bone_root=str(need(tissue_mask_dir(data, out), "tissue masks (Step 2)")),
                   roi_alignment_csv=str(need(step_dir(out, 1) / "roi_alignment.csv", "Step 1 roi_alignment.csv")),
                   output_dir=str(step_dir(out, 3)), hovernet_json_root=str(hovernet_dir(data, out)))
    elif step in (4, 5):
        tm = need(tissue_mask_dir(data, out), "tissue masks (Step 2)")
        hv = need(hovernet_dir(data, out), "HoVer-Net detections (Step 3)")
        rm = need(roi_mask_dir(out), "Step 1 ROI masks")
        root = _common_root(tm, hv, rm)
        cfg.update(xml_root=str(ann), wsi_root=str(images), masks_root=str(root),
                   bone_mask_subdir=_rel(tm, root), roi_mask_subdir=_rel(rm, root), **common)
        if step == 4:
            cfg.update(hovernet_subdir=_rel(hv, root), output_dir=str(step_dir(out, 4)),
                       donor_id_csv=str(donor_csv(data)) if donor_csv(data) else None)
        else:
            splits = training_split(data, out)
            cfg.update(hovernet_root=str(hv), hovernet_suffix=".json", output_dir=str(step_dir(out, 5)),
                       predict_output_dir=str(step_dir(out, 5) / "predictions"),
                       splits_csv=str(splits) if splits else None,
                       model_path=str(classifier_path(out)),
                       use_morphology=True, use_intensity=True)
    elif step == 6:
        s6 = step_dir(out, 6)
        cfg.update(input_csv=str(s6 / "cell_counts_compiled.csv"),
                   step6_counts_csv=str(s6 / "cell_counts_compiled.csv"),
                   step4_eval_csv=str(step_dir(out, 4) / "hovernet_eval_ALL.csv"),
                   step5_nuclei_csv=str(s6 / "step5_nuclei_with_predictions.csv"),
                   step5_predictions_csv=str(step_dir(out, 5) / "predictions" / "predicted_cell_counts.csv"),
                   timing_csv=None, output_dir=str(s6),
                   cell_type_cols=["Osteocytes", "Osteoblasts"], **common)
    return cfg


def write_settings(step: int, data_dir, output_dir) -> Path:
    """Write OUTPUT_DIR/stepN_<name>/settings.yaml and return its path."""
    cfg = settings(step, data_dir, output_dir)
    d = step_dir(output_dir, step)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "settings.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path
