#!/usr/bin/env python3
"""Run the GPU-free path on the OsteoVision dataset: Step 1, then Steps 4 and 5.

The Radboud Data Repository collection holds the slides, the expert
annotations and the outputs of the two GPU steps (``precomputed_public/``:
Step 2 tissue masks and Step 3 HoVer-Net detections). This command runs, on a
CPU only:

1. Step 1: one ROI mask per slide (``tools/make_roi_mask.py``), about one
   minute per slide. The collection does not include ROI masks.
2. Step 4: detection evaluation (the ``step4_evaluation.ipynb`` notebook,
   executed unchanged with a generated config).
3. Step 5: the released classifier (``classifier_parameters.yaml``) applied
   to every detection, with the published inference settings
   (the default inference settings: the inference zone and the
   5th-percentile hematoxylin filter).

Expected layout (the collection as downloaded, unchanged)::

    <collection>/images/<SLIDE>/<SLIDE>.mrxs   (+ the <SLIDE>/ companion folder)
    <collection>/annotations/<SLIDE>.xml
    <collection>/precomputed_public/tissue_masks/<SLIDE>_bone.tif
    <collection>/precomputed_public/hovernet_json/<SLIDE>.json
    <collection>/precomputed_public/classifier_parameters.yaml

Outputs, all under ``--output``::

    step1_roi/roi_masks/<SLIDE>_roi_mask.tif
    step4_detection_eval/   hovernet_eval*.csv, settings.yaml, the executed notebook
    step5_classification/   settings.yaml, predictions/predicted_cell_counts.csv,
                            predictions/predicted_nuclei.csv

The same folders as the notebooks use, so the notebooks can continue from
here with ``DATA_DIR`` set to the collection and ``OUTPUT_DIR`` to ``--output``.

Usage, in the analysis container, from the folder that holds the collection::

    docker run --rm -v "$PWD:/work" -e PYTHONNOUSERSITE=1 \\
        docker.io/glkoons/osteovision-analysis:v1.5.1 \\
        python3 /app/scripts/run_cpu_path.py \\
            --collection /work/<collection folder> --output /work/output \\
            --slides BONE_0001 BONE_0010

Leave out ``--slides`` to run all slides (about seven hours for 310 slides on
one CPU, most of it Step 1 at about 80 seconds per slide). Slides whose ROI mask already exists are not
redone, so an interrupted run can be restarted with the same command.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

# The released inference settings (README "Shipped classifier parameters";
# pipeline/step5_classification/config_production_intensity_option_b.yaml).
STEP5_INFERENCE = {
    "use_morphology": True,
    "use_intensity": True,
    "asymmetric_band": True,
    "min_h_mean_percentile": 5.0,
    "min_h_mean": None,
    "lacuna_inst_size_max": None,
}


def find_pipeline_dir() -> Path:
    """The step folders: <repo>/pipeline in a clone, /app in the container."""
    for cand in (HERE.parent / "pipeline", HERE.parent):
        if (cand / "step4_detection_eval").is_dir() and (cand / "step5_classification").is_dir():
            return cand
    raise SystemExit("Cannot find the pipeline step folders next to this script.")


def rel_parts(path: Path, root: Path) -> list:
    return list(Path(os.path.relpath(path, root)).parts)


def discover_slides(collection: Path) -> list:
    pre = collection / "precomputed_public"
    slides = []
    for js in sorted((pre / "hovernet_json").glob("*.json")):
        sid = js.stem
        if (collection / "images" / sid / f"{sid}.mrxs").is_file():
            slides.append(sid)
    return slides


def check_inputs(collection: Path, slides: list) -> None:
    pre = collection / "precomputed_public"
    missing = []
    for sid in slides:
        for p in (collection / "images" / sid / f"{sid}.mrxs",
                  collection / "annotations" / f"{sid}.xml",
                  pre / "tissue_masks" / f"{sid}_bone.tif",
                  pre / "hovernet_json" / f"{sid}.json"):
            if not p.is_file():
                missing.append(str(p))
    if not (pre / "classifier_parameters.yaml").is_file():
        missing.append(str(pre / "classifier_parameters.yaml"))
    if missing:
        raise SystemExit("Missing input file(s):\n  " + "\n  ".join(missing[:20])
                         + ("\n  ..." if len(missing) > 20 else ""))


def run_step1(collection: Path, out: Path, slides: list) -> None:
    roi_dir = out / "step1_roi" / "roi_masks"
    roi_dir.mkdir(parents=True, exist_ok=True)
    script = HERE / "make_roi_mask.py"
    for i, sid in enumerate(slides, 1):
        target = roi_dir / f"{sid}_roi_mask.tif"
        if target.is_file() and target.stat().st_size > 0:
            print(f"[step1] {i}/{len(slides)} {sid}: ROI mask exists, kept")
            continue
        t0 = time.time()
        rc = subprocess.call([sys.executable, str(script),
                              "--slide", str(collection / "images" / sid / f"{sid}.mrxs"),
                              "--annotation", str(collection / "annotations" / f"{sid}.xml"),
                              "--output", str(target)])
        if rc != 0:
            raise SystemExit(f"[step1] {sid}: make_roi_mask.py failed (exit {rc})")
        print(f"[step1] {i}/{len(slides)} {sid}: done in {time.time() - t0:.0f} s")


def step4_config(pipe: Path, collection: Path, out: Path) -> dict:
    cfg = yaml.safe_load((pipe / "step4_detection_eval" / "config_template.yaml").read_text())
    pre = collection / "precomputed_public"
    root = Path(os.path.commonpath([str(collection), str(out)]))
    cfg.update({
        "xml_root": str(collection / "annotations"),
        "wsi_root": str(collection / "images"),
        "masks_root": str(root),
        "bone_mask_subdir": rel_parts(pre / "tissue_masks", root),
        "hovernet_subdir": rel_parts(pre / "hovernet_json", root),
        "roi_mask_subdir": rel_parts(out / "step1_roi" / "roi_masks", root),
        "output_dir": str(out / "step4_detection_eval"),
        # The collection has no donor table; the split it feeds is only
        # needed for training, not for applying the released classifier.
        "donor_id_csv": None,
        # The collection holds exactly the 310 analysed slides.
        "excluded_slides": None,
    })
    return cfg


def step5_config(pipe: Path, collection: Path, out: Path) -> dict:
    cfg = yaml.safe_load((pipe / "step5_classification" / "config_template.yaml").read_text())
    pre = collection / "precomputed_public"
    root = Path(os.path.commonpath([str(collection), str(out)]))
    cfg.update({
        "hovernet_root": str(pre / "hovernet_json"),
        "hovernet_suffix": ".json",
        "xml_root": str(collection / "annotations"),
        "wsi_root": str(collection / "images"),
        "masks_root": str(root),
        "bone_mask_subdir": rel_parts(pre / "tissue_masks", root),
        "roi_mask_subdir": rel_parts(out / "step1_roi" / "roi_masks", root),
        "output_dir": str(out / "step5_classification"),
        "predict_output_dir": str(out / "step5_classification" / "predictions"),
        "model_path": str(pre / "classifier_parameters.yaml"),
        "splits_csv": None,
        "excluded_slides": None,
        "slide_id_mapping_csv": None,
    })
    cfg.update(STEP5_INFERENCE)
    return cfg


def run_step4(pipe: Path, cfg_path: Path, out: Path) -> None:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    step_dir = pipe / "step4_detection_eval"
    nb = nbformat.read(str(step_dir / "step4_evaluation.ipynb"), as_version=4)
    # The notebook writes its settings from DATA_DIR and OUTPUT_DIR; here the
    # settings file made above is used instead, so the run is pinned exactly.
    needle = "config_path = notebook_paths.write_settings(4, DATA_DIR, OUTPUT_DIR)"
    hits = 0
    for cell in nb.cells:
        if cell.cell_type == "code" and needle in cell.source:
            cell.source = cell.source.replace(needle, f"config_path = {str(cfg_path)!r}")
            hits += 1
    if hits != 1:
        raise SystemExit("Step 4 notebook: could not find the config_path line to set.")
    (out / "step4_detection_eval").mkdir(parents=True, exist_ok=True)
    executed = out / "step4_detection_eval" / "step4_evaluation_executed.ipynb"
    print(f"[step4] running {step_dir / 'step4_evaluation.ipynb'}")
    try:
        ExecutePreprocessor(timeout=-1, kernel_name="python3").preprocess(
            nb, {"metadata": {"path": str(step_dir)}})
    finally:
        nbformat.write(nb, str(executed))
    print(f"[step4] done; executed notebook: {executed}")


def run_step5(pipe: Path, cfg: dict) -> None:
    sys.path.insert(0, str(pipe / "step5_classification"))
    import step5_utils

    print(f"[step5] applying {cfg['model_path']}")
    df = step5_utils.predict_full_dataset(cfg)
    print(f"[step5] done; {len(df)} slide(s) in {cfg['predict_output_dir']}/predicted_cell_counts.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--collection", required=True, type=Path,
                    help="the downloaded collection folder (holds images/, annotations/, precomputed_public/)")
    ap.add_argument("--output", required=True, type=Path, help="where all outputs are written")
    ap.add_argument("--slides", nargs="+", help="public slide IDs to run (default: all)")
    ap.add_argument("--steps", nargs="+", type=int, choices=(1, 4, 5), default=[1, 4, 5],
                    help="steps to run (default: 1 4 5)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    collection = args.collection.resolve()
    out = args.output.resolve()
    pipe = find_pipeline_dir()
    slides = args.slides or discover_slides(collection)
    if not slides:
        raise SystemExit(f"No slides found under {collection}")
    check_inputs(collection, slides)
    print(f"{len(slides)} slide(s); pipeline code: {pipe}; output: {out}")

    cfg4, cfg5 = step4_config(pipe, collection, out), step5_config(pipe, collection, out)
    p4 = out / "step4_detection_eval" / "settings.yaml"
    p5 = out / "step5_classification" / "settings.yaml"
    p4.parent.mkdir(parents=True, exist_ok=True)
    p5.parent.mkdir(parents=True, exist_ok=True)
    p4.write_text(yaml.safe_dump(cfg4, sort_keys=False))
    p5.write_text(yaml.safe_dump(cfg5, sort_keys=False))

    if 1 in args.steps:
        run_step1(collection, out, slides)
    if 4 in args.steps or 5 in args.steps:
        have = [s for s in slides if (out / "step1_roi" / "roi_masks" / f"{s}_roi_mask.tif").is_file()]
        if not have:
            raise SystemExit("No ROI masks in the output folder: run Step 1 first (--steps 1).")
        # Steps 4 and 5 run on every slide that has a ROI mask, and skip the
        # rest with a warning; so with --slides they cover just those slides.
    if 4 in args.steps:
        run_step4(pipe, p4, out)
    if 5 in args.steps:
        run_step5(pipe, cfg5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
