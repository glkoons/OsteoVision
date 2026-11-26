#!/usr/bin/env python3
"""Dry run of the slide exclusion list at every step 4 to 6 enumeration point.

Enumerates the slides each consumer would use, with the exclusion list
applied exactly as the consumer applies it, and logs how many slides were
found, excluded and used. Nothing is computed and nothing is written except
the optional log file. Used to check an exclusion list against the input
before a rerun.

Enumeration points
------------------
Raw folder listings (every listed slide must be found):
  * step 4 ``step4_utils.discover_slides`` (annotation XMLs, from the step 4
    config); also reports how many of the kept slides have all input files;
  * step 5 ``step5_utils.discover_hovernet_jsons`` (HoVer-Net JSONs, from
    the step 5 config);
  * step 6 ``compile_cell_counts.discover_annotation_xmls`` and
    ``paper/analyses/osteoclast_spatial_summary.py`` (annotation XMLs; same rule).
Tables (all or none of the listed slides may be present):
  * step 5 ``build_labeled_dataset`` (``splits_csv`` of the step 5 config);
  * every ``--table NAME=PATH`` given: the per-slide or per-nucleus CSVs
    read by step 5 and 6 code and the analysis-script consumers (labeled
    tables, compiled counts, evaluation, predictions, timing, bone area).
    Only the ``slide_id`` column is read.

The exclusion list and mapping come from ``--excluded-slides`` and
``--slide-id-mapping-csv``, or else from the step 4 config keys.

Usage (cluster, from the repository root)::

    python3 tools/check_exclusion_dry_run.py \\
        --step4-config pipeline/step4_detection_eval/config_production.yaml \\
        --step5-config pipeline/step5_classification/config_production_intensity.yaml \\
        --table labeled_with_intensity=/path/to/labeled_with_intensity.csv \\
        --table cell_counts_compiled=/path/to/cell_counts_compiled.csv \\
        --expect-used 310 --expect-excluded 2 --log dry_run.log

Exit code 0 when every enumeration point passes its rule and, for every
point that holds the full cohort, the counts equal the expectations.
No slide name is printed except the public IDs of the exclusion list.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
import slide_exclusion  # noqa: E402

log = logging.getLogger("check_exclusion_dry_run")


def _row(name: str, rule: str, n_in: int, excluded, n_used: int) -> dict:
    """Return one result row of the dry run."""
    return {"point": name, "rule": rule, "slides_in": n_in,
            "excluded": " ".join(excluded) or "-", "n_excluded": len(excluded),
            "slides_used": n_used}


def check_step4(cfg_path: Path, overrides: dict) -> list[dict]:
    """Enumerate step 4 slides through the real ``discover_slides``.

    Args:
        cfg_path: step 4 config.
        overrides: exclusion keys to impose on the config (may be empty).

    Returns:
        list of result rows.
    """
    sys.path.insert(0, str(REPO_ROOT / "pipeline" / "step4_detection_eval"))
    import step4_utils

    cfg = step4_utils.load_config(cfg_path)
    cfg.update(overrides)
    # discover_slides warns once per slide with a missing input, naming the
    # slide; the dry run reports counts only, so those warnings are muted.
    logging.getLogger(step4_utils.__name__).setLevel(logging.ERROR)
    slides = step4_utils.discover_slides(cfg)
    info = cfg["_exclusion_summary"]
    rows = [_row("step 4 discover_slides (annotation XMLs)", "all",
                 info["slides_in"], info["excluded"], info["slides_after_exclusion"])]
    log.info("step 4: %d of %d kept slides have every input file (ROI mask, "
             "bone mask, HoVer-Net JSON, WSI)", len(slides), info["slides_after_exclusion"])
    return rows


def check_step5(cfg_path: Path, overrides: dict) -> list[dict]:
    """Enumerate step 5 slides: the splits table and the HoVer-Net JSON listing.

    Args:
        cfg_path: step 5 config.
        overrides: exclusion keys to impose on the config (may be empty).

    Returns:
        list of result rows.
    """
    sys.path.insert(0, str(REPO_ROOT / "pipeline" / "step5_classification"))
    import step5_utils

    cfg = step5_utils.load_config(cfg_path)
    cfg.update(overrides)
    exclusion = slide_exclusion.from_config(cfg)
    rows = []
    splits = step5_utils.load_slide_splits(cfg["splits_csv"])
    _, info = slide_exclusion.filter_frame(
        exclusion, splits, "step 5 build_labeled_dataset (splits_csv)", require="all_or_none")
    rows.append(_row("step 5 build_labeled_dataset (splits_csv)", "all_or_none",
                     info["slides_in"], info["excluded"], info["slides_out"]))
    json_map, n_found, excluded = step5_utils.discover_hovernet_jsons(cfg, exclusion)
    rows.append(_row("step 5 predict_full_dataset (HoVer-Net JSONs)", "all",
                     n_found, excluded, len(json_map)))
    return rows


def check_xmls(xml_dir: Path, exclusion) -> list[dict]:
    """Enumerate annotation XMLs as compile_cell_counts and the osteoclast summary do.

    Args:
        xml_dir: annotation folder.
        exclusion: SlideExclusion or None.

    Returns:
        list of result rows.
    """
    sys.path.insert(0, str(REPO_ROOT / "pipeline" / "step6_statistics"))
    import compile_cell_counts

    kept, n_found, excluded = compile_cell_counts.discover_annotation_xmls(xml_dir, exclusion)
    return [
        _row("step 6 compile_cell_counts (annotation XMLs)", "all", n_found, excluded, len(kept)),
        _row("osteoclast_spatial_summary.py (annotation XMLs; same listing)", "all",
             n_found, excluded, len(kept)),
    ]


def check_table(name: str, path: Path, exclusion) -> dict:
    """Apply the exclusion list to the ``slide_id`` column of a table.

    Args:
        name: label for the log.
        path: CSV path.
        exclusion: SlideExclusion or None.

    Returns:
        one result row.
    """
    ids = pd.read_csv(path, usecols=["slide_id"], dtype=str)
    _, info = slide_exclusion.filter_frame(
        exclusion, ids, f"table {name}", require="all_or_none")
    return _row(f"table {name}", "all_or_none", info["slides_in"], info["excluded"],
                info["slides_out"])


def main(argv=None) -> int:
    """Run the dry run and return the exit code.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: 0 on success, 1 on any failure or count mismatch.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step4-config", type=Path, default=None)
    ap.add_argument("--step5-config", type=Path, default=None)
    ap.add_argument("--xml-dir", type=Path, default=None,
                    help="Annotation folder for the step 6 listing (default: "
                         "xml_root of the step 4 config).")
    ap.add_argument("--table", action="append", default=[], metavar="NAME=PATH",
                    help="A per-slide or per-nucleus CSV with a slide_id column; repeatable.")
    ap.add_argument("--expect-used", type=int, default=None)
    ap.add_argument("--expect-excluded", type=int, default=None)
    ap.add_argument("--log", type=Path, default=None, help="Also write the log here.")
    slide_exclusion.add_cli_arguments(ap)
    ns = ap.parse_args(argv)

    handlers = [logging.StreamHandler(sys.stdout)]
    if ns.log:
        handlers.append(logging.FileHandler(ns.log, mode="w", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)

    overrides = {}
    if ns.excluded_slides is not None:
        overrides = {"excluded_slides": ns.excluded_slides,
                     "slide_id_mapping_csv": ns.slide_id_mapping_csv}
    xml_dir = ns.xml_dir
    keys_from = overrides
    if not overrides and ns.step4_config is not None:
        import yaml
        cfg4 = yaml.safe_load(ns.step4_config.read_text(encoding="utf-8"))
        keys_from = {"excluded_slides": cfg4.get("excluded_slides"),
                     "slide_id_mapping_csv": cfg4.get("slide_id_mapping_csv")}
        xml_dir = xml_dir or Path(cfg4["xml_root"])
    elif ns.step4_config is not None and xml_dir is None:
        import yaml
        xml_dir = Path(yaml.safe_load(ns.step4_config.read_text(encoding="utf-8"))["xml_root"])
    exclusion = slide_exclusion.load_exclusion(keys_from.get("excluded_slides"),
                                               keys_from.get("slide_id_mapping_csv"))

    log.info("git commit %s", slide_exclusion.git_commit())
    if exclusion is None:
        log.error("No exclusion list configured; nothing to check.")
        return 1
    d = exclusion.describe()
    log.info("exclusion list %s (sha256 %s, %d rows): %s",
             d["excluded_slides_csv"]["path"], d["excluded_slides_csv"]["sha256"],
             d["excluded_slides_csv"]["rows"], " ".join(exclusion.public_ids))
    if d["slide_id_mapping_csv"]:
        log.info("mapping %s (sha256 %s)", d["slide_id_mapping_csv"]["path"],
                 d["slide_id_mapping_csv"]["sha256"])

    rows, failures = [], []
    checks = []
    if ns.step4_config is not None:
        checks.append(("step 4", lambda: check_step4(ns.step4_config, overrides)))
    if ns.step5_config is not None:
        checks.append(("step 5", lambda: check_step5(ns.step5_config, overrides)))
    if xml_dir is not None:
        checks.append(("step 6 XMLs", lambda: check_xmls(xml_dir, exclusion)))
    for spec in ns.table:
        name, _, path = spec.partition("=")
        checks.append((f"table {name}",
                       lambda name=name, path=path: [check_table(name, Path(path), exclusion)]))
    for label, fn in checks:
        try:
            rows.extend(fn())
        except slide_exclusion.SlideExclusionError as exc:
            failures.append(f"{label}: {exc}")
            log.error("FAIL %s: %s", label, exc)

    for r in rows:
        bad = False
        if r["n_excluded"] and ns.expect_excluded is not None and r["n_excluded"] != ns.expect_excluded:
            bad = True
        # A point that holds the full cohort must use exactly the expected count.
        if r["n_excluded"] and ns.expect_used is not None and r["slides_used"] != ns.expect_used:
            bad = True
        if r["rule"] == "all" and ns.expect_excluded is not None and r["n_excluded"] != ns.expect_excluded:
            bad = True
        r["check"] = "FAIL" if bad else "ok"
        if bad:
            failures.append(f"{r['point']}: counts differ from the expectation")

    table = pd.DataFrame(rows)
    if not table.empty:
        log.info("\n%s", table.to_string(index=False))
    if failures:
        log.error("%d failure(s)", len(failures))
        return 1
    log.info("dry run passed: %d enumeration points", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
