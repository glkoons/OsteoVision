"""Tests for pipeline/slide_exclusion.py and its wiring into steps 4 to 6.

All slide names here are synthetic: public-form IDs (``BONE_0001`` ...) and
made-up internal names (``INT_<n>``). No research identifier appears.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

PIPELINE = Path(__file__).resolve().parent
REPO = PIPELINE.parent
sys.path.insert(0, str(PIPELINE))
import slide_exclusion as se  # noqa: E402

RESEARCH_ID = re.compile(r"BONE_\d+_[FMfm]\d+")
PUBLIC = [f"BONE_{i:04d}" for i in range(1, 311)]
# Two synthetic listed slides for the tests (any public-form IDs would do).
EX_A, EX_B = "BONE_0201", "BONE_0300"


def _write_list(path: Path, ids=(EX_A, EX_B)) -> Path:
    """Write an exclusion list with the four required columns."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "reason", "decision_ref", "date_added"])
        for s in ids:
            w.writerow([s, "duplicate scan", "TEST", "2026-10-01"])
    return path


def _write_mapping(path: Path) -> Path:
    """Map every public ID to a synthetic internal name INT_<n> (CRLF, like the real file)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["old_name", "new_name", "orig_name"])
        for i, p in enumerate(PUBLIC, 1):
            w.writerow([f"INT_{i}", p, f"ORIG_{i}"])
    return path


# ---------------------------------------------------------------------------
# The shipped list and the configs
# ---------------------------------------------------------------------------

def test_shipped_list_is_empty_and_has_the_four_columns():
    """pipeline/excluded_slides.csv: the four columns and no rows (the deposit holds the 310 slides)."""
    shipped = PIPELINE / "excluded_slides.csv"
    excl = se.load_exclusion(shipped)
    assert excl.public_ids == ()
    assert excl.list_rows == 0
    text = shipped.read_text(encoding="utf-8")
    assert text.splitlines() == [",".join(se.LIST_COLUMNS)]
    assert not RESEARCH_ID.search(text)


def test_empty_list_keeps_everything_and_still_checks_the_namespace(tmp_path):
    """An empty list excludes nothing; with a mapping, a slide absent from it stops the run."""
    empty = _write_list(tmp_path / "empty.csv", ids=())
    excl = se.load_exclusion(empty)
    kept, excluded = excl.split(PUBLIC, "ctx", require="all")
    assert kept == PUBLIC and excluded == []
    out, info = se.filter_frame(excl, pd.DataFrame({"slide_id": PUBLIC}), "ctx")
    assert len(out) == len(PUBLIC) and info["excluded"] == []
    internal = [f"INT_{i}" for i in range(1, len(PUBLIC) + 1)]
    excl = se.load_exclusion(empty, _write_mapping(tmp_path / "map.csv"))
    kept, excluded = excl.split(internal, "ctx", require="all")
    assert kept == internal and excluded == []
    with pytest.raises(se.SlideExclusionError, match="not list them"):
        excl.split(internal + ["INT_999"], "ctx", require="all_or_none")


def test_every_step4_to_6_config_has_both_keys():
    """Templates default the list and leave the mapping null; production configs set both."""
    import yaml

    files = sorted(PIPELINE.glob("step[456]_*/config*.yaml"))
    assert len(files) == 7
    for f in files:
        cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert "excluded_slides" in cfg and "slide_id_mapping_csv" in cfg, f.name
        assert cfg["excluded_slides"] == "excluded_slides.csv", f.name
        if f.name == "config_template.yaml":
            assert cfg["slide_id_mapping_csv"] is None, f.name
        else:
            assert cfg["slide_id_mapping_csv"], f.name
        # The default list resolves to the shipped file.
        assert se.resolve_path(cfg["excluded_slides"]) == PIPELINE / "excluded_slides.csv" \
            or se.resolve_path(cfg["excluded_slides"]).resolve() == (PIPELINE / "excluded_slides.csv").resolve()


# ---------------------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "null", "None"])
def test_empty_key_means_no_exclusion(value):
    """An empty key excludes nothing, and the helpers pass everything through."""
    assert se.load_exclusion(value) is None
    kept, excluded = se.split_ids(None, ["A", "B"], "ctx")
    assert kept == ["A", "B"] and excluded == []


def test_list_must_hold_public_ids_only(tmp_path):
    """A non-public entry is rejected, and the message does not repeat it."""
    bad = _write_list(tmp_path / "x.csv", ids=(EX_A, "INT_7"))
    with pytest.raises(se.SlideExclusionError) as err:
        se.load_exclusion(bad)
    assert "INT_7" not in str(err.value)


def test_public_ids_all_mode_excludes_two(tmp_path):
    """Public-ID input: 310 in, 2 excluded, 308 used, order kept."""
    excl = se.load_exclusion(_write_list(tmp_path / "x.csv"))
    kept, excluded = excl.split(PUBLIC, "ctx", require="all")
    assert excluded == [EX_A, EX_B]
    assert len(kept) == 308 and kept == [p for p in PUBLIC if p not in excluded]


def test_all_mode_fails_when_a_listed_slide_is_missing(tmp_path):
    """A raw listing without one listed slide stops the run."""
    excl = se.load_exclusion(_write_list(tmp_path / "x.csv"))
    with pytest.raises(se.SlideExclusionError, match="1 of the 2 excluded slides"):
        excl.split([p for p in PUBLIC if p != EX_B], "ctx", require="all")


def test_all_or_none_accepts_already_filtered_and_rejects_partial(tmp_path):
    """A filtered table passes unchanged; a partially filtered one stops the run."""
    excl = se.load_exclusion(_write_list(tmp_path / "x.csv"))
    filtered = [p for p in PUBLIC if p not in (EX_A, EX_B)]
    kept, excluded = excl.split(filtered, "ctx", require="all_or_none")
    assert kept == filtered and excluded == []
    with pytest.raises(se.SlideExclusionError):
        excl.split([p for p in PUBLIC if p != EX_A], "ctx", require="all_or_none")


def test_internal_names_need_the_mapping(tmp_path):
    """Internal names without a mapping fail loudly; with the mapping they are excluded."""
    lst = _write_list(tmp_path / "x.csv")
    internal = [f"INT_{i}" for i in range(1, len(PUBLIC) + 1)]
    with pytest.raises(se.SlideExclusionError, match="slide_id_mapping_csv"):
        se.load_exclusion(lst).split(internal, "ctx", require="all_or_none")
    excl = se.load_exclusion(lst, _write_mapping(tmp_path / "map.csv"))
    kept, excluded = excl.split(internal, "ctx", require="all")
    assert excluded == [EX_A, EX_B]
    assert "INT_201" not in kept and "INT_300" not in kept and len(kept) == 308


def test_filter_frame_counts_and_row_order(tmp_path):
    """Per-nucleus table: rows of the excluded slides go, the rest keep their order."""
    excl = se.load_exclusion(_write_list(tmp_path / "x.csv"))
    df = pd.DataFrame({"slide_id": [p for p in PUBLIC for _ in range(2)],
                       "v": range(620)})
    out, info = se.filter_frame(excl, df, "ctx")
    assert info == {"slides_in": 310, "slides_out": 308, "rows_in": 620,
                    "rows_out": 616, "excluded": [EX_A, EX_B]}
    assert out["v"].is_monotonic_increasing


def test_provenance_sidecar_has_hashes_and_no_internal_names(tmp_path, monkeypatch):
    """The sidecar records job, commit, list hash and counts, and never an internal name."""
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("OSTEOVISION_GIT_COMMIT", "abc123")
    excl = se.load_exclusion(_write_list(tmp_path / "x.csv"), _write_mapping(tmp_path / "m.csv"))
    out = tmp_path / "result.csv"
    out.write_text("a\n1\n", encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("k: 1\n", encoding="utf-8")
    side = se.write_provenance(out, se.provenance_record(
        "test", excl, slides_in=310, slides_out=308, excluded=[EX_A, EX_B],
        config_path=cfg))
    rec = json.loads(side.read_text(encoding="utf-8"))
    assert side.name == "result.csv.provenance.json"
    assert rec["slurm_job_id"] == "123" and rec["git_commit"] == "abc123"
    assert rec["excluded_slides_csv"]["rows"] == 2
    assert len(rec["excluded_slides_csv"]["sha256"]) == 64
    assert rec["config"]["sha256"] == se.file_sha256(cfg)
    assert rec["slides_in"] == 310 and rec["slides_out"] == 308
    assert rec["output"]["sha256"] == se.file_sha256(out)
    assert "INT_" not in side.read_text(encoding="utf-8")


def test_git_commit_reads_the_repository(monkeypatch):
    """Without the override, the commit is read from .git (40 hex) or reported unknown."""
    monkeypatch.delenv("OSTEOVISION_GIT_COMMIT", raising=False)
    c = se.git_commit()
    assert c == "unknown" or re.fullmatch(r"[0-9a-f]{40}", c)


# ---------------------------------------------------------------------------
# Wiring into the steps
# ---------------------------------------------------------------------------

def test_step4_discover_slides_applies_the_list(tmp_path):
    """step4_utils.discover_slides drops listed XMLs before checking inputs."""
    pytest.importorskip("tifffile")
    sys.path.insert(0, str(PIPELINE / "step4_detection_eval"))
    import step4_utils

    xml_root = tmp_path / "xml"
    xml_root.mkdir()
    for s in ("BONE_0001", "BONE_0002", EX_A, EX_B):
        (xml_root / f"{s}.xml").write_text("<ASAP_Annotations/>", encoding="utf-8")
    cfg = {"xml_root": str(xml_root), "masks_root": str(tmp_path), "wsi_root": str(tmp_path),
           "output_dir": str(tmp_path / "out"),
           "excluded_slides": str(_write_list(tmp_path / "x.csv"))}
    step4_utils.discover_slides(cfg)
    assert cfg["_exclusion_summary"] == {"slides_in": 4, "excluded": [EX_A, EX_B],
                                         "slides_after_exclusion": 2}
    (xml_root / f"{EX_B}.xml").unlink()
    with pytest.raises(se.SlideExclusionError):
        step4_utils.discover_slides(cfg)


def test_step5_jsons_and_splits_apply_the_list(tmp_path):
    """step5_utils: the JSON listing and the splits table both drop the listed slides."""
    pytest.importorskip("sklearn")
    pytest.importorskip("tifffile")
    sys.path.insert(0, str(PIPELINE / "step5_classification"))
    import step5_utils

    hov = tmp_path / "hov"
    hov.mkdir()
    for s in ("BONE_0001", EX_A, EX_B):
        (hov / f"{s}.json").write_text("{}", encoding="utf-8")
    lst = _write_list(tmp_path / "x.csv")
    cfg = {"hovernet_root": str(hov), "hovernet_suffix": ".json"}
    json_map, n_found, excluded = step5_utils.discover_hovernet_jsons(cfg, se.load_exclusion(lst))
    assert list(json_map) == ["BONE_0001"] and n_found == 3 and len(excluded) == 2

    splits = tmp_path / "splits.csv"
    pd.DataFrame({"slide_id": ["BONE_0001", EX_A, EX_B],
                  "split": ["train", "val", "val"]}).to_csv(splits, index=False)
    cfg = {"splits_csv": str(splits), "hovernet_root": str(hov), "xml_root": str(tmp_path),
           "output_dir": str(tmp_path / "o"), "excluded_slides": str(lst)}
    with pytest.raises(RuntimeError):  # no GT XML anywhere, so nothing is matched
        step5_utils.build_labeled_dataset(cfg)
    assert cfg["_exclusion_summary"]["slides_out"] == 1
    assert cfg["_exclusion_summary"]["excluded"] == [EX_A, EX_B]


def test_step6_compile_applies_the_list_and_writes_provenance(tmp_path):
    """compile_cell_counts: 4 annotated XMLs in, 2 rows out, sidecar written."""
    pytest.importorskip("tifffile")
    sys.path.insert(0, str(PIPELINE / "step6_statistics"))
    import compile_cell_counts

    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    ids = ["BONE_0001", "BONE_0002", EX_A, EX_B]
    dot = ('<ASAP_Annotations><Annotations><Annotation Type="Dot" PartOfGroup="Osteocytes">'
           '<Coordinates><Coordinate X="1" Y="1"/></Coordinates></Annotation>'
           '</Annotations></ASAP_Annotations>')
    for s in ids:
        (xml_dir / f"{s}.xml").write_text(dot, encoding="utf-8")
    donors = tmp_path / "donors.csv"
    pd.DataFrame({"slide_id": ids, "donor_id": [1, 1, 2, 2], "sex": "F", "age": 50,
                  "block_id": 1, "section_id": [1, 2, 3, 4]}).to_csv(donors, index=False)
    area = tmp_path / "bone_area.csv"
    pd.DataFrame({"slide_id": ids, "bone_area_mm2": 1.0}).to_csv(area, index=False)
    out = tmp_path / "counts.csv"
    n = compile_cell_counts.compile_cell_counts(
        xml_dir, donors, out, bone_area_csv=area,
        exclusion=se.load_exclusion(_write_list(tmp_path / "x.csv")))
    assert n == 2
    assert set(pd.read_csv(out)["slide_id"]) == {"BONE_0001", "BONE_0002"}
    rec = json.loads((tmp_path / "counts.csv.provenance.json").read_text(encoding="utf-8"))
    assert rec["slides_in"] == 4 and rec["slides_out"] == 2


def test_step6_comparison_filters_every_input(tmp_path):
    """step6_utils.run_comparison drops the listed slides from each input table."""
    sys.path.insert(0, str(PIPELINE / "step6_statistics"))
    import step6_utils

    ids = ["BONE_0001", "BONE_0002", EX_A, EX_B]
    band = {f"band{b}_{k}": v for b in (20, 40) for k, v in
            (("tp", 50), ("fp", 10), ("fn", 20), ("precision", 0.8),
             ("recall", 0.7), ("f1", 0.75))}
    eval_csv = tmp_path / "eval.csv"
    pd.DataFrame([{"slide_id": s, "qc1_exclude": False, "n_pred_total": 100 * (i + 1),
                   "n_gt_total": 50, **band} for i, s in enumerate(ids)]).to_csv(
        eval_csv, index=False)
    nuclei_csv = tmp_path / "nuclei.csv"
    pd.DataFrame({"slide_id": [s for s in ids for _ in range(4)],
                  "gt_label": ["osteocyte", "osteoblast"] * 8,
                  "predicted_label": ["osteocyte", "osteoblast"] * 8,
                  "hovernet_type": 1, "bone_surface_dist_um": 5.0}).to_csv(nuclei_csv, index=False)
    counts_csv = tmp_path / "counts.csv"
    pd.DataFrame({"slide_id": ids, "donor_id": [1, 1, 2, 2], "sex": ["F", "F", "M", "M"],
                  "age": 50, "block_id": 1, "bone_area_mm2": 1.0, "Osteocytes": 5,
                  "Osteoblasts": 5}).to_csv(counts_csv, index=False)
    timing_csv = tmp_path / "timing.csv"
    pd.DataFrame({"slide_id": ids + ["BONE_0001"], "gpu": "GPU", "infer_sec": 60,
                  "n_nuclei": 1000, "status": "OK"}).to_csv(timing_csv, index=False)
    out = tmp_path / "out"
    cfg = {"step4_eval_csv": str(eval_csv), "step5_nuclei_csv": str(nuclei_csv),
           "step6_counts_csv": str(counts_csv), "timing_csv": str(timing_csv),
           "output_dir": str(out), "bands_um": [20.0, 40.0],
           "excluded_slides": str(_write_list(tmp_path / "x.csv"))}
    res = step6_utils.run_comparison(cfg)
    assert set(res["density_comparison"]["slide_id"]) == {"BONE_0001", "BONE_0002"}
    # Timing counts runs, not slides: 5 runs in, 3 kept (two of one slide).
    assert int(res["timing_summary"]["n_slides"].sum()) == 3
    rec = json.loads((out / "density_comparison.csv.provenance.json").read_text())
    assert rec["per_input"]["timing_csv"]["rows_in"] == 5
    assert rec["per_input"]["timing_csv"]["rows_out"] == 3
    assert rec["slides_in"] == 4 and rec["slides_out"] == 2


def test_loo_cv_with_list_equals_prefiltered_input(tmp_path):
    """paper/analyses/step6_loo_cv.py: --excluded-slides on the full table equals running on a filtered table."""
    pytest.importorskip("sklearn")
    import numpy as np
    sys.path.insert(0, str((REPO / "paper/analyses/step6_loo_cv.py").parent))
    sys.path.insert(0, str((REPO / "tools/check_exclusion_dry_run.py").parent))
    import step6_loo_cv

    rng = np.random.default_rng(1)
    slides = [f"BONE_{i:04d}" for i in (1, 2, 3, 4, 5, 6, 201, 300)]
    donor = {s: str(k % 3 + 1) for k, s in enumerate(slides)}
    rows = []
    for s in slides:
        for _ in range(30):
            b = rng.normal()
            rows.append({"slide_id": s, "donor_id": donor[s],
                         "gt_label": "osteoblast" if b > 0 else "osteocyte",
                         "bone_surface_dist_um": b + rng.normal(scale=0.5),
                         "area_px2": rng.normal(), "circularity": rng.normal(),
                         "bbox_eccentricity": rng.normal()})
    full = pd.DataFrame(rows)
    full_csv, pre_csv = tmp_path / "full.csv", tmp_path / "pre.csv"
    full.to_csv(full_csv, index=False)
    full[~full["slide_id"].isin([EX_A, EX_B])].to_csv(pre_csv, index=False)
    lst = _write_list(tmp_path / "x.csv")
    common = ["--standardize", "--n-perm", "3", "--save-predictions"]
    step6_loo_cv.main(["--labeled-csv", str(full_csv), "--excluded-slides", str(lst),
                       "--output-dir", str(tmp_path / "a")] + common)
    step6_loo_cv.main(["--labeled-csv", str(pre_csv), "--output-dir", str(tmp_path / "b")] + common)
    for name in ("loo_cv_summary.csv", "loo_cv_per_fold.csv", "permutation_auc.csv",
                 "loo_cv_predictions.csv"):
        a = pd.read_csv(tmp_path / "a" / name)
        b = pd.read_csv(tmp_path / "b" / name)
        pd.testing.assert_frame_equal(a, b)
    rec = json.loads((tmp_path / "a" / "loo_cv_summary.csv.provenance.json").read_text())
    assert rec["slides_in"] == 8 and rec["slides_out"] == 6


def test_dry_run_script_reports_used_and_excluded(tmp_path):
    """tools/check_exclusion_dry_run.py: tables and XML listing, 308 used and 2 excluded."""
    pytest.importorskip("tifffile")
    sys.path.insert(0, str((REPO / "paper/analyses/step6_loo_cv.py").parent))
    sys.path.insert(0, str((REPO / "tools/check_exclusion_dry_run.py").parent))
    import check_exclusion_dry_run as dry

    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    for p in PUBLIC:
        (xml_dir / f"{p}.xml").write_text("<x/>", encoding="utf-8")
    table = tmp_path / "t.csv"
    pd.DataFrame({"slide_id": PUBLIC, "v": 1}).to_csv(table, index=False)
    lst = _write_list(tmp_path / "x.csv")
    rc = dry.main(["--excluded-slides", str(lst), "--xml-dir", str(xml_dir),
                   "--table", f"t={table}", "--expect-used", "308",
                   "--expect-excluded", "2", "--log", str(tmp_path / "dry.log")])
    assert rc == 0
    log = (tmp_path / "dry.log").read_text(encoding="utf-8")
    assert "dry run passed: 3 enumeration points" in log
    (xml_dir / f"{EX_A}.xml").unlink()
    assert dry.main(["--excluded-slides", str(lst), "--xml-dir", str(xml_dir)]) == 1


def test_step6_gee_set_a_filters_input(tmp_path):
    """step6_gee.run_analysis drops the listed slides before fitting."""
    pytest.importorskip("statsmodels")
    sys.path.insert(0, str(PIPELINE / "step6_statistics"))
    import step6_gee

    ids = [f"BONE_{i:04d}" for i in range(1, 21)] + [EX_B]
    ids[11] = EX_A  # the listed slides sit at positions 11 and 20
    df = pd.DataFrame({"slide_id": ids, "donor_id": [i % 6 + 1 for i in range(21)],
                       "sex": ["F" if i % 2 else "M" for i in range(21)],
                       "age": [50 + i % 6 for i in range(21)], "block_id": 1,
                       "bone_area_mm2": 2.0, "Osteocytes": [10 + i for i in range(21)],
                       "Osteoblasts": [5 + i % 4 for i in range(21)]})
    ids_list = _write_list(tmp_path / "x.csv", ids=(EX_A, EX_B))
    csv_path = tmp_path / "counts.csv"
    df.to_csv(csv_path, index=False)
    out = tmp_path / "out"
    step6_gee.run_analysis({"input_csv": str(csv_path), "output_dir": str(out),
                            "cell_type_cols": ["Osteocytes", "Osteoblasts"],
                            "excluded_slides": str(ids_list)})
    rec = json.loads((out / "effect_sizes.csv.provenance.json").read_text())
    assert rec["slides_in"] == 21 and rec["slides_out"] == 19


def test_train_with_features_runs_after_import_fix(tmp_path):
    """paper/analyses/step6_train_with_features.py imports and runs, with the list applied."""
    pytest.importorskip("sklearn")
    pytest.importorskip("tifffile")
    import numpy as np
    sys.path.insert(0, str((REPO / "paper/analyses/step6_loo_cv.py").parent))
    sys.path.insert(0, str((REPO / "tools/check_exclusion_dry_run.py").parent))
    import step6_train_with_features as twf

    rng = np.random.default_rng(2)
    rows = []
    for k, s in enumerate(["BONE_0001", "BONE_0002", "BONE_0003", EX_A, EX_B]):
        split = ["train", "train", "test", "val", "val"][k]
        for _ in range(40):
            b = rng.normal()
            rows.append({"slide_id": s, "split": split,
                         "gt_label": "osteoblast" if b > 0 else "osteocyte",
                         "bone_surface_dist_um": b, "area_px2": rng.normal(),
                         "circularity": rng.normal(), "bbox_eccentricity": rng.normal()})
    csv_path = tmp_path / "labeled.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    out = tmp_path / "out"
    twf.main(["--labeled-csv", str(csv_path), "--output-dir", str(out),
              "--features", "bone_surface_dist_um,area_px2,circularity,bbox_eccentricity",
              "--excluded-slides", str(_write_list(tmp_path / "x.csv"))])
    assert (out / "classifier_coefficients.csv").exists()
    rec = json.loads((out / "classifier_coefficients.csv.provenance.json").read_text())
    assert rec["slides_in"] == 5 and rec["slides_out"] == 3


def test_osteoclast_summary_runs_after_import_fix(tmp_path):
    """paper/analyses/osteoclast_spatial_summary.py imports its helpers and applies the list."""
    pytest.importorskip("sklearn")
    pytest.importorskip("tifffile")
    sys.path.insert(0, str((REPO / "paper/analyses/step6_loo_cv.py").parent))
    sys.path.insert(0, str((REPO / "tools/check_exclusion_dry_run.py").parent))
    import osteoclast_spatial_summary as ocs

    xml_root = tmp_path / "xml"
    xml_root.mkdir()
    ann = ('<ASAP_Annotations><Annotations><Annotation PartOfGroup="Osteoclasts">'
           '<Coordinates><Coordinate X="1" Y="1"/><Coordinate X="3" Y="3"/>'
           '</Coordinates></Annotation></Annotations></ASAP_Annotations>')
    ids = ["BONE_0001", "BONE_0002", EX_A, EX_B]
    for s in ids:
        (xml_root / f"{s}.xml").write_text(ann, encoding="utf-8")
    donors = tmp_path / "donors.csv"
    pd.DataFrame({"slide_id": ids, "donor_id": ["1", "2", "3", "3"]}).to_csv(donors, index=False)
    out = tmp_path / "out"
    ocs.main(["--xml-root", str(xml_root), "--masks-root", str(tmp_path),
              "--wsi-root", str(tmp_path), "--output-dir", str(out),
              "--donor-csv", str(donors),
              "--excluded-slides", str(_write_list(tmp_path / "x.csv"))])
    res = pd.read_csv(out / "osteoclast_spatial_summary.csv", dtype=str)
    assert list(res["slide_id"]) == ["BONE_0001", "BONE_0002"]
    assert list(res["donor_id"]) == ["1", "2"]
    rec = json.loads((out / "osteoclast_spatial_summary.csv.provenance.json").read_text())
    assert rec["slides_in"] == 4 and rec["slides_out"] == 2
