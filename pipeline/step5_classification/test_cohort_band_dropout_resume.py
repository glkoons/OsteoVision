"""Regression for ``paper/analyses/cohort_band_dropout_diag.py`` resume logic.

Job 803695 (2026-04-25) processed about 33 slides, hit the SLURM 4 h
TIMEOUT, and lost every row because the CSV was only written at the
end of ``main()``. Commit ``a331f4c`` switched the script to incremental
``flush``-per-row append + skip-if-done resumption. This test locks
the resume contract:

1. Slides whose ``slide_id`` already appears in the output CSV with no
   error are skipped (``done_ok``).
2. Slides whose ``slide_id`` already appears with ``error: missing: ...``
   are skipped too (``done_missing``) — the data was missing on the
   prior run, no point re-checking the same paths this run.
3. New slide_ids are processed; if their data files are absent the
   missing row is appended.
4. The header row appears exactly once.

We stub out :func:`cohort_band_dropout_diag.diagnose_slide` because
exercising the real path needs a WSI + Hover-Net JSON + bone mask;
this test isolates the resume bookkeeping.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = (REPO_ROOT / "paper/analyses/cohort_band_dropout_diag.py").parent
sys.path.insert(0, str(SCRIPTS_DIR))
import cohort_band_dropout_diag as cb  # noqa: E402


def _write_manifest(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["slide_id", "donor_id"])
        w.writeheader()
        for sid, did in rows:
            w.writerow({"slide_id": sid, "donor_id": did})


def _write_partial_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cb.CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_resume_skips_done_and_missing_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run-state CSV with one ``done_ok`` row and one ``done_missing``
    row carries forward unchanged; only the new (third) slide is
    processed in the rerun."""
    out_csv = tmp_path / "out" / "per_slide_dropouts.csv"
    _write_partial_csv(out_csv, [
        {"slide_id": "BONE_A", "donor_id": "D1",
         "n_total": 100, "n_in_bone_gt40": 5,
         "n_recovered_gt_match": 2, "gt_oc_total": 10,
         "error": ""},
        {"slide_id": "BONE_B", "donor_id": "D2",
         "error": "missing: /no/such.json"},
    ])

    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [
        ("BONE_A", "D1"), ("BONE_B", "D2"), ("BONE_C", "D3"),
    ])

    # Empty roots — every BONE_C path probe will fail and the script
    # records ``error: missing: ...`` for it. BONE_A / BONE_B should be
    # skipped before any path probe runs.
    json_root = tmp_path / "jsons"
    mask_root = tmp_path / "masks"
    wsi_root = tmp_path / "wsi"
    json_root.mkdir()
    mask_root.mkdir()
    wsi_root.mkdir()

    diagnose_calls: list[str] = []

    def fake_diagnose_slide(slide_id, donor_id, *args, **kwargs):
        diagnose_calls.append(slide_id)
        return {"slide_id": slide_id, "donor_id": donor_id,
                "n_total": 1, "error": ""}

    monkeypatch.setattr(cb, "diagnose_slide", fake_diagnose_slide)
    monkeypatch.setattr(sys, "argv", [
        "cohort_band_dropout_diag.py",
        "--manifest", str(manifest),
        "--json-root", str(json_root),
        "--mask-root", str(mask_root),
        "--wsi-root", str(wsi_root),
        "--out", str(out_csv),
    ])

    rc = cb.main()
    assert rc == 0

    with out_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    by_id = {r["slide_id"]: r for r in rows}
    assert set(by_id) == {"BONE_A", "BONE_B", "BONE_C"}

    # BONE_A: untouched done_ok row.
    assert by_id["BONE_A"]["error"] == ""
    assert by_id["BONE_A"]["n_total"] == "100"
    # BONE_B: untouched done_missing row.
    assert by_id["BONE_B"]["error"].startswith("missing:")
    # BONE_C: new this run; data missing → recorded as missing.
    assert by_id["BONE_C"]["error"].startswith("missing:")

    # diagnose_slide must NOT have been called for any slide: BONE_A/B
    # were skipped by resume bookkeeping, BONE_C was filtered out by
    # the path-existence pre-check before diagnose_slide.
    assert diagnose_calls == []

    # The header row should appear exactly once at the top of the CSV.
    text_lines = out_csv.read_text(encoding="utf-8").splitlines()
    header_count = sum(1 for line in text_lines
                       if line.startswith("slide_id,donor_id"))
    assert header_count == 1


def test_resume_appends_diagnose_result_for_new_slide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a new slide's data files exist, ``diagnose_slide`` is
    called and its returned row is appended to the CSV. The done_ok
    row from the previous run is preserved."""
    out_csv = tmp_path / "out" / "per_slide_dropouts.csv"
    _write_partial_csv(out_csv, [
        {"slide_id": "BONE_A", "donor_id": "D1",
         "n_total": 100, "error": ""},
    ])

    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("BONE_A", "D1"), ("BONE_C", "D3")])

    json_root = tmp_path / "jsons"
    mask_root = tmp_path / "masks"
    wsi_root = tmp_path / "wsi"
    # Create the BONE_C input files so the path-existence pre-check
    # passes and diagnose_slide is invoked.
    (json_root / "BONE_C" / "json").mkdir(parents=True)
    (json_root / "BONE_C" / "json" / "BONE_C.json").write_text("{}")
    mask_root.mkdir()
    (mask_root / "BONE_C_bone.tif").write_text("")
    (wsi_root / "BONE_C").mkdir(parents=True)
    (wsi_root / "BONE_C" / "BONE_C.mrxs").write_text("")

    diagnose_calls: list[str] = []

    def fake_diagnose_slide(slide_id, donor_id, *args, **kwargs):
        diagnose_calls.append(slide_id)
        return {"slide_id": slide_id, "donor_id": donor_id,
                "n_total": 42, "n_in_bone_gt40": 7,
                "n_recovered_gt_match": 3, "gt_oc_total": 9,
                "error": ""}

    monkeypatch.setattr(cb, "diagnose_slide", fake_diagnose_slide)
    monkeypatch.setattr(sys, "argv", [
        "cohort_band_dropout_diag.py",
        "--manifest", str(manifest),
        "--json-root", str(json_root),
        "--mask-root", str(mask_root),
        "--wsi-root", str(wsi_root),
        "--out", str(out_csv),
    ])

    rc = cb.main()
    assert rc == 0

    with out_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert diagnose_calls == ["BONE_C"]
    by_id = {r["slide_id"]: r for r in rows}
    assert by_id["BONE_A"]["n_total"] == "100"
    assert by_id["BONE_C"]["n_total"] == "42"
    assert by_id["BONE_C"]["error"] == ""


def test_first_run_writes_header_and_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the output CSV does not yet exist, the script creates it
    with a single header row and writes one row per processed slide."""
    out_csv = tmp_path / "out" / "per_slide_dropouts.csv"
    assert not out_csv.exists()

    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("BONE_X", "D1")])

    monkeypatch.setattr(cb, "diagnose_slide",
                        lambda sid, did, *a, **k: {"slide_id": sid,
                                                   "donor_id": did,
                                                   "n_total": 5,
                                                   "error": ""})

    json_root = tmp_path / "jsons"
    mask_root = tmp_path / "masks"
    wsi_root = tmp_path / "wsi"
    (json_root / "BONE_X" / "json").mkdir(parents=True)
    (json_root / "BONE_X" / "json" / "BONE_X.json").write_text("{}")
    mask_root.mkdir()
    (mask_root / "BONE_X_bone.tif").write_text("")
    (wsi_root / "BONE_X").mkdir(parents=True)
    (wsi_root / "BONE_X" / "BONE_X.mrxs").write_text("")

    monkeypatch.setattr(sys, "argv", [
        "cohort_band_dropout_diag.py",
        "--manifest", str(manifest),
        "--json-root", str(json_root),
        "--mask-root", str(mask_root),
        "--wsi-root", str(wsi_root),
        "--out", str(out_csv),
    ])

    rc = cb.main()
    assert rc == 0

    text_lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert text_lines[0].startswith("slide_id,donor_id")
    # One header + one data row.
    assert len(text_lines) == 2
    assert "BONE_X" in text_lines[1]
