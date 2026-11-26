"""Tests for paper/figures/panel_data.py.

Two layers:

* Regression (``test_regression_*``): when the canonical 310-slide inputs
  are on this machine, every
  CSV the script writes must be byte-identical (sha256) to the file in
  the published panel-data folder (``OSTEOVISION_EXPECTED_PANEL_DIR``). Skipped, with the reason, when they are absent (for
  example in CI or outside the authors' workstation).
* CI fixture (``test_fixture_*``): a synthetic pipeline output tree in
  ``fixtures/tree/`` (generic IDs DONOR_01 to DONOR_04, SLIDE_001 to
  SLIDE_012; written by ``fixtures/make_fixture.py``). It exercises every panel
  end to end and checks schemas and internal consistency. It is never used
  for a paper figure.

Run: python -m pytest paper/figures/test_panel_data.py -v
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel_data as pdm  # noqa: E402

REPO = pdm.REPO
FIXTURE = HERE / "fixtures" / "tree"

# ---------------------------------------------------------------------------
# Canonical 310-slide inputs (DATA_EXPORTS.md) and the expected exports
# ---------------------------------------------------------------------------
# The regression runs only when both environment variables name the authors'
# canonical 310-slide outputs and the archived panel exports; otherwise the
# regression tests skip and only the synthetic-fixture tests run.
CAN = Path(os.environ.get("OSTEOVISION_CANON_ROOT", "__unset__"))
P3 = CAN / "p3_rerun_310"
EXPORTS = Path(os.environ.get("OSTEOVISION_EXPORTS_DIR", "__unset__"))
EXPECTED_DIR = Path(os.environ.get("OSTEOVISION_EXPECTED_PANEL_DIR", str(EXPORTS / "panel_data_310")))
CANON = {
    "donor_csv": CAN / "donor_metadata.csv",
    "eval_csv": P3 / "inputs/B/hovernet_eval_FILTERED_QC1pass_310.csv",
    "counts_csv": P3 / "inputs/A/cell_counts_compiled_310.csv",
    "predicted_counts": P3 / "inputs/D/predicted_cell_counts_310.csv",
    "loo_main_dir": P3 / "loo_cv_310",
    "loo_ref_dir": P3 / "loo_log4_310",
    "classifier_params": REPO / "pipeline/step5_classification/model/classifier_parameters.yaml",
    "classifier_coefficients_csv": CAN / "step6/training_intensity/classifier_coefficients.csv",
    "timing_csv": P3 / "inputs/A/timing_original_hovernet_310.csv",
    "excluded_slides": REPO / "pipeline/excluded_slides.csv",
    "mapping": REPO / "pub/data/private_name_mapping.csv",
    "gee_results": Path(os.environ.get("OSTEOVISION_GEE", str(P3 / "gee/results_gee_310.csv"))),
    "data_exports_md": EXPORTS / "DATA_EXPORTS.md",
}
EXPECTED = ["Fig2A_DetectionPRF_310.csv", "Fig2B_PerSlideF1_310.csv",
            "Fig3A_ROC_310.csv", "Fig3B_PerFoldROC_310.csv", "Fig3C_PermNull_310.csv",
            "Fig3C_PermNull_raw_310.csv", "Fig3D_SignedCoef_310.csv",
            "Fig4A_OsteoblastDensityBySex_310.csv", "Fig4B_OsteocyteDensityBySex_310.csv",
            "Fig5A_SexForest_310.csv", "Fig5B_AgeForest_310.csv",
            "FigS3_ROC_310.csv", "FigS2_GPUtiming_310.csv"]
# The archived exports and DATA_EXPORTS.md keep the names of the October 2026 export, before the
# supplementary figures were renumbered by first citation; the bytes are unchanged.
EXPORT_NAME = {"FigS3_ROC_310.csv": "FigS2A_ROC_310.csv", "FigS2_GPUtiming_310.csv": "FigS4_GPUtiming_310.csv"}
# Panels of the archived export that the article no longer has (Figure 2 has panels A and B only;
# the per-donor AUC panels were dropped on 2026-11-26 to protect the slide-to-donor key).
RETIRED_EXPORTS = ["Fig2C_Top15F1_310.csv", "FigS1_perDonorAUC_310.csv", "FigS2B_PerDonorAUC_310.csv"]
# Panels whose content changed on 2026-11-26 (key protection): Figure 3B carries the per-fold
# mean and SD instead of one curve per donor, and Figure 4 densities are whole numbers. The
# archived export keeps the old bytes, so these are checked by content in test_regression_values.
CHANGED_2026_11_26 = {"Fig3B_PerFoldROC_310.csv", "Fig4A_OsteoblastDensityBySex_310.csv",
                      "Fig4B_OsteocyteDensityBySex_310.csv"}


def export_name(name: str) -> str:
    return EXPORT_NAME.get(name, name)


def _missing_canon():
    missing = [k for k, p in CANON.items() if not p.exists()]
    missing += [f"expected {f}" for f in map(export_name, EXPECTED) if not (EXPECTED_DIR / f).is_file()]
    return missing


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def canon_run(tmp_path_factory):
    missing = _missing_canon()
    if missing:
        pytest.skip(f"canonical 310-slide inputs absent: {missing}")
    out = tmp_path_factory.mktemp("canon310")
    c = CANON
    argv = ["--out-dir", str(out), "--tag", "310", "--strict",
            "--donor-csv", str(c["donor_csv"]), "--eval-csv", str(c["eval_csv"]),
            "--counts-csv", str(c["counts_csv"]), "--predicted-counts", str(c["predicted_counts"]),
            "--loo-main-dir", str(c["loo_main_dir"]), "--loo-ref-dir", str(c["loo_ref_dir"]),
            "--classifier-params", str(c["classifier_params"]),
            "--classifier-coefficients-csv", str(c["classifier_coefficients_csv"]),
            "--timing-csv", str(c["timing_csv"]),
            "--excluded-slides", str(c["excluded_slides"]), "--slide-id-mapping-csv", str(c["mapping"]),
            "--slide-label-csv", str(c["mapping"])]
    assert pdm.main(argv) == 0
    return out


@pytest.mark.parametrize("name", EXPECTED)
def test_regression_sha256(canon_run, name):
    """Every generated CSV is byte-identical to the published 310-slide panel file."""
    got, want = canon_run / name, EXPECTED_DIR / export_name(name)
    assert got.is_file(), f"{name} was not written"
    if name in CHANGED_2026_11_26:
        pytest.skip(f"{name} changed on 2026-11-26; checked in test_regression_values")
    assert sha(got) == sha(want), f"{name}: generated sha256 {sha(got)} != export {sha(want)}"


def test_regression_exports_match_data_exports_md():
    """The expected files are still the ones DATA_EXPORTS.md records."""
    if _missing_canon():
        pytest.skip("canonical inputs absent")
    table = {}
    for line in CANON["data_exports_md"].read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `(Fig[^`]+\.csv)` \| [^|]+ \| `([0-9a-f]{64})`", line)
        if m:
            table[m.group(1)] = m.group(2)
    assert sorted(table) == sorted([export_name(n) for n in EXPECTED] + RETIRED_EXPORTS)
    for name in map(export_name, EXPECTED):
        assert sha(EXPECTED_DIR / name) == table[name], name


def test_regression_values(canon_run):
    """VALUES.json carries the annotation values DATA_EXPORTS.md and the P3 GEE table record."""
    v = json.loads((canon_run / "VALUES.json").read_text(encoding="utf-8"))
    P = v["panels"]
    assert v["skipped"] == {}
    assert P["Fig4A"]["annotation"]["label"] == "RR 1.45 (1.08–1.93) *"
    assert P["Fig4B"]["annotation"]["label"] == "RR 1.08 (0.75–1.56) n.s."
    assert [f"{P['Fig4A']['median_per_sex'][s]:.1f}" for s in "FM"] == ["84.2", "65.0"]
    assert [f"{P['Fig4B']['median_per_sex'][s]:.1f}" for s in "FM"] == ["126.2", "157.7"]
    assert P["Fig3A"]["label"] == "Pooled AUC = 0.96"
    assert P["Fig3B"]["label_mean"] == "Mean per-fold AUC = 0.97 ± 0.01"
    assert P["Fig3B"]["label_pooled"] == "Pooled AUC = 0.96" and P["Fig3B"]["n_folds"] == 15
    b = pd.read_csv(canon_run / "Fig3B_PerFoldROC_310.csv")
    assert list(b.columns) == ["X", "Per-fold mean", "Per-fold mean - SD", "Per-fold mean + SD", "Pooled", "Chance"]
    for name in ("Fig4A_OsteoblastDensityBySex_310.csv", "Fig4B_OsteocyteDensityBySex_310.csv"):
        old = pd.read_csv(EXPECTED_DIR / name)
        new = pd.read_csv(canon_run / name)
        assert list(new.columns) == list(old.columns)
        for c in old.columns:
            assert list(new[c].dropna()) == [float(f"{x:.0f}") for x in old[c].dropna()], (name, c)
    c = P["Fig3C"]
    assert (c["n_permutations"], c["n_at_or_above_observed"], c["label_p"]) == (200, 0, "p = 0.005")
    assert c["counts"] == [1, 3, 35, 66, 55, 29, 10, 1]
    assert abs(c["p"] - c["p_pipeline_summary"]) < 1e-12
    assert P["Fig2B"]["counts"] == [7, 21, 23, 44, 46, 46, 46, 34, 19, 14, 8, 2]
    assert f"{P['Fig2B']['median']:.6f}" == "0.246017"
    assert round(P["Fig5A"]["max_upper_ci"], 4) == 2.5790
    assert list(P["S2"]["runs_per_gpu"].values()) == [12, 32, 105, 105, 147]
    assert list(P["S2"]["median_minutes_from_2dp_values"].values()) == [22.24, 24.37, 30.43, 46.58, 63.47]
    assert P["S3"]["label"] == {"9-feature": "Pooled 9-feature AUC = 0.96", "4-feature": "Pooled 4-feature AUC = 0.86"}
    # Rate ratios: the same as the published table built from the same pipeline functions.
    gr = pd.read_csv(CANON["gee_results"])
    for panel, cell in (("Fig4A", "Osteoblasts"), ("Fig4B", "Osteocytes")):
        q = gr[(gr.slides == 310) & (gr.set == "A") & (gr.cell == cell) & (gr.effect == "sex")].iloc[0]
        a = P[panel]["annotation"]
        for k in ("RR", "lo", "hi", "p"):
            assert abs(a[k] - q[k]) < 1e-7, (panel, k)
    for panel, eff in (("Fig5A", "sex"), ("Fig5B", "age")):
        for r in P[panel]["rows"]:
            src = "GT" if r["source"] == "Ground truth" else "classifier"
            q = gr[(gr.slides == 310) & (gr.set == "B") & (gr.cell == r["cell"]) & (gr.source == src)
                   & (gr.effect == eff)].iloc[0]
            assert (r["RR"], r["lo"], r["hi"]) == (q["RR_pipeline_4dp"], q["RR_lo_4dp"], q["RR_hi_4dp"])


def test_regression_rank_labels_equal_published_donor_labels():
    """Donor labels by rank reproduce the published renumbering (_common.deidentify_donor)."""
    if _missing_canon():
        pytest.skip("canonical inputs absent")
    sys.path.insert(0, str(REPO / "paper/figures"))
    from _common import deidentify_donor
    ns = pdm.build_parser().parse_args(["--out-dir", "unused", "--donor-csv", str(CANON["donor_csv"])])
    inp = pdm.Inputs(ns)
    assert all(inp.donor_label[d] == deidentify_donor(d) for d in inp.donor_label)


def test_regression_no_identifiers(canon_run):
    for p in canon_run.iterdir():
        assert pdm.identifier_hits(p.read_text(encoding="utf-8")) == [], p.name


# ---------------------------------------------------------------------------
# Synthetic CI fixture
# ---------------------------------------------------------------------------
HEADERS = {
    "Fig2A_DetectionPRF.csv": "Metric,20 µm zone,40 µm zone",
    "Fig2B_PerSlideF1.csv": "Per-slide F1 score (20 µm zone)",
    "Fig3A_ROC.csv": "X,Classifier,Chance",
    "Fig3B_PerFoldROC.csv": "X,Per-fold mean,Per-fold mean - SD,Per-fold mean + SD,Pooled,Chance",
    "Fig3C_PermNull.csv": "Bin start,Bin end,Bin center,Count",
    "Fig3C_PermNull_raw.csv": "Permuted AUC",
    "Fig3D_SignedCoef.csv": "Feature,Osteoblast (+),Osteocyte (−)",
    "Fig4A_OsteoblastDensityBySex.csv": "Osteoblast F,Osteoblast M",
    "Fig4B_OsteocyteDensityBySex.csv": "Osteocyte F,Osteocyte M",
    "Fig5A_SexForest.csv": "Order (top to bottom),Cell type,Source,Marker,RR,CI low,CI high,ln RR,ln half-width",
    "Fig5B_AgeForest.csv": "Order (top to bottom),Cell type,Source,Marker,RR,CI low,CI high,ln RR,ln half-width",
    "FigS3_ROC.csv": "X,4-feature,9-feature,Chance",
    "FigS2_GPUtiming.csv": "GPU-A,GPU-B",
}


def run_fixture(out: Path, donor="donor_table.csv", extra=()):
    argv = ["--pipeline-root", str(FIXTURE), "--donor-csv", str(FIXTURE / donor),
            "--classifier-params", str(FIXTURE / "model/classifier_parameters.yaml"),
            "--out-dir", str(out), *extra]
    return pdm.main(argv)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    out = tmp_path_factory.mktemp("fixture")
    assert run_fixture(out, extra=["--strict"]) == 0
    return out


def read(out, name, **kw):
    return pd.read_csv(out / name, **kw)


def test_fixture_files_and_bytes(fx):
    names = sorted(p.name for p in fx.iterdir())
    want = sorted([f"{s}.csv" for stems in pdm.FILE_STEM.values() for s in stems] + ["VALUES.json"])
    assert names == want
    for n in names:
        b = (fx / n).read_bytes()
        assert not b.startswith(b"\xef\xbb\xbf") and b"\r" not in b and b.endswith(b"\n"), n
        assert pdm.identifier_hits(b.decode("utf-8")) == [], n
    for n, h in HEADERS.items():
        assert (fx / n).read_text(encoding="utf-8").split("\n")[0] == h, n
    # No panel names a donor (key protection, 2026-11-26).
    for n in names:
        assert "Donor " not in (fx / n).read_text(encoding="utf-8"), n


def test_fixture_detection(fx):
    ev = pd.read_csv(FIXTURE / "step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv")
    a = read(fx, "Fig2A_DetectionPRF.csv").set_index("Metric")
    for b in (20, 40):
        tp, fp, fn = (ev[f"band{b}_{c}"].sum() for c in ("tp", "fp", "fn"))
        p, r = tp / (tp + fp), tp / (tp + fn)
        assert a.loc["Precision", f"{b} µm zone"] == pytest.approx(p, abs=5e-7)
        assert a.loc["F1", f"{b} µm zone"] == pytest.approx(2 * p * r / (p + r), abs=5e-7)
    f1 = read(fx, "Fig2B_PerSlideF1.csv").iloc[:, 0]
    assert len(f1) == len(ev) and f1.is_monotonic_increasing
    v = json.loads((fx / "VALUES.json").read_text(encoding="utf-8"))["panels"]
    assert sum(v["Fig2B"]["counts"]) == len(ev)


def test_fixture_classifier_panels(fx):
    v = json.loads((fx / "VALUES.json").read_text(encoding="utf-8"))["panels"]
    pf = pd.read_csv(FIXTURE / "step6/loo_cv_9feature/loo_cv_per_fold.csv")
    roc = read(fx, "Fig3A_ROC.csv")
    assert tuple(roc.iloc[0, :2]) == (0, 0) and tuple(roc.iloc[-1, :2]) == (1, 1)
    assert roc["X"].is_monotonic_increasing and roc["Classifier"].is_monotonic_increasing
    assert roc["Chance"].notna().sum() == 2
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz
    assert abs(trapezoid(roc["Classifier"], roc["X"]) - v["Fig3A"]["pooled_auc"]) < 0.01
    b = read(fx, "Fig3B_PerFoldROC.csv")
    band = b.dropna(subset=["Per-fold mean"])
    assert len(band) == pdm.FIG3B_GRID and band["X"].is_monotonic_increasing
    assert (band["Per-fold mean - SD"] <= band["Per-fold mean"] + 1e-12).all()
    assert (band["Per-fold mean"] <= band["Per-fold mean + SD"] + 1e-12).all()
    assert band["Per-fold mean"].iloc[0] == 0 and band["Per-fold mean"].iloc[-1] == 1
    assert b["Pooled"].notna().sum() > 2 and b["Chance"].notna().sum() == 2
    assert v["Fig3B"]["n_folds"] == len(pf)
    assert v["Fig3B"]["mean_fold_auc"] == pytest.approx(pf["auc"].mean())
    perm = pd.read_csv(FIXTURE / "step6/loo_cv_9feature/permutation_auc.csv")["permuted_auc"]
    c = read(fx, "Fig3C_PermNull.csv")
    assert c["Count"].sum() == len(perm)
    summ = pd.read_csv(FIXTURE / "step6/loo_cv_9feature/loo_cv_summary.csv")
    assert v["Fig3C"]["p"] == pytest.approx(summ["permutation_p"].iloc[0])
    assert len(read(fx, "Fig3C_PermNull_raw.csv")) == len(perm)
    s2a = read(fx, "FigS3_ROC.csv")
    assert (s2a.iloc[:, 1:].notna().sum(axis=1) == 1).all() and s2a["Chance"].notna().sum() == 2
    import yaml
    prm = yaml.safe_load((FIXTURE / "model/classifier_parameters.yaml").read_text(encoding="utf-8"))
    d = read(fx, "Fig3D_SignedCoef.csv")
    vals = d.iloc[:, 1].fillna(d.iloc[:, 2])
    assert sorted(round(x, 4) for x in vals) == sorted(round(f["coef"], 4) for f in prm["features"])
    assert list(vals.abs()) == sorted(vals.abs(), reverse=True)


def test_fixture_sex_panels(fx):
    v = json.loads((fx / "VALUES.json").read_text(encoding="utf-8"))["panels"]
    cc = pd.read_csv(FIXTURE / "step6/cell_counts_compiled.csv")
    g = cc.groupby(["donor_id", "sex"]).agg(n=("Osteoblasts", "sum"), a=("bone_area_mm2", "sum")).reset_index()
    a = read(fx, "Fig4A_OsteoblastDensityBySex.csv")
    for s in ("F", "M"):
        dens = sorted(g.loc[g.sex == s, "n"] / g.loc[g.sex == s, "a"], reverse=True)
        assert list(a[f"Osteoblast {s}"].dropna()) == [float(f"{x:.0f}") for x in dens]
    assert v["Fig4A"]["annotation"]["label"].startswith("RR ")
    for n in ("Fig5A_SexForest.csv", "Fig5B_AgeForest.csv"):
        f = read(fx, n)
        assert len(f) == 4 and f["RR"].notna().all()
        assert np.allclose(np.log(f["RR"]), f["ln RR"], atol=6e-5)
        assert ((f["CI low"] <= f["RR"]) & (f["RR"] <= f["CI high"])).all()
    s4 = read(fx, "FigS2_GPUtiming.csv")
    tm = pd.read_csv(FIXTURE / "step3/timing_original_hovernet.csv")
    assert int(s4.notna().sum().sum()) == int((tm["status"] == "OK").sum())


def test_fixture_without_sex_skips_sex_panels(tmp_path):
    assert run_fixture(tmp_path, donor="donor_table_no_sex.csv") == 0
    v = json.loads((tmp_path / "VALUES.json").read_text(encoding="utf-8"))
    assert set(v["skipped"]) == {"Fig4A", "Fig4B", "Fig5A", "Fig5B"}
    assert all("no sex column" in r for r in v["skipped"].values())
    assert not list(tmp_path.glob("Fig4*")) and not list(tmp_path.glob("Fig5*"))
    assert (tmp_path / "Fig3A_ROC.csv").is_file()
    assert run_fixture(tmp_path / "strict", donor="donor_table_no_sex.csv", extra=["--strict"]) == 1


def test_fixture_without_age_skips_models(tmp_path):
    assert run_fixture(tmp_path, donor="donor_table_no_age.csv") == 0
    v = json.loads((tmp_path / "VALUES.json").read_text(encoding="utf-8"))
    assert set(v["skipped"]) == {"Fig5A", "Fig5B"}
    assert v["panels"]["Fig4A"]["annotation"] is None
    assert "no age column" in v["panels"]["Fig4A"]["annotation_skipped"]


def test_fixture_missing_input_is_skipped(tmp_path):
    assert run_fixture(tmp_path, extra=["--timing-csv", str(tmp_path / "absent.csv"), "--panels", "S2,Fig2A"]) == 0
    v = json.loads((tmp_path / "VALUES.json").read_text(encoding="utf-8"))
    assert list(v["skipped"]) == ["S2"] and "not found" in v["skipped"]["S2"]
    assert (tmp_path / "Fig2A_DetectionPRF.csv").is_file()


def test_identifier_check_stops_a_research_style_label(tmp_path):
    # Built at run time so that no research-style token is stored in this file.
    token = "BONE_" + "1" + "_" + "F" + "50_1_1"
    assert pdm.identifier_hits(f"Slide\n{token}\n") != []
    assert pdm.identifier_hits("Slide\nBONE_0042\n") == []
