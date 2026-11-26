"""Tests for check_panels.py, the panel PDF checker.

Two kinds of input are exercised:

* a small synthetic panel set made inside the test (generic labels, no
  project identifier): CSV files are written, drawn with plot_panels.py to
  PDF, and checked. Always run. The same panels are then checked against
  altered data, an altered color rule and an altered text layer, and each
  change must be caught;
* the real panels, when the environment names them:

  - ``OSTEOVISION_PANEL_DATA``: folder of per-panel CSV files and VALUES.json;
  - ``OSTEOVISION_PANEL_PDFS``: folder of panel PDFs drawn from those files
    (for example the ``panels/`` folder that make_figures.py writes);
  - ``OSTEOVISION_RETURNED_PDFS``: optional, a folder of panel PDFs exported
    from other software under the same file names.

Real-data tests skip when their inputs are absent.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

fitz = pytest.importorskip("pymupdf")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import check_panels as cp  # noqa: E402
import plot_panels as pp  # noqa: E402

RULES = cp.load_rules()
STYLE = RULES["style"]
SYNTH_PANELS = ["Fig2B", "Fig3C", "Fig3D", "Fig4A"]

REAL_DATA = os.environ.get("OSTEOVISION_PANEL_DATA")
REAL_PDFS = os.environ.get("OSTEOVISION_PANEL_PDFS")
RETURNED_PDFS = os.environ.get("OSTEOVISION_RETURNED_PDFS")
needs_real = pytest.mark.skipif(not (REAL_DATA and REAL_PDFS and Path(REAL_DATA).is_dir() and Path(REAL_PDFS).is_dir()),
                                reason="set OSTEOVISION_PANEL_DATA and OSTEOVISION_PANEL_PDFS")
needs_returned = pytest.mark.skipif(not (REAL_DATA and RETURNED_PDFS and Path(RETURNED_PDFS).is_dir()),
                                    reason="set OSTEOVISION_PANEL_DATA and OSTEOVISION_RETURNED_PDFS")


def known_fails():
    """FAIL rows the current repository state is expected to produce.

    The S2 points beyond the whiskers are filled with ``style.flier``. When
    that color is not on the fill allow list, the checker must flag it.
    """
    out = set()
    if str(STYLE.get("flier", "")).upper() not in RULES["roles"]:
        out.add((LAYOUT_STEM("FigS2") + ".pdf", "c. fill colors"))
    return out


def LAYOUT_STEM(panel):
    return RULES["layout"]["panels"][panel]["stem"]


# ---------------------------------------------------------------------------
# Synthetic panels
# ---------------------------------------------------------------------------

def write_csv(path, header, rows):
    lines = [",".join(header)] + [",".join(str(x) for x in r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_data(folder: Path, null_counts=(6, 21, 24, 9)):
    """Small, self-consistent CSV files for SYNTH_PANELS, and VALUES.json."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = LAYOUT_STEM
    write_csv(folder / f"{stem('Fig2B')}_9.csv", ["Per-item score"],
              [[v] for v in (0.02, 0.06, 0.07, 0.11, 0.12, 0.13, 0.18, 0.21, 0.22)])
    # Permutation null in 4 bins of 0.001; the raw values re-bin to the table.
    centers = (0.4985, 0.4995, 0.5005, 0.5015)
    raw = [c for c, k in zip(centers, null_counts) for _ in range(k)]
    write_csv(folder / f"{stem('Fig3C')}_9.csv", ["Bin start", "Bin end", "Bin center", "Count"],
              [[round(c - 0.0005, 3), round(c + 0.0005, 3), c, k] for c, k in zip(centers, null_counts)])
    write_csv(folder / f"{RULES['layout']['panels']['Fig3C']['raw_stem']}_9.csv", ["Permuted AUC"], [[v] for v in raw])
    write_csv(folder / f"{stem('Fig3D')}_9.csv", ["Feature", "Osteoblast (+)", "Osteocyte (\u2212)"],
              [["Feature one", 1.5, ""], ["Feature two", "", -0.8], ["Feature three", 0.2, ""]])
    write_csv(folder / f"{stem('Fig4A')}_9.csv", ["Osteoblast F", "Osteoblast M"],
              [[10.0, 15.0], [20.0, 12.0], [30.0, ""], [25.0, ""]])
    values = {
        "Fig3C": {"observed_auc": 0.97, "p_value": 1 / (len(raw) + 1), "n_permutations": len(raw)},
        "Fig4A": {"rr": 1.3, "ci_low": 1.01, "ci_high": 1.7, "p": 0.02},
    }
    (folder / "VALUES.json").write_text(json.dumps(values), encoding="utf-8")
    return folder / "VALUES.json"


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    data = tmp_path_factory.mktemp("panel_data")
    vp = make_data(data)
    pdfs = tmp_path_factory.mktemp("panels")
    pp.render_all(data, vp, pdfs, panels=SYNTH_PANELS)
    return data, pdfs


def fails(results):
    return {(name, r[0]) for name, _pid, rows in results for r in rows if r[3] == "FAIL"}


def rows_of(results, name):
    return {r[0]: r for n, _pid, rows in results if n == name for r in rows}


def test_synthetic_panels_pass(synthetic, tmp_path):
    data, pdfs = synthetic
    out = tmp_path / "report.md"
    results, n_fail = cp.run([str(pdfs)], str(data), str(out), quiet=True)
    assert len(results) == len(SYNTH_PANELS)
    assert fails(results) == set(), fails(results)
    assert n_fail == 0
    assert not any(r[3] == "NOT CHECKED" for _n, _p, rows in results for r in rows)
    text = out.read_text(encoding="utf-8")
    assert not re.search(r"\| FAIL \|$", text, re.M)
    # the 3C counts and 3D coefficients are matched as value labels
    r3c = rows_of(results, LAYOUT_STEM("Fig3C") + ".pdf")
    assert r3c["e. value labels: count above each bar, left to right (CSV Count column)"][2] == "6, 21, 24, 9"
    r3d = rows_of(results, LAYOUT_STEM("Fig3D") + ".pdf")
    key = [k for k in r3d if k.startswith("e. value labels: value at each bar end")][0]
    assert r3d[key][2] == "1.50, \u22120.80, 0.20"


def test_cli_exit_status(synthetic, tmp_path):
    data, pdfs = synthetic
    assert cp.main([str(pdfs), "--csv-dir", str(data), "--out", str(tmp_path / "r.md")]) == 0


def test_altered_data_is_caught(synthetic, tmp_path):
    data, pdfs = synthetic
    bad = tmp_path / "data"
    bad.mkdir()
    for p in data.iterdir():
        (bad / p.name).write_bytes(p.read_bytes())
    p3d = bad / f"{LAYOUT_STEM('Fig3D')}_9.csv"
    p3d.write_text(p3d.read_text(encoding="utf-8").replace("1.5", "1.7"), encoding="utf-8")
    results, n_fail = cp.run([str(pdfs)], str(bad), str(tmp_path / "r.md"), quiet=True)
    f = fails(results)
    d3 = LAYOUT_STEM("Fig3D") + ".pdf"
    assert (d3, "e. geometry: signed bar lengths, top to bottom") in f
    assert any(n == d3 and c.startswith("e. value labels") for n, c in f)


def test_color_rule_is_caught(synthetic, tmp_path):
    """A layout whose bar fill differs from the drawn one makes the bar panels fail."""
    data, pdfs = synthetic
    text = (HERE / "panel_layouts.yaml").read_text(encoding="utf-8")
    alt = tmp_path / "panel_layouts.yaml"
    alt.write_text(re.sub(r'(bar_fill:\s*)"#[0-9A-Fa-f]{6}"', r'\1"#123456"', text), encoding="utf-8")
    results, _ = cp.run([str(pdfs)], str(data), str(tmp_path / "r.md"), layout_path=str(alt), quiet=True)
    f = fails(results)
    for panel in ("Fig2B", "Fig3C"):
        assert (LAYOUT_STEM(panel) + ".pdf", "c. fill colors") in f, panel
    assert (LAYOUT_STEM("Fig3D") + ".pdf", "c. fill colors") not in f


def test_extra_text_and_identifiers_are_caught(synthetic, tmp_path):
    """A stray number and identifier-like strings fail; the strings are never printed."""
    data, pdfs = synthetic
    stem = LAYOUT_STEM("Fig2B")
    folder = tmp_path / "pdfs"
    folder.mkdir()
    doc = fitz.open(pdfs / f"{stem}.pdf")
    internal = "BONE_%d_%s%02d" % (999, "F", 0)   # internal-name pattern; not a real name
    stray_label = "BONE_%04d" % 9999                 # a slide label absent from the data file
    page = doc[0]
    page.insert_text((20, 20), "0.777", fontsize=9)
    page.insert_text((20, 30), internal, fontsize=9)
    page.insert_text((20, 40), stray_label, fontsize=9)
    doc.save(folder / f"{stem}.pdf")
    doc.close()
    out = tmp_path / "r.md"
    results, _ = cp.run([str(folder)], str(data), str(out), quiet=True)
    f = fails(results)
    name = f"{stem}.pdf"
    assert (name, "e. numeric tokens in the text layer") in f
    assert (name, "d. BONE_ labels") in f
    assert any(c.startswith("d. internal slide names") for n, c in f if n == name)
    text = out.read_text(encoding="utf-8")
    assert internal not in text and stray_label not in text
    assert "0.777" in text  # numbers are printed; identifiers are not


def test_lone_tick_label_is_a_tick(tmp_path):
    """A y axis with a single tick label ("0") still explains that number."""
    data = tmp_path / "data"
    vp = make_data(data, null_counts=(2, 7, 8, 3))
    pp.render_all(data, vp, tmp_path / "pdfs", panels=["Fig3C"])
    results, _ = cp.run([str(tmp_path / "pdfs")], str(data), str(tmp_path / "r.md"), quiet=True)
    rows = rows_of(results, LAYOUT_STEM("Fig3C") + ".pdf")
    assert rows["e. numeric tokens in the text layer"][3] == "PASS", rows["e. numeric tokens in the text layer"]
    assert rows["e. value labels: count above each bar, left to right (CSV Count column)"][3] == "PASS"


def test_panel_ids_and_csv_suffixes(tmp_path):
    layout = RULES["layout"]
    assert cp.panel_id_for("Fig3C_PermNull.pdf", layout) == "Fig3C"
    assert cp.panel_id_for("FigS3_ROC.pdf", layout) == "FigS3"
    assert cp.panel_id_for("Figure3.pdf", layout) is None
    for name in ("Fig3C_PermNull_310.csv", "Fig3C_PermNull_raw_310.csv"):
        (tmp_path / name).write_text("a\n1\n")
    assert cp.find_csv(tmp_path, "Fig3C_PermNull").name == "Fig3C_PermNull_310.csv"
    assert cp.find_csv(tmp_path, "Fig3C_PermNull_raw").name == "Fig3C_PermNull_raw_310.csv"


def test_allow_list_comes_from_the_repository():
    common = cp.module_constants(HERE / "_common.py", ["CELL_COLOR_OSTEOBLAST", "CELL_COLOR_OSTEOCYTE"])
    want = {common["CELL_COLOR_OSTEOBLAST"].upper(), common["CELL_COLOR_OSTEOCYTE"].upper(), "#FFFFFF", "#000000"}
    want |= {str(STYLE[k]).upper() for k in cp.FILL_ROLES}
    assert set(RULES["roles"]) == want
    assert RULES["bar_fill"] == str(STYLE["bar_fill"]).upper()
    assert RULES["modal_pt"] == float(STYLE["font_pt"])


def test_shipped_files_name_no_private_location():
    # absolute user paths, and decision numbers of the authors' private log
    pattern = re.compile(r"[A-Za-z]:[\\/]Users[\\/]|/home/\w+/|\bDEC-\d+")
    for name in ("check_panels.py", "CHECKING.md"):
        p = HERE / name
        if p.exists():
            hits = [ln for ln in p.read_text(encoding="utf-8").splitlines() if pattern.search(ln)]
            assert not hits, (name, hits)


# ---------------------------------------------------------------------------
# Real panels
# ---------------------------------------------------------------------------

@needs_real
def test_real_panels(tmp_path):
    results, _ = cp.run([REAL_PDFS], REAL_DATA, str(tmp_path / "r.md"), quiet=True)
    assert results
    assert all(pid is not None for _n, pid, _r in results)
    assert fails(results) <= known_fails(), fails(results) - known_fails()
    errors = [r for _n, _p, rows in results for r in rows if "check failed" in r[2]]
    assert not errors, errors


@needs_returned
def test_returned_exports_run(tmp_path):
    results, _ = cp.run([RETURNED_PDFS], REAL_DATA, str(tmp_path / "r.md"), quiet=True)
    assert results
    errors = [r for _n, _p, rows in results for r in rows if "check failed" in r[2]]
    assert not errors, errors
