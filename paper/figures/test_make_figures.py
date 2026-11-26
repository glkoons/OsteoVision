"""Tests for paper/figures/make_figures.py, the one-command figure driver.

Two layers, as in the other figure tests:

* No data (always run, the CI form). The driver runs end to end on the
  synthetic panel-data fixture in ``fixtures/tree/`` (generic IDs DONOR_01
  to DONOR_04, SLIDE_001 to SLIDE_012; never a paper figure) and every
  expected panel CSV, panel and composite must exist. Missing inputs and
  unset placeholders must stop the run. The histology part runs on the
  synthetic slide of ``test_histology_figures.py``, with ``openslide``
  stubbed. The example configuration must carry the render commands of
  ``PROVENANCE_public.md``.
* Canonical data (skipped unless the environment names it):
  - with ``OSTEOVISION_CANON_ROOT`` and ``OSTEOVISION_EXPORTS_DIR`` as for
    ``test_panel_data.py``, the driver's 15 panel CSVs must equal the
    published 310-slide panel files by sha256;
  - with ``OSTEOVISION_FIG_REGRESSION`` as for
    ``test_histology_figures.py``, the driver must write the published
    Figure 1, S4 and graphical-abstract PNGs byte for byte (md5).

Run: python -m pytest paper/figures/test_make_figures.py -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figures as mf  # noqa: E402
import panel_data as pdm  # noqa: E402
import plot_panels as pp  # noqa: E402
import compose_figures as cf  # noqa: E402
import test_panel_data as tpd  # noqa: E402  (module import: its tests are not re-collected)
import test_histology_figures as thf  # noqa: E402
from test_histology_figures import synthetic  # noqa: E402,F401  (pytest fixture)

FIXTURE = HERE / "fixtures" / "tree"
EXAMPLE = HERE / "histology_config.example.yaml"


def fixture_argv(out, *extra):
    return ["--pipeline-root", str(FIXTURE), "--donor-csv", str(FIXTURE / "donor_table.csv"),
            "--classifier-params", str(FIXTURE / "model/classifier_parameters.yaml"),
            "--out-dir", str(out), *extra]


def run(argv):
    """Run the driver; return (exit code, stdout + stderr)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = mf.main(argv)
    return rc, buf.getvalue()


def expected_outputs(out: Path, tag: str = ""):
    suffix = f"_{tag}" if tag else ""
    files = [out / "panel_data" / "VALUES.json"]
    files += [out / "panel_data" / f"{s}{suffix}.csv" for stems in pdm.FILE_STEM.values() for s in stems]
    layout = pp.load_layout()
    for panel in pp.PANEL_IDS:
        stem = layout["panels"][panel]["stem"]
        files += [out / "panels" / f"{stem}.pdf", out / "panels" / f"{stem}.png"]
    for name in cf.COMPOSITE_IDS:
        files += [out / "figures" / f"{name}{ext}" for ext in (".pdf", ".png", ".tif", "_thumb.png")]
    return files


# ---------------------------------------------------------------------------
# No data: the synthetic fixture  [CI, never a figure]
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("make_figures_fixture")
    rc, log = run(fixture_argv(out))
    return out, rc, log


def test_fixture_end_to_end_writes_every_output(fixture_run):
    out, rc, log = fixture_run
    assert rc == 0, log
    missing = [str(p.relative_to(out)) for p in expected_outputs(out) if not p.is_file()]
    assert missing == [], missing
    assert all(p.stat().st_size > 0 for p in expected_outputs(out))


def test_fixture_run_prints_each_command(fixture_run):
    _, _, log = fixture_run
    for script in ("panel_data.py", "plot_panels.py", "compose_figures.py"):
        assert f"python paper/figures/{script}" in log, script
    assert "--strict" in log


def test_fixture_csvs_equal_a_direct_panel_data_run(fixture_run, tmp_path):
    """The driver adds nothing to panel_data.py: same bytes as a direct run."""
    out, rc, _ = fixture_run
    assert rc == 0
    assert tpd.run_fixture(tmp_path, extra=["--strict"]) == 0
    for p in sorted(tmp_path.glob("*.csv")):
        assert tpd.sha(p) == tpd.sha(out / "panel_data" / p.name), p.name


def test_missing_input_stops_the_run(tmp_path):
    rc, log = run(fixture_argv(tmp_path, "--eval-csv", str(tmp_path / "absent.csv")))
    assert rc == 1
    assert "absent.csv" in log and "ERROR" in log
    assert not (tmp_path / "panels").exists()


def test_missing_optional_input_needs_allow_skips(tmp_path):
    absent = ["--timing-csv", str(tmp_path / "no_timing.csv")]
    rc, log = run(fixture_argv(tmp_path / "strict", *absent))
    assert rc == 1 and "no_timing.csv" in log
    rc, log = run(fixture_argv(tmp_path / "skips", *absent, "--allow-skips"))
    assert rc == 0, log
    assert "SKIPPED S2" in log
    stem = pp.load_layout()["panels"]["FigS2"]["stem"]
    assert not (tmp_path / "skips" / "panels" / f"{stem}.png").exists()
    assert (tmp_path / "skips" / "figures" / "Figure3.png").is_file()


def test_unknown_option_is_refused(tmp_path):
    rc, log = run(fixture_argv(tmp_path, "--no-such-flag", "1"))
    assert rc == 1 and "not valid" in log


def test_panel_subset(tmp_path):
    rc, log = run(fixture_argv(tmp_path, "--panels", "Fig2A,Fig2B"))
    assert rc == 0, log
    assert sorted(p.name for p in (tmp_path / "panel_data").glob("*.csv")) == \
        ["Fig2A_DetectionPRF.csv", "Fig2B_PerSlideF1.csv"]
    assert (tmp_path / "figures" / "Figure2.png").is_file()
    assert not (tmp_path / "figures" / "Figure3.png").exists()


def test_without_donor_table_figure2_and_s2(tmp_path):
    """The documented route without donors: each slide its own donor."""
    import pandas as pd
    slides = pd.read_csv(FIXTURE / "donor_table.csv")["slide_id"]
    table = tmp_path / "slides_as_donors.csv"
    pd.DataFrame({"slide_id": slides, "donor_id": slides}).to_csv(table, index=False)
    out = tmp_path / "out"
    rc, log = run(["--out-dir", str(out), "--donor-csv", str(table),
                   "--eval-csv", str(FIXTURE / "step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv"),
                   "--timing-csv", str(FIXTURE / "step3/timing_original_hovernet.csv"),
                   "--panels", "Fig2A,Fig2B,S2"])
    assert rc == 0, log
    assert (out / "figures" / "Figure2.png").is_file()
    assert (out / "panel_data" / "FigS2_GPUtiming.csv").is_file()
    assert not (out / "figures" / "Figure3.png").exists()


def test_panel_subset_names_a_missing_input(tmp_path):
    rc, log = run(fixture_argv(tmp_path, "--panels", "Fig2A", "--eval-csv", str(tmp_path / "gone.csv")))
    assert rc == 1 and "gone.csv" in log


def test_example_config_refuses_unset_placeholders(tmp_path):
    rc, log = run(["--histology-only", "--histology-config", str(EXAMPLE), "--out-dir", str(tmp_path)])
    assert rc == 1
    assert "placeholder <dataset> is not set" in log


def _field_selection_commands():
    """The render commands of PROVENANCE_public.md, as token lists per script."""
    text = (HERE / "PROVENANCE_public.md").read_text(encoding="utf-8")
    cmds = {}
    for block in re.findall(r"```\n(python paper/figures/[^`]+?)```", text):
        tokens = block.replace("\\\n", " ").split()
        cmds[Path(tokens[1]).name] = tokens[2:]
    return cmds


def test_example_config_matches_field_selection(tmp_path):
    """Fields, slides and flags of the example equal the recorded commands."""
    cfg = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    recorded = _field_selection_commands()
    roots = {name: str(tmp_path / f"ROOT_{name}") for name in cfg["roots"]}
    for section, (script, png, _) in mf.HISTOLOGY.items():
        _, argv, output = mf.histology_argv(section, cfg[section], roots, tmp_path, tmp_path, check=False)
        got = [a.replace("\\", "/") for a in argv]
        for name, root in roots.items():
            got = [a.replace(root.replace("\\", "/"), f"<{name}>") for a in got]
        want = list(recorded[script])
        i, j = got.index("--output"), want.index("--output")
        assert Path(got[i + 1]).name == want[j + 1] == png
        del got[i:i + 2], want[j:j + 2]
        assert got == want, section


def test_histology_from_config_on_synthetic_slide(synthetic, tmp_path):
    """The driver renders all three histology figures from a configuration."""
    s = synthetic
    cfg = {
        "roots": {"syn": str(s["root"])},
        "figure1": {"wsi": "<syn>/SLIDE_001.tif", "bone_mask": "<syn>/SLIDE_001_tissue.tif",
                    "hovernet_json": "<syn>/SLIDE_001_hovernet.json",
                    "predictions": "<syn>/SLIDE_001_predictions.csv",
                    "wide_xy": [500, 500], "wide_size": 3000, "tight_xy": [1500, 1600],
                    "tight_size": 600, "panel_px": 300},
        "figS4": {"wsi": "<syn>/SLIDE_001.tif", "predictions": "<syn>/SLIDE_001_predictions.csv",
                  "crop_x": 800, "crop_y": 800, "crop_size": 2400, "level": 1},
        "graphical_abstract": {"wsi": "<syn>/SLIDE_001.tif",
                               "predictions": "<syn>/SLIDE_001_predictions.csv",
                               "crop_xy": [1200, 1300], "crop_size": [800, 800],
                               "counts_csv": "<syn>/counts.csv", "headline_kind": "model"},
    }
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        written = mf.run_histology(cfg, tmp_path, tmp_path)
    assert sorted(written) == sorted(mf.HISTOLOGY)
    for section, path in written.items():
        assert path.is_file() and path.name == mf.HISTOLOGY[section][1]
    assert "python paper/figures/fig1_pipeline_overview.py" in buf.getvalue()


def test_histology_missing_input_stops_before_rendering(tmp_path):
    cfg = {"figS4": {"wsi": str(tmp_path / "absent.mrxs"), "crop_x": 0, "crop_y": 0, "crop_size": 10}}
    with pytest.raises(mf.FigureError, match="missing input for --wsi"):
        mf.run_histology(cfg, tmp_path, tmp_path, echo=False)
    assert not any((tmp_path / "histology").iterdir())


# ---------------------------------------------------------------------------
# Canonical data (skipped unless the environment names it)
# ---------------------------------------------------------------------------

def test_canonical_panel_csvs_equal_the_310_exports(tmp_path):
    """Driver output = the files sent to the illustrator, by sha256."""
    missing = tpd._missing_canon()
    if missing:
        pytest.skip(f"canonical 310-slide inputs absent: {missing}")
    c = tpd.CANON
    rc, log = run(["--out-dir", str(tmp_path), "--tag", "310",
                   "--donor-csv", str(c["donor_csv"]), "--eval-csv", str(c["eval_csv"]),
                   "--counts-csv", str(c["counts_csv"]), "--predicted-counts", str(c["predicted_counts"]),
                   "--loo-main-dir", str(c["loo_main_dir"]), "--loo-ref-dir", str(c["loo_ref_dir"]),
                   "--classifier-params", str(c["classifier_params"]),
                   "--classifier-coefficients-csv", str(c["classifier_coefficients_csv"]),
                   "--timing-csv", str(c["timing_csv"]),
                   "--excluded-slides", str(c["excluded_slides"]),
                   "--slide-id-mapping-csv", str(c["mapping"]), "--slide-label-csv", str(c["mapping"])])
    assert rc == 0, log
    table = {}
    for line in c["data_exports_md"].read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `(Fig[^`]+\.csv)` \| [^|]+ \| `([0-9a-f]{64})`", line)
        if m:
            table[m.group(1)] = m.group(2)
    assert sorted(table) == sorted([tpd.export_name(n) for n in tpd.EXPECTED] + tpd.RETIRED_EXPORTS)
    for name in tpd.EXPECTED:
        got = tpd.sha(tmp_path / "panel_data" / name)
        old = tpd.export_name(name)
        assert got == tpd.sha(tpd.EXPECTED_DIR / old) == table[old], name
    missing_out = [str(p.relative_to(tmp_path)) for p in expected_outputs(tmp_path, "310") if not p.is_file()]
    assert missing_out == [], missing_out


@pytest.mark.parametrize("key,section", [("fig1", "figure1"), ("s3", "figS4"),
                                         ("ga", "graphical_abstract")])
def test_canonical_histology_md5(monkeypatch, tmp_path, key, section):
    """Driver + configuration reproduce the published render byte for byte.

    The configuration is built in memory from the regression manifest, and
    the driver runs with echo off, so no resolved private path is printed
    or written to a file.
    """
    manifest = thf._manifest()
    fig = manifest["figures"][key]
    resolve = thf._resolver(manifest)
    for read in fig["slide"]["reads"]:
        if not Path(read["rgba"]).is_file():
            pytest.skip("replay arrays absent")
    argv = [resolve(a) for a in fig["argv"] + fig.get("headline_argv", [])]
    for flag, value in zip(argv, argv[1:]):
        if flag in ("--wsi", "--xml", "--bone-mask", "--hovernet-json", "--predictions") \
                and not Path(value).exists():
            pytest.skip(f"canonical input for {flag} absent on this machine")
    replay = type("Replay", (thf._ReplaySlide,), {"spec": fig["slide"]})
    monkeypatch.setitem(sys.modules, "openslide", thf._fake_openslide(replay))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        written = mf.run_histology({section: {"extra_args": argv}}, tmp_path, tmp_path, echo=False)
    got = hashlib.md5(written[section].read_bytes()).hexdigest()
    assert got == fig["md5"], f"{key}: md5 {got} != published {fig['md5']}"
