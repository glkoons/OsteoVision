"""Checks for figS5_hematoxylin_histogram.py on a synthetic feature table."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("figS5", HERE / "figS5_hematoxylin_histogram.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def features(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "features.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pred_id", "H_mean", "bone_surface_dist_um", "in_band", "predicted_label"])
        for i in range(400):
            w.writerow([i, f"{rng.normal(-0.1, 0.1):.4f}", f"{rng.uniform(0, 120):.2f}", "True",
                        ["osteocyte", "", "osteoblast"][i % 3]])
        w.writerow([999, "0.9", "5", "False", "osteocyte"])  # outside the zone: never counted
    return path


def test_selection_counts_and_cutoff(mod, features, tmp_path):
    h, d, n_all = mod.load(features)
    assert n_all == 401
    assert len(h) == 267  # labels "osteocyte" and blank (filtered), inside the zone only
    out = tmp_path / "S5.png"
    s = mod.draw(h, d, out)
    assert out.stat().st_size > 10_000
    assert s["n_deep"] + s["n_surface"] == 267
    assert s["p5"] == pytest.approx(np.percentile(h, 5))
    assert s["n_below_p5"] == int((h < s["p5"]).sum())


def test_cutoff_label_rounds_with_a_true_minus(mod):
    assert mod.cutoff_label(-0.345461) == "\u22120.345"
    assert mod.cutoff_label(0.1239) == "0.124"


def test_step5_table_is_read_per_slide(mod, tmp_path):
    p = tmp_path / "predicted_nuclei.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "pred_id", "x_wsi", "y_wsi", "bone_surface_dist_um", "predicted_label",
                    "predicted_prob", "H_mean"])
        w.writerow(["S1", 1, 0, 0, 5, "osteocyte", 0.1, -0.1])
        w.writerow(["S1", 2, 0, 0, 50, "lacuna_filtered", 0.1, -0.5])
        w.writerow(["S1", 3, 0, 0, 5, "osteoblast", 0.9, 0.1])
        w.writerow(["S2", 4, 0, 0, 5, "osteocyte", 0.1, -0.2])
    h, d, n = mod.load(p, "S1")
    assert n == 3 and sorted(h.tolist()) == [-0.5, -0.1]


def test_cli_writes_panel_data(mod, features, tmp_path):
    pd_csv = tmp_path / "panel.csv"
    assert mod.main(["--features-csv", str(features), "--output", str(tmp_path / "f.png"),
                     "--panel-data", str(pd_csv)]) == 0
    rows = list(csv.DictReader(open(pd_csv)))
    assert len(rows) == 267
    assert {r["zone"] for r in rows} <= {"deep", "surface"}


def test_panel_data_writes_the_s5_csv_and_the_figure_reads_it(mod, features, tmp_path):
    import sys
    sys.path.insert(0, str(HERE))
    import panel_data as pdm
    donors = tmp_path / "donors.csv"
    donors.write_text("slide_id,donor_id,sex,age,block_id,section_id\nS1,D1,F,50,1,1\n", encoding="utf-8")
    out = tmp_path / "pd"
    assert pdm.main(["--out-dir", str(out), "--donor-csv", str(donors), "--panels", "S5",
                     "--s5-features-csv", str(features), "--tag", "310", "--strict"]) == 0
    csv_path = out / "FigS5_OsteocyteHematoxylin_310.csv"
    raw = csv_path.read_bytes()
    assert b"\r" not in raw
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert list(rows[0]) == ["Mean hematoxylin (OD)", "Distance to bone surface (\u00b5m)", "Zone", "Below 5th percentile"]
    assert len(rows) == 267
    h, d, _ = mod.load(features)
    h2, d2 = mod.load_panel_csv(csv_path)
    assert np.allclose(h, h2, atol=1e-6) and np.allclose(d, d2, atol=1e-3)
    p5 = np.percentile(h, 5)
    assert sum(int(r["Below 5th percentile"]) for r in rows) == int((h < p5).sum())
    assert mod.main(["--panel-csv", str(csv_path), "--output", str(tmp_path / "f.png")]) == 0
