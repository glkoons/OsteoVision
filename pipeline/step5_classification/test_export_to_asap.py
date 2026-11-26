"""Tests for ``tools/export_to_asap.py`` (Step 5 predictions to ASAP XML)."""
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tools/export_to_asap.py"
if not SCRIPT.is_file():  # inside the analysis container the tools are in /app/scripts
    SCRIPT = Path("/app/scripts/export_to_asap.py")


@pytest.fixture(scope="module")
def mod():
    if not SCRIPT.is_file():
        pytest.skip("export_to_asap.py not found")
    spec = importlib.util.spec_from_file_location("export_to_asap", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def output_dir(tmp_path):
    pred = tmp_path / "step5_classification" / "predictions"
    pred.mkdir(parents=True)
    pd.DataFrame({
        "slide_id": ["S1", "S1", "S1", "S2"],
        "pred_id": ["a", "b", "c", "d"],
        "x_wsi": [10.0, 20.5, 30.0, 40.0],
        "y_wsi": [11.0, 21.0, 31.25, 41.0],
        "bone_surface_dist_um": [1.0, 2.0, 3.0, 4.0],
        "predicted_label": ["osteoblast", "osteocyte", "lacuna_filtered", "osteocyte"],
        "predicted_prob": [0.9, 0.1, 0.2, 0.3],
    }).to_csv(pred / "predicted_nuclei.csv", index=False)
    return tmp_path


def _groups(path):
    root = ET.parse(path).getroot()
    declared = [g.get("Name") for g in root.find("AnnotationGroups")]
    dots = {}
    for a in root.find("Annotations"):
        assert a.get("Type") == "Dot"
        c = a.find("Coordinates/Coordinate")
        dots.setdefault(a.get("PartOfGroup"), []).append((float(c.get("X")), float(c.get("Y"))))
    return declared, dots


def test_one_file_per_slide_with_every_group_declared(mod, output_dir):
    assert mod.main(["--output-dir", str(output_dir)]) == 0
    asap = output_dir / "step5_classification" / "asap"
    assert sorted(p.name for p in asap.iterdir() if p.name.endswith("_predictions.xml")) == [
        "S1_predictions.xml", "S2_predictions.xml"]
    assert len(list(asap.iterdir())) == 6
    declared, dots = _groups(asap / "S1_predictions.xml")
    assert declared == [g[0] for g in mod.GROUPS]
    assert dots == {"Predicted osteoblasts": [(10.0, 11.0)],
                    "Predicted osteocytes": [(20.5, 21.0)],
                    "Predicted osteocytes removed by hematoxylin filter": [(30.0, 31.25)]}


def test_group_names_and_colors_differ_from_the_expert_annotations(mod):
    names = {g[0] for g in mod.GROUPS}
    colors = {g[1].lower() for g in mod.GROUPS}
    assert not names & {"Osteoblasts", "Osteocytes"}
    assert not colors & {"#ffff00", "#0000ff"}
    assert all(n.startswith("Predicted") for n in names)
    assert len(mod.GROUPS) == 3


def test_single_slide_and_unknown_slide(mod, output_dir):
    mod.main(["--output-dir", str(output_dir), "--slide", "S2"])
    asap = output_dir / "step5_classification" / "asap"
    assert sorted(p.name for p in asap.iterdir()) == [
        "S2_osteoblasts.xml", "S2_osteocytes.xml", "S2_predictions.xml"]
    with pytest.raises(SystemExit, match="not in"):
        mod.main(["--output-dir", str(output_dir), "--slide", "S9"])


def test_missing_table_names_the_path(mod, tmp_path):
    with pytest.raises(SystemExit, match="predicted_nuclei.csv"):
        mod.main(["--output-dir", str(tmp_path)])


def test_three_files_per_slide(mod, output_dir):
    asap = output_dir / "step5_classification" / "asap"
    mod.main(["--output-dir", str(output_dir), "--slide", "S1"])
    assert sorted(p.name for p in asap.iterdir()) == [
        "S1_osteoblasts.xml", "S1_osteocytes.xml", "S1_predictions.xml"]
    declared, dots = _groups(asap / "S1_osteoblasts.xml")
    assert declared == ["Predicted osteoblasts"] and list(dots) == ["Predicted osteoblasts"]
    declared, dots = _groups(asap / "S1_osteocytes.xml")
    assert declared == ["Predicted osteocytes", "Predicted osteocytes removed by hematoxylin filter"]
    assert sorted(dots) == declared
    full, _ = _groups(asap / "S1_predictions.xml")
    assert len(full) == 3
