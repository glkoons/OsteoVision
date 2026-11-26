"""
test_step5.py — Unit tests for step5_utils.py (cell-type classifier training)

Run with:
    pytest test_step5.py -v

All tests are self-contained — no real slide files or OpenSlide required.

Mocking strategy:
  - Synthetic ASAP XML, HoVerNet JSON, and slide-split CSV are written to
    tmp_path and read by the real parsing functions.
  - Matplotlib is monkeypatched in figure tests to avoid MKL crashes on
    Windows (same strategy as Step 7 tests).
  - Bone surface distance computation is monkeypatched to return synthetic
    values without needing real TIFFs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import yaml

import step5_utils
from step5_utils import (
    _lr_core,
    apply_surface_band_filter,
    assemble_feature_matrix,
    build_labeled_dataset,
    build_slide_dataset,
    compute_contour_morphology,
    evaluate_classifier,
    extract_asap_gt_dots,
    extract_hovernet_nuclei,
    greedy_match_1to1,
    load_config,
    load_slide_splits,
    normalize_cell_label,
    save_results,
    train_classifier,
)


# ============================================================================
# Helpers
# ============================================================================

MPP = 0.24  # µm/px used in all tests


def _make_config(tmp_path: Path, **overrides) -> Dict[str, Any]:
    cfg = {
        "splits_csv": str(tmp_path / "splits.csv"),
        "hovernet_root": str(tmp_path / "hovernet"),
        "xml_root": str(tmp_path / "xml"),
        "output_dir": str(tmp_path / "out"),
        "mpp_um_per_px": MPP,
        "match_radius_um": 10.0,
        "surface_band_um": 40.0,
        "seed": 42,
    }
    cfg.update(overrides)
    return cfg


def _write_config_yaml(tmp_path: Path, cfg: Dict[str, Any]) -> Path:
    p = tmp_path / "config.yaml"
    with p.open("w") as f:
        yaml.dump(cfg, f)
    return p


def _make_hovernet_json(
    path: Path,
    nuclei: list,  # list of dicts with x, y and optional contour
) -> None:
    """Write a minimal HoVerNet JSON with x/y format."""
    data = {str(i): nuc for i, nuc in enumerate(nuclei)}
    path.write_text(json.dumps(data))


def _make_asap_xml(
    path: Path,
    roi: tuple = (0.0, 0.0, 1000.0, 1000.0),  # x0, y0, w, h
    ocy_dots=((100.0, 100.0), (200.0, 200.0)),
    ob_dots=((150.0, 150.0),),
) -> None:
    """Write a minimal ASAP XML with ROI rectangle and GT dots."""
    x0, y0, w, h = roi
    x1, y1 = x0 + w, y0 + h
    lines = [
        '<?xml version="1.0"?>',
        "<ASAP_Annotations><Annotations>",
        '  <Annotation Type="Rectangle" PartOfGroup="roi">',
        "    <Coordinates>",
        f'      <Coordinate Order="0" X="{x0}" Y="{y0}"/>',
        f'      <Coordinate Order="1" X="{x1}" Y="{y0}"/>',
        f'      <Coordinate Order="2" X="{x1}" Y="{y1}"/>',
        f'      <Coordinate Order="3" X="{x0}" Y="{y1}"/>',
        "    </Coordinates>",
        "  </Annotation>",
    ]
    for x, y in ocy_dots:
        lines += [
            '  <Annotation Type="Dot" PartOfGroup="Osteocytes">',
            "    <Coordinates>",
            f'      <Coordinate Order="0" X="{x}" Y="{y}"/>',
            "    </Coordinates>",
            "  </Annotation>",
        ]
    for x, y in ob_dots:
        lines += [
            '  <Annotation Type="Dot" PartOfGroup="Osteoblasts">',
            "    <Coordinates>",
            f'      <Coordinate Order="0" X="{x}" Y="{y}"/>',
            "    </Coordinates>",
            "  </Annotation>",
        ]
    lines += ["</Annotations></ASAP_Annotations>"]
    path.write_text("\n".join(lines))


def _make_slide_files(
    tmp_path: Path,
    slide_id: str = "slide01",
    split: str = "train",
) -> Dict[str, Path]:
    """Create synthetic slide input files and return their paths."""
    hov_dir = tmp_path / "hovernet"
    xml_dir = tmp_path / "xml"
    hov_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)

    json_path = hov_dir / f"{slide_id}.json"
    xml_path = xml_dir / f"{slide_id}.xml"

    # GT dots at WSI px: osteocyte at (100,100), (200,200); osteoblast at (150,150)
    # HoVerNet preds: 2 very close to GT (within 5px = 1.2 µm), 1 far away
    _make_hovernet_json(json_path, [
        {"x": 100.5, "y": 100.5},   # TP — will match osteocyte at (100,100)
        {"x": 150.3, "y": 150.3},   # TP — will match osteoblast at (150,150)
        {"x": 500.0, "y": 500.0},   # FP — no GT nearby
    ])
    _make_asap_xml(xml_path,
                   ocy_dots=[(100.0, 100.0), (200.0, 200.0)],
                   ob_dots=[(150.0, 150.0)])

    splits_path = tmp_path / "splits.csv"
    pd.DataFrame([{"slide_id": slide_id, "split": split}]).to_csv(
        splits_path, index=False
    )

    return {
        "slide_id": slide_id, "split": split,
        "json_path": json_path, "xml_path": xml_path,
        "splits_path": splits_path,
    }


def _make_labeled_df(
    n_ocy: int = 30,
    n_ob: int = 10,
    splits=("train", "test"),
) -> pd.DataFrame:
    """Return a synthetic labeled_df for classifier tests."""
    np.random.seed(42)
    rows = []
    labels = (["osteocyte"] * n_ocy) + (["osteoblast"] * n_ob)
    for i, lbl in enumerate(labels):
        rows.append({
            "slide_id": f"slide{i:03d}",
            "split": splits[i % len(splits)],
            "pred_id": str(i),
            "x_wsi": float(i * 10),
            "y_wsi": float(i * 5),
            "gt_label": lbl,
            "match_dist_um": float(np.random.uniform(0, 5)),
            # Surface distance: osteoblasts near surface (low), osteocytes higher
            "bone_surface_dist_um": (
                float(np.random.uniform(0, 20)) if lbl == "osteoblast"
                else float(np.random.uniform(10, 40))
            ),
        })
    return pd.DataFrame(rows)


# ============================================================================
# TestLoadConfig
# ============================================================================

class TestLoadConfig:
    def test_loads_valid_config(self, tmp_path):
        cfg = _make_config(tmp_path)
        path = _write_config_yaml(tmp_path, cfg)
        loaded = load_config(path)
        assert loaded["match_radius_um"] == 10.0
        assert loaded["mpp_um_per_px"] == MPP
        assert loaded["seed"] == 42

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "no_such_config.yaml")

    def test_missing_required_key_raises(self, tmp_path):
        path = _write_config_yaml(tmp_path, {"splits_csv": "/x"})
        with pytest.raises(KeyError, match="missing required keys"):
            load_config(path)

    def test_defaults_applied(self, tmp_path):
        cfg = _make_config(tmp_path)
        path = _write_config_yaml(tmp_path, cfg)
        loaded = load_config(path)
        assert loaded["surface_band_um"] == 40.0
        assert loaded["bone_label"] == 2
        assert loaded["target_mpp"] == 4.0
        assert loaded["classifier_type"] == "logistic"


# ============================================================================
# TestLoadSlideSplits
# ============================================================================

class TestLoadSlideSplits:
    def test_loads_valid_csv(self, tmp_path):
        p = tmp_path / "splits.csv"
        pd.DataFrame([
            {"slide_id": "s1", "split": "train"},
            {"slide_id": "s2", "split": "test"},
        ]).to_csv(p, index=False)
        df = load_slide_splits(p)
        assert len(df) == 2
        assert set(df.columns) >= {"slide_id", "split"}

    def test_missing_column_raises(self, tmp_path):
        p = tmp_path / "splits.csv"
        pd.DataFrame([{"slide_id": "s1"}]).to_csv(p, index=False)
        with pytest.raises(ValueError, match="Missing"):
            load_slide_splits(p)


# ============================================================================
# TestNormalizeCellLabel
# ============================================================================

class TestNormalizeCellLabel:
    @pytest.mark.parametrize("text,expected", [
        ("Osteocytes", "osteocyte"),
        ("osteocyte", "osteocyte"),
        ("OSTEOCYT", "osteocyte"),
        ("Osteoblasts", "osteoblast"),
        ("osteoblast", "osteoblast"),
        ("OSTEOBLAST", "osteoblast"),
        ("ROI", None),
        ("", None),
        (None, None),
        ("marrow", None),
    ])
    def test_label_variants(self, text, expected):
        assert normalize_cell_label(text) == expected


# ============================================================================
# TestExtractHovernetNuclei
# ============================================================================

class TestExtractHovernetNuclei:
    def test_scalar_xy_format(self, tmp_path):
        p = tmp_path / "test.json"
        _make_hovernet_json(p, [
            {"x": 100.0, "y": 200.0},
            {"x": 300.0, "y": 400.0},
        ])
        df = extract_hovernet_nuclei(p, mpp_um_per_px=MPP)
        assert len(df) == 2
        assert "x_wsi" in df.columns
        assert "x_um" in df.columns
        assert df["x_um"].iloc[0] == pytest.approx(100.0 * MPP)

    def test_um_conversion(self, tmp_path):
        p = tmp_path / "test.json"
        _make_hovernet_json(p, [{"x": 1000.0, "y": 2000.0}])
        df = extract_hovernet_nuclei(p, mpp_um_per_px=0.5)
        assert df["x_um"].iloc[0] == pytest.approx(500.0)
        assert df["y_um"].iloc[0] == pytest.approx(1000.0)

    def test_contour_extracted_when_present(self, tmp_path):
        p = tmp_path / "test.json"
        contour = [[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]
        _make_hovernet_json(p, [{"x": 10.0, "y": 10.0, "contour": contour}])
        df = extract_hovernet_nuclei(p, mpp_um_per_px=MPP)
        assert df["contour"].iloc[0] is not None

    def test_no_nuclei_raises(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("{}")
        with pytest.raises(ValueError, match="no valid nuclei"):
            extract_hovernet_nuclei(p, mpp_um_per_px=MPP)

    def test_non_dict_json_raises(self, tmp_path):
        p = tmp_path / "list.json"
        p.write_text("[1, 2, 3]")
        with pytest.raises(ValueError, match="expected top-level dict"):
            extract_hovernet_nuclei(p, mpp_um_per_px=MPP)


# ============================================================================
# TestExtractAsapGtDots
# ============================================================================

class TestExtractAsapGtDots:
    def test_parses_osteocyte_and_osteoblast(self, tmp_path):
        xml_path = tmp_path / "slide.xml"
        _make_asap_xml(xml_path,
                       ocy_dots=[(100.0, 100.0), (200.0, 200.0)],
                       ob_dots=[(300.0, 300.0)])
        df = extract_asap_gt_dots(xml_path, mpp_um_per_px=MPP)
        assert len(df) == 3
        assert set(df["gt_label"]) == {"osteocyte", "osteoblast"}

    def test_um_conversion(self, tmp_path):
        xml_path = tmp_path / "slide.xml"
        _make_asap_xml(xml_path, ocy_dots=[(1000.0, 2000.0)], ob_dots=[])
        df = extract_asap_gt_dots(xml_path, mpp_um_per_px=0.5)
        assert df["x_um"].iloc[0] == pytest.approx(500.0)
        assert df["y_um"].iloc[0] == pytest.approx(1000.0)

    def test_no_dots_raises(self, tmp_path):
        xml_path = tmp_path / "nodots.xml"
        xml_path.write_text(
            '<?xml version="1.0"?>'
            '<ASAP_Annotations><Annotations>'
            '<Annotation Type="Rectangle" PartOfGroup="roi">'
            '<Coordinates>'
            '<Coordinate Order="0" X="0" Y="0"/>'
            '<Coordinate Order="1" X="100" Y="0"/>'
            '<Coordinate Order="2" X="100" Y="100"/>'
            '<Coordinate Order="3" X="0" Y="100"/>'
            '</Coordinates></Annotation>'
            '</Annotations></ASAP_Annotations>'
        )
        with pytest.raises(ValueError, match="no osteocyte/osteoblast"):
            extract_asap_gt_dots(xml_path, mpp_um_per_px=MPP)


# ============================================================================
# TestComputeContourMorphology
# ============================================================================

class TestComputeContourMorphology:
    def test_square_contour(self):
        # 10×10 square
        contour = [[0, 0], [10, 0], [10, 10], [0, 10]]
        morph = compute_contour_morphology(contour)
        assert morph["area_px2"] == pytest.approx(100.0, abs=1.0)
        assert morph["perimeter_px"] == pytest.approx(40.0, abs=1.0)
        # circularity of square ≈ 0.785
        assert 0.7 < morph["circularity"] < 0.9

    def test_circle_like_high_circularity(self):
        # Approximate circle with many points
        n = 64
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = 10.0
        contour = [[float(r * np.cos(a)), float(r * np.sin(a))] for a in angles]
        morph = compute_contour_morphology(contour)
        # Circularity should be close to 1.0 for a circle
        assert morph["circularity"] > 0.95

    def test_degenerate_contour_returns_nan(self):
        morph = compute_contour_morphology([[0, 0], [1, 0]])  # only 2 points
        assert all(math.isnan(v) for v in morph.values())

    def test_bbox_eccentricity_square_is_one(self):
        contour = [[0, 0], [10, 0], [10, 10], [0, 10]]
        morph = compute_contour_morphology(contour)
        assert morph["bbox_eccentricity"] == pytest.approx(1.0, abs=0.01)


# ============================================================================
# TestGreedyMatch
# ============================================================================

class TestGreedyMatch1to1:
    def _um(self, pts):
        return np.array(pts, dtype=float)

    def test_perfect_match(self):
        preds = self._um([[0, 0], [10, 0], [20, 0]])
        gt = self._um([[0.5, 0], [10.5, 0], [20.5, 0]])
        matches = greedy_match_1to1(preds, gt, radius_um=5.0)
        assert len(matches) == 3
        dists = [d for _, _, d in matches]
        assert all(d <= 5.0 for d in dists)

    def test_no_gt(self):
        assert greedy_match_1to1(self._um([[0, 0]]), self._um([]), 5.0) == []

    def test_no_preds(self):
        assert greedy_match_1to1(self._um([]), self._um([[0, 0]]), 5.0) == []

    def test_outside_radius_not_matched(self):
        preds = self._um([[0, 0]])
        gt = self._um([[20, 0]])  # 20 µm away
        matches = greedy_match_1to1(preds, gt, radius_um=10.0)
        assert matches == []

    def test_exact_radius_boundary_is_match(self):
        # Locked match radius is 10 µm (methods.md §7.2). At distance ==
        # radius the comparison must be inclusive (<=), not exclusive (<).
        preds = self._um([[0, 0]])
        gt = self._um([[10, 0]])
        matches = greedy_match_1to1(preds, gt, radius_um=10.0)
        assert len(matches) == 1

    def test_just_beyond_radius_is_no_match(self):
        preds = self._um([[0, 0]])
        gt = self._um([[10.0001, 0]])
        assert greedy_match_1to1(preds, gt, radius_um=10.0) == []

    def test_one_to_one_constraint(self):
        # Two preds near same GT — only one should match
        preds = self._um([[0.5, 0], [1.0, 0]])
        gt = self._um([[0, 0]])
        matches = greedy_match_1to1(preds, gt, radius_um=5.0)
        assert len(matches) == 1

    def test_greedy_prefers_closest(self):
        preds = self._um([[1, 0], [3, 0]])
        gt = self._um([[0, 0]])
        matches = greedy_match_1to1(preds, gt, radius_um=5.0)
        assert len(matches) == 1
        pi, _, _ = matches[0]
        assert pi == 0  # pred at [1,0] is closer than [3,0]


# ============================================================================
# TestBuildSlideDataset
# ============================================================================

class TestBuildSlideDataset:
    def test_returns_matched_rows(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        df = build_slide_dataset(
            slide_id=sf["slide_id"], split=sf["split"],
            json_path=sf["json_path"], xml_path=sf["xml_path"],
            mpp_um_per_px=MPP, match_radius_um=10.0,
        )
        # preds at (100.5,100.5) and (150.3,150.3) should match GT at (100,100) and (150,150)
        assert len(df) == 2

    def test_output_columns(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        df = build_slide_dataset(
            slide_id=sf["slide_id"], split=sf["split"],
            json_path=sf["json_path"], xml_path=sf["xml_path"],
            mpp_um_per_px=MPP, match_radius_um=10.0,
        )
        for col in ["slide_id", "split", "pred_id", "x_wsi", "y_wsi",
                    "gt_id", "gt_label", "match_dist_um"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_labels_correct(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        df = build_slide_dataset(
            slide_id=sf["slide_id"], split=sf["split"],
            json_path=sf["json_path"], xml_path=sf["xml_path"],
            mpp_um_per_px=MPP, match_radius_um=10.0,
        )
        labels = set(df["gt_label"])
        assert "osteocyte" in labels
        assert "osteoblast" in labels

    def test_no_duplicate_pred_ids(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        df = build_slide_dataset(
            slide_id=sf["slide_id"], split=sf["split"],
            json_path=sf["json_path"], xml_path=sf["xml_path"],
            mpp_um_per_px=MPP, match_radius_um=10.0,
        )
        assert not df["pred_id"].duplicated().any()

    def test_match_dist_within_radius(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        df = build_slide_dataset(
            slide_id=sf["slide_id"], split=sf["split"],
            json_path=sf["json_path"], xml_path=sf["xml_path"],
            mpp_um_per_px=MPP, match_radius_um=10.0,
        )
        assert (df["match_dist_um"] <= 10.0).all()


# ============================================================================
# TestBuildLabeledDataset
# ============================================================================

class TestBuildLabeledDataset:
    def test_full_run(self, tmp_path):
        sf = _make_slide_files(tmp_path)
        cfg = _make_config(tmp_path)
        labeled = build_labeled_dataset(cfg)
        assert len(labeled) > 0
        assert "gt_label" in labeled.columns
        assert "slide_id" in labeled.columns

    def test_missing_json_skipped(self, tmp_path, caplog):
        import logging
        sf = _make_slide_files(tmp_path, slide_id="slide01")
        # Add a second slide row that points to a missing JSON
        splits = pd.read_csv(sf["splits_path"])
        new_row = pd.DataFrame([{
            "slide_id": "missing_slide", "split": "train"
        }])
        pd.concat([splits, new_row]).to_csv(sf["splits_path"], index=False)
        cfg = _make_config(tmp_path)
        with caplog.at_level(logging.WARNING):
            labeled = build_labeled_dataset(cfg)
        assert "Missing HoVerNet JSON" in caplog.text
        assert len(labeled) > 0  # slide01 still produces rows

    def test_no_slides_raises(self, tmp_path):
        # Write a splits CSV with a batch that has no files
        splits_path = tmp_path / "splits.csv"
        pd.DataFrame([{"slide_id": "none", "split": "train"}]).to_csv(
            splits_path, index=False
        )
        cfg = _make_config(tmp_path)
        with pytest.raises(RuntimeError, match="No matched nuclei"):
            build_labeled_dataset(cfg)


# ============================================================================
# TestApplySurfaceBandFilter
# ============================================================================

class TestApplySurfaceBandFilter:
    def test_filters_by_distance(self):
        df = pd.DataFrame({
            "bone_surface_dist_um": [10.0, 30.0, 45.0, np.nan],
            "gt_label": ["osteocyte"] * 4,
        })
        filtered = apply_surface_band_filter(df, 40.0)
        assert len(filtered) == 2  # 10 and 30 pass; 45 and NaN excluded

    def test_all_pass(self):
        df = pd.DataFrame({"bone_surface_dist_um": [5.0, 15.0, 39.9], "gt_label": ["osteocyte"] * 3})
        assert len(apply_surface_band_filter(df, 40.0)) == 3

    def test_all_fail(self):
        df = pd.DataFrame({"bone_surface_dist_um": [50.0, 100.0], "gt_label": ["osteocyte"] * 2})
        assert len(apply_surface_band_filter(df, 40.0)) == 0

    def test_no_surface_dist_column_returns_unchanged(self, caplog):
        import logging
        df = pd.DataFrame({"gt_label": ["osteocyte", "osteoblast"]})
        with caplog.at_level(logging.WARNING):
            result = apply_surface_band_filter(df, 40.0)
        assert len(result) == 2  # unchanged
        assert "surface filter skipped" in caplog.text


# ============================================================================
# TestAssembleFeatureMatrix
# ============================================================================

class TestAssembleFeatureMatrix:
    def test_surface_dist_included(self):
        df = _make_labeled_df()
        X, y, names = assemble_feature_matrix(df, use_surface_dist=True,
                                               use_morphology=False)
        assert "bone_surface_dist_um" in names
        assert len(X) == len(df)

    def test_labels_binary(self):
        df = _make_labeled_df()
        _, y, _ = assemble_feature_matrix(df, use_surface_dist=True,
                                           use_morphology=False)
        assert set(y.unique()) <= {0, 1}
        # osteoblast = 1
        osteoblast_rows = df["gt_label"] == "osteoblast"
        assert (y[osteoblast_rows] == 1).all()

    def test_nan_imputed(self):
        df = _make_labeled_df()
        df.loc[df.index[:5], "bone_surface_dist_um"] = np.nan
        X, _, _ = assemble_feature_matrix(df, use_surface_dist=True,
                                           use_morphology=False)
        assert not X["bone_surface_dist_um"].isna().any()

    def test_morphology_columns_if_present(self):
        df = _make_labeled_df()
        df["area_px2"] = 50.0
        df["circularity"] = 0.8
        X, _, names = assemble_feature_matrix(df, use_surface_dist=False,
                                               use_morphology=True)
        assert "area_px2" in names
        assert "circularity" in names

    def test_intensity_included_when_requested(self):
        """use_intensity=True with all 5 columns present returns them in the feature matrix."""
        df = _make_labeled_df()
        for c in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
            df[c] = 0.5
        X, _, names = assemble_feature_matrix(
            df,
            use_surface_dist=False,
            use_morphology=False,
            use_intensity=True,
        )
        assert {"H_mean", "H_std", "E_mean", "E_std", "HE_ratio"} <= set(names)
        assert X.shape[1] == 5

    def test_intensity_omitted_by_default(self):
        """use_intensity defaults to False — intensity cols are NOT picked up even if present in df."""
        df = _make_labeled_df()
        for c in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
            df[c] = 0.5
        X, _, names = assemble_feature_matrix(
            df, use_surface_dist=True, use_morphology=False
        )
        assert "H_mean" not in names
        assert X.shape[1] == 1  # only bone_surface_dist_um

    def test_intensity_missing_cols_raises(self):
        """use_intensity=True with any intensity column missing raises ValueError."""
        df = _make_labeled_df()
        # Deliberately include only 4 of the 5 intensity columns
        for c in ("H_mean", "H_std", "E_mean", "E_std"):
            df[c] = 0.5
        with pytest.raises(ValueError, match="HE_ratio"):
            assemble_feature_matrix(
                df,
                use_surface_dist=False,
                use_morphology=False,
                use_intensity=True,
            )

    def test_intensity_all_cols_missing_raises(self):
        """use_intensity=True with no intensity columns at all raises ValueError with a guidance message."""
        df = _make_labeled_df()
        with pytest.raises(ValueError, match="step5_add_intensity"):
            assemble_feature_matrix(
                df,
                use_surface_dist=False,
                use_morphology=False,
                use_intensity=True,
            )


# ============================================================================
# TestAddIntensityPerSlide
# ============================================================================

class TestAddIntensityPerSlide:
    """Coverage for the new notebook-facing intensity-extraction wrapper."""

    def test_raises_without_wsi_root(self):
        """add_intensity_per_slide requires cfg['wsi_root'] — missing => ValueError."""
        from step5_utils import add_intensity_per_slide

        df = _make_labeled_df()
        cfg = {}  # no wsi_root
        with pytest.raises(ValueError, match="wsi_root"):
            add_intensity_per_slide(df, cfg)

    def test_raises_with_null_wsi_root(self):
        """A null wsi_root (the config template's unset placeholder) also raises."""
        from step5_utils import add_intensity_per_slide

        df = _make_labeled_df()
        cfg = {"wsi_root": None}
        with pytest.raises(ValueError, match="wsi_root"):
            add_intensity_per_slide(df, cfg)


# ============================================================================
# TestTrainClassifier
# ============================================================================

class TestTrainClassifier:
    def test_trains_successfully(self):
        df = _make_labeled_df()
        X, y, _ = assemble_feature_matrix(df, use_surface_dist=True,
                                           use_morphology=False)
        model = train_classifier(X, y, seed=42)
        assert hasattr(model, "predict")
        assert _lr_core(model).coef_.shape[1] == X.shape[1]

    def test_empty_features_raises(self):
        X = pd.DataFrame()
        y = pd.Series([0, 1])
        with pytest.raises(ValueError, match="empty"):
            train_classifier(X, y, seed=42)

    def test_reproducible_with_same_seed(self):
        df = _make_labeled_df()
        X, y, _ = assemble_feature_matrix(df, use_surface_dist=True,
                                           use_morphology=False)
        m1 = train_classifier(X, y, seed=99)
        m2 = train_classifier(X, y, seed=99)
        np.testing.assert_array_equal(_lr_core(m1).coef_, _lr_core(m2).coef_)


# ============================================================================
# TestEvaluateClassifier
# ============================================================================

class TestEvaluateClassifier:
    def _fit_and_eval(self, n_ocy=40, n_ob=15):
        df = _make_labeled_df(n_ocy=n_ocy, n_ob=n_ob)
        X, y, _ = assemble_feature_matrix(df, use_surface_dist=True,
                                           use_morphology=False)
        train_mask = df["split"] == "train"
        test_mask = df["split"] == "test"
        model = train_classifier(X[train_mask], y[train_mask], seed=42)
        return evaluate_classifier(model, X[test_mask], y[test_mask])

    def test_returns_expected_keys(self):
        metrics = self._fit_and_eval()
        for key in ["roc_auc", "balanced_accuracy", "classification_report",
                    "confusion_matrix", "y_pred", "y_prob"]:
            assert key in metrics

    def test_roc_auc_in_range(self):
        metrics = self._fit_and_eval()
        assert 0.0 <= metrics["roc_auc"] <= 1.0

    def test_balanced_accuracy_in_range(self):
        metrics = self._fit_and_eval()
        assert 0.0 <= metrics["balanced_accuracy"] <= 1.0

    def test_confusion_matrix_shape(self):
        metrics = self._fit_and_eval()
        assert metrics["confusion_matrix"].shape == (2, 2)

    def test_y_prob_in_zero_one(self):
        metrics = self._fit_and_eval()
        assert (metrics["y_prob"] >= 0).all() and (metrics["y_prob"] <= 1).all()


# ============================================================================
# TestSaveResults
# ============================================================================

class TestSaveResults:
    def test_writes_csv(self, tmp_path):
        df = _make_labeled_df()
        X, y, names = assemble_feature_matrix(df, use_surface_dist=True,
                                               use_morphology=False)
        train_mask = df["split"] == "train"
        test_mask = df["split"] == "test"
        model = train_classifier(X[train_mask], y[train_mask], seed=42)
        metrics = evaluate_classifier(model, X[test_mask], y[test_mask])
        path = save_results(metrics, names, model, tmp_path)
        assert path.exists()
        saved = pd.read_csv(path)
        assert "metric" in saved.columns
        assert "value" in saved.columns
        assert "roc_auc" in saved["metric"].values

    def test_creates_output_dir(self, tmp_path):
        df = _make_labeled_df()
        X, y, names = assemble_feature_matrix(df, use_surface_dist=True,
                                               use_morphology=False)
        model = train_classifier(X, y, seed=42)
        metrics = evaluate_classifier(model, X, y)
        new_dir = tmp_path / "nested" / "dir"
        save_results(metrics, names, model, new_dir)
        assert new_dir.exists()


# ============================================================================
# TestFigures — monkeypatch matplotlib to avoid MKL crashes on Windows
# ============================================================================

@pytest.fixture
def stub_matplotlib(monkeypatch):
    """Replace plt.subplots with a stub that writes a minimal PNG on savefig."""
    import matplotlib.pyplot as plt_mod

    def _fake_subplots(*args, **kwargs):
        fig = MagicMock()

        def _fake_savefig(path, **kw):
            Path(str(path)).write_bytes(b"\x89PNG\r\n\x1a\n")

        fig.savefig = _fake_savefig
        fig.tight_layout = MagicMock()
        fig.colorbar = MagicMock()
        ax = MagicMock()
        return fig, ax

    monkeypatch.setattr(plt_mod, "subplots", _fake_subplots)
    monkeypatch.setattr(plt_mod, "close", MagicMock())


class TestPlotRocCurve:
    def test_saves_png(self, tmp_path, stub_matplotlib):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.4, 0.6, 0.8, 0.3, 0.9])
        path = step5_utils.plot_roc_curve(y_true, y_prob, 0.85, tmp_path, figure_dpi=72)
        assert path.exists()
        assert path.suffix == ".png"


class TestPlotConfusionMatrix:
    def test_saves_png(self, tmp_path, stub_matplotlib):
        cm = np.array([[10, 2], [3, 8]])
        path = step5_utils.plot_confusion_matrix(
            cm, ("osteocyte", "osteoblast"), tmp_path, figure_dpi=72
        )
        assert path.exists()


class TestPlotFeatureImportance:
    def test_saves_png(self, tmp_path, stub_matplotlib):
        df = _make_labeled_df()
        X, y, names = assemble_feature_matrix(df, use_surface_dist=True,
                                               use_morphology=False)
        model = train_classifier(X, y, seed=42)
        path = step5_utils.plot_feature_importance(model, names, tmp_path, figure_dpi=72)
        assert path.exists()


# ============================================================================
# TestAddBoneSurfaceDistances — monkeypatch to avoid needing real TIFFs
# ============================================================================

class TestAddBoneSurfaceDistances:
    def test_nan_when_no_masks_root(self, tmp_path):
        df = _make_labeled_df(n_ocy=5, n_ob=3)
        cfg = _make_config(tmp_path)
        cfg["masks_root"] = None
        result = step5_utils.add_bone_surface_distances(df, cfg)
        assert "bone_surface_dist_um" in result.columns
        assert result["bone_surface_dist_um"].isna().all()

    def test_nan_when_no_wsi_root(self, tmp_path):
        df = _make_labeled_df(n_ocy=5, n_ob=3)
        cfg = _make_config(tmp_path)
        cfg["masks_root"] = str(tmp_path)
        cfg["wsi_root"] = None
        result = step5_utils.add_bone_surface_distances(df, cfg)
        assert result["bone_surface_dist_um"].isna().all()

    def test_distances_injected_when_mocked(self, tmp_path):
        """Verify that computed distances are inserted into the DataFrame."""
        df = _make_labeled_df(n_ocy=4, n_ob=2)
        df["slide_id"] = "slide01"
        cfg = _make_config(tmp_path)
        cfg["masks_root"] = str(tmp_path / "masks")
        cfg["wsi_root"] = str(tmp_path / "wsi")

        # Mock _parse_roi_rectangle and get_surface_distances_for_nuclei
        with (
            patch.object(step5_utils, "_parse_roi_rectangle",
                         return_value=(0.0, 0.0, 1000.0, 1000.0)),
            patch.object(step5_utils, "get_surface_distances_for_nuclei",
                         return_value=np.full(6, 15.0)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = step5_utils.add_bone_surface_distances(df, cfg)

        assert result["bone_surface_dist_um"].notna().any()
