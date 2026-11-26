"""Tests: no donor from the slide name.

Six shipping scripts used to derive the donor of a slide from its name when the
input had no ``donor_id`` column. On public slide IDs (``BONE_0001`` to
``BONE_0310``) that rule makes every slide its own donor, so a
leave-one-donor-out analysis silently becomes leave-one-slide-out. The scripts
now stop with a clear message unless a ``donor_id`` column or a donor table
(``--donor-csv``) is given. One test per script, plus a check that the donor
table reproduces the fold and permutation order of the published runs.

All slide IDs here are synthetic public-form IDs; donor IDs are bare numbers.
"""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = (REPO / "paper/analyses/step6_loo_cv.py").parent
sys.path.insert(0, str(SCRIPTS_DIR))

MESSAGE = "A donor_id column or the donor table is required"


def _labeled(n_slides: int = 6, per_slide: int = 30, seed: int = 0) -> pd.DataFrame:
    """Synthetic per-nucleus table keyed by public-form slide IDs, no donor_id."""
    rng = np.random.default_rng(seed)
    slides = np.repeat([f"BONE_{i:04d}" for i in range(1, n_slides + 1)], per_slide)
    n = len(slides)
    base = rng.normal(size=n)
    return pd.DataFrame({
        "slide_id": slides,
        "gt_label": np.where(base > 0, "osteoblast", "osteocyte"),
        "bone_surface_dist_um": base + rng.normal(scale=0.5, size=n),
        "area_px2": rng.normal(size=n),
        "circularity": rng.normal(size=n),
        "bbox_eccentricity": rng.normal(size=n),
    })


def _donor_table(path: Path, n_slides: int = 6) -> Path:
    """Write a donor table that puts two slides under each donor (1, 2, 3)."""
    pd.DataFrame({
        "slide_id": [f"BONE_{i:04d}" for i in range(1, n_slides + 1)],
        "donor_id": [str((i - 1) // 2 + 1) for i in range(1, n_slides + 1)],
    }).to_csv(path, index=False)
    return path


def test_step6_loo_cv_requires_donor(tmp_path):
    """step6_loo_cv.py stops without donor_id; with the table it uses 3 donors, not 6 slides."""
    pytest.importorskip("sklearn")
    import step6_loo_cv

    csv = tmp_path / "labeled.csv"
    _labeled().to_csv(csv, index=False)
    with pytest.raises(SystemExit, match=MESSAGE):
        step6_loo_cv.main(["--labeled-csv", str(csv), "--skip-permutation",
                           "--output-dir", str(tmp_path / "out_a")])

    donors = _donor_table(tmp_path / "donors.csv")
    out = tmp_path / "out_b"
    assert step6_loo_cv.main(["--labeled-csv", str(csv), "--donor-csv", str(donors),
                              "--skip-permutation", "--standardize",
                              "--output-dir", str(out)]) == 0
    assert int(pd.read_csv(out / "loo_cv_summary.csv")["n_donors"].iloc[0]) == 3
    assert len(pd.read_csv(out / "loo_cv_per_fold.csv")) == 3


def test_text_donor_ids_keep_published_permutation_order():
    """Bare-number text donor IDs give the same permutation null as the old prefixed labels.

    The published runs grouped by text labels of the form ``<prefix>_<n>``; the
    donor table gives ``<n>`` as text. Both sort lexicographically in the same
    order (1, 11, 2, 3), so the random-number stream, and therefore the null
    distribution, is unchanged.
    """
    pytest.importorskip("sklearn")
    from step6_loo_cv import permutation_null

    df = _labeled(n_slides=8, per_slide=25, seed=3)
    numbers = ["1", "1", "11", "11", "2", "2", "3", "3"]
    by_slide = dict(zip([f"BONE_{i:04d}" for i in range(1, 9)], numbers))
    bare = df.assign(donor_id=df["slide_id"].map(by_slide))
    prefixed = df.assign(donor_id="BONE_" + bare["donor_id"])
    feats = ["bone_surface_dist_um", "area_px2", "circularity", "bbox_eccentricity"]
    a = permutation_null(bare, feats, True, 5, 1337)
    b = permutation_null(prefixed, feats, True, 5, 1337)
    np.testing.assert_array_equal(a, b)


def test_step6_donor_diagnostic_requires_donor(tmp_path):
    """step6_donor_diagnostic.py stops without donor_id; works with the table."""
    pytest.importorskip("scipy")
    import step6_donor_diagnostic

    csv = tmp_path / "labeled.csv"
    _labeled().to_csv(csv, index=False)
    with pytest.raises(SystemExit, match=MESSAGE):
        step6_donor_diagnostic.main(["--labeled-csv", str(csv),
                                     "--output-dir", str(tmp_path / "a")])
    donors = _donor_table(tmp_path / "donors.csv")
    assert step6_donor_diagnostic.main(["--labeled-csv", str(csv),
                                        "--donor-csv", str(donors),
                                        "--output-dir", str(tmp_path / "b")]) == 0
    assert len(pd.read_csv(tmp_path / "b" / "donor_summary.csv")) == 3


def test_radius_sensitivity_sweep_requires_donor(tmp_path):
    """radius_sensitivity_sweep.py stops before the sweep when no donor table is given."""
    import radius_sensitivity_sweep

    with pytest.raises(SystemExit, match=MESSAGE):
        radius_sensitivity_sweep.main([
            "--step4-config", str(tmp_path / "s4.yaml"),
            "--step5-config", str(tmp_path / "s5.yaml"),
            "--output-dir", str(tmp_path / "out"),
        ])
    assert not (tmp_path / "out").exists()


def test_band_sensitivity_sweep_requires_donor(tmp_path):
    """band_sensitivity_sweep.py stops before any band runs; with the table it passes it on.

    Without the check, every step6_loo_cv.py subprocess would stop and the
    sweep would write an empty summary (the script catches the failures).
    """
    pytest.importorskip("sklearn")
    import band_sensitivity_sweep

    csv = tmp_path / "labeled.csv"
    _labeled().to_csv(csv, index=False)
    with pytest.raises(SystemExit, match=MESSAGE):
        band_sensitivity_sweep.main(["--labeled-csv", str(csv),
                                     "--output-dir", str(tmp_path / "a")])
    assert not (tmp_path / "a").exists()

    donors = _donor_table(tmp_path / "donors.csv")
    band_sensitivity_sweep.main(["--labeled-csv", str(csv), "--donor-csv", str(donors),
                                 "--output-dir", str(tmp_path / "b"), "--bands", "40",
                                 "--n-perm", "0", "--feature-sets", "4feat"])
    summary = pd.read_csv(tmp_path / "b" / "band_sensitivity_summary.csv")
    assert len(summary) == 1 and int(summary["n_donors"].iloc[0]) == 3


def test_analyzed_area_profile_requires_donor(tmp_path):
    """analyzed_area_profile.py stops when neither the model input nor a table gives the donor."""
    import analyzed_area_profile

    slides = [f"BONE_{i:04d}" for i in range(1, 5)]
    pd.DataFrame({"slide_id": slides, "bone_area_mm2": [1.0, 2.0, 3.0, 4.0],
                  "spacing_um_per_px": 0.24, "read_level": 0}).to_csv(
        tmp_path / "bone_area.csv", index=False)
    pd.DataFrame({"slide_id": slides, "bone_area_mm2": [1.0, 2.0, 3.0, 4.0],
                  "Osteocytes": 10, "Osteoblasts": 5}).to_csv(
        tmp_path / "counts.csv", index=False)
    pd.DataFrame({"slide_id": slides, "roi_area_px": 1e8}).to_csv(
        tmp_path / "roi.csv", index=False)
    args = ["--bone-area-csv", str(tmp_path / "bone_area.csv"),
            "--counts-csv", str(tmp_path / "counts.csv"),
            "--roi-csv", str(tmp_path / "roi.csv"),
            "--outdir", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match=MESSAGE):
        analyzed_area_profile.main(args)
    assert not (tmp_path / "out").exists()

    # With a donor table the mapping is built from it, as bare numbers.
    donors = _donor_table(tmp_path / "donors.csv", n_slides=4)
    counts = pd.read_csv(tmp_path / "counts.csv")
    mapping = analyzed_area_profile.build_donor_map(counts, donors)
    assert mapping == {"BONE_0001": 1, "BONE_0002": 1, "BONE_0003": 2, "BONE_0004": 2}


def test_osteoclast_spatial_summary_requires_donor(tmp_path):
    """osteoclast_spatial_summary.py stops before reading any slide without a donor table."""
    import osteoclast_spatial_summary

    xml_root = tmp_path / "annotations"
    xml_root.mkdir()
    (xml_root / "BONE_0001.xml").write_text(
        '<ASAP_Annotations><Annotations><Annotation PartOfGroup="Osteoclasts">'
        '<Coordinates><Coordinate X="1" Y="1"/><Coordinate X="3" Y="3"/>'
        '</Coordinates></Annotation></Annotations></ASAP_Annotations>')
    with pytest.raises(SystemExit, match=MESSAGE):
        osteoclast_spatial_summary.main([
            "--xml-root", str(xml_root), "--masks-root", str(tmp_path),
            "--wsi-root", str(tmp_path), "--output-dir", str(tmp_path / "out"),
        ])
    assert not (tmp_path / "out").exists()


def test_anonymize_ids_is_denied_from_export():
    """scripts/anonymize_ids.py holds the research-name pattern, so the export must deny it.

    It is denied by a DELETE glob in scripts/release/strip_list.txt. The release
    scaffolding is itself not exported, so the test skips there.
    """
    strip = REPO / "scripts" / "release" / "strip_list.txt"
    if not strip.exists():
        pytest.skip("release scaffolding not present (public export)")
    globs = [ln.split(None, 1)[1].strip() for ln in strip.read_text(encoding="utf-8").splitlines()
             if ln.startswith("DELETE")]
    assert any(fnmatch.fnmatch("scripts/anonymize_ids.py", g) for g in globs)
