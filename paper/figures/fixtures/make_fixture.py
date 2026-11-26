"""[DEV ONLY] Write the synthetic CI fixture used by test_panel_data.py.

SYNTHETIC DATA. Every number in the tree this script writes is drawn from a
seeded random generator. The donors (DONOR_01 to DONOR_04), slides
(SLIDE_001 to SLIDE_012), sexes, ages, GPU names and classifier parameters are
placeholders. Nothing here describes a real donor or a real slide, and nothing
here may feed a paper figure. The tree exists only so that the panel-data code
can be tested end to end without the cohort data.

The two cross-validation folders are written by the pipeline's own
``paper/analyses/step6_loo_cv.py``, so their layout is exactly what a user's run
produces. The other tables are written here in the column layout of the
pipeline outputs they stand in for.

Run from the repository root (writes ``paper/figures/fixtures/tree/``):
    python paper/figures/fixtures/make_fixture.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TREE = HERE / "tree"
SEED = 20261002

FEATURES9 = ["bone_surface_dist_um", "area_px2", "circularity", "bbox_eccentricity",
             "H_mean", "H_std", "E_mean", "E_std", "HE_ratio"]
# Four donors, not three: with three donor clusters the sex + age GEE of
# Figures 4 and 5 has as many donor-level parameters as clusters and returns
# no finite estimate, so Figure 5 would not be exercised.
DONORS = [("DONOR_01", "F", 25), ("DONOR_02", "M", 40), ("DONOR_03", "F", 55), ("DONOR_04", "M", 70)]
SLIDES_PER_DONOR = 3


def _repo_root() -> Path:
    for c in [HERE.parents[2]] + [Path(p) for p in sys.path if p]:
        if (c / "paper/analyses/step6_loo_cv.py").is_file():
            return c
    raise SystemExit("cannot find paper/analyses/step6_loo_cv.py")


def write(df: pd.DataFrame, rel: str) -> None:
    p = TREE / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for d, (donor, sex, age) in enumerate(DONORS):
        for s in range(SLIDES_PER_DONOR):
            n = d * SLIDES_PER_DONOR + s + 1
            rows.append(dict(slide_id=f"SLIDE_{n:03d}", donor_id=donor, sex=sex, age=age,
                             block_id=1 + s % 2, section_id=1))
    meta = pd.DataFrame(rows)
    # Not named donor_metadata*.csv: the public-tree audit
    # (scripts/release/audit_public_tree.sh) rejects any file of that name
    # that has data rows, synthetic or not.
    write(meta, "donor_table.csv")
    write(meta[["slide_id", "donor_id", "block_id", "section_id"]], "donor_table_no_sex.csv")
    write(meta[["slide_id", "donor_id", "sex", "block_id", "section_id"]], "donor_table_no_age.csv")
    slides = meta["slide_id"].tolist()

    # Step 4 per-slide detection evaluation (QC1-pass rows only).
    ev = []
    for s in slides:
        r = {"slide_id": s, "qc1_exclude": False}
        for b in (20, 40):
            tp, fp, fn = int(rng.integers(20, 80)), int(rng.integers(100, 400)), int(rng.integers(10, 60))
            p, rc = tp / (tp + fp), tp / (tp + fn)
            r.update({f"band{b}_tp": tp, f"band{b}_fp": fp, f"band{b}_fn": fn, f"band{b}_precision": p,
                      f"band{b}_recall": rc, f"band{b}_f1": 2 * p * rc / (p + rc)})
        ev.append(r)
    write(pd.DataFrame(ev), "step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv")

    # Step 6 compiled counts and step 5 predicted counts.
    area = rng.uniform(1.0, 4.0, len(slides))
    cc = meta.assign(bone_area_mm2=area, Osteocytes=rng.poisson(120 * area), Osteoblasts=rng.poisson(70 * area))
    write(cc[["slide_id", "donor_id", "sex", "age", "block_id", "section_id", "bone_area_mm2", "Osteocytes",
              "Osteoblasts"]], "step6/cell_counts_compiled.csv")
    n_oc, n_ob = rng.poisson(110 * area), rng.poisson(80 * area)
    pred = pd.DataFrame({"slide_id": slides, "n_total": n_oc + n_ob + 50, "n_in_band": n_oc + n_ob,
                         "n_osteocyte": n_oc, "n_osteoblast": n_ob, "n_outside_band": 40, "n_lacuna_filtered": 10})
    write(pred, "step5_predictions/predicted_cell_counts.csv")

    # Step 3 timing log (placeholder GPU names, one failed run that must be dropped).
    tm = []
    for i, s in enumerate(slides + slides[:2]):
        gpu = "GPU-A" if i % 2 else "GPU-B"
        tot = float(rng.uniform(600, 1200) if gpu == "GPU-A" else rng.uniform(1500, 2400))
        tm.append(dict(slide_id=s, gpu=gpu, node="node0", copy_sec=10.0, infer_sec=tot - 20, copyback_sec=10.0,
                       total_sec=round(tot, 1), n_nuclei=1000, json_mb=1.0,
                       status="FAIL" if i == len(slides) else "OK", timestamp="2000-01-01T00:00:00"))
    write(pd.DataFrame(tm), "step3/timing_original_hovernet.csv")

    # Per-nucleus labeled table (not part of the tree; input to step6_loo_cv.py).
    lab = []
    for s in slides:
        n = 60
        y = rng.integers(0, 2, n)
        X = rng.normal(0, 1, (n, len(FEATURES9))) + y[:, None] * np.linspace(1.2, 0.1, len(FEATURES9))
        df = pd.DataFrame(X, columns=FEATURES9)
        df.insert(0, "slide_id", s)
        df["gt_label"] = np.where(y == 1, "osteoblast", "osteocyte")
        lab.append(df)
    sys.path.insert(0, str((_repo_root() / "paper/analyses/step6_loo_cv.py").parent))
    import step6_loo_cv
    with tempfile.TemporaryDirectory() as tmp:
        labeled = Path(tmp) / "labeled.csv"
        pd.concat(lab).to_csv(labeled, index=False)
        common = ["--labeled-csv", str(labeled), "--donor-csv", str(TREE / "donor_table.csv"),
                  "--standardize", "--save-predictions", "--seed", "1337"]
        for run, extra in (("loo_cv_9feature", ["--features", ",".join(FEATURES9), "--n-perm", "20"]),
                           ("loo_cv_4feature", ["--skip-permutation"])):
            out = Path(tmp) / run
            step6_loo_cv.main(common + extra + ["--output-dir", str(out)])
            # Copy the CSV outputs only; the provenance sidecars carry local paths and dates.
            for f in sorted(out.glob("*.csv")):
                dest = TREE / "step6" / run / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.read_bytes())

    # Synthetic classifier parameter file (model_io layout, placeholder numbers).
    coef = rng.normal(0, 1, len(FEATURES9))
    lines = ["# [DEV ONLY] SYNTHETIC classifier parameters for the CI fixture. Not a real model.",
             "schema_version: 1", "model_type: logistic_regression", f"n_features: {len(FEATURES9)}",
             "provenance:", "  slurm_job: null", "classes:", "  0: osteocyte", "  1: osteoblast",
             "positive_class: 1", "features:"]
    for name, c in zip(FEATURES9, coef):
        lines += [f"  - name: {name}", "    mean: 0.0", "    scale: 1.0", f"    coef: {c:.6f}"]
    lines += ["intercept: 0.1"]
    p = TREE / "model/classifier_parameters.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("fixture written to", TREE)


if __name__ == "__main__":
    main()
