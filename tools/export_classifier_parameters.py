"""Export the shipped classifier as a labeled plain-text parameter artifact.

WHY THIS EXISTS
---------------
The published classifier is a 1,381-byte pickle. A pickle cannot carry labels,
and this one carries none: ``feature_names_in_`` is absent from BOTH pipeline
steps, because ``train_classifier`` fits on ``X_train.to_numpy()``
(``pipeline/step5_classification/step5_utils.py:1454``), which discards the
column index. Only the column COUNT is then guarded. Feeding nine columns in
the wrong order produces a confident, silent, wrong answer.

A text file can carry labels. This script emits one, generated directly from
the pickle so that no number is ever transcribed by hand.

The emitted artifact is NORMATIVE: it, not the pickle, is the definition of the
published model. Shipping both would recreate the dual-lineage hazard that
already bit this project once (the ``.STALE-800214.bak`` coefficients).

Usage
-----
    python tools/export_classifier_parameters.py \
        --pickle output/step6/training_intensity/classifier_model.pkl \
        --out pipeline/step5_classification/model/classifier_parameters.yaml \
        --slurm-job 800546
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import warnings
from pathlib import Path

import numpy as np

# The class encoding, quoted from the single place it is defined:
# pipeline/step5_classification/step5_utils.py:1383-1384
#     # Label: osteoblast = 1 (positive class), osteocyte = 0
#     y = (labeled_df["gt_label"] == "osteoblast").astype(int)
CLASS_NAMES = {0: "osteocyte", 1: "osteoblast"}

# Feature order as returned by assemble_feature_matrix() for the shipped
# 9-feature configuration. Asserted against the coefficient CSV below rather
# than trusted.
FEATURE_ORDER = [
    "bone_surface_dist_um", "area_px2", "circularity", "bbox_eccentricity",
    "H_mean", "H_std", "E_mean", "E_std", "HE_ratio",
]


def f(x: float) -> str:
    """Shortest representation that round-trips exactly to the same float64."""
    return repr(float(x))


def main() -> None:
    """Read the pickle, cross-check it, and write the labeled artifact."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pickle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coef-csv", type=Path, default=None,
                    help="classifier_coefficients.csv, used to verify that "
                         "the coefficient/name pairing is not an assumption")
    ap.add_argument("--slurm-job", type=int, required=True)
    ns = ap.parse_args()

    raw = ns.pickle.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw).hexdigest()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pickle.loads(raw)

    scaler = model.named_steps["scaler"]
    lr = model.named_steps["lr"]
    mean, scale, coef = scaler.mean_, scaler.scale_, lr.coef_[0]
    intercept = float(lr.intercept_[0])

    assert list(lr.classes_) == [0, 1], f"unexpected classes_: {lr.classes_}"
    assert len(mean) == len(scale) == len(coef) == 9, "expected 9 features"

    # Verify the name->coefficient pairing against the CSV the training run
    # wrote, so the ordering in this file is evidence rather than assumption.
    if ns.coef_csv is not None:
        rows = [ln.split(",") for ln in
                ns.coef_csv.read_text().strip().splitlines()[1:]]
        csv_names = [r[0] for r in rows]
        csv_coefs = np.array([float(r[1]) for r in rows])
        assert csv_names == FEATURE_ORDER, f"CSV order differs: {csv_names}"
        assert np.allclose(csv_coefs, coef, rtol=0, atol=1e-12), \
            "CSV coefficients disagree with the pickle"
        print(f"  verified against {ns.coef_csv}: 9/9 names and coefficients")

    # A worked example, so a reader can prove their own implementation is
    # correct rather than discovering a wrong-order failure downstream. Feeding
    # the means themselves makes every standardized value exactly 0.
    logit_at_mean = intercept
    p_at_mean = 1.0 / (1.0 + np.exp(-logit_at_mean))
    # And feeding mean + scale makes every standardized value exactly 1.
    logit_at_plus1 = float(np.sum(coef)) + intercept
    p_at_plus1 = 1.0 / (1.0 + np.exp(-logit_at_plus1))

    lines = []
    add = lines.append
    add("# OsteoVision osteoblast / osteocyte classifier")
    add("# Normative parameter artifact. 28 numbers: 9 means, 9 standard")
    add("# deviations, 9 coefficients, 1 intercept.")
    add("#")
    add("# THIS FILE, NOT A PICKLE, DEFINES THE PUBLISHED MODEL.")
    add("#")
    add("# The features MUST be standardized with the mean and scale given")
    add("# below BEFORE the coefficients are applied. The published pickle did")
    add("# this internally, inside a scikit-learn Pipeline; a text file cannot,")
    add("# so the step moves onto the caller and is stated explicitly here.")
    add("# Applying the coefficients to raw, unstandardized features produces a")
    add("# confident and completely wrong answer, with no error raised.")
    add("#")
    add("# Match features to parameters BY NAME, never by position. The source")
    add("# pickle carries no feature names at all (feature_names_in_ is absent")
    add("# from both pipeline steps, because the fit is done on a bare numpy")
    add("# array), so a wrong column order there fails silently. Names are")
    add("# given here so that the same mistake is visible on inspection.")
    add("#")
    add("# Generated by tools/export_classifier_parameters.py — do not edit")
    add("# by hand.")
    add("")
    add("schema_version: 1")
    add("model_type: logistic_regression")
    add("n_features: 9")
    add("")
    add("provenance:")
    add(f"  slurm_job: {ns.slurm_job}")
    add(f"  source_pickle_sha256: {sha}")
    add(f"  source_pickle_md5: {md5}")
    add(f"  source_pickle_bytes: {len(raw)}")
    add(f"  source_pickle_path: {ns.pickle.as_posix()}")
    add("  # Select the source artifact by sha256, never by filename: a")
    add("  # different, 1-feature model with the identical basename exists at")
    add("  # output/demo/step6/classifier_model.pkl and loads without complaint.")
    add("")
    add("classes:")
    for k in sorted(CLASS_NAMES):
        add(f"  {k}: {CLASS_NAMES[k]}")
    add("positive_class: 1  # osteoblast; the coefficients below are its logit")
    add("# Defined at pipeline/step5_classification/step5_utils.py:1383-1384 as")
    add('#   y = (labeled_df["gt_label"] == "osteoblast").astype(int)')
    add("")
    add("standardization:")
    add("  required: true")
    add("  formula: z = (x - mean) / scale")
    add("")
    add("decision_function:")
    add("  formula: logit = intercept + sum_i(coef_i * z_i)")
    add("  probability: P(osteoblast) = 1 / (1 + exp(-logit))")
    add("  threshold: 0.5")
    add("")
    add("# ORDER IS THE FITTED ORDER. Names are normative; positions are not.")
    add("features:")
    for name, m, s, c in zip(FEATURE_ORDER, mean, scale, coef):
        add(f"  - name: {name}")
        add(f"    mean:  {f(m)}")
        add(f"    scale: {f(s)}")
        add(f"    coef:  {f(c)}")
    add("")
    add(f"intercept: {f(intercept)}")
    add("")
    add("# Self-test. Use these to prove an implementation before trusting it.")
    add("self_test:")
    add("  - name: all_features_at_their_mean")
    add("    description: every z is exactly 0, so logit reduces to intercept")
    add(f"    expected_logit: {f(logit_at_mean)}")
    add(f"    expected_p_osteoblast: {f(p_at_mean)}")
    add("  - name: all_features_one_sd_above_mean")
    add("    description: every z is exactly 1, so logit is intercept + sum(coef)")
    add(f"    expected_logit: {f(logit_at_plus1)}")
    add(f"    expected_p_osteoblast: {f(p_at_plus1)}")
    add("")

    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"  wrote {ns.out}  ({ns.out.stat().st_size} bytes)")
    print(f"  sha256 of source pickle: {sha}")
    print(f"  P(osteoblast) at mean   : {p_at_mean:.6f}")
    print(f"  P(osteoblast) at +1 SD  : {p_at_plus1:.6f}")


if __name__ == "__main__":
    main()
