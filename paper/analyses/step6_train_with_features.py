"""Step 6 classifier retraining from a pre-built labelled CSV with user-chosen features.

The production training script `paper/cluster_jobs/step6/01_run_step6_training.sh` rebuilds
the labelled-nucleus CSV from scratch via `step6_utils.run_training`, which
uses the hard-coded feature set (surface distance + optional HoVer-Net
morphology) and does not know about the intensity columns added later by
`paper/analyses/step6_add_intensity.py`.

This script is the surgical retrain path: it reads a pre-built labelled CSV
(e.g. `labeled_with_intensity.csv`), assembles a feature matrix from
user-specified columns, trains a logistic regression (standardized by
default), evaluates on the held-out test split, and writes the same
outputs as `run_training` so the downstream publication artefacts
(`classifier_metrics.csv`, `classifier_model.pkl`,
`classifier_coefficients.csv`, ROC / confusion-matrix / feature-importance
/ calibration plots) are drop-in replacements.

Input CSV must contain:
  - ``gt_label``     : "osteocyte" or "osteoblast" (case-insensitive)
  - ``split``        : "train" or "test" (as produced by step 5)
  - every feature column named in ``--features``

Outputs (in ``--output-dir``):
  - ``classifier_metrics.csv``
  - ``classifier_model.pkl``
  - ``classifier_coefficients.csv``
  - ``roc_curve.png``, ``confusion_matrix.png``, ``feature_importance.png``,
    ``calibration_curve.png``

Usage
-----
    python paper/analyses/step6_train_with_features.py \
        --labeled-csv /path/to/your/data/osteovision/step6/training/labeled_with_intensity.csv \
        --features bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio \
        --output-dir /path/to/your/data/osteovision/step6/training_intensity
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
# The training helpers moved from pipeline/step6_training/step6_utils.py to
# pipeline/step5_classification/step5_utils.py in the 2026-06-03 step
# renumbering; the functions used here kept their names and signatures.
sys.path.insert(0, str(REPO_ROOT / "pipeline" / "step5_classification"))
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import step5_utils as step6_utils  # noqa: E402
import slide_exclusion  # noqa: E402


DEFAULT_FEATURES = [
    "bone_surface_dist_um",
    "area_px2",
    "circularity",
    "bbox_eccentricity",
    "H_mean",
    "H_std",
    "E_mean",
    "E_std",
    "HE_ratio",
]


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: arguments (defaults to ``sys.argv[1:]``).

    Returns:
        argparse.Namespace.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labeled-csv", required=True, type=Path)
    p.add_argument(
        "--features",
        default=",".join(DEFAULT_FEATURES),
        help="Comma-separated feature column names.",
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument(
        "--no-standardize",
        action="store_true",
        help="Disable StandardScaler wrapping (default: standardize=True).",
    )
    p.add_argument("--figure-dpi", type=int, default=150)
    slide_exclusion.add_cli_arguments(p)
    return p.parse_args(argv)


def build_feature_matrix(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Feature columns missing from labelled CSV: {missing}. "
            f"Present columns: {list(df.columns)}"
        )
    X = df[feature_cols].copy()
    for c in X.columns:
        med = X[c].median()
        X[c] = X[c].fillna(med if not np.isnan(med) else 0.0)

    lower = df["gt_label"].astype(str).str.strip().str.lower()
    y = (lower == "osteoblast").astype(int)
    y.name = "gt_label_binary"
    return X, y


def main(argv=None) -> None:
    """Train, evaluate and save the classifier from a labeled CSV.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("step6_train_with_features")

    args = parse_args(argv)
    feature_cols = [c.strip() for c in args.features.split(",") if c.strip()]

    if not args.labeled_csv.exists():
        raise SystemExit(f"Labelled CSV not found: {args.labeled_csv}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Reading %s", args.labeled_csv)
    df = pd.read_csv(args.labeled_csv)
    log.info("Loaded %d rows, %d columns", len(df), len(df.columns))

    for required in ("gt_label", "split"):
        if required not in df.columns:
            raise SystemExit(f"Labelled CSV missing required column: {required}")

    # Exclusion list (--excluded-slides): the listed slides leave the table
    # before the splits are used. "All or none": the input may be filtered.
    exclusion = slide_exclusion.from_cli(args)
    df, excl_info = slide_exclusion.filter_frame(
        exclusion, df, "step6_train_with_features.py (labeled CSV)",
        require="all_or_none")
    df = df.reset_index(drop=True)

    X, y = build_feature_matrix(df, feature_cols)

    train_mask = df["split"].astype(str).str.lower() == "train"
    test_mask = df["split"].astype(str).str.lower() == "test"

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    log.info(
        "Train: %d samples (osteoblast=%d, osteocyte=%d)",
        len(X_train),
        int(y_train.sum()),
        int((1 - y_train).sum()),
    )
    log.info(
        "Test:  %d samples (osteoblast=%d, osteocyte=%d)",
        len(X_test),
        int(y_test.sum()),
        int((1 - y_test).sum()),
    )
    log.info("Features (%d): %s", len(feature_cols), feature_cols)

    if len(X_train) == 0:
        raise SystemExit("No training samples (split='train'). Check the CSV.")
    if len(X_test) == 0:
        raise SystemExit("No test samples (split='test'). Check the CSV.")

    log.info("=== Training logistic regression ===")
    model = step6_utils.train_classifier(
        X_train, y_train, seed=args.seed, standardize=not args.no_standardize
    )

    log.info("=== Evaluating on test split ===")
    metrics = step6_utils.evaluate_classifier(model, X_test, y_test)

    log.info("=== Saving results ===")
    step6_utils.save_results(metrics, feature_cols, model, args.output_dir)

    # Also write a standalone classifier_coefficients.csv for fig3 panel D.
    lr = step6_utils._lr_core(model)
    coef_df = pd.DataFrame(
        {"feature": feature_cols, "coef": list(lr.coef_[0])}
    )
    coef_path = args.output_dir / "classifier_coefficients.csv"
    coef_df.to_csv(coef_path, index=False)
    log.info("Wrote %s", coef_path)

    record = slide_exclusion.provenance_record(
        "paper/analyses/step6_train_with_features.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"],
        extra={"labeled_csv_sha256": slide_exclusion.file_sha256(args.labeled_csv),
               "n_train": int(len(X_train)), "n_test": int(len(X_test))})
    for name in ("classifier_coefficients.csv", "classifier_metrics.csv",
                 "classifier_model.pkl"):
        if (args.output_dir / name).exists():
            slide_exclusion.write_provenance(args.output_dir / name, record)

    step6_utils.plot_roc_curve(
        y_test.to_numpy(), metrics["y_prob"], metrics["roc_auc"],
        args.output_dir, figure_dpi=args.figure_dpi,
    )
    step6_utils.plot_confusion_matrix(
        metrics["confusion_matrix"], ("osteocyte", "osteoblast"),
        args.output_dir, figure_dpi=args.figure_dpi,
    )
    step6_utils.plot_feature_importance(
        model, feature_cols, args.output_dir, figure_dpi=args.figure_dpi
    )
    step6_utils.plot_calibration_curve(
        metrics.get("calibration_prob_true", np.array([])),
        metrics.get("calibration_prob_pred", np.array([])),
        args.output_dir, figure_dpi=args.figure_dpi,
    )

    print()
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print(f"Balanced accuracy : {metrics['balanced_accuracy']:.4f}")
    print(f"Cohen's kappa     : {metrics.get('cohens_kappa', 0):.4f}")
    if metrics.get("decision_boundary_um") is not None:
        print(f"Decision boundary : {metrics['decision_boundary_um']:.2f} µm "
              f"(first feature: {feature_cols[0]})")
    print(f"Outputs           : {args.output_dir}")


if __name__ == "__main__":
    main()
