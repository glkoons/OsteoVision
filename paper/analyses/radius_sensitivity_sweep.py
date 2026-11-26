"""Matching-radius sensitivity sweep for Step 4 detection + Step 5 classifier.

Re-runs GT-to-prediction matching at each of five radii (5, 7.5, 10,
12.5, 15 µm) and reports:
  - Step 4: detection P/R/F1 (micro-averaged, 20 µm and 40 µm zones)
  - Step 5: classifier LOO-CV AUC (9-feature intensity logistic)

This is a robustness check — the production radius (10 µm) was chosen
a priori from nuclear diameter heuristics. The sweep confirms the
results are not fragile to reasonable radius perturbations.

Strategy
--------
For each radius:
  1. Run Step 4 ``step4_utils.run_evaluation`` with ``match_radius_um``
     overridden (full per-slide evaluation; expensive but complete).
  2. Run Step 5 ``step5_utils.build_labeled_dataset`` at the new radius,
     add the bone-surface distances, the 40 µm training zone and (for the
     nine-feature model) the stain-intensity features, then donor-level
     LOO-CV with the logistic model.

Runtime: ~5-15 hours per radius for Step 4 (310 slides) + the labeled
dataset, intensity features and LOO-CV of Step 5 per radius. Designed
for a weekend batch job.

Usage
-----
    python paper/analyses/radius_sensitivity_sweep.py \
        --step4-config <Step 4 settings or config YAML> \
        --step5-config <Step 5 settings or config YAML, with splits_csv> \
        --output-dir /path/to/output/radius_sweep \
        --donor-csv /path/to/donor_metadata.csv \
        [--radii 5.0,7.5,10.0,12.5,15.0] \
        [--skip-step4]  # classifier sweep only

The Step 4 and Step 5 files are the ones the notebooks write
(``<output>/step4_detection_eval/settings.yaml``,
``<output>/step5_classification/settings.yaml``), or the paper's
``config_production*.yaml``. The Step 5 file needs ``splits_csv`` (Step 4
writes ``qc1_slide_splits.csv`` from the donor table).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _donor_table import DONOR_REQUIRED, attach_donor_id  # noqa: E402


def _import_step(module: str):
    """Import a pipeline step module from the repository's pipeline/ folder."""
    root = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
    folder = {"step4_utils": "step4_detection_eval", "step5_utils": "step5_classification"}[module]
    for d in (root / "pipeline" / folder, root / "pipeline"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return __import__(module)


def run_step4_at_radius(cfg_path: str, radius: float, output_dir: Path):
    """Run the full Step 4 detection evaluation at a given matching radius."""
    step4_utils = _import_step("step4_utils")

    cfg = step4_utils.load_config(cfg_path)
    cfg["match_radius_um"] = radius
    cfg["output_dir"] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = step4_utils.run_evaluation(cfg)

    # Extract micro-averaged P/R/F1 from QC1-pass rows
    rows = summary.get("rows_qc1_pass", [])
    det = {"n_qc1_pass": len(rows)}
    for band in [20, 40]:
        key = f"band{band}"
        tp = sum(r.get(f"{key}_tp", 0) for r in rows)
        fp = sum(r.get(f"{key}_fp", 0) for r in rows)
        fn = sum(r.get(f"{key}_fn", 0) for r in rows)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0
        det[f"P_{band}"] = round(p, 4)
        det[f"R_{band}"] = round(rec, 4)
        det[f"F1_{band}"] = round(f1, 4)
        det[f"TP_{band}"] = tp
        det[f"FP_{band}"] = fp
        det[f"FN_{band}"] = fn
    return det


def run_step5_loo_at_radius(cfg_path: str, radius: float, output_dir: Path,
                            features: list[str], seed: int = 1337,
                            donor_csv: Path | None = None):
    """Build labeled dataset and run LOO-CV at a given matching radius.

    Args:
        cfg_path: step 5 classification config YAML.
        radius: GT-to-prediction matching radius in micrometers.
        output_dir: folder for this radius's outputs.
        features: feature columns for the logistic model.
        seed: random seed of the logistic model.
        donor_csv: donor table (``slide_id``, ``donor_id``); required,
            because the labeled dataset has no ``donor_id`` column.

    Returns:
        dict with the matched-nucleus count and the LOO AUC mean and SD.
    """
    step5_utils = _import_step("step5_utils")

    cfg = step5_utils.load_config(cfg_path)
    cfg["match_radius_um"] = radius
    cfg["output_dir"] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    surface_band = float(cfg.get("surface_band_um", 40.0))

    # Build labeled dataset at this radius
    labeled_df = step5_utils.build_labeled_dataset(cfg)
    if labeled_df.empty:
        return {"n_matched": 0}

    labeled_df = step5_utils.add_bone_surface_distances(labeled_df, cfg)
    if "bone_surface_dist_um" in labeled_df.columns:
        labeled_df = step5_utils.apply_surface_band_filter(labeled_df, surface_band)

    # The nine-feature model needs the stain-intensity features, which the
    # labeled dataset does not carry: add them as Step 5 training does.
    use_intensity = any(f in step5_utils.INTENSITY_COLUMNS for f in features)
    if use_intensity and not all(c in labeled_df.columns for c in step5_utils.INTENSITY_COLUMNS):
        labeled_df = step5_utils.add_intensity_per_slide(labeled_df, cfg)

    # Donor from the donor table, never from the slide name:
    # the labeled dataset carries no donor_id column.
    labeled_df = attach_donor_id(labeled_df, donor_csv,
                                 f"The labeled dataset at radius {radius}")

    n_matched = len(labeled_df)
    labeled_df.to_csv(output_dir / "labeled_nuclei_filtered.csv", index=False)

    # Assemble features
    X, y, _ = step5_utils.assemble_feature_matrix(
        labeled_df, use_surface_dist=True, use_morphology=True,
        use_intensity=use_intensity,
    )
    for f in features:
        if f in labeled_df.columns and f not in X.columns:
            X[f] = labeled_df[f].values

    available = [f for f in features if f in X.columns]
    missing = [f for f in features if f not in X.columns]
    if missing:
        raise SystemExit(f"Features not available at radius {radius}: {', '.join(missing)}")

    X_use = X[available].copy()
    for c in X_use.columns:
        if X_use[c].isna().any():
            X_use[c] = X_use[c].fillna(X_use[c].median())

    # LOO-CV
    donors = labeled_df["donor_id"].values
    unique_donors = sorted(set(donors))

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    fold_results = []
    for held_out in unique_donors:
        test_mask = donors == held_out
        train_mask = ~test_mask
        if test_mask.sum() < 2 or train_mask.sum() < 2:
            continue

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                class_weight="balanced", max_iter=1000,
                random_state=seed, solver="lbfgs",
            )),
        ])
        model.fit(X_use.values[train_mask], y.values[train_mask])
        y_prob = model.predict_proba(X_use.values[test_mask])[:, 1]
        try:
            auc = roc_auc_score(y.values[test_mask], y_prob)
        except ValueError:
            auc = float("nan")

        fold_results.append({
            "radius_um": radius,
            "held_out_donor": held_out,
            "n_test": int(test_mask.sum()),
            "auc": round(auc, 4),
        })

    pd.DataFrame(fold_results).to_csv(output_dir / "loo_per_fold.csv", index=False)

    aucs = [r["auc"] for r in fold_results]
    return {
        "n_matched": n_matched,
        "loo_auc_mean": round(np.nanmean(aucs), 4) if aucs else float("nan"),
        "loo_auc_std": round(np.nanstd(aucs), 4) if aucs else float("nan"),
        "n_folds": len(aucs),
    }


def run_sweep(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    radii = [float(r) for r in args.radii.split(",")]
    features = args.features.split(",")

    results = []
    for radius in radii:
        log.info("=" * 60)
        log.info("RADIUS: %.1f um", radius)
        log.info("=" * 60)
        t0 = time.time()

        radius_dir = output_dir / f"radius_{radius:.1f}"

        # Step 4 detection
        det = {}
        if not args.skip_step4:
            log.info("--- Step 4 detection evaluation ---")
            try:
                det = run_step4_at_radius(
                    args.step4_config, radius, radius_dir / "step4"
                )
                log.info(
                    "  Detection: P_20=%.3f R_20=%.3f F1_20=%.3f | "
                    "P_40=%.3f R_40=%.3f F1_40=%.3f",
                    det.get("P_20", 0), det.get("R_20", 0), det.get("F1_20", 0),
                    det.get("P_40", 0), det.get("R_40", 0), det.get("F1_40", 0),
                )
            except Exception as e:
                log.error("Step 4 failed at radius %.1f: %s", radius, e)

        # Step 5 classifier
        log.info("--- Step 5 classifier LOO-CV ---")
        cls = run_step5_loo_at_radius(
            args.step5_config, radius, radius_dir / "step5", features,
            donor_csv=args.donor_csv,
        )
        log.info(
            "  Classifier: n_matched=%d, LOO AUC=%.4f +/- %.4f",
            cls.get("n_matched", 0),
            cls.get("loo_auc_mean", float("nan")),
            cls.get("loo_auc_std", float("nan")),
        )

        elapsed = time.time() - t0
        row = {"radius_um": radius, "elapsed_min": round(elapsed / 60, 1)}
        row.update(det)
        row.update(cls)
        results.append(row)

        log.info("Radius %.1f um complete in %.1f min", radius, elapsed / 60)

    # Summary
    summary_df = pd.DataFrame(results)
    summary_path = output_dir / "radius_sweep_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    log.info("Summary: %s", summary_path)
    print()
    print(summary_df.to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step4-config", type=str,
                    help="Step 4 (detection evaluation) settings or config YAML. "
                         "Required unless --skip-step4.")
    ap.add_argument("--step5-config", type=str, required=True,
                    help="Step 5 (classification) settings or config YAML, with splits_csv.")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--radii", type=str, default="5.0,7.5,10.0,12.5,15.0")
    ap.add_argument("--features", type=str,
                    default="bone_surface_dist_um,area_px2,circularity,bbox_eccentricity,H_mean,H_std,E_mean,E_std,HE_ratio")
    ap.add_argument("--skip-step4", action="store_true",
                    help="Skip the Step 4 detection evaluation (classifier LOO-CV only).")
    ap.add_argument("--donor-csv", type=Path, default=None,
                    help="Donor table (columns slide_id, donor_id; layout of "
                         "pipeline/step6_statistics/donor_metadata.csv). "
                         "Required: the labeled dataset has no donor_id "
                         "column, and the donor is never derived from the "
                         "slide name.")
    ns = ap.parse_args(argv)
    if not ns.skip_step4 and not ns.step4_config:
        ap.error("--step4-config is required unless --skip-step4 is given")
    # Fail before the (multi-hour) sweep starts, not at the first LOO-CV.
    if ns.donor_csv is None:
        raise SystemExit(DONOR_REQUIRED.format(
            context="The labeled dataset built by this sweep"))
    run_sweep(ns)


if __name__ == "__main__":
    main()
