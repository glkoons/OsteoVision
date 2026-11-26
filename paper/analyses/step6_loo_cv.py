"""Donor-level leave-one-out cross-validation + permutation test for Step 6.

The production training script (`paper/cluster_jobs/step6/01_run_step6_training.sh`)
does a single train/test split and writes one AUC. The manuscript needs
the LOO-CV mean/std + a permutation-test p-value, which this script
computes from the cached `labeled_nuclei_filtered.csv`.

Inputs
------
--labeled-csv : step 6 ``labeled_nuclei_filtered.csv``; must contain
                ``slide_id``, ``gt_label``, and at least one feature
                column, plus ``donor_id`` unless ``--donor-csv`` is given.
--donor-csv   : donor table (``slide_id``, ``donor_id``), required when
                the labeled CSV has no ``donor_id`` column. The script
                stops with a message otherwise; it never derives the
                donor from the slide name.
--excluded-slides, --slide-id-mapping-csv : optional exclusion list of
                public slide IDs (``pipeline/excluded_slides.csv``) and the
                internal-name mapping; see ``pipeline/slide_exclusion.py``.
                Each output gets a ``<output>.provenance.json`` sidecar.
--features    : comma-separated feature column names to use. Default:
                ``bone_surface_dist_um,area_px2,circularity,bbox_eccentricity``
                (the locked Step 6 feature set).
--n-perm      : number of permutation iterations for the null
                distribution. Default 1000.
--standardize : wrap the classifier in a ``StandardScaler`` pipeline.
                **Strongly recommended** — fixes the unscaled-feature
                coefficient collapse observed in the 2026-04-15
                production run (AUC 0.865 unscaled → expected higher
                scaled).
--output-dir  : where to write ``loo_cv_per_fold.csv`` and
                ``permutation_auc.csv``.

Outputs
-------
``loo_cv_per_fold.csv``  — one row per donor fold, columns:
    held_out_donor, n_train, n_test, auc, balanced_acc.
``permutation_auc.csv``  — one row per permutation, column:
    permuted_auc.
``loo_cv_summary.csv``   — single row of: mean_auc, std_auc,
    permutation_p, observed_auc, n_donors.
``loo_cv_predictions.csv`` (only with ``--save-predictions``) —
    per-nucleus held-out predictions pooled across folds, columns:
    donor_id, slide_id, row_idx, y_true, y_prob. Feeds fig3 panel A
    (real pooled-LOO ROC).

Also prints a human-readable summary to stdout.

Permutation null and ``--model``
--------------------------------
``--model`` selects the classifier family for both the **observed**
LOO-CV AUC and the permutation null, so ``permutation_p`` in
``loo_cv_summary.csv`` is a like-for-like test for every family.

History: before 2026-09-29 ``permutation_null`` took no ``model``
argument and always refit the logistic default, whatever ``--model``
said. The published headline p-values (p = 0.00498, n = 200; jobs
800113 and 800215) ran with the default ``--model logistic``, so
observed and null already agreed and those numbers are unaffected by
the fix. The one run that differed is the 4-feature random-forest
reference (job 799196, ``--model rf``): its recorded p compared an RF
observed AUC against a logistic null. That job has NOT been re-run;
its p is documented with that caveat in ``pub/training_method.md``.

Usage
-----
    python paper/analyses/step6_loo_cv.py \
        --labeled-csv /path/to/your/data/osteovision/step6/training/labeled_nuclei_filtered.csv \
        --donor-csv /path/to/your/data/osteovision/donor_metadata.csv \
        --standardize \
        --output-dir /path/to/your/data/osteovision/step6/loo_cv/

Runtime: ~2-5 min for 15 donors × 38 k nuclei with standardize.
Permutations add ~n_perm × 0.5 s (n=1000 → ~8 min).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _donor_table import attach_donor_id  # noqa: E402
# The exclusion-list helper lives in pipeline/slide_exclusion.py.
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline"))
import slide_exclusion  # noqa: E402


DEFAULT_FEATURES = [
    "bone_surface_dist_um",
    "area_px2",
    "circularity",
    "bbox_eccentricity",
]


def label_to_int(series: pd.Series) -> np.ndarray:
    """Map gt_label strings to {0: osteocyte, 1: osteoblast}. Case-insensitive."""
    lower = series.astype(str).str.strip().str.lower()
    mapping = {"osteocyte": 0, "osteoblast": 1}
    unknown = lower[~lower.isin(mapping)].unique()
    if len(unknown):
        raise SystemExit(f"Unknown gt_label values: {unknown.tolist()}")
    return lower.map(mapping).to_numpy()


def make_classifier(standardize: bool, seed: int = 1337,
                    model: str = "logistic"):
    """Return an un-fitted estimator. ``model`` selects the family."""
    if model == "majority":
        # Baseline: predict the majority class every time. AUC is
        # undefined (single-class predictions); we return the always-
        # osteoblast prob so roc_auc_score degrades gracefully.
        class _Majority:
            def fit(self, X, y):
                import numpy as _np
                self.majority_ = int(_np.bincount(y).argmax())
                return self
            def predict(self, X):
                import numpy as _np
                return _np.full(len(X), self.majority_, dtype=int)
            def predict_proba(self, X):
                import numpy as _np
                p = _np.zeros((len(X), 2))
                p[:, self.majority_] = 1.0
                return p
        return _Majority()
    if model == "logistic":
        lr = LogisticRegression(
            class_weight="balanced", max_iter=1000,
            random_state=seed, solver="lbfgs",
        )
        if standardize:
            return Pipeline([("scaler", StandardScaler()), ("lr", lr)])
        return lr
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=200, max_depth=12,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
    if model == "gbm":
        return GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1,
            random_state=seed,
        )
    raise ValueError(f"unknown model {model!r}")


def loo_cv(df: pd.DataFrame, features: list[str], standardize: bool,
           seed: int, model: str = "logistic",
           collect_predictions: bool = False):
    """Run donor-level LOO-CV. Return one row per fold.

    If ``collect_predictions`` is True, also return a second DataFrame
    with the per-nucleus held-out predictions from every fold (pooled
    across donors). The predictions frame has columns:
    ``donor_id``, ``slide_id`` (if present), ``row_idx``, ``y_true``,
    ``y_prob``. Use this for fig3 panel A (pooled-LOO ROC) so it
    reflects the real 15-donor cross-validation rather than a mock.
    """
    donors = sorted(df["donor_id"].unique())
    rows = []
    pred_frames: list[pd.DataFrame] = []
    y_all = label_to_int(df["gt_label"])
    X_all = df[features].to_numpy(dtype=float)

    for donor in donors:
        test_mask = (df["donor_id"] == donor).to_numpy()
        train_mask = ~test_mask
        y_train, y_test = y_all[train_mask], y_all[test_mask]
        if len(np.unique(y_test)) < 2 or len(np.unique(y_train)) < 2:
            # Fold has only one class — skip; record auc=NaN.
            rows.append({
                "held_out_donor": donor,
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                "auc": float("nan"),
                "balanced_acc": float("nan"),
            })
            continue

        clf = make_classifier(standardize, seed, model=model)
        clf.fit(X_all[train_mask], y_train)
        prob = clf.predict_proba(X_all[test_mask])[:, 1]
        pred = (prob >= 0.5).astype(int)

        rows.append({
            "held_out_donor": donor,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "auc": float(roc_auc_score(y_test, prob)),
            "balanced_acc": float(balanced_accuracy_score(y_test, pred)),
        })

        if collect_predictions:
            test_idx = np.flatnonzero(test_mask)
            pred_rows = {
                "donor_id": donor,
                "row_idx": test_idx,
                "y_true": y_test,
                "y_prob": prob,
            }
            if "slide_id" in df.columns:
                pred_rows["slide_id"] = df["slide_id"].to_numpy()[test_idx]
            pred_frames.append(pd.DataFrame(pred_rows))

    fold_df = pd.DataFrame(rows)
    if collect_predictions:
        pred_df = (pd.concat(pred_frames, ignore_index=True)
                   if pred_frames else pd.DataFrame(
                       columns=["donor_id", "row_idx", "y_true", "y_prob"]))
        return fold_df, pred_df
    return fold_df


def permutation_null(df: pd.DataFrame, features: list[str],
                    standardize: bool, n_perm: int, seed: int,
                    model: str = "logistic") -> np.ndarray:
    """Permute labels (preserving per-donor grouping) and recompute LOO AUC.

    We shuffle labels *within each donor* so the null distribution
    reflects the donor-level bias, not just random label noise — a
    stricter (more conservative) permutation test.

    ``model`` selects the classifier family used for every permuted
    refit and defaults to ``"logistic"``, the same default ``loo_cv``
    and ``--model`` use, so the null is built by the same family as
    the observed statistic. Before 2026-09-29 this argument did not
    exist and the null was always logistic; see the module docstring,
    "Permutation null and --model", for which published numbers that
    did and did not affect.
    """
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_perm, dtype=float)
    y_orig = df["gt_label"].to_numpy()

    for i in range(n_perm):
        shuffled = df.copy()
        # In-place per-donor label shuffle.
        for donor, idx in shuffled.groupby("donor_id").groups.items():
            perm = rng.permutation(len(idx))
            shuffled.loc[idx, "gt_label"] = y_orig[idx.to_numpy()[perm]]
        fold_df = loo_cv(shuffled, features, standardize, seed + i,
                         model=model)
        aucs[i] = np.nanmean(fold_df["auc"].to_numpy())
        if (i + 1) % max(1, n_perm // 10) == 0:
            print(f"  permutation {i+1}/{n_perm}  mean_auc={aucs[i]:.4f}",
                  file=sys.stderr)
    return aucs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labeled-csv", type=Path, required=True)
    ap.add_argument("--donor-csv", type=Path, default=None,
                    help="Donor table (columns slide_id, donor_id; layout of "
                         "pipeline/step6_statistics/donor_metadata.csv). "
                         "Required when the labeled CSV has no donor_id "
                         "column; the script stops otherwise.")
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    ap.add_argument("--one-hot", default="",
                    help="Comma-separated categorical columns to one-hot "
                         "encode and append to the feature matrix "
                         "(e.g. hovernet_type).")
    ap.add_argument("--per-slide-zscore", action="store_true",
                    help="Z-score each feature within slide before "
                         "classification (cancels per-slide drift).")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--model", choices=["logistic", "rf", "gbm", "majority"],
                    default="logistic",
                    help="Classifier family. rf / gbm are non-linear; "
                         "majority is a baseline (predict dominant class).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--skip-permutation", action="store_true",
                    help="Run LOO only; skip the (slow) permutation test.")
    ap.add_argument("--save-predictions", action="store_true",
                    help="Pool per-fold held-out predictions into "
                         "loo_cv_predictions.csv (donor_id, slide_id, "
                         "row_idx, y_true, y_prob). Fig3 panel A reads "
                         "this to render the real pooled-LOO ROC "
                         "instead of a mock.")
    slide_exclusion.add_cli_arguments(ap)
    ns = ap.parse_args(argv)

    features = [c.strip() for c in ns.features.split(",") if c.strip()]
    ns.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {ns.labeled_csv} ...", file=sys.stderr)
    df = pd.read_csv(ns.labeled_csv)
    missing = [c for c in features + ["gt_label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in labeled CSV: {missing}")
    # Exclusion list (--excluded-slides): drop the listed slides before
    # anything else, keeping row order, so the result equals running on a
    # pre-filtered table. "All or none" because the input may be filtered.
    exclusion = slide_exclusion.from_cli(ns)
    df, excl_info = slide_exclusion.filter_frame(
        exclusion, df, "step6_loo_cv.py (labeled CSV)", require="all_or_none")
    # The donor comes from a donor_id column or from the donor table, never
    # from the slide name: public slide IDs do not
    # encode the donor, so a name-based rule would make every slide its own
    # donor and turn leave-one-donor-out into leave-one-slide-out.
    df = attach_donor_id(df, ns.donor_csv, "The labeled CSV")
    df = df.dropna(subset=features + ["gt_label"]).reset_index(drop=True)

    # Optional: one-hot encode categorical columns and append to features.
    onehot_cols = [c.strip() for c in ns.one_hot.split(",") if c.strip()]
    for col in onehot_cols:
        if col not in df.columns:
            raise SystemExit(f"--one-hot column {col!r} not in CSV.")
        dummies = pd.get_dummies(df[col].astype(str), prefix=col, dtype=float)
        df = pd.concat([df, dummies], axis=1)
        features = features + list(dummies.columns)
        print(f"  +{len(dummies.columns)} one-hot features from {col}",
              file=sys.stderr)

    # Optional: per-slide z-score normalisation of every numeric feature.
    if ns.per_slide_zscore:
        if "slide_id" not in df.columns:
            raise SystemExit("--per-slide-zscore needs slide_id in the CSV.")
        for col in features:
            grouped = df.groupby("slide_id")[col]
            mean = grouped.transform("mean")
            std = grouped.transform("std").replace(0, 1)
            df[col] = (df[col] - mean) / std
        print(f"  per-slide z-scored {len(features)} features", file=sys.stderr)
    print(f"  {len(df):,} nuclei across {df['donor_id'].nunique()} donors",
          file=sys.stderr)
    print(f"  features: {features}", file=sys.stderr)
    print(f"  standardize: {ns.standardize}", file=sys.stderr)

    print(f"Running donor-level LOO-CV (model={ns.model}) ...", file=sys.stderr)
    if ns.save_predictions:
        fold_df, pred_df = loo_cv(
            df, features, ns.standardize, ns.seed,
            model=ns.model, collect_predictions=True,
        )
        pred_path = ns.output_dir / "loo_cv_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        print(f"  saved pooled predictions: {pred_path} "
              f"({len(pred_df):,} rows)", file=sys.stderr)
    else:
        fold_df = loo_cv(df, features, ns.standardize, ns.seed,
                         model=ns.model)
    fold_path = ns.output_dir / "loo_cv_per_fold.csv"
    fold_df.to_csv(fold_path, index=False)

    observed_auc = float(np.nanmean(fold_df["auc"].to_numpy()))
    observed_std = float(np.nanstd(fold_df["auc"].to_numpy(), ddof=1))

    p_value = float("nan")
    if not ns.skip_permutation:
        print(f"Running permutation test (n={ns.n_perm}, model={ns.model}) ...",
              file=sys.stderr)
        # Fixed 2026-09-29: permutation_null previously ignored --model,
        # so the RF observed LOO (job 799196) was compared against a
        # logistic null. Published logistic p-values are unaffected.
        perm_aucs = permutation_null(df, features, ns.standardize,
                                      ns.n_perm, ns.seed, model=ns.model)
        pd.DataFrame({"permuted_auc": perm_aucs}).to_csv(
            ns.output_dir / "permutation_auc.csv", index=False,
        )
        # One-sided p: fraction of permuted >= observed, with +1 smoothing.
        n_ge = int(np.sum(perm_aucs >= observed_auc))
        p_value = (n_ge + 1) / (ns.n_perm + 1)

    summary = pd.DataFrame([{
        "n_donors": int(df["donor_id"].nunique()),
        "mean_auc": observed_auc,
        "std_auc": observed_std,
        "permutation_p": p_value,
        "standardize": bool(ns.standardize),
        "n_perm": int(ns.n_perm if not ns.skip_permutation else 0),
    }])
    summary.to_csv(ns.output_dir / "loo_cv_summary.csv", index=False)

    # Provenance sidecar beside each output written above.
    record = slide_exclusion.provenance_record(
        "paper/analyses/step6_loo_cv.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"],
        extra={"labeled_csv_sha256": slide_exclusion.file_sha256(ns.labeled_csv),
               "rows_in": excl_info["rows_in"], "rows_out": excl_info["rows_out"],
               "argv": [str(a) for a in (argv if argv is not None else sys.argv[1:])]},
    )
    for name in ("loo_cv_summary.csv", "loo_cv_per_fold.csv",
                 "loo_cv_predictions.csv" if ns.save_predictions else None,
                 "permutation_auc.csv" if not ns.skip_permutation else None):
        if name:
            slide_exclusion.write_provenance(ns.output_dir / name, record)

    print()
    print("=== LOO-CV summary ===")
    print(f"  donors          : {int(df['donor_id'].nunique())}")
    print(f"  mean AUC        : {observed_auc:.4f}")
    print(f"  std AUC         : {observed_std:.4f}")
    print(f"  permutation p   : {p_value:.4g}"
          if not ns.skip_permutation else "  permutation p   : (skipped)")
    print(f"  standardize     : {ns.standardize}")
    print(f"  outputs in      : {ns.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
