"""Diagnose why some donors' LOO-CV AUC is low.

Prints, for each donor:
  - nucleus count (total, in-band, per-class)
  - osteoblast:osteocyte ratio
  - per-feature median and IQR, compared to the cohort median

Flags donors whose feature distributions sit far from the cohort median
(KS distance per feature). Large distances suggest feature-space drift
(stain variation, shrinkage, imaging pipeline change) rather than a
model-capacity problem.

Usage
-----
    python paper/analyses/step6_donor_diagnostic.py \
        --labeled-csv .../labeled_nuclei_filtered.csv \
        --donor-csv .../donor_metadata.csv \
        --loo-fold-csv .../loo_cv_per_fold.csv \
        --output-dir /tmp/step6_diag/

Writes ``donor_summary.csv`` with per-donor stats joined to LOO AUC,
plus ``feature_ks_matrix.csv`` (KS distance per feature × donor).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _donor_table import attach_donor_id  # noqa: E402
# The exclusion-list helper lives in pipeline/slide_exclusion.py.
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline"))
import slide_exclusion  # noqa: E402

DEFAULT_FEATURES = [
    "bone_surface_dist_um", "area_px2",
    "circularity", "bbox_eccentricity",
]


def main(argv=None) -> int:
    """Write per-donor summary and KS-distance tables; return 0 on success.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labeled-csv", type=Path, required=True)
    ap.add_argument("--donor-csv", type=Path, default=None,
                    help="Donor table (columns slide_id, donor_id). Required "
                         "when the labeled CSV has no donor_id column.")
    ap.add_argument("--loo-fold-csv", type=Path, default=None,
                    help="Optional: loo_cv_per_fold.csv from step6_loo_cv.py.")
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    ap.add_argument("--output-dir", type=Path, required=True)
    slide_exclusion.add_cli_arguments(ap)
    ns = ap.parse_args(argv)

    features = [c.strip() for c in ns.features.split(",") if c.strip()]
    df = pd.read_csv(ns.labeled_csv)
    exclusion = slide_exclusion.from_cli(ns)
    df, excl_info = slide_exclusion.filter_frame(
        exclusion, df, "step6_donor_diagnostic.py (labeled CSV)",
        require="all_or_none")
    # Donor from a donor_id column or the donor table, never from the slide
    # name.
    df = attach_donor_id(df, ns.donor_csv, "The labeled CSV")
    df["donor_id"] = df["donor_id"].astype(str)

    ns.output_dir.mkdir(parents=True, exist_ok=True)

    # Per-donor summary stats.
    rows = []
    for donor, sub in df.groupby("donor_id"):
        n = len(sub)
        n_ob = int((sub["gt_label"].str.lower() == "osteoblast").sum())
        n_oc = int((sub["gt_label"].str.lower() == "osteocyte").sum())
        row = {
            "donor_id": donor,
            "n_total": n,
            "n_osteoblast": n_ob,
            "n_osteocyte": n_oc,
            "ob_to_oc_ratio": (n_ob / n_oc) if n_oc else float("nan"),
        }
        for f in features:
            if f in sub.columns:
                row[f"{f}_median"] = float(sub[f].median())
                row[f"{f}_iqr"] = float(sub[f].quantile(0.75)
                                        - sub[f].quantile(0.25))
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("donor_id")

    # Join in per-fold AUC if available.
    if ns.loo_fold_csv and ns.loo_fold_csv.exists():
        loo = pd.read_csv(ns.loo_fold_csv)
        # Compare donor IDs as text on both sides of the join.
        loo["held_out_donor"] = loo["held_out_donor"].astype(str)
        summary = summary.merge(loo, left_on="donor_id",
                                right_on="held_out_donor", how="left")

    # KS distance: each donor vs cohort-minus-this-donor, per feature.
    ks_rows = []
    for donor, sub in df.groupby("donor_id"):
        other = df[df["donor_id"] != donor]
        row = {"donor_id": donor}
        for f in features:
            if f in sub.columns and f in other.columns:
                a = sub[f].dropna().to_numpy()
                b = other[f].dropna().to_numpy()
                if len(a) > 5 and len(b) > 5:
                    row[f"ks_{f}"] = float(ks_2samp(a, b).statistic)
        ks_rows.append(row)
    ks_df = pd.DataFrame(ks_rows).sort_values("donor_id")
    ks_df["ks_mean"] = ks_df.filter(like="ks_").mean(axis=1)

    summary = summary.merge(ks_df, on="donor_id", how="left")
    summary.to_csv(ns.output_dir / "donor_summary.csv", index=False)
    ks_df.to_csv(ns.output_dir / "feature_ks_matrix.csv", index=False)
    record = slide_exclusion.provenance_record(
        "paper/analyses/step6_donor_diagnostic.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"])
    for name in ("donor_summary.csv", "feature_ks_matrix.csv"):
        slide_exclusion.write_provenance(ns.output_dir / name, record)

    # Print top-3 and bottom-3 by AUC (if available).
    print()
    print("=== Per-donor summary (sorted by AUC if available) ===")
    show_cols = ["donor_id", "n_total", "n_osteoblast", "n_osteocyte",
                 "ob_to_oc_ratio", "ks_mean"]
    if "auc" in summary.columns:
        show_cols.append("auc")
        summary = summary.sort_values("auc")
    print(summary[show_cols].to_string(index=False,
                                        float_format=lambda v: f"{v:.4f}"))

    print()
    print("=== Per-feature KS distance (cohort-vs-donor; higher = more drift) ===")
    ks_cols = ["donor_id"] + [c for c in ks_df.columns if c.startswith("ks_")]
    print(ks_df[ks_cols].to_string(index=False,
                                    float_format=lambda v: f"{v:.4f}"))

    # Correlate AUC with KS distance if available.
    if "auc" in summary.columns and "ks_mean" in summary.columns:
        corr = summary[["auc", "ks_mean"]].corr().iloc[0, 1]
        print()
        print(f"Correlation(AUC, ks_mean) = {corr:.3f}  "
              "(more negative = worse donors have more feature-distribution drift)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
