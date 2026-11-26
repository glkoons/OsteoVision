"""Stratify the cohort band-dropout match rate (asymmetric_band ship
decision evidence) by donor, sex, age decade, and slide.

Reads ``per_slide_dropouts.csv`` produced by SLURM 812094 and
``donor_metadata.csv`` (donor_id → sex / age). Writes:

    output/diagnostics/cohort_band_dropout/
        per_donor_match_rate.csv   — donor-level summary
        per_sex_match_rate.csv     — sex-level summary
        per_age_decade_match_rate.csv
        outlier_slides.csv         — slides whose match rate deviates
                                     from the cohort by >1 σ

Cohort summary (recomputed from CSV, not relying on the SLURM tail):

    n_in_bone_gt40              518 303     # detections recovered
    n_recovered_gt_match        215 009     # match a GT OC w/in 10 µm
    overall match rate           41.5 %     # 215 009 / 518 303
    fraction of GT OC recovered  44.0 %     # 215 009 / 488 982

CLI flags: ``--cohort-csv``, ``--donor-csv``, ``--out-dir`` — point at
your own cohort's per-slide dropout CSV / donor metadata / output
directory. The cohort CSV and the output directory default to
``output/diagnostics/cohort_band_dropout/``; the donor table defaults to
``pipeline/step6_statistics/donor_metadata.csv``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
COHORT_CSV = (REPO_ROOT / "output" / "diagnostics" / "cohort_band_dropout"
              / "per_slide_dropouts.csv")
DONOR_CSV = (REPO_ROOT / "pipeline" / "step6_statistics"
             / "donor_metadata.csv")
OUT_DIR = REPO_ROOT / "output" / "diagnostics" / "cohort_band_dropout"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-csv", type=Path, default=COHORT_CSV,
                    help="Per-slide dropout CSV produced by the cohort "
                         "band-dropout diagnostic.")
    ap.add_argument("--donor-csv", type=Path, default=DONOR_CSV,
                    help="Donor metadata CSV with donor_id / sex / age "
                         "columns.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="Directory to write the per-donor / per-sex / "
                         "per-age-decade / outlier CSVs into.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.cohort_csv)
    # drop the (currently empty) error rows defensively; the ``error``
    # column is optional (older CSVs / reader-supplied CSVs may omit it)
    if "error" in df.columns:
        df = df[df["error"].fillna("").str.strip() == ""].copy()

    donor_raw = pd.read_csv(args.donor_csv)
    DONOR_REQUIRED = ["donor_id", "sex", "age"]
    missing_donor_cols = [c for c in DONOR_REQUIRED if c not in donor_raw.columns]
    if missing_donor_cols:
        raise ValueError(
            f"{args.donor_csv} is missing required columns: "
            f"{missing_donor_cols}. Expected at minimum {DONOR_REQUIRED}; "
            f"got {list(donor_raw.columns)}."
        )
    donor_meta = donor_raw[DONOR_REQUIRED].drop_duplicates()
    donor_meta["donor_id"] = donor_meta["donor_id"].astype(int)
    df["donor_id"] = df["donor_id"].astype(int)

    df = df.merge(donor_meta, on="donor_id", how="left")
    missing = sorted(df.loc[df["sex"].isna(), "donor_id"].unique().tolist())
    if missing:
        raise ValueError(
            f"{len(missing)} donor_id(s) missing from the donor table: "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    # ----- Cohort total
    n_recovered_total = int(df["n_in_bone_gt40"].sum())
    n_match_total = int(df["n_recovered_gt_match"].sum())
    n_gt_oc_total = int(df["gt_oc_total"].sum())
    print("Cohort totals:")
    print(f"  slides:                       {len(df):>4d}")
    print(f"  donors:                       {df['donor_id'].nunique():>4d}")
    print(f"  recovered (in_bone+>40 um):   {n_recovered_total:>10,d}")
    print(f"  match GT OC within 10 um:     {n_match_total:>10,d}")
    print(f"  GT OC dots cohort-wide:       {n_gt_oc_total:>10,d}")
    print(f"  overall match rate:           {100.0 * n_match_total / n_recovered_total:.1f} %")
    print(f"  fraction of GT OC recovered:  {100.0 * n_match_total / n_gt_oc_total:.1f} %")
    print()

    # ----- Per-donor breakdown
    per_donor = (df.groupby("donor_id")
                 .agg(n_slides=("slide_id", "nunique"),
                      sex=("sex", "first"),
                      age=("age", "first"),
                      n_recovered=("n_in_bone_gt40", "sum"),
                      n_match=("n_recovered_gt_match", "sum"),
                      n_gt_oc=("gt_oc_total", "sum"))
                 .reset_index())
    per_donor["match_pct"] = (
        100.0 * per_donor["n_match"] / per_donor["n_recovered"]
    ).round(1)
    per_donor["recall_pct"] = (
        100.0 * per_donor["n_match"] / per_donor["n_gt_oc"]
    ).round(1)
    per_donor = per_donor.sort_values("donor_id")
    per_donor.to_csv(args.out_dir / "per_donor_match_rate.csv", index=False)
    print("Per-donor match rate (sorted by donor_id):")
    print(per_donor[["donor_id", "sex", "age", "n_slides",
                     "n_recovered", "n_match", "n_gt_oc",
                     "match_pct", "recall_pct"]].to_string(index=False))
    print()

    # ----- Per-sex
    per_sex = (df.groupby("sex")
               .agg(n_slides=("slide_id", "nunique"),
                    n_donors=("donor_id", "nunique"),
                    n_recovered=("n_in_bone_gt40", "sum"),
                    n_match=("n_recovered_gt_match", "sum"),
                    n_gt_oc=("gt_oc_total", "sum"))
               .reset_index())
    per_sex["match_pct"] = (
        100.0 * per_sex["n_match"] / per_sex["n_recovered"]
    ).round(1)
    per_sex["recall_pct"] = (
        100.0 * per_sex["n_match"] / per_sex["n_gt_oc"]
    ).round(1)
    per_sex.to_csv(args.out_dir / "per_sex_match_rate.csv", index=False)
    print("Per-sex match rate:")
    print(per_sex.to_string(index=False))
    print()

    # ----- Per-age-decade
    df["age_decade"] = (df["age"] // 10) * 10
    per_age = (df.groupby("age_decade")
               .agg(n_slides=("slide_id", "nunique"),
                    n_donors=("donor_id", "nunique"),
                    n_recovered=("n_in_bone_gt40", "sum"),
                    n_match=("n_recovered_gt_match", "sum"),
                    n_gt_oc=("gt_oc_total", "sum"))
               .reset_index())
    per_age["match_pct"] = (
        100.0 * per_age["n_match"] / per_age["n_recovered"]
    ).round(1)
    per_age["recall_pct"] = (
        100.0 * per_age["n_match"] / per_age["n_gt_oc"]
    ).round(1)
    per_age.to_csv(args.out_dir / "per_age_decade_match_rate.csv", index=False)
    print("Per-age-decade match rate:")
    print(per_age.to_string(index=False))
    print()

    # ----- Outlier slides (per-slide match rate)
    df["slide_match_pct"] = (
        100.0 * df["n_recovered_gt_match"] / df["n_in_bone_gt40"].replace(0, pd.NA)
    )
    finite = df["slide_match_pct"].dropna()
    mu, sigma = finite.mean(), finite.std()
    print(f"Per-slide match rate distribution:")
    print(f"  mean:  {mu:.1f} %")
    print(f"  std:   {sigma:.1f} %")
    print(f"  min:   {finite.min():.1f} %  ({df.loc[df['slide_match_pct'].idxmin(), 'slide_id']})")
    print(f"  max:   {finite.max():.1f} %  ({df.loc[df['slide_match_pct'].idxmax(), 'slide_id']})")
    print()

    high_mask = df["slide_match_pct"] > mu + sigma
    low_mask = df["slide_match_pct"] < mu - sigma
    outliers = df[high_mask | low_mask].copy()
    outliers["direction"] = "high"
    outliers.loc[low_mask, "direction"] = "low"
    outliers = outliers.sort_values("slide_match_pct")
    outliers[[
        "slide_id", "donor_id", "sex", "age",
        "n_in_bone_gt40", "n_recovered_gt_match",
        "slide_match_pct", "direction",
    ]].to_csv(args.out_dir / "outlier_slides.csv", index=False)
    print(f"Outlier slides (>1 SD from mean): {len(outliers):d}")
    print(f"  high outliers (>{mu + sigma:.1f}%): "
          f"{int(high_mask.sum())} slides — asymmetric works well")
    print(f"  low outliers (<{mu - sigma:.1f}%):  "
          f"{int(low_mask.sum())} slides — asymmetric struggles")
    print()
    print("Top 5 LOW-outlier slides (asymmetric_band most likely "
          "hallucinating empty lacunae):")
    for _, row in outliers[outliers["direction"] == "low"].head(5).iterrows():
        print(f"  {row['slide_id']:25s}  donor {row['donor_id']:>2}  "
              f"({row['sex']}{row['age']})  "
              f"recovered={int(row['n_in_bone_gt40']):>5d}  "
              f"match_pct={row['slide_match_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
