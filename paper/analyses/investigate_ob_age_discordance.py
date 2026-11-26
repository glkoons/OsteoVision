"""Per-donor osteoblast age discordance between classifier and expert counts.

Supplementary Discussion S-D.5 of the OsteoVision manuscript. The donor-level
GEE of classifier osteoblast counts shows an age effect that the expert
(ground-truth) counts do not. This script asks whether that discordance is
carried by a few donors or is a systematic, age-correlated shift.

For each donor, osteoblast density is the summed count over the summed bone
area of its slides, once for the expert dots and once for the classifier
calls. Each density is centred on the cohort mean and divided by its own
standard deviation; the discordance is the classifier score minus the expert
score (positive: the classifier calls relatively more osteoblasts in that
donor). The script reports the Pearson correlation of discordance with donor
age over all donors and again without donors whose discordance lies more than
2 standard deviations from zero.

Inputs (no donor data is stored in this script):

  --gt     cell_counts_compiled.csv from Step 6 (columns slide_id,
           bone_area_mm2, Osteoblasts, and donor_id, sex, age unless
           --donor-csv is given)
  --pred   predicted_cell_counts.csv from Step 5 (slide_id, n_osteoblast)
  --donor-csv  optional donor table (slide_id, donor_id, sex, age), in the
           layout of pipeline/step6_statistics/donor_metadata.csv; it
           replaces the donor columns of --gt

Output, in --out-dir: per_donor_ob_age_discordance.csv (one row per donor)
and correlation_summary.csv. Both carry the donor ages you supplied; keep
them with your donor table.

Run:
    python paper/analyses/investigate_ob_age_discordance.py \\
        --gt <step6>/cell_counts_compiled.csv \\
        --pred <step5>/predicted_cell_counts.csv \\
        --donor-csv <donor_metadata.csv> \\
        --out-dir <folder>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DONOR_COLS = ["donor_id", "sex", "age"]


def load_and_merge(gt_path: Path, pred_path: Path, donor_csv: Path | None) -> pd.DataFrame:
    gt = pd.read_csv(gt_path)
    pred = pd.read_csv(pred_path)
    if donor_csv is not None:
        donors = pd.read_csv(donor_csv)
        missing = [c for c in ["slide_id"] + DONOR_COLS if c not in donors.columns]
        if missing:
            raise SystemExit(f"{donor_csv}: missing column(s) {missing}")
        gt = gt.drop(columns=[c for c in DONOR_COLS if c in gt.columns])
        gt = gt.merge(donors[["slide_id"] + DONOR_COLS], on="slide_id",
                      how="left", validate="one_to_one")
    need = ["slide_id", "bone_area_mm2", "Osteoblasts"] + DONOR_COLS
    missing = [c for c in need if c not in gt.columns]
    if missing:
        raise SystemExit(f"{gt_path}: missing column(s) {missing} "
                         "(give --donor-csv for donor_id, sex and age)")
    if gt[DONOR_COLS].isna().any().any():
        bad = gt.loc[gt[DONOR_COLS].isna().any(axis=1), "slide_id"].tolist()
        raise SystemExit(f"{len(bad)} slide(s) have no donor_id, sex or age, "
                         f"for example {bad[:3]}")
    merged = gt.merge(pred[["slide_id", "n_osteoblast"]], on="slide_id",
                      how="inner", validate="one_to_one")
    for label, a, b in (("expert", gt, merged), ("classifier", pred, merged)):
        lost = set(a["slide_id"]) - set(b["slide_id"])
        if lost:
            print(f"WARNING: {len(lost)} {label} slide(s) have no match in the other table")
    return merged


def per_donor_table(merged: pd.DataFrame) -> pd.DataFrame:
    g = merged.groupby(DONOR_COLS, as_index=False).agg(
        n_slides=("slide_id", "count"),
        bone_area_mm2=("bone_area_mm2", "sum"),
        expert_ob=("Osteoblasts", "sum"),
        classifier_ob=("n_osteoblast", "sum"),
    )
    g["expert_ob_density_per_mm2"] = g["expert_ob"] / g["bone_area_mm2"]
    g["classifier_ob_density_per_mm2"] = g["classifier_ob"] / g["bone_area_mm2"]
    g["density_ratio"] = g["classifier_ob_density_per_mm2"] / g["expert_ob_density_per_mm2"]
    z = {}
    for col in ("expert_ob_density_per_mm2", "classifier_ob_density_per_mm2"):
        centred = g[col] - g[col].mean()
        z[col] = centred / centred.std(ddof=1)
    g["discordance"] = z["classifier_ob_density_per_mm2"] - z["expert_ob_density_per_mm2"]
    return g.sort_values("donor_id").reset_index(drop=True)


def correlations(per_donor: pd.DataFrame) -> pd.DataFrame:
    sd = per_donor["discordance"].std(ddof=1)
    keep = per_donor["discordance"].abs() <= 2 * sd
    rows = []
    for label, sub in (("all donors", per_donor), ("without |discordance| > 2 SD", per_donor[keep])):
        r, p = stats.pearsonr(sub["age"].astype(float), sub["discordance"].astype(float))
        rows.append({"donors": label, "n": len(sub), "pearson_r": r, "p_two_sided": p})
    out = pd.DataFrame(rows)
    out.attrs["excluded"] = per_donor.loc[~keep, "donor_id"].tolist()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", type=Path, required=True, help="Step 6 cell_counts_compiled.csv")
    ap.add_argument("--pred", type=Path, required=True, help="Step 5 predicted_cell_counts.csv")
    ap.add_argument("--donor-csv", type=Path, default=None, help="donor table (slide_id, donor_id, sex, age)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    merged = load_and_merge(args.gt, args.pred, args.donor_csv)
    per_donor = per_donor_table(merged)
    corr = correlations(per_donor)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_donor.to_csv(args.out_dir / "per_donor_ob_age_discordance.csv", index=False, float_format="%.6f")
    corr.to_csv(args.out_dir / "correlation_summary.csv", index=False, float_format="%.6f")

    print(f"{len(merged)} slides, {len(per_donor)} donors")
    for _, row in corr.iterrows():
        print(f"  {row['donors']}: n = {row['n']}, Pearson r = {row['pearson_r']:+.4f}, "
              f"p = {row['p_two_sided']:.4f}")
    excl = corr.attrs.get("excluded", [])
    print(f"  donors beyond 2 SD of discordance: {len(excl)}")
    print(f"Wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
