"""
step6_block_models_manuscript.py: Table 3, Table 4 and the manuscript numbers under model B

Model B (chosen 2026-11-18): negative-binomial GEE (alpha 1, log link),
offset log(bone_area_mm2), donor clusters, robust (sandwich) SE, fixed
effects sex + age, nested-exchangeable working correlation with the tissue
block (donor_id:block_id) inside the donor (step6_gee_block_models.py).
Used for ground-truth and classifier counts alike. Model A (sex + age,
exchangeable) is reported once, as the sensitivity check of the osteoblast
sex effect.

CIs use z = 1.96 as the pipeline does; t(14) values use n_donors - 1 df.

Writes into --out-dir (refuses to overwrite any file):
    Table3_modelB.csv, Table4_modelB.csv, numbers_modelB_long.csv,
    MANUSCRIPT_NUMBERS_B.md
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6_gee_block_models as bm  # noqa: E402

Z = 1.96
ALPHA, ALPHA4 = 0.05, 0.05 / 4
CELL_ORDER = ["Osteoblasts", "Osteocytes"]
EFF_LABEL = {"sex": "Sex (F vs M)", "age": "Age (per 10 years)"}


def estimates(res, n_donors):
    out = {}
    df_t = n_donors - 1
    tc = stats.t.ppf(0.975, df_t)
    for eff, term, scale in (("sex", "sex[T.F]", 1.0), ("age", "age", 10.0)):
        b, se = float(res.params[term]), float(res.bse[term])
        z = b / se
        out[eff] = dict(
            RR=math.exp(b * scale), lo=math.exp((b - Z * se) * scale), hi=math.exp((b + Z * se) * scale),
            p=float(res.pvalues[term]),
            p_t14=float(2 * stats.t.sf(abs(z), df_t)),
            lo_t14=math.exp((b - tc * se) * scale), hi_t14=math.exp((b + tc * se) * scale),
        )
    return out


def write_new(path, text):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--counts-csv", required=True)
    ap.add_argument("--pred-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ns = ap.parse_args(argv)
    out = Path(ns.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cc, frames = bm.build_frames(ns.counts_csv, ns.pred_csv)
    n_donors = int(cc["donor_id"].nunique())
    rows = []
    for (src, ct), df in frames.items():
        res = bm.fit(df, "sex + age", "nested")
        rho = res.cov_struct.dep_params
        for eff, v in estimates(res, n_donors).items():
            rows.append(dict(model="B", source=src, cell=ct, effect=eff, n_slides=len(df),
                             converged=bool(res.converged), rho_within_block=float(rho[0]),
                             rho_between_blocks=float(rho[1]), **v))
    resA = bm.fit(frames[("GT", "Osteoblasts")], "sex + age", "exchangeable")
    a = estimates(resA, n_donors)["sex"]
    rows.append(dict(model="A", source="GT", cell="Osteoblasts", effect="sex", n_slides=len(frames[("GT", "Osteoblasts")]),
                     converged=bool(resA.converged), rho_within_block=np.nan, rho_between_blocks=np.nan, **a))
    long = pd.DataFrame(rows)
    long["lt_alpha4"] = long["p"] < ALPHA4
    long["lt_0.05"] = long["p"] < ALPHA
    long["t14_lt_alpha4"] = long["p_t14"] < ALPHA4
    long["t14_lt_0.05"] = long["p_t14"] < ALPHA

    B = long[long.model == "B"].set_index(["source", "cell", "effect"])

    # Table 3 (ground truth), layout of the manuscript table.
    t3 = ["Cell type,Effect,Rate ratio,95% CI,Significant"]
    for ct in CELL_ORDER:
        for eff in ("sex", "age"):
            v = B.loc[("GT", ct, eff)]
            sig = f"Yes (p = {v.p:.3f})" if v.p < ALPHA else "No"
            t3.append(f"{ct},{EFF_LABEL[eff]},{v.RR:.2f},{v.lo:.2f}–{v.hi:.2f},{sig}")
    write_new(out / "Table3_modelB.csv", "\n".join(t3) + "\n")

    # Table 4 (ground truth versus classifier), layout of the manuscript table.
    def cell4(v):
        return f"{v.RR:.3f} ({v.lo:.3f}–{v.hi:.3f}, p = {v.p:.3f})"
    t4 = ["Cell type,Effect,Ground-truth RR (95% CI; p),Classifier RR (95% CI; p)"]
    for ct in CELL_ORDER:
        for eff in ("sex", "age"):
            t4.append(f"{ct},{EFF_LABEL[eff]},\"{cell4(B.loc[('GT', ct, eff)])}\",\"{cell4(B.loc[('classifier', ct, eff)])}\"")
    write_new(out / "Table4_modelB.csv", "\n".join(t4) + "\n")

    if (out / "numbers_modelB_long.csv").exists():
        raise SystemExit("refusing to overwrite numbers_modelB_long.csv")
    long.to_csv(out / "numbers_modelB_long.csv", index=False)

    # MANUSCRIPT_NUMBERS_B.md
    L = ["# Manuscript numbers under model B", "",
         "Model B: negative-binomial GEE (alpha fixed at 1, log link), offset log(bone area, mm²), "
         f"clustered by donor ({n_donors} donors, {len(cc)} slides), robust (sandwich) standard errors, fixed effects "
         "sex + age, and a nested-exchangeable working correlation: slides from the same tissue block correlate "
         "rho_w, slides from different blocks of the same donor rho_b. Used for ground-truth and classifier counts. "
         "95% CI = exp(b ± 1.96·SE); p from the normal reference (as before); t(14) = small-sample variant on "
         f"{n_donors - 1} df. α/4 = 0.0125. Age effects per 10 years. Sex: female relative to male.", "",
         "| Source | Cell | Effect | RR | 95% CI | p | α/4 (0.0125) | t(14) p | t(14) 95% CI | rho_w | rho_b | converged |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for src in ("GT", "classifier"):
        for ct in CELL_ORDER:
            for eff in ("sex", "age"):
                v = B.loc[(src, ct, eff)]
                L.append(f"| {'Ground truth' if src == 'GT' else 'Classifier'} | {ct} | {EFF_LABEL[eff]} | "
                         f"{v.RR:.3f} | {v.lo:.3f}–{v.hi:.3f} | {v.p:.4f} | "
                         f"{'below' if v.p < ALPHA4 else 'above'} | {v.p_t14:.4f} | {v.lo_t14:.3f}–{v.hi_t14:.3f} | "
                         f"{v.rho_within_block:.3f} | {v.rho_between_blocks:.3f} | {v.converged} |")
    ob = B.loc[("GT", "Osteoblasts", "sex")]
    L += ["", "## Text-ready values", "",
          f"- Abstract, Results 3.6.1, Table 3, Figure 4A, Discussion: osteoblast density female vs male "
          f"RR = {ob.RR:.2f}, 95% CI {ob.lo:.2f}–{ob.hi:.2f}, p = {ob.p:.3f} "
          f"({'below' if ob.p < ALPHA4 else 'above'} α/4 = 0.0125).",
          f"- Small-sample variant, t reference on 14 df: p = {ob.p_t14:.3f} (95% CI {ob.lo_t14:.2f}–{ob.hi_t14:.2f}).",
          f"- Figure 4B: osteocyte RR {B.loc[('GT', 'Osteocytes', 'sex')].RR:.2f} "
          f"(95% CI {B.loc[('GT', 'Osteocytes', 'sex')].lo:.2f}–{B.loc[('GT', 'Osteocytes', 'sex')].hi:.2f}), "
          f"p = {B.loc[('GT', 'Osteocytes', 'sex')].p:.3f}.",
          f"- Sensitivity (model A, sex + age, exchangeable, no block structure): osteoblast sex RR = {a['RR']:.2f}, "
          f"95% CI {a['lo']:.2f}–{a['hi']:.2f}, p = {a['p']:.3f} "
          f"({'below' if a['p'] < ALPHA4 else 'above'} α/4); t(14) p = {a['p_t14']:.3f}.",
          "- Working correlations (rho_w same block / rho_b different blocks, same donor): "
          + "; ".join(f"{'ground truth' if s == 'GT' else 'classifier'} {c.lower()} "
                      f"{B.loc[(s, c, 'sex')].rho_within_block:.2f} / {B.loc[(s, c, 'sex')].rho_between_blocks:.2f}"
                      for s in ("GT", "classifier") for c in CELL_ORDER) + ".",
          "- Contrasts below α/4 under model B: "
          + (", ".join(f"{s} {c} {e}" for (s, c, e), v in B.iterrows() if v.p < ALPHA4) or "none") + ".",
          "- Contrasts below 0.05 under model B: "
          + (", ".join(f"{s} {c} {e} (p = {v.p:.3f})" for (s, c, e), v in B.iterrows() if v.p < ALPHA) or "none") + ".",
          "- Table 3 and the ground-truth rows of Table 4 are now one model, so they carry the same numbers; "
          "the paragraph explaining 1.43 versus 1.45 is no longer needed.",
          "- All model B fits converged: " + str(bool(B["converged"].all())) + ".",
          "", "Files: Table3_modelB.csv, Table4_modelB.csv, numbers_modelB_long.csv (unrounded)."]
    write_new(out / "MANUSCRIPT_NUMBERS_B.md", "\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
