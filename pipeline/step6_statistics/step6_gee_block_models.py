"""
step6_gee_block_models.py — block-term alternatives to the Step 6 headline GEE
OsteoVision Pipeline — Step 6

Read-only companion to step6_gee.py (which is NOT modified). The headline
model in step6_gee.run_all_models is

    cell_count ~ sex + age + C(block_id)
    NegativeBinomial(alpha=1.0), log link, offset = log(bone_area_mm2),
    groups = donor_id, Exchangeable working correlation, robust (sandwich) SE

block_id is the block's number *within* its donor (1..11), so C(block_id)
pools unrelated blocks across donors (block 8 of donor 3 and block 8 of
donor 4 share one coefficient). This script refits, with everything else
identical (outcome, family, alpha, link, offset, donor clusters, robust SE,
sex + age fixed effects):

  current  the headline specification, reproduced and checked against
           p3_rerun_310/gee/results_gee_310.csv
  A        sex + age, Exchangeable, groups = donor_id (no block term)
  B        sex + age, groups = donor_id, nested-exchangeable working
           correlation: slides of the same block (donor_id:block_id)
           correlate rho_w, slides of different blocks of one donor rho_b
           (class NestedExchangeable below; statsmodels' Nested diverged).

for ground-truth counts and classifier (automated) counts. For each fit it
reports RR, Wald 95% CI and p (normal reference, as in the manuscript), the
small-sample variant with a t reference on (n_donors - 1) = 14 df (as in
Results 3.6.1), and the alpha/4 = 0.0125 Bonferroni comparison.

Usage:
    python3 step6_gee_block_models.py --counts-csv ... --pred-csv ... \
        --reference-csv ... --output-dir ...
"""

import argparse
import hashlib
import json
import math
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6_gee  # noqa: E402  (unchanged headline module; reused for data prep)

import statsmodels  # noqa: E402
from statsmodels.genmod.cov_struct import CovStruct, Exchangeable  # noqa: E402
from statsmodels.genmod.families import NegativeBinomial  # noqa: E402
from statsmodels.genmod.generalized_estimating_equations import GEE  # noqa: E402

CELLS = ["Osteoblasts", "Osteocytes"]
PRED_COLS = {"Osteoblasts": "n_osteoblast", "Osteocytes": "n_osteocyte"}
ALPHA = 0.05
ALPHA_BONF = ALPHA / 4  # 0.0125, four prespecified contrasts
AGE_SCALE = 10
NB_ALPHA = 1.0
MAXITER = 200

MODELS = {
    "current": dict(rhs="sex + age + C(block_id)", cov="exchangeable",
                    label="Headline: sex + age + C(block_id), exchangeable, donor clusters"),
    "A": dict(rhs="sex + age", cov="exchangeable",
              label="A: sex + age, exchangeable, donor clusters (no block term)"),
    "B": dict(rhs="sex + age", cov="nested",
              label="B: sex + age, donor clusters, nested-exchangeable working correlation (block within donor)"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NestedExchangeable(CovStruct):
    """Block-within-donor exchangeable working correlation for GEE.

    Within a donor cluster, corr(slide i, slide j) = rho_w when i and j come
    from the same tissue block and rho_b when they come from different blocks
    of that donor. Both are moment estimates from Pearson residuals, mirroring
    statsmodels' Exchangeable.update (same scale estimator and ddof), split by
    pair type. With one block per donor it reduces to Exchangeable.

    statsmodels' own Nested structure was tried first and diverged on every
    fit (variance components of order 1e33 with the fixed-alpha NB family),
    so it is not used.
    """

    def __init__(self, blocks):
        super().__init__()
        self._blocks = np.asarray(blocks).ravel()
        self.dep_params = np.r_[0.0, 0.0]  # [rho_within_block, rho_between_blocks]
        self.raw_dep_params = self.dep_params.copy()

    def initialize(self, model):
        super().initialize(model)
        if len(self._blocks) != model.nobs:
            raise ValueError("block labels do not align with the model rows")
        self.blk_li = model.cluster_list(self._blocks)

    def update(self, params):
        m = self.model
        endog, cached, varfunc = m.endog_li, m.cached_means, m.family.variance
        nobs, ddof = m.nobs, m.ddof_scale
        scale, n_tot = 0.0, 0.0
        s = {"w": 0.0, "b": 0.0}
        n = {"w": 0.0, "b": 0.0}
        for i in range(m.num_group):
            expval, _ = cached[i]
            r = (endog[i] - expval) / np.sqrt(varfunc(expval))
            scale += np.sum(r * r)
            n_tot += len(r)
            iu = np.triu_indices(len(r), 1)
            prod = np.outer(r, r)[iu]
            same = (self.blk_li[i][:, None] == self.blk_li[i][None, :])[iu]
            s["w"] += prod[same].sum()
            n["w"] += same.sum()
            s["b"] += prod[~same].sum()
            n["b"] += (~same).sum()
        scale /= (n_tot * (nobs - ddof) / float(nobs))
        raw = []
        for k in ("w", "b"):
            npairs = n[k]
            raw.append(s[k] / scale / (npairs * (npairs - ddof) / npairs) if npairs > ddof else 0.0)
        self.raw_dep_params = np.array(raw)
        rw, rb = np.clip(raw, 0.0, 0.98)
        self.dep_params = np.r_[rw, rb]

    def covariance_matrix(self, expval, index):
        b = self.blk_li[index]
        rw, rb = self.dep_params
        R = np.where(b[:, None] == b[None, :], rw, rb).astype(float)
        np.fill_diagonal(R, 1.0)
        return R, True

    def summary(self):
        return (f"rho_within_block={self.dep_params[0]:.4f} rho_between_blocks={self.dep_params[1]:.4f} "
                f"(raw {self.raw_dep_params[0]:.4f}, {self.raw_dep_params[1]:.4f})")


def fit(df, rhs, cov):
    kw = dict(groups=df["donor_id"].values, data=df,
              family=NegativeBinomial(alpha=NB_ALPHA), offset=df["log_area"].values)
    if cov == "nested":
        kw["cov_struct"] = NestedExchangeable(df["block_code"].values)
    elif cov == "nested_selftest":  # one block per donor: must equal Exchangeable
        kw["cov_struct"] = NestedExchangeable(np.zeros(len(df)))
    else:
        kw["cov_struct"] = Exchangeable()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GEE.from_formula(f"cell_count ~ {rhs}", **kw)
        res = model.fit(maxiter=MAXITER)
    return res


def effects(res, n_donors):
    out = {}
    dfree = n_donors - 1
    zc, tc = stats.norm.ppf(0.975), stats.t.ppf(0.975, dfree)
    for eff, term, scale in (("sex", "sex[T.F]", 1.0), ("age", "age", float(AGE_SCALE))):
        b, se = float(res.params[term]), float(res.bse[term])
        if not (math.isfinite(se) and se > 0):
            se = float("nan")  # degenerate fit; reported as NaN, never as a result
        z = b / se
        out[eff] = dict(
            coef=b, se=se,
            RR=math.exp(b * scale), lo=math.exp((b - zc * se) * scale), hi=math.exp((b + zc * se) * scale),
            p=float(2 * stats.norm.sf(abs(z))),
            p_statsmodels=float(res.pvalues[term]),
            lo_t=math.exp((b - tc * se) * scale), hi_t=math.exp((b + tc * se) * scale),
            p_t=float(2 * stats.t.sf(abs(z), dfree)),
        )
    return out


def cov_summary(res, cov):
    cs = res.cov_struct
    if isinstance(cs, NestedExchangeable):
        return {"rho_within_block": float(cs.dep_params[0]), "rho_between_blocks": float(cs.dep_params[1]),
                "raw": [float(v) for v in cs.raw_dep_params]}
    return {"exchangeable_rho": float(np.atleast_1d(cs.dep_params)[0])}


def build_frames(counts_csv, pred_csv):
    cc = step6_gee.load_cell_data(counts_csv, required_cols=[
        "slide_id", "donor_id", "sex", "age", "block_id", "bone_area_mm2"] + CELLS)
    pp = pd.read_csv(pred_csv)
    meta = cc[["slide_id", "donor_id", "sex", "age", "block_id", "bone_area_mm2"]]
    merged = pp.merge(meta, on="slide_id", how="inner")
    if len(merged) != len(cc):
        raise SystemExit(f"prediction/count slide overlap {len(merged)} != {len(cc)}")
    frames = {}
    # Ground truth: the headline module's own long-format preparation.
    gt_long = step6_gee.prepare_long_format(cc, CELLS)
    for ct in CELLS:
        frames[("GT", ct)] = gt_long[gt_long["cell_type"] == ct].copy()
        m = merged.copy()
        m["cell_count"] = m[PRED_COLS[ct]].astype(float)
        m["log_area"] = np.log(m["bone_area_mm2"])
        m["sex"] = pd.Categorical(m["sex"], categories=["M", "F"])
        frames[("classifier", ct)] = m
    for df in frames.values():
        df["block_uid"] = df["donor_id"].astype(str) + ":" + df["block_id"].astype(str)
        df["block_code"] = pd.factorize(df["block_uid"])[0]
    return cc, frames


def fit_model_b(df):
    """Model B on one long-format table (cell_count, log_area, sex, age, donor_id, block_id)."""
    d = df.copy()
    d["block_code"] = pd.factorize(d["donor_id"].astype(str) + ":" + d["block_id"].astype(str))[0]
    return fit(d, "sex + age", "nested")


def gee_comparison_b(counts_df, predictions_csv_path, exclusion=None):
    """Model B counterpart of step6_utils.gee_comparison.

    Same inputs, merge, area clip, rounding and output columns as
    step6_utils.gee_comparison (which stays unchanged), with model B in place
    of the exchangeable sex + age GEE, plus the two working correlations.
    """
    import slide_exclusion  # pipeline/slide_exclusion.py, on sys.path via step6_gee

    pred_df = pd.read_csv(predictions_csv_path)
    pred_df, _ = slide_exclusion.filter_frame(
        exclusion, pred_df, "card 811 model B (predictions CSV)", require="all_or_none")
    counts_df, _ = slide_exclusion.filter_frame(
        exclusion, counts_df, "card 811 model B (counts)", require="all_or_none")
    merged = pred_df.merge(
        counts_df[["slide_id", "donor_id", "sex", "age", "block_id", "bone_area_mm2"]],
        on="slide_id", how="inner")
    rows = []
    for ct_name, pred_col in (("Osteocytes", "n_osteocyte"), ("Osteoblasts", "n_osteoblast")):
        for source, count_col, src in (("GT", ct_name, counts_df), ("classifier", pred_col, merged)):
            df = src.copy()
            df["cell_count"] = df[count_col].astype(float)
            df["log_area"] = np.log(df["bone_area_mm2"].clip(lower=0.01))
            df["sex"] = pd.Categorical(df["sex"], categories=["M", "F"])
            res = fit_model_b(df)
            p, b = res.params, res.bse
            rows.append({
                "cell_type": ct_name, "source": source,
                "RR_sex_F": round(float(np.exp(p["sex[T.F]"])), 4),
                "CI_lo_sex": round(float(np.exp(p["sex[T.F]"] - 1.96 * b["sex[T.F]"])), 4),
                "CI_hi_sex": round(float(np.exp(p["sex[T.F]"] + 1.96 * b["sex[T.F]"])), 4),
                "p_sex": round(float(res.pvalues["sex[T.F]"]), 4),
                "RR_age_10y": round(float(np.exp(p["age"] * 10)), 4),
                "CI_lo_age": round(float(np.exp((p["age"] - 1.96 * b["age"]) * 10)), 4),
                "CI_hi_age": round(float(np.exp((p["age"] + 1.96 * b["age"]) * 10)), 4),
                "p_age": round(float(res.pvalues["age"]), 4),
                "n_slides": len(df), "converged": res.converged,
                "rho_within_block": float(res.cov_struct.dep_params[0]),
                "rho_between_blocks": float(res.cov_struct.dep_params[1]),
            })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--counts-csv", required=True)
    ap.add_argument("--pred-csv", required=True)
    ap.add_argument("--reference-csv", required=True,
                    help="p3_rerun_310/gee/results_gee_310.csv (current published values)")
    ap.add_argument("--output-dir", required=True)
    ns = ap.parse_args(argv)

    out_dir = Path(ns.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):  # never overwrite an earlier run
        raise SystemExit(f"output dir is not empty: {out_dir}")

    cc, frames = build_frames(ns.counts_csv, ns.pred_csv)
    n_donors = cc["donor_id"].nunique()
    n_blocks = cc.groupby("donor_id")["block_id"].nunique().sum()
    print(f"slides {len(cc)}  donors {n_donors}  donor-blocks {n_blocks}  "
          f"distinct block_id labels {cc['block_id'].nunique()}")

    rows, covinfo = [], {}
    for (src, ct), df in frames.items():
        for mkey, spec in MODELS.items():
            res = fit(df, spec["rhs"], spec["cov"])
            print(f"fit {src:10s} {ct:11s} {mkey:7s} converged={res.converged} "
                  f"iters={len(getattr(res, 'fit_history', {}).get('params', [])) - 1} "
                  f"b_sex={res.params['sex[T.F]']:.4f} se_sex={res.bse['sex[T.F]']:.4f} "
                  f"b_age={res.params['age']:.5f} se_age={res.bse['age']:.5f}", flush=True)
            covinfo[f"{src}|{ct}|{mkey}"] = cov_summary(res, spec["cov"])
            for eff, v in effects(res, n_donors).items():
                rows.append(dict(source=src, cell=ct, effect=eff, model=mkey, formula=spec["rhs"],
                                 cov_struct=spec["cov"], n=len(df), converged=bool(res.converged), **v))
        # Self-test: the nested structure with a single block per donor must
        # reproduce model A (Exchangeable) exactly.
        a = fit(df, "sex + age", "exchangeable")
        s = fit(df, "sex + age", "nested_selftest")
        diff = float(np.max(np.abs(np.r_[a.params.values - s.params.values, a.bse.values - s.bse.values])))
        print(f"selftest {src} {ct}: max |diff| vs Exchangeable = {diff:.2e}")
        if diff > 1e-6:
            raise SystemExit("NestedExchangeable self-test failed")
        covinfo[f"{src}|{ct}|selftest_max_abs_diff"] = diff
    long = pd.DataFrame(rows)

    # Published Table 4 also ran sex + age exchangeable with bone area clipped
    # at 0.01 mm2 (step6_utils.gee_comparison). Record whether the clip binds.
    clip_binds = int((cc["bone_area_mm2"] < 0.01).sum())

    # Reproduction check against the published table (310-slide rows).
    ref = pd.read_csv(ns.reference_csv)
    ref = ref[ref["slides"] == 310]
    checks = []
    for _, r in ref.iterrows():
        src = "GT" if r["source"] == "GT" else "classifier"
        mkey = "current" if r["set"] == "A" else "A"  # Set B used sex + age only
        mine = long[(long.source == src) & (long.cell == r["cell"]) & (long.effect == r["effect"])
                    & (long.model == mkey)].iloc[0]
        checks.append(dict(set=r["set"], source=src, cell=r["cell"], effect=r["effect"], model=mkey,
                           RR_pub=r["RR_pipeline_4dp"], RR_mine=round(mine.RR, 4),
                           lo_pub=r["RR_lo_4dp"], lo_mine=round(mine.lo, 4),
                           hi_pub=r["RR_hi_4dp"], hi_mine=round(mine.hi, 4),
                           p_pub=r["p"], p_mine=mine.p,
                           match=bool(abs(round(mine.RR, 4) - r["RR_pipeline_4dp"]) < 6e-5
                                      and abs(round(mine.lo, 4) - r["RR_lo_4dp"]) < 6e-5
                                      and abs(round(mine.hi, 4) - r["RR_hi_4dp"]) < 6e-5
                                      and abs(mine.p - r["p"]) < 6e-5)))
    checks = pd.DataFrame(checks)

    # Side-by-side: one row per source x cell x effect.
    def cell_txt(v):
        return f"{v.RR:.3f} ({v.lo:.3f}–{v.hi:.3f}), p={v.p:.4f}"
    sbs = []
    for (src, ct, eff), g in long.groupby(["source", "cell", "effect"], sort=False):
        g = g.set_index("model")
        row = dict(source=src, cell=ct, effect=eff)
        for m in MODELS:
            v = g.loc[m]
            row[f"{m}"] = cell_txt(v)
            row[f"{m}_p_t14"] = round(v.p_t, 4)
            row[f"{m}_lt_alpha4"] = bool(v.p < ALPHA_BONF)
            row[f"{m}_lt_0.05"] = bool(v.p < ALPHA)
        flags = []
        for m in ("A", "B"):
            for thr, name in ((ALPHA_BONF, "alpha/4"), (ALPHA, "0.05")):
                a, b = g.loc["current"].p < thr, g.loc[m].p < thr
                if a != b:
                    flags.append(f"{m} crosses {name} ({'sig->ns' if a else 'ns->sig'})")
                at, bt = g.loc["current"].p_t < thr, g.loc[m].p_t < thr
                if at != bt:
                    flags.append(f"{m} t14 crosses {name} ({'sig->ns' if at else 'ns->sig'})")
        row["flags"] = "; ".join(flags)
        sbs.append(row)
    sbs = pd.DataFrame(sbs)

    long.to_csv(out_dir / "block_models_long.csv", index=False)
    sbs.to_csv(out_dir / "block_models_side_by_side.csv", index=False)
    checks.to_csv(out_dir / "reproduction_check.csv", index=False)
    info = {
        "analysis": "block models",
        "script": str(Path(__file__).resolve()),
        "python": sys.version, "platform": platform.platform(),
        "statsmodels": statsmodels.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "inputs": {k: {"path": str(p), "sha256": sha256(p)} for k, p in
                   (("counts_csv", ns.counts_csv), ("pred_csv", ns.pred_csv), ("reference_csv", ns.reference_csv))},
        "n_slides": int(len(cc)), "n_donors": int(n_donors), "n_donor_blocks": int(n_blocks),
        "distinct_block_id_labels": int(cc["block_id"].nunique()),
        "bone_area_below_0.01_clip": clip_binds,
        "family": f"NegativeBinomial(alpha={NB_ALPHA}) fixed, log link",
        "offset": "log(bone_area_mm2)", "groups": "donor_id", "cov_type": "robust (sandwich), statsmodels default",
        "models": MODELS, "alpha_bonferroni": ALPHA_BONF, "t_df": int(n_donors - 1),
        "reproduction_all_match": bool(checks["match"].all()),
        "working_covariance": covinfo,
    }
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    print("\n=== reproduction check (published 310-slide values) ===")
    print(checks.to_string(index=False))
    print("\n=== side by side ===")
    print(sbs[["source", "cell", "effect", "current", "A", "B", "flags"]].to_string(index=False))
    print("\n=== working covariance ===")
    print(json.dumps(covinfo, indent=1))
    print(f"\nbone-area clip binds on {clip_binds} slides; reproduction all match: {info['reproduction_all_match']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
