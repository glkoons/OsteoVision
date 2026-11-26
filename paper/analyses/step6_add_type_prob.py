"""Merge HoVer-Net per-nucleus ``type_prob`` vectors into labeled_nuclei CSV.

The labeled CSV keeps ``hovernet_type`` (argmax class id) but drops the
full ``type_prob`` — a 6-element probability over the PanNuke classes.
The probabilities carry strictly more information. This script re-reads
each HoVer-Net JSON, extracts ``type_prob`` for every nucleus that
appears in the labeled CSV, and writes a new CSV with 6 extra columns
(``type_prob_0`` ... ``type_prob_5``).

Usage
-----
    python paper/analyses/step6_add_type_prob.py \
        --labeled-csv /data/.../labeled_nuclei_filtered.csv \
        --hovernet-root /data/.../step3/hovernet \
        --output /data/.../labeled_with_type_prob.csv

PanNuke class indices (see pipeline/step3_cells/type_info.json):
  0: background   1: neoplastic   2: inflammatory
  3: connective   4: dead         5: epithelial

Osteoblasts and osteocytes are mesenchymal (would map loosely to
"connective" in PanNuke). ``type_prob_3`` is the feature most likely
to carry signal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def load_type_probs(json_path: Path) -> dict[int, list[float]]:
    """Return ``{pred_id: [type_prob_0, ..., type_prob_5]}`` from a JSON."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    nuc = data.get("nuc", data)  # allow flat format too
    out: dict[int, list[float]] = {}
    for key, entry in nuc.items():
        try:
            nid = int(key)
        except ValueError:
            continue
        tp = entry.get("type_prob")
        if tp is None:
            continue
        # Ensure length-6 (pad with zeros if shorter).
        v = list(tp) + [0.0] * max(0, 6 - len(tp))
        out[nid] = v[:6]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labeled-csv", type=Path, required=True)
    ap.add_argument("--hovernet-root", type=Path, required=True,
                    help="Root containing {slide_id}/json/{slide_id}.json.")
    ap.add_argument("--output", type=Path, required=True)
    ns = ap.parse_args(argv)

    df = pd.read_csv(ns.labeled_csv)
    for req in ("slide_id", "pred_id"):
        if req not in df.columns:
            raise SystemExit(f"labeled CSV must have {req!r} column.")

    new_cols = [f"type_prob_{i}" for i in range(6)]
    for c in new_cols:
        df[c] = float("nan")

    slide_ids = df["slide_id"].unique()
    for i, sid in enumerate(slide_ids, 1):
        j = ns.hovernet_root / sid / "json" / f"{sid}.json"
        if not j.exists():
            print(f"[warn] missing JSON for {sid}; leaving NaNs.",
                  file=sys.stderr)
            continue
        probs = load_type_probs(j)
        mask = df["slide_id"] == sid
        pred_ids = df.loc[mask, "pred_id"].astype(int).tolist()
        rows = [probs.get(pid, [float("nan")] * 6) for pid in pred_ids]
        df.loc[mask, new_cols] = rows
        if i % 20 == 0 or i == len(slide_ids):
            print(f"  {i}/{len(slide_ids)} slides merged", file=sys.stderr)

    # Report coverage.
    n_total = len(df)
    n_filled = df[new_cols[0]].notna().sum()
    print(f"type_prob merged on {n_filled}/{n_total} rows "
          f"({100*n_filled/n_total:.1f}%)", file=sys.stderr)

    ns.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ns.output, index=False)
    print(f"Wrote {ns.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
