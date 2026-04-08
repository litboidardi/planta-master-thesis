
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.common import CANONICAL_ANALYTES, canonical_analyte_order


META_COLS = [
    "folder",
    "sample_name",
    "description",
    "creation_date",
    "inj_datetime",
    "sample_type",
    "instrument_name",
    "acq_method",
    "da_method",
    "sample_amount",
    "sample_amount_unit",
    "dil",
    "mult",
    "series",
    "sample_date",
    "prefix_clean",
    "suffix_clean",
    "folder_tags",
    "zero_sample_amount",
]


def build_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    amount_pivot = (
        df_long.pivot_table(index="folder", columns="compound", values="amount", aggfunc="first")
        .rename(columns=lambda c: f"amount_mgL_{c}")
    )
    conc_pivot = (
        df_long.pivot_table(index="folder", columns="compound", values="concentration", aggfunc="first")
        .rename(columns=lambda c: f"conc_pct_{c}")
    )
    meta = df_long.groupby("folder", as_index=True)[META_COLS].first()
    out = meta.join(conc_pivot, how="left").join(amount_pivot, how="left").reset_index(drop=False)

    ordered_conc = canonical_analyte_order(out.columns, "conc_pct_")
    ordered_amount = canonical_analyte_order(out.columns, "amount_mgL_")
    cols = META_COLS[:1] + META_COLS[1:]  # preserve order
    final_cols = ["folder"] + [c for c in META_COLS if c != "folder"]
    final_cols += [f"conc_pct_{a}" for a in ordered_conc if f"conc_pct_{a}" in out.columns]
    final_cols += [f"amount_mgL_{a}" for a in ordered_amount if f"amount_mgL_{a}" in out.columns]
    final_cols = [c for c in final_cols if c in out.columns]
    return out[final_cols]


def build_qc_summary(df_long: pd.DataFrame, df_wide: pd.DataFrame) -> str:
    amount_cols = [c for c in df_wide.columns if c.startswith("amount_mgL_")]
    conc_cols = [c for c in df_wide.columns if c.startswith("conc_pct_")]
    analytes = sorted({c.replace("amount_mgL_", "") for c in amount_cols})

    lines = []
    lines.append("# Chromatography QC summary")
    lines.append("")
    lines.append(f"- Total long rows: {len(df_long)}")
    lines.append(f"- Total runs (wide rows): {len(df_wide)}")
    lines.append(f"- Unique analytes: {len(analytes)}")
    lines.append(f"- Runs with zero `sample_amount`: {int(df_wide['zero_sample_amount'].fillna(False).sum())}")
    lines.append(f"- Long rows with negative amount: {int(df_long.get('negative_amount', pd.Series(dtype=bool)).fillna(False).sum())}")
    lines.append(f"- Long rows with negative concentration: {int(df_long.get('negative_concentration', pd.Series(dtype=bool)).fillna(False).sum())}")
    lines.append("")
    lines.append("## Runs by tag")
    tag_counts = (
        df_wide["folder_tags"]
        .fillna("")
        .replace("", "untagged")
        .value_counts()
        .sort_values(ascending=False)
    )
    for tag, count in tag_counts.items():
        lines.append(f"- {tag}: {count}")
    lines.append("")
    lines.append("## Analyte inventory")
    for analyte in analytes:
        det = int((df_wide[f"amount_mgL_{analyte}"] > 0).fillna(False).sum()) if f"amount_mgL_{analyte}" in df_wide.columns else 0
        neg = int((df_wide[f"amount_mgL_{analyte}"] < 0).fillna(False).sum()) if f"amount_mgL_{analyte}" in df_wide.columns else 0
        lines.append(f"- {analyte}: positive runs={det}, negative runs={neg}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pivot long chromatograph table to one row per run and write QC summary.")
    parser.add_argument("long_csv", help="Input long CSV.")
    parser.add_argument("--out-wide", default="chromatografia_results_wide.csv", help="Output wide CSV path.")
    parser.add_argument("--out-qc", default="chromatografia_qc_summary.md", help="Output QC markdown path.")
    args = parser.parse_args()

    df_long = pd.read_csv(args.long_csv)
    df_wide = build_wide(df_long)
    df_wide.to_csv(args.out_wide, index=False)

    qc_text = build_qc_summary(df_long, df_wide)
    Path(args.out_qc).write_text(qc_text, encoding="utf-8")
    print(f"Saved {args.out_wide}")
    print(f"Saved {args.out_qc}")


if __name__ == "__main__":
    main()
