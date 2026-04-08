
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.common import (
    count_non_null_by_prefix,
    parse_series_key,
    representative_run_score,
)
from thesis_pipeline.image_utils import parse_photo_member


def load_photo_inventory(photo_zip: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(photo_zip) as zf:
        for member in zf.namelist():
            parsed = parse_photo_member(member)
            if parsed is not None:
                rows.append(parsed)
    if not rows:
        raise ValueError("No parseable image files found in the photo zip.")
    df = pd.DataFrame(rows).sort_values(["cultivar", "plant_num", "photo_date", "photo_datetime"]).reset_index(drop=True)
    return df


def prepare_chrom_inventory(wide_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(wide_csv)
    cultivar_plant = df["prefix_clean"].apply(parse_series_key)
    df["cultivar"] = cultivar_plant.apply(lambda x: x[0])
    df["plant_num"] = cultivar_plant.apply(lambda x: x[1])
    df["sample_date"] = pd.to_datetime(df["sample_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["match_score"] = df.apply(representative_run_score, axis=1)
    df["non_null_amount"] = df.apply(lambda r: count_non_null_by_prefix(r, "amount_mgL_"), axis=1)
    df["non_null_pct"] = df.apply(lambda r: count_non_null_by_prefix(r, "conc_pct_"), axis=1)
    return df


def choose_best_candidate(candidates: pd.DataFrame) -> pd.Series:
    candidates = candidates.sort_values(["match_score", "inj_datetime"], ascending=[False, True]).reset_index(drop=True)
    return candidates.iloc[0]


def build_match_table(photo_df: pd.DataFrame, chrom_df: pd.DataFrame) -> pd.DataFrame:
    analyte_cols = [c for c in chrom_df.columns if c.startswith("amount_mgL_") or c.startswith("conc_pct_")]
    rows = []
    for _, photo in photo_df.iterrows():
        subset = chrom_df[
            (chrom_df["cultivar"] == photo["cultivar"])
            & (chrom_df["plant_num"] == photo["plant_num"])
        ].copy()
        subset_dates = pd.to_datetime(subset["sample_date"], errors="coerce")
        photo_date = pd.to_datetime(photo["photo_date"], errors="coerce")

        exact = subset[subset["sample_date"] == photo["photo_date"]].copy()
        prev_subset = subset[subset_dates <= photo_date].copy()
        next_subset = subset[subset_dates >= photo_date].copy()

        row = dict(photo)
        row["exact_match"] = bool(len(exact) > 0)
        row["exact_chrom_candidates"] = int(len(exact))
        row["exact_candidate_folders"] = "; ".join(exact["folder"].astype(str).tolist()) if len(exact) else np.nan

        if len(prev_subset):
            prev_subset["day_diff"] = (photo_date - pd.to_datetime(prev_subset["sample_date"])).dt.days
            prev_best = prev_subset.sort_values(["day_diff", "match_score"], ascending=[True, False]).iloc[0]
            row["prev_sample_date"] = prev_best["sample_date"]
            row["prev_day_diff"] = int(prev_best["day_diff"])
            row["prev_folder"] = prev_best["folder"]
        else:
            row["prev_sample_date"] = np.nan
            row["prev_day_diff"] = np.nan
            row["prev_folder"] = np.nan

        if len(next_subset):
            next_subset["day_diff"] = (pd.to_datetime(next_subset["sample_date"]) - photo_date).dt.days
            next_best = next_subset.sort_values(["day_diff", "match_score"], ascending=[True, False]).iloc[0]
            row["next_sample_date"] = next_best["sample_date"]
            row["next_day_diff"] = int(next_best["day_diff"])
            row["next_folder"] = next_best["folder"]
        else:
            row["next_sample_date"] = np.nan
            row["next_day_diff"] = np.nan
            row["next_folder"] = np.nan

        matched = None
        if len(exact):
            matched = choose_best_candidate(exact)
            row["matched_match_type"] = "exact"
            row["matched_day_diff"] = 0
        elif len(prev_subset):
            matched = prev_subset.sort_values(["day_diff", "match_score"], ascending=[True, False]).iloc[0]
            row["matched_match_type"] = "previous"
            row["matched_day_diff"] = int(row["prev_day_diff"])
        elif len(next_subset):
            matched = next_subset.sort_values(["day_diff", "match_score"], ascending=[True, False]).iloc[0]
            row["matched_match_type"] = "next"
            row["matched_day_diff"] = int(row["next_day_diff"])
        else:
            row["matched_match_type"] = np.nan
            row["matched_day_diff"] = np.nan

        if matched is not None:
            same_day = subset[subset["sample_date"] == matched["sample_date"]]
            row["match_confidence"] = "exact_high" if row["exact_match"] and len(exact) == 1 else ("exact_review" if row["exact_match"] else "nearest_review")
            row["recommended_for_main_analysis"] = bool(
                row["exact_match"]
                and not bool(matched.get("zero_sample_amount", False))
                and int(matched.get("non_null_amount", 0)) > 0
                and len(same_day) == 1
            )
            row["matched_folder"] = matched["folder"]
            row["matched_sample_name"] = matched["sample_name"]
            row["matched_description"] = matched["description"]
            row["matched_sample_date"] = matched["sample_date"]
            row["matched_inj_datetime"] = matched["inj_datetime"]
            row["matched_sample_amount"] = matched["sample_amount"]
            row["matched_sample_amount_unit"] = matched["sample_amount_unit"]
            row["matched_zero_sample_amount"] = bool(matched.get("zero_sample_amount", False))
            row["matched_same_day_chrom_candidates"] = int(len(same_day))
            row["matched_same_day_candidate_folders"] = "; ".join(same_day["folder"].astype(str).tolist())
            row["matched_duplicate_same_day"] = bool(len(same_day) > 1)
            row["matched_match_score"] = float(matched["match_score"])
            row["matched_non_null_amount"] = int(matched["non_null_amount"])
            row["matched_non_null_pct"] = int(matched["non_null_pct"])
            for col in analyte_cols:
                row[f"matched_{col}"] = matched.get(col)
        else:
            row["match_confidence"] = "unmatched"
            row["recommended_for_main_analysis"] = False

        rows.append(row)

    out = pd.DataFrame(rows)
    return out


def write_workbook(all_df: pd.DataFrame, exact_df: pd.DataFrame, strict_df: pd.DataFrame, no_exact_df: pd.DataFrame, out_xlsx: Path) -> None:
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        summary = pd.DataFrame(
            {
                "Metric": [
                    "All photos",
                    "Exact matches",
                    "Exact strict",
                    "No exact match",
                    "Recommended for main analysis",
                ],
                "Value": [
                    len(all_df),
                    len(exact_df),
                    len(strict_df),
                    len(no_exact_df),
                    int(all_df["recommended_for_main_analysis"].fillna(False).sum()),
                ],
            }
        )
        summary.to_excel(writer, sheet_name="Summary", index=False)
        all_df.to_excel(writer, sheet_name="All_photos", index=False)
        exact_df.to_excel(writer, sheet_name="Exact", index=False)
        strict_df.to_excel(writer, sheet_name="Exact_strict", index=False)
        no_exact_df.to_excel(writer, sheet_name="No_exact_candidates", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Match photo filenames to chromatograph runs using cultivar + plant + sample_date.")
    parser.add_argument("photo_zip", help="ZIP with plant photos.")
    parser.add_argument("chrom_wide_csv", help="Wide chromatograph CSV.")
    parser.add_argument("--out-dir", default="matching_outputs", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    photo_df = load_photo_inventory(Path(args.photo_zip))
    chrom_df = prepare_chrom_inventory(Path(args.chrom_wide_csv))

    all_df = build_match_table(photo_df, chrom_df)
    exact_df = all_df[all_df["exact_match"]].copy()
    strict_df = exact_df[
        (~exact_df["matched_zero_sample_amount"].fillna(False))
        & (~exact_df["matched_duplicate_same_day"].fillna(False))
        & (exact_df["matched_non_null_amount"].fillna(0) > 0)
    ].copy()
    no_exact_df = all_df[~all_df["exact_match"]].copy()

    coverage = (
        exact_df.groupby(["cultivar", "photo_date"], as_index=False)
        .size()
        .rename(columns={"size": "exact_matches"})
        .sort_values(["cultivar", "photo_date"])
    )

    all_df.to_csv(out_dir / "priradenie_foto_chrom_vsetky_fotky.csv", index=False)
    exact_df.to_csv(out_dir / "priradenie_foto_chrom_exact.csv", index=False)
    strict_df.to_csv(out_dir / "priradenie_foto_chrom_exact_strict.csv", index=False)
    no_exact_df.to_csv(out_dir / "priradenie_foto_chrom_bez_exact_kandidati.csv", index=False)
    coverage.to_csv(out_dir / "priradenie_foto_chrom_coverage_by_date.csv", index=False)
    write_workbook(all_df, exact_df, strict_df, no_exact_df, out_dir / "priradenie_foto_chrom.xlsx")
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
