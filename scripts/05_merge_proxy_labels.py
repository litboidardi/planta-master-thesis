
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from openpyxl import Workbook
except Exception:  # pragma: no cover
    Workbook = None

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))


REVIEW_COLS = [
    "sample_id",
    "cultivar",
    "plant_num",
    "photo_date",
    "photo_filename",
    "crop_filename",
    "assistant_proxy_label",
    "assistant_proxy_confidence",
    "recommended_for_image_model",
    "review_blur",
    "review_exposure",
    "review_low_contrast",
    "matched_sample_name",
    "matched_sample_date",
    "matched_conc_pct_CBGA",
    "matched_conc_pct_CBDA",
    "matched_conc_pct_CBCA",
    "matched_conc_pct_THCA-A",
    "matched_conc_pct_CBDVA",
    "chem_acid_total_pct",
    "chem_neutral_total_pct",
    "chem_measured_total_pct",
    "green_fraction",
    "amber_fraction",
    "pale_fraction",
    "brightness_mean",
    "lab_L_mean",
    "shannon_entropy",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
]


def build_review_workbook(df: pd.DataFrame, out_xlsx: Path) -> None:
    if Workbook is None:
        return
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df[REVIEW_COLS].to_excel(writer, sheet_name="Proxy_labels", index=False)
        manifest = df[["sample_id", "assistant_proxy_label"]].rename(columns={"assistant_proxy_label": "final_label"})
        manifest.to_excel(writer, sheet_name="Final_label_manifest", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge the released proxy label manifest into the paired feature table.")
    parser.add_argument("paired_csv", help="Paired dataset CSV from script 04.")
    parser.add_argument("label_manifest_csv", help="CSV with columns sample_id,label")
    parser.add_argument("--out-csv", default="proxy_label_suggestions.csv", help="Output CSV path.")
    parser.add_argument("--out-workbook", default="proxy_label_review_workbook.xlsx", help="Output review workbook.")
    args = parser.parse_args()

    paired = pd.read_csv(args.paired_csv)
    manifest = pd.read_csv(args.label_manifest_csv)

    label_col = "label"
    if "assistant_proxy_label" in manifest.columns:
        label_col = "assistant_proxy_label"
    elif "final_label" in manifest.columns:
        label_col = "final_label"

    out = paired.merge(manifest[["sample_id", label_col]], on="sample_id", how="left")
    out = out.rename(columns={label_col: "assistant_proxy_label"})
    out["assistant_proxy_confidence"] = "released_manifest"

    preferred_cols = [c for c in REVIEW_COLS if c in out.columns]
    other_cols = [c for c in out.columns if c not in preferred_cols]
    out = out[preferred_cols + other_cols]

    out.to_csv(args.out_csv, index=False)
    build_review_workbook(out, Path(args.out_workbook))
    print(f"Saved {args.out_csv}")
    print(f"Saved {args.out_workbook}")


if __name__ == "__main__":
    main()
