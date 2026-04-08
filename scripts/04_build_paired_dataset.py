
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.common import CANONICAL_ANALYTES, ensure_dir, slugify
from thesis_pipeline.image_utils import center_crop_square, derive_image_review_flags, extract_handcrafted_features


ACID_ANALYTES = ["CBCA", "CBDA", "CBDVA", "CBGA", "THCA-A", "THCVA"]
NEUTRAL_ANALYTES = ["CBC", "CBD", "CBG", "CBN", "D8-THC", "D9-THC"]


def chemistry_summary(row: pd.Series) -> dict:
    acid_total = 0.0
    neutral_total = 0.0
    measured = {}
    for analyte in CANONICAL_ANALYTES:
        col = f"matched_conc_pct_{analyte}"
        if col not in row:
            continue
        val = row[col]
        if pd.notna(val):
            measured[analyte] = float(val)
            if analyte in ACID_ANALYTES:
                acid_total += float(val)
            elif analyte in NEUTRAL_ANALYTES:
                neutral_total += float(val)
    dominant = max(measured.items(), key=lambda kv: abs(kv[1]))[0] if measured else np.nan
    return {
        "chem_acid_total_pct": acid_total,
        "chem_neutral_total_pct": neutral_total,
        "chem_measured_total_pct": acid_total + neutral_total,
        "dominant_analyte_pct": dominant,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the paired photo+chromatography dataset with crops and handcrafted image features.")
    parser.add_argument("match_csv", help="Strict exact match CSV from script 03.")
    parser.add_argument("photo_zip", help="ZIP with source photos.")
    parser.add_argument("--out-dir", default="paired_exact_strict_320", help="Output crop directory.")
    parser.add_argument("--out-csv", default="paired_exact_strict_with_image_features.csv", help="Output CSV path.")
    parser.add_argument("--out-zip", default="", help="Optional ZIP path for the cropped images.")
    parser.add_argument("--crop-size", type=int, default=320, help="Output crop size.")
    args = parser.parse_args()

    out_dir = ensure_dir(Path(args.out_dir))
    match_df = pd.read_csv(args.match_csv).copy()
    match_df["sample_id"] = match_df.apply(lambda r: f"{r['cultivar']}{int(r['plant_num'])}_{r['photo_date']}", axis=1)

    feature_rows = []
    with zipfile.ZipFile(args.photo_zip) as zf:
        for _, row in match_df.iterrows():
            with zf.open(row["photo_zip_path"]) as fh:
                img = Image.open(fh).convert("RGB")
                crop = center_crop_square(img, scale=0.8).resize((args.crop_size, args.crop_size), Image.Resampling.LANCZOS)
                crop_name = f"{row['sample_id']}_{slugify(Path(row['photo_filename']).stem)}.jpg"
                crop_path = out_dir / crop_name
                crop.save(crop_path, quality=92)

                arr = np.array(crop)
                features = extract_handcrafted_features(arr)
                review = derive_image_review_flags(features)
                chem = chemistry_summary(row)
                feature_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "crop_filename": crop_name,
                        "crop_path": str(crop_path),
                        "crop_strategy": f"center_square_80pct_min_dim_resize{args.crop_size}",
                        **chem,
                        **features,
                        **review,
                    }
                )

    feat_df = pd.DataFrame(feature_rows)
    out_df = match_df.merge(feat_df, on="sample_id", how="left")
    out_df.to_csv(args.out_csv, index=False)

    if args.out_zip:
        with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for img_path in sorted(out_dir.glob("*.jpg")):
                zf.write(img_path, img_path.name)

    print(f"Saved {args.out_csv}")
    if args.out_zip:
        print(f"Saved {args.out_zip}")


if __name__ == "__main__":
    main()
