
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.image_utils import make_contact_sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate contact sheets and representative misclassification sheets.")
    parser.add_argument("proxy_csv", help="Proxy label CSV from script 05.")
    parser.add_argument("crop_dir", help="Directory with cropped images from script 04.")
    parser.add_argument("--predictions-csv", default="", help="Optional predictions CSV from script 07.")
    parser.add_argument("--out-dir", default="contact_sheets", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.proxy_csv)
    crop_dir = Path(args.crop_dir)

    # Per-cultivar contact sheets
    for cultivar, g in df.sort_values(["plant_num", "photo_date"]).groupby("cultivar"):
        paths = [crop_dir / fn for fn in g["crop_filename"]]
        labels = [f"{sid} | {lab}" for sid, lab in zip(g["sample_id"], g["assistant_proxy_label"])]
        make_contact_sheet(paths, labels, f"{cultivar} proxy labels", out_dir / f"contact_{cultivar}_proxy_labels.jpg")

    if args.predictions_csv:
        pred = pd.read_csv(args.predictions_csv)
        merged = df.merge(pred[["sample_id", "logreg_lopo_pred"]], on="sample_id", how="left")
        mis = merged[merged["assistant_proxy_label"] != merged["logreg_lopo_pred"]].copy()
        if len(mis):
            paths = [crop_dir / fn for fn in mis["crop_filename"]]
            labels = [
                f"{sid} | true={yt} | pred={yp}"
                for sid, yt, yp in zip(mis["sample_id"], mis["assistant_proxy_label"], mis["logreg_lopo_pred"])
            ]
            make_contact_sheet(paths[:16], labels[:16], "Representative misclassified examples", out_dir / "fig_reprezentativne_chybne_klasifikacie.png")

    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
