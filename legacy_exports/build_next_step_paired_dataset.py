import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy


BASE = Path("/mnt/data")
MATCH_CSV = BASE / "priradenie_foto_chrom_exact_strict.csv"
PHOTO_ZIP = BASE / "konope_fotografie.zip"
OUT_DIR = BASE / "paired_exact_strict_320"
OUT_CSV = BASE / "paired_exact_strict_with_image_features.csv"


def center_crop_square(img: Image.Image, scale: float = 0.8) -> Image.Image:
    w, h = img.size
    side = int(min(w, h) * scale)
    left = max(0, (w - side) // 2)
    top = max(0, (h - side) // 2)
    return img.crop((left, top, left + side, top + side))


def circular_mean_deg(vals_deg: np.ndarray) -> float:
    vals_rad = np.deg2rad(vals_deg)
    return float((np.rad2deg(np.arctan2(np.mean(np.sin(vals_rad)), np.mean(np.cos(vals_rad)))) + 360) % 360)


def extract_features(arr_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2LAB)

    rgb_mean = arr_rgb.mean(axis=(0, 1))
    rgb_std = arr_rgb.std(axis=(0, 1))

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(hsv[:, :, 2].mean())
    contrast_rms = float(gray.std())
    entropy = float(shannon_entropy(gray))

    hue_deg = hsv[:, :, 0].astype(np.float32) * 2.0
    hue_mean = circular_mean_deg(hue_deg.flatten())

    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_mask = ((H >= 30) & (H <= 95) & (S >= 40) & (V >= 40))
    amber_mask = ((H >= 5) & (H <= 25) & (S >= 50) & (V >= 50))
    pale_mask = ((S <= 40) & (V >= 160))
    dark_mask = (V <= 45)
    highlight_mask = (V >= 235)

    R = arr_rgb[:, :, 0].astype(np.float32)
    G = arr_rgb[:, :, 1].astype(np.float32)
    B = arr_rgb[:, :, 2].astype(np.float32)
    exg = 2 * G - R - B

    gray_q = (gray / 4).astype(np.uint8)  # 0..63
    glcm = graycomatrix(
        gray_q,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=64,
        symmetric=True,
        normed=True,
    )

    return {
        "rgb_mean_r": float(rgb_mean[0]),
        "rgb_mean_g": float(rgb_mean[1]),
        "rgb_mean_b": float(rgb_mean[2]),
        "rgb_std_r": float(rgb_std[0]),
        "rgb_std_g": float(rgb_std[1]),
        "rgb_std_b": float(rgb_std[2]),
        "hue_mean_deg": hue_mean,
        "brightness_mean": brightness_mean,
        "gray_std_contrast": contrast_rms,
        "laplacian_var_sharpness": sharpness,
        "shannon_entropy": entropy,
        "green_fraction": float(green_mask.mean()),
        "amber_fraction": float(amber_mask.mean()),
        "pale_fraction": float(pale_mask.mean()),
        "dark_fraction": float(dark_mask.mean()),
        "highlight_fraction": float(highlight_mask.mean()),
        "lab_L_mean": float(lab[:, :, 0].mean()),
        "lab_a_mean": float(lab[:, :, 1].mean()),
        "lab_b_mean": float(lab[:, :, 2].mean()),
        "exg_mean": float(exg.mean()),
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "glcm_energy": float(graycoprops(glcm, "energy").mean()),
        "glcm_correlation": float(graycoprops(glcm, "correlation").mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    match_df = pd.read_csv(MATCH_CSV)
    match_df["sample_id"] = match_df.apply(lambda r: f"{r['cultivar']}{int(r['plant_num'])}_{r['photo_date']}", axis=1)

    rows = []
    with zipfile.ZipFile(PHOTO_ZIP) as zf:
        for _, row in match_df.iterrows():
            photo_path = row["photo_zip_path"]
            with zf.open(photo_path) as f:
                img = Image.open(f).convert("RGB")
                crop = center_crop_square(img, scale=0.8).resize((320, 320), Image.Resampling.LANCZOS)

                crop_name = f"{row['sample_id']}_{Path(photo_path).stem.replace(' ', '_')}.jpg"
                crop_path = OUT_DIR / crop_name
                crop.save(crop_path, quality=92)

                features = extract_features(np.array(crop))
                rows.append({
                    "sample_id": row["sample_id"],
                    "crop_filename": crop_name,
                    "crop_path": str(crop_path.relative_to(BASE)),
                    **features,
                })

    feat_df = pd.DataFrame(rows)
    out = match_df.merge(feat_df, on="sample_id", how="left")
    out.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()