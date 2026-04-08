
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy

from .common import slugify


PHOTO_FILENAME_RE = re.compile(
    r"^(?P<cultivar>[A-Za-z]+)(?P<plant>\d+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+at\s+(?P<h>\d{2})\.(?P<m>\d{2})\.(?P<s>\d{2})",
    flags=re.IGNORECASE,
)


def parse_photo_member(member: str) -> Optional[dict]:
    path = Path(member)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        return None
    if "__MACOSX" in member:
        return None
    m = PHOTO_FILENAME_RE.match(path.name)
    if not m:
        return None
    cultivar = m.group("cultivar").upper()
    plant_num = int(m.group("plant"))
    photo_date = m.group("date")
    photo_datetime = f"{photo_date} {m.group('h')}:{m.group('m')}:{m.group('s')}"
    return {
        "photo_zip_path": member,
        "photo_filename": path.name,
        "cultivar": cultivar,
        "plant_num": plant_num,
        "photo_date": photo_date,
        "photo_datetime": photo_datetime,
    }


def center_crop_square(img: Image.Image, scale: float = 0.8) -> Image.Image:
    w, h = img.size
    side = int(min(w, h) * scale)
    left = max(0, (w - side) // 2)
    top = max(0, (h - side) // 2)
    return img.crop((left, top, left + side, top + side))


def circular_mean_deg(vals_deg: np.ndarray) -> float:
    vals_rad = np.deg2rad(vals_deg)
    return float((np.rad2deg(np.arctan2(np.mean(np.sin(vals_rad)), np.mean(np.cos(vals_rad)))) + 360) % 360)


def extract_handcrafted_features(arr_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2LAB)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(hsv[:, :, 2].mean())
    saturation_mean = float(hsv[:, :, 1].mean())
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
        "laplacian_var_sharpness": sharpness,
        "brightness_mean": brightness_mean,
        "saturation_mean": saturation_mean,
        "gray_std_contrast": contrast_rms,
        "green_fraction": float(green_mask.mean()),
        "amber_fraction": float(amber_mask.mean()),
        "pale_fraction": float(pale_mask.mean()),
        "dark_fraction": float(dark_mask.mean()),
        "highlight_fraction": float(highlight_mask.mean()),
        "rgb_mean_r": float(R.mean()),
        "rgb_mean_g": float(G.mean()),
        "rgb_mean_b": float(B.mean()),
        "hue_mean_deg": hue_mean,
        "lab_L_mean": float(lab[:, :, 0].mean()),
        "lab_a_mean": float(lab[:, :, 1].mean()),
        "lab_b_mean": float(lab[:, :, 2].mean()),
        "shannon_entropy": entropy,
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "glcm_energy": float(graycoprops(glcm, "energy").mean()),
        "glcm_correlation": float(graycoprops(glcm, "correlation").mean()),
        "exg_mean": float(exg.mean()),
    }


def derive_image_review_flags(features: dict) -> dict:
    review_blur = bool(features["laplacian_var_sharpness"] < 1855)
    review_exposure = bool((features["brightness_mean"] < 125) or (features["brightness_mean"] > 150))
    review_low_contrast = bool(features["gray_std_contrast"] < 41)
    return {
        "review_blur": review_blur,
        "review_exposure": review_exposure,
        "review_low_contrast": review_low_contrast,
        "recommended_for_image_model": bool(not (review_blur or review_exposure or review_low_contrast)),
    }


def make_contact_sheet(
    image_paths: list[Path],
    labels: list[str],
    title: str,
    out_path: Path,
    thumb_size: int = 220,
    columns: int = 4,
) -> None:
    if not image_paths:
        raise ValueError("No images supplied for contact sheet.")
    rows = int(np.ceil(len(image_paths) / columns))
    pad = 18
    header_h = 60
    label_h = 54
    width = columns * thumb_size + (columns + 1) * pad
    height = header_h + rows * (thumb_size + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((pad, 16), title, fill=(0, 0, 0), font=font)

    for idx, (img_path, label) in enumerate(zip(image_paths, labels)):
        row = idx // columns
        col = idx % columns
        x = pad + col * (thumb_size + pad)
        y = header_h + pad + row * (thumb_size + label_h)
        img = Image.open(img_path).convert("RGB")
        img.thumbnail((thumb_size, thumb_size))
        thumb = Image.new("RGB", (thumb_size, thumb_size), color=(245, 245, 245))
        ox = (thumb_size - img.width) // 2
        oy = (thumb_size - img.height) // 2
        thumb.paste(img, (ox, oy))
        canvas.paste(thumb, (x, y))
        draw.rectangle((x, y + thumb_size + 4, x + thumb_size, y + thumb_size + label_h - 6), outline=(220, 220, 220))
        draw.text((x + 6, y + thumb_size + 12), slugify(img_path.stem), fill=(0, 0, 0), font=font)
        draw.text((x + 6, y + thumb_size + 28), label, fill=(0, 0, 0), font=font)

    canvas.save(out_path, quality=92)


def load_pil_from_zip(zip_path: Path, member: str) -> Image.Image:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return Image.open(io.BytesIO(fh.read())).convert("RGB")
