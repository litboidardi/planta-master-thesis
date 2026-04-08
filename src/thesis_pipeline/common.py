
from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd


CANONICAL_ANALYTES = [
    "CBC",
    "CBCA",
    "CBD",
    "CBDA",
    "CBDVA",
    "CBG",
    "CBGA",
    "CBN",
    "D8-THC",
    "D9-THC",
    "THCA-A",
    "THCVA",
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_float(value) -> float | np.nan:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.floating)):
        try:
            if math.isnan(float(value)) or math.isinf(float(value)):
                return np.nan
        except Exception:
            return np.nan
        return float(value)
    text = str(value).strip().replace(",", ".")
    if text == "":
        return np.nan
    try:
        val = float(text)
        if math.isnan(val) or math.isinf(val):
            return np.nan
        return val
    except Exception:
        return np.nan


def safe_bool(value) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def dd_mm_yy_to_iso(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})[-/](\d{2})", text.strip())
    if not m:
        return None
    day, month, year2 = map(int, m.groups())
    year = 2000 + year2
    try:
        return f"{year:04d}-{month:02d}-{day:02d}"
    except Exception:
        return None


def split_series_and_date(name: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Returns (prefix_clean, sample_date_iso, suffix_clean).
    """
    if not isinstance(name, str):
        name = "" if name is None else str(name)
    text = name.strip()
    m = re.search(r"(?P<prefix>.*?)(?P<date>\d{1,2}[-/]\d{1,2}[-/]\d{2})(?P<suffix>.*)$", text)
    if not m:
        prefix = re.sub(r"\s+", " ", text).strip()
        return prefix, None, None
    prefix = re.sub(r"[\s/_-]+$", "", m.group("prefix").strip())
    suffix = re.sub(r"^[\s/_-]+", "", m.group("suffix").strip())
    return prefix, dd_mm_yy_to_iso(m.group("date")), suffix or None


def classify_folder_tags(*texts: str) -> str:
    combined = " ".join([t for t in texts if isinstance(t, str)]).lower()
    tags: list[str] = []

    standard_keywords = [
        "cal", "kal", "standard", "std", "blank", "mix", "kyselin", "001", "qc"
    ]
    technical_keywords = ["skuska", "test", "trial", "oprava", "repeat", "rerun"]
    ok_keywords = [" ok", "ok ", "_ok", "-ok", "(ok)"]

    if any(k in combined for k in standard_keywords):
        tags.append("standard_or_cal")
    if any(k in combined for k in technical_keywords):
        tags.append("technical_or_test")
    if any(k in combined for k in ok_keywords):
        tags.append("ok_tag")

    if re.search(r"\b(?:CBG|HVN|MID|HEV)\s*\d+\b", combined, flags=re.I):
        tags.append("biological_candidate")

    return ";".join(dict.fromkeys(tags))


def parse_series_key(prefix_clean: str) -> tuple[Optional[str], Optional[int]]:
    if prefix_clean is None:
        return None, None
    m = re.match(r"^\s*([A-Za-z]+)\s*(\d+)\s*$", str(prefix_clean))
    if not m:
        return None, None
    cultivar = m.group(1).upper()
    try:
        plant_num = int(m.group(2))
    except Exception:
        plant_num = None
    return cultivar, plant_num


def count_non_null_by_prefix(row: pd.Series, prefix: str) -> int:
    return int(row.filter(like=prefix).notna().sum())


def representative_run_score(row: pd.Series) -> float:
    score = 0.0
    score += float(count_non_null_by_prefix(row, "amount_mgL_"))
    score += float(count_non_null_by_prefix(row, "conc_pct_"))
    if not bool(row.get("zero_sample_amount", False)):
        score += 20.0
    tags = str(row.get("folder_tags", "")).lower()
    name_blob = " ".join(
        [str(row.get("folder", "")), str(row.get("sample_name", "")), str(row.get("description", ""))]
    ).lower()
    if "technical_or_test" in tags:
        score -= 10.0
    if any(k in name_blob for k in ["skuska", "test", "oprava", "trial"]):
        score -= 8.0
    if "ok_tag" in tags or re.search(r"(^|[\s_-])ok($|[\s_-])", name_blob):
        score += 2.0
    inj = pd.to_datetime(row.get("inj_datetime"), errors="coerce")
    if pd.notna(inj):
        # mild preference for earlier injections when score is tied
        score += (1e-8 * (2_000_000_000 - int(inj.value // 10**9)))
    return score


def select_representative_runs(wide_df: pd.DataFrame) -> pd.DataFrame:
    df = wide_df.copy()
    if "prefix_clean" not in df.columns:
        raise ValueError("Expected column 'prefix_clean' in wide chromatograph table.")
    cultivar_plant = df["prefix_clean"].apply(parse_series_key)
    df["cultivar"] = cultivar_plant.apply(lambda x: x[0])
    df["plant_num"] = cultivar_plant.apply(lambda x: x[1])
    df["representative_score"] = df.apply(representative_run_score, axis=1)

    biological = df[df["cultivar"].notna() & df["sample_date"].notna()].copy()
    biological["sample_date"] = pd.to_datetime(biological["sample_date"], errors="coerce").dt.date.astype(str)
    biological = biological.sort_values(
        ["cultivar", "plant_num", "sample_date", "representative_score"],
        ascending=[True, True, True, False],
    )
    selected = (
        biological.groupby(["cultivar", "plant_num", "sample_date"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    return selected


def canonical_analyte_order(columns: Iterable[str], prefix: str) -> list[str]:
    names = [c.replace(prefix, "", 1) for c in columns if c.startswith(prefix)]
    seen: list[str] = []
    for analyte in CANONICAL_ANALYTES:
        if analyte in names:
            seen.append(analyte)
    for analyte in sorted(names):
        if analyte not in seen:
            seen.append(analyte)
    return seen
