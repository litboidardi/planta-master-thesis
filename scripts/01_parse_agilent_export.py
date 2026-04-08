
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.common import (
    classify_folder_tags,
    safe_bool,
    safe_float,
    split_series_and_date,
)


NS = {"a": "urn:schemas-agilent-com:acaml21"}


def _findtext(parent, path, default=None):
    if parent is None:
        return default
    el = parent.find(path, NS)
    return el.text if el is not None and el.text is not None else default


def _find_attr(parent, path, attr, default=None):
    if parent is None:
        return default
    el = parent.find(path, NS)
    return el.attrib.get(attr, default) if el is not None else default


def parse_meta(acaml_file: Path) -> dict:
    root = ET.parse(acaml_file).getroot()
    info = {
        "description": root.findtext(".//a:DocInfo/a:Description", default="", namespaces=NS),
        "creation_date": root.findtext(".//a:DocInfo/a:CreationDate", default="", namespaces=NS),
    }

    for cf in root.findall(".//a:CustomField", NS):
        if cf.attrib.get("Name") != "InjectionMetaDataItems":
            continue
        xml_child = cf.find("a:Xml", NS)
        if xml_child is None or len(xml_child) == 0:
            continue
        arr = xml_child[0]
        inj = arr[0] if len(arr) else arr
        info.update(
            {
                "sample_name": inj.attrib.get("SampleName"),
                "sample_type": inj.attrib.get("SampleType"),
                "inj_datetime": inj.attrib.get("InjectionAcqDateTime"),
                "instrument_name": inj.attrib.get("InstrumentName"),
                "acq_method": inj.attrib.get("AcqMethodName"),
                "da_method": inj.attrib.get("DaMethodName"),
                "sample_injections_count": safe_float(inj.attrib.get("InjectionsCount") or inj.attrib.get("SampleInjectionsCount")),
                "dil": _findtext(inj, "Dil"),
                "mult": _findtext(inj, "Mult"),
            }
        )
        sa = inj.find("SampleAmount")
        if sa is not None:
            info["sample_amount"] = safe_float(sa.attrib.get("val"))
            info["sample_amount_unit"] = sa.attrib.get("unit")
        break
    return info


def locate_injection_acaml(zf: zipfile.ZipFile) -> bytes:
    preferred = [
        "Base/InjectionACAML",
        "Base/InjectionACAML.xml",
    ]
    for name in preferred:
        try:
            return zf.read(name)
        except KeyError:
            pass
    for name in zf.namelist():
        if name.lower().endswith("injectionacaml") or name.lower().endswith("injectionacaml.xml"):
            return zf.read(name)
    raise FileNotFoundError("Could not locate InjectionACAML inside .rx archive.")


def parse_folder(folder: Path) -> list[dict]:
    base = folder.name.replace(".sirslt", "")
    info = {"folder": base}
    acaml_files = list(folder.glob("*.acaml"))
    rx_files = list(folder.glob("*.rx"))

    if acaml_files:
        try:
            info.update(parse_meta(acaml_files[0]))
        except Exception as exc:
            info["parse_error_acaml"] = str(exc)

    if not rx_files:
        return []

    with zipfile.ZipFile(rx_files[0]) as zf:
        xml_bytes = locate_injection_acaml(zf)
    root = ET.fromstring(xml_bytes)

    peak_by_id = {}
    for peak in root.findall(".//a:Peak", NS):
        peak_id = peak.attrib.get("id")
        peak_by_id[peak_id] = {
            "peak_retention_time": safe_float(_find_attr(peak, "a:RetentionTime", "val")),
            "peak_area_percent": safe_float(_find_attr(peak, "a:AreaPercent", "val")),
            "peak_height_percent": safe_float(_find_attr(peak, "a:HeightPercent", "val")),
            "baseline_start": safe_float(_find_attr(peak, "a:BaselineStart", "val")),
            "baseline_end": safe_float(_find_attr(peak, "a:BaselineEnd", "val")),
        }

    prefix_clean, sample_date, suffix_clean = split_series_and_date(base)
    folder_tags = classify_folder_tags(base, info.get("sample_name", ""), info.get("description", ""))

    rows: list[dict] = []
    for ic in root.findall(".//a:InjectionCompound", NS):
        name = (ic.findtext("a:CompoundName", default="", namespaces=NS) or "").strip()
        if not name:
            continue

        amount_el = ic.find("a:Amount", NS)
        conc_el = ic.find("a:Concentration", NS)
        area_el = ic.find("a:Area", NS)
        height_el = ic.find("a:Height", NS)
        peak_id_el = ic.find(".//a:Qualified/a:Peaks/a:Peak_ID", NS)

        row = dict(info)
        row.update(
            {
                "compound": name,
                "amount": safe_float(amount_el.attrib.get("val") if amount_el is not None else None),
                "amount_unit": amount_el.attrib.get("unit") if amount_el is not None else None,
                "concentration": safe_float(conc_el.attrib.get("val") if conc_el is not None else None),
                "concentration_unit": conc_el.attrib.get("unit") if conc_el is not None else None,
                "area": safe_float(area_el.attrib.get("val") if area_el is not None else None),
                "height": safe_float(height_el.attrib.get("val") if height_el is not None else None),
                "response_factor": safe_float(_find_attr(ic, "a:ResponseFactor", "val")),
                "response_factor_mode": _findtext(ic, "a:ResponseFactorMode"),
                "quant_type": _findtext(ic, "a:QuantType"),
                "expected_rt": safe_float(_find_attr(ic, "a:ExpectedRetTime", "val")),
                "corr_expected_rt": safe_float(_find_attr(ic, "a:CorrExpectedRetTime", "val")),
                "expected_signal": safe_float(_find_attr(ic, "a:ExpectedSignal", "val")),
                "time_begin": safe_float(_find_attr(ic, "a:TimeBegin", "val")),
                "time_end": safe_float(_find_attr(ic, "a:TimeEnd", "val")),
                "spectra_confirm_result": _findtext(ic, "a:SpectraConfirmResult"),
                "is_internal_standard": safe_bool(_findtext(ic, "a:IsInternalStandard")),
                "is_time_ref": safe_bool(_findtext(ic, "a:IsTimeReference")),
                "has_quant_result": bool(amount_el is not None or conc_el is not None),
                "negative_amount": bool(safe_float(amount_el.attrib.get("val") if amount_el is not None else None) < 0) if amount_el is not None else False,
                "negative_concentration": bool(safe_float(conc_el.attrib.get("val") if conc_el is not None else None) < 0) if conc_el is not None else False,
                "not_detected": bool(
                    pd.isna(safe_float(amount_el.attrib.get("val") if amount_el is not None else None))
                    and pd.isna(safe_float(conc_el.attrib.get("val") if conc_el is not None else None))
                ),
                "series": re.sub(r"\s+", "", prefix_clean or base),
                "sample_date": sample_date,
                "prefix_clean": prefix_clean,
                "suffix_clean": suffix_clean,
                "folder_tags": folder_tags,
                "zero_sample_amount": bool(safe_float(info.get("sample_amount")) == 0),
            }
        )

        peak_id = peak_id_el.attrib.get("id") if peak_id_el is not None else None
        if peak_id and peak_id in peak_by_id:
            row.update(peak_by_id[peak_id])

        rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Agilent/OpenLab .sirslt export into a long CSV table.")
    parser.add_argument("results_dir", help="Directory containing *.sirslt folders.")
    parser.add_argument("--out", default="chromatografia_results_long.csv", help="Output CSV path.")
    args = parser.parse_args()

    folders = sorted(Path(args.results_dir).glob("*.sirslt"))
    if not folders:
        raise SystemExit(f"No .sirslt folders found in {args.results_dir!r}")

    all_rows = []
    for folder in folders:
        all_rows.extend(parse_folder(folder))

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
