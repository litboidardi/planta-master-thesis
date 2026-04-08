
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches
from openpyxl import Workbook

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from thesis_pipeline.common import CANONICAL_ANALYTES, parse_series_key, select_representative_runs


def prepare_tables(wide_csv: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(wide_csv)
    selected = select_representative_runs(df)

    # Filter to runs with non-zero sample amount for the main occurrence table
    selected_nonzero = selected[(~selected["zero_sample_amount"].fillna(False))].copy()

    occurrence_rows = []
    for cultivar, g in selected_nonzero.groupby("cultivar"):
        for analyte in CANONICAL_ANALYTES:
            col = f"amount_mgL_{analyte}"
            if col not in g.columns:
                continue
            positive = g[g[col] > 0]
            occurrence_rows.append(
                {
                    "Odroda": cultivar,
                    "Analyt": analyte,
                    "Behy spolu": int(len(g)),
                    "Detegované behy": int(len(positive)),
                    "Výskyt [%]": round((len(positive) / len(g) * 100) if len(g) else 0.0, 1),
                    "Medián mg/L pri detekcii": round(float(positive[col].median()), 3) if len(positive) else None,
                    "Max mg/L": round(float(positive[col].max()), 3) if len(positive) else None,
                }
            )
    occurrence = pd.DataFrame(occurrence_rows).sort_values(["Odroda", "Detegované behy", "Analyt"], ascending=[True, False, True])

    overall_rows = []
    for analyte in CANONICAL_ANALYTES:
        col = f"amount_mgL_{analyte}"
        if col not in selected_nonzero.columns:
            continue
        positive = selected_nonzero[selected_nonzero[col] > 0]
        overall_rows.append(
            {
                "Analyt": analyte,
                "Detegované behy": int(len(positive)),
                "Počet odrôd s výskytom": int(positive["cultivar"].nunique()),
                "Medián mg/L pri detekcii": round(float(positive[col].median()), 3) if len(positive) else None,
                "Max mg/L": round(float(positive[col].max()), 3) if len(positive) else None,
            }
        )
    overall = pd.DataFrame(overall_rows).sort_values(["Detegované behy", "Analyt"], ascending=[False, True])

    matrix = occurrence.pivot(index="Analyt", columns="Odroda", values="Výskyt [%]").reset_index()

    selected_table = selected_nonzero.copy()
    selected_table["Odroda"] = selected_table["cultivar"]
    selected_table["Séria"] = selected_table["cultivar"].astype(str) + selected_table["plant_num"].astype(str)
    selected_table["Dátum"] = selected_table["sample_date"]
    selected_table["Beh"] = selected_table["folder"]
    selected_table["Tagy"] = selected_table["folder_tags"]
    selected_table["Počet pozitívnych analytov"] = selected_table[[c for c in selected_table.columns if c.startswith("amount_mgL_")]].gt(0).sum(axis=1)
    selected_table["Počet negatívnych analytov"] = selected_table[[c for c in selected_table.columns if c.startswith("amount_mgL_")]].lt(0).sum(axis=1)

    keep_cols = ["Odroda", "Séria", "Dátum", "Beh", "Tagy", "sample_amount", "Počet pozitívnych analytov", "Počet negatívnych analytov"] + [f"amount_mgL_{a}" for a in CANONICAL_ANALYTES if f"amount_mgL_{a}" in selected_table.columns]
    selected_table = selected_table[keep_cols].rename(columns=lambda c: c.replace("amount_mgL_", "mgL_"))

    inventory_qc = pd.DataFrame(
        {
            "Metrika": [
                "Všetky chromatografické behy (wide)",
                "Reprezentatívne biologické behy",
                "Reprezentatívne biologické behy s nenulovou navážkou",
                "Behy so zero_sample_amount",
                "Behy so štandard/kalibrácia tagom",
            ],
            "Hodnota": [
                len(df),
                len(selected),
                len(selected_nonzero),
                int(df["zero_sample_amount"].fillna(False).sum()),
                int(df["folder_tags"].fillna("").str.contains("standard_or_cal").sum()),
            ],
        }
    )

    thesis_use_map = pd.DataFrame(
        {
            "Zistenie z chromatografie": [
                "Dominancia CBGA v časti CBG sérií",
                "Dominancia CBDA v HVN a MID sériách",
                "Prítomnosť minoritných analytov CBCA a CBDVA vo vybraných behoch",
                "Negatívne hodnoty pri CBDA v časti behov – interpretované ako QC / kalibračná limitácia",
                "Potvrdenie časovej variability chemického profilu medzi dňami a rastlinami",
            ],
            "Ako bolo použité v diplomovej práci": [
                "Interpretácia chemických profilov a výber primárnych targetov pre multimodálne prepájanie",
                "Diskusia rozdielov medzi odrodami a PCA / heatmap vizualizácie",
                "Doplnenie tabuľky nájdených analytov a výskytu v odrodách",
                "Sekcia o limitoch chromatografickej časti a reprodukovateľnosti",
                "Podkapitola Dataset, párovanie a chromatografická analýza",
            ],
        }
    )

    return {
        "Occurrence_By_Variety": occurrence,
        "Overall_Analytes": overall,
        "Occurrence_Matrix": matrix,
        "Inventory_QC": inventory_qc,
        "Selected_Runs_Nonzero": selected_table,
        "Thesis_Use_Map": thesis_use_map,
    }


def write_workbook(tables: dict[str, pd.DataFrame], out_xlsx: Path) -> None:
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, df in tables.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def write_docx_report(tables: dict[str, pd.DataFrame], out_docx: Path) -> None:
    doc = Document()
    doc.add_heading("Chromatographic report (without photo pairing)", level=1)
    doc.add_paragraph(
        "This report summarises the chromatographic measurements alone. "
        "Biological runs were separated from standards, calibration runs and technical/test injections; "
        "when multiple runs existed for the same cultivar/plant/date, one representative run was selected."
    )

    qc = tables["Inventory_QC"]
    doc.add_heading("Inventory and QC", level=2)
    for _, row in qc.iterrows():
        doc.add_paragraph(f"{row['Metrika']}: {row['Hodnota']}", style="List Bullet")

    doc.add_heading("Occurrence of analytes by cultivar", level=2)
    doc.add_paragraph(
        "Occurrence means a positive quantified result in the representative chromatographic run. "
        "The main table below is suitable as a supervisor-facing summary."
    )
    occ = tables["Occurrence_By_Variety"]
    table = doc.add_table(rows=1, cols=len(occ.columns))
    for i, col in enumerate(occ.columns):
        table.rows[0].cells[i].text = str(col)
    for _, row in occ.iterrows():
        cells = table.add_row().cells
        for i, col in enumerate(occ.columns):
            cells[i].text = "" if pd.isna(row[col]) else str(row[col])

    doc.add_heading("What was carried into the thesis", level=2)
    thesis_map = tables["Thesis_Use_Map"]
    for _, row in thesis_map.iterrows():
        doc.add_paragraph(f"{row['Zistenie z chromatografie']} → {row['Ako bolo použité v diplomovej práci']}", style="List Bullet")

    doc.save(out_docx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the supervisor-facing chromatography report and summary tables.")
    parser.add_argument("chrom_wide_csv", help="Wide chromatograph CSV.")
    parser.add_argument("--out-dir", default="chromatography_report_outputs", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = prepare_tables(Path(args.chrom_wide_csv))
    tables["Occurrence_By_Variety"].to_csv(out_dir / "chromatografia_analyte_occurrence_by_variety.csv", index=False)
    tables["Overall_Analytes"].to_csv(out_dir / "chromatografia_overall_analytes.csv", index=False)
    tables["Occurrence_Matrix"].to_csv(out_dir / "chromatografia_occurrence_matrix_display.csv", index=False)
    tables["Selected_Runs_Nonzero"].to_csv(out_dir / "chromatografia_selected_runs_nonzero.csv", index=False)
    write_workbook(tables, out_dir / "chromatografia_report_supervisor.xlsx")
    write_docx_report(tables, out_dir / "chromatograficky_report_bez_parovania.docx")
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
