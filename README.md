# Extrakcia príznakov a rozpoznávanie vzorov v poľnohospodárskej produkcii - Diplomová práca - teoretický základ

Diplomová práca sa zameriava na návrh a implementáciu systému pre monitorovanie poľnohospodárskej produkcie s dôrazom na skleníkové pestovanie konope.

# Diplomová práca – kódová časť projektu

Tento repozitár zhromažďuje kód, ktorý bol použitý na spracovanie chromatografických dát, párovanie fotografií k rastlinám, extrakciu obrazových príznakov, baseline modely strojového učenia a generovanie tabuliek / figúr do diplomovej práce.

## Čo tu je

- `scripts/01_parse_agilent_export.py`  
  Parsovanie Agilent/OpenLab exportu (`*.sirslt`, `*.rx`, `*.acaml`) do long CSV.

- `scripts/02_build_chrom_wide.py`  
  Pivot long → wide, základný QC sumár chromatografických behov.

- `scripts/03_match_photos_to_chrom.py`  
  Párovanie fotografií ku chromatografickým behov podľa `cultivar + plant + sample_date`.

- `scripts/04_build_paired_dataset.py`  
  Cropovanie obrázkov na 320×320 a extrakcia hand-crafted obrazových príznakov.

- `scripts/05_merge_proxy_labels.py`  
  Pripojenie proxy label manifestu k paired datasetu a export review workbooku.

- `scripts/06_analyze_paired_chemistry.py`  
  Chemické grafy a korelácie nad paired datasetom.

- `scripts/07_train_baselines_lopo.py`  
  Baseline ML pipeline: `KMeans`, `LogisticRegression` s `Leave-One-Plant-Out`, `RandomForest`.

- `scripts/08_plot_confusion_matrices.py`  
  Generovanie `confusion matrix` figúr zo saved predictions.

- `scripts/09_make_contact_sheets.py`  
  Contact sheets pre labeled cropy a reprezentatívne misclassifications.

- `scripts/10_build_chromatography_report.py`  
  Supervisor-facing chromatografický report bez párovania k fotografiám.

## Odporúčaná štruktúra raw dát

```text
data/
  raw/
    agilent_export/
      *.sirslt/
    photos/
      konope_fotografie.zip
```

## Minimálny pipeline

```bash
python scripts/01_parse_agilent_export.py data/raw/agilent_export --out data/interim/chromatografia_results_long.csv
python scripts/02_build_chrom_wide.py data/interim/chromatografia_results_long.csv --out-wide data/interim/chromatografia_results_wide.csv --out-qc data/interim/chromatografia_qc_summary.md
python scripts/03_match_photos_to_chrom.py data/raw/photos/konope_fotografie.zip data/interim/chromatografia_results_wide.csv --out-dir data/interim/matching
python scripts/04_build_paired_dataset.py data/interim/matching/priradenie_foto_chrom_exact_strict.csv data/raw/photos/konope_fotografie.zip --out-dir data/interim/paired_exact_strict_320 --out-csv data/interim/paired_exact_strict_with_image_features.csv
python scripts/05_merge_proxy_labels.py data/interim/paired_exact_strict_with_image_features.csv config/proxy_label_manifest.csv --out-csv data/interim/proxy_label_suggestions.csv --out-workbook data/interim/proxy_label_review_workbook.xlsx
python scripts/07_train_baselines_lopo.py data/interim/proxy_label_suggestions.csv --out-dir data/interim/baselines
python scripts/08_plot_confusion_matrices.py data/interim/baselines/interim_classification_predictions_full58.csv --pred-recommended data/interim/baselines/interim_classification_predictions_recommended31.csv --out-dir data/interim/confusion
```

## Dôležitá poznámka

Časť kódu bola v priebehu projektu exportovaná priamo ako samostatné `.py` súbory, časť bola spätne zrekonštruovaná z uložených intermediate CSV / PNG / DOCX výstupov tak, aby bol verejný GitHub repozitár kompletný a použiteľný. Detail je v `manifests/RECONSTRUCTION_NOTE.md`.