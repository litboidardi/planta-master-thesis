#!/usr/bin/env bash
set -euo pipefail

python scripts/01_parse_agilent_export.py data/raw/agilent_export --out data/interim/chromatografia_results_long.csv
python scripts/02_build_chrom_wide.py data/interim/chromatografia_results_long.csv --out-wide data/interim/chromatografia_results_wide.csv --out-qc data/interim/chromatografia_qc_summary.md
python scripts/03_match_photos_to_chrom.py data/raw/photos/konope_fotografie.zip data/interim/chromatografia_results_wide.csv --out-dir data/interim/matching
python scripts/04_build_paired_dataset.py data/interim/matching/priradenie_foto_chrom_exact_strict.csv data/raw/photos/konope_fotografie.zip --out-dir data/interim/paired_exact_strict_320 --out-csv data/interim/paired_exact_strict_with_image_features.csv
python scripts/05_merge_proxy_labels.py data/interim/paired_exact_strict_with_image_features.csv config/proxy_label_manifest.csv --out-csv data/interim/proxy_label_suggestions.csv --out-workbook data/interim/proxy_label_review_workbook.xlsx
python scripts/06_analyze_paired_chemistry.py data/interim/proxy_label_suggestions.csv --out-dir data/interim/paired_chemistry
python scripts/07_train_baselines_lopo.py data/interim/proxy_label_suggestions.csv --out-dir data/interim/baselines
python scripts/08_plot_confusion_matrices.py data/interim/baselines/interim_classification_predictions_full58.csv --pred-recommended data/interim/baselines/interim_classification_predictions_recommended31.csv --out-dir data/interim/confusion
python scripts/09_make_contact_sheets.py data/interim/proxy_label_suggestions.csv data/interim/paired_exact_strict_320 --predictions-csv data/interim/baselines/interim_classification_predictions_full58.csv --out-dir data/interim/contact_sheets
python scripts/10_build_chromatography_report.py data/interim/chromatografia_results_wide.csv --out-dir data/interim/chrom_report
