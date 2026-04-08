# Code index

## Chromatography
- `scripts/01_parse_agilent_export.py` → `chromatografia_results_long.csv`
- `scripts/02_build_chrom_wide.py` → `chromatografia_results_wide.csv`, `chromatografia_qc_summary.md`
- `scripts/10_build_chromatography_report.py` → 
  - `chromatografia_analyte_occurrence_by_variety.csv`
  - `chromatografia_overall_analytes.csv`
  - `chromatografia_occurrence_matrix_display.csv`
  - `chromatografia_selected_runs_nonzero.csv`
  - `chromatografia_report_supervisor.xlsx`
  - `chromatograficky_report_bez_parovania.docx`

## Photo ↔ chromatography matching
- `scripts/03_match_photos_to_chrom.py` →
  - `priradenie_foto_chrom_vsetky_fotky.csv`
  - `priradenie_foto_chrom_exact.csv`
  - `priradenie_foto_chrom_exact_strict.csv`
  - `priradenie_foto_chrom_bez_exact_kandidati.csv`
  - `priradenie_foto_chrom_coverage_by_date.csv`
  - `priradenie_foto_chrom.xlsx`

## Paired dataset and image features
- `scripts/04_build_paired_dataset.py` →
  - `paired_exact_strict_with_image_features.csv`
  - `paired_exact_strict_320/`

## Labels
- `scripts/05_merge_proxy_labels.py` + `config/proxy_label_manifest.csv` →
  - `proxy_label_suggestions.csv`
  - `proxy_label_review_workbook.xlsx`

## Paired chemistry analysis
- `scripts/06_analyze_paired_chemistry.py` →
  - `fig_key_analytes_timecourse.png`
  - `fig_chemistry_heatmap_exact_strict.png`
  - `fig_pca_chemistry_exact_strict.png`
  - `feature_chem_correlations_primary_targets.csv`

## Machine learning baselines
- `scripts/07_train_baselines_lopo.py` →
  - `interim_classification_predictions.csv`
  - `interim_classification_predictions_full58.csv`
  - `interim_classification_predictions_recommended31.csv`
  - `interim_baseline_metrics.csv`
  - `confusion_matrix_metrics_summary.csv`

- `scripts/08_plot_confusion_matrices.py` →
  - per-model and combined confusion matrix figures
  - `LogReg_handcrafted_LOPO_full58_misclassified_samples.csv`

- `scripts/09_make_contact_sheets.py` →
  - cultivar contact sheets
  - representative misclassification figure
