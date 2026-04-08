# Reconstruction note

Tento repozitár kombinuje dve vrstvy:

1. **Priamo exportované skripty z pracovného prostredia**
   - `legacy_exports/parse_agilent_chrom.py`
   - `legacy_exports/build_next_step_paired_dataset.py`

2. **Doplnené / zrekonštruované skripty**
   - z uložených intermediate CSV, PNG, XLSX a DOCX výstupov
   - cieľom bolo spraviť verejný GitHub repozitár kompletný a spustiteľný

To znamená:
- parsovanie chromatografie a cropovanie / feature extraction vychádza z pôvodne exportovaných `.py` súborov,
- párovanie fotografií, baseline modely, confusion matrix plotting a supervisor chromatografický report boli znovu zostavené tak, aby zodpovedali saved outputs a workflow použitému v práci,
- `config/proxy_label_manifest.csv` je v repo pridaný ako **kanonický label manifest** pre aktuálnu verziu experimentov.