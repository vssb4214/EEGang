# EEGang — COGS 138 Final Project

**Can EEG Predict Fast vs. Slow Familiar Song Recognition?**

Group **EEGang**: Aries Cole, Ryan Van Bruinisse, Suraj Bendi

## Research question

Can EEG activity recorded during music listening predict whether a participant will recognize a familiar song quickly or slowly?

## Quick start

```bash
pip install -r requirements.txt

# Link or clone OpenNeuro ds005876 into ./ds005876
# (behavioral TSV + events included in a minimal clone)

# Optional: download raw EEG and extract features (large download)
python scripts/download_and_extract_eeg.py

# Build analysis CSVs and figures
python scripts/build_cogs138_analysis.py

# Generate notebook
python scripts/make_notebook.py

# Validate deliverables
python validate_final_project.py
```

## Main deliverable

- `FinalProject-GroupXYZ.ipynb` — full write-up and analysis
- `analysis/cogs138_fast_slow_trials.csv` — trial-level labels and features
- `visuals/cogs138_final/` — figures for presentation

## Dataset

[OpenNeuro ds005876](https://openneuro.org/datasets/ds005876) — Song Familiarity EEG. Raw EEG `.fdt` files require download via `openneuro-py` or DataLad (see `scripts/download_and_extract_eeg.py`).

## Presentation

- `presentation_script_2min.md` — short talk script
- `presentation_outline_8min.md` — backup outline
- `slides.md` — slide bullets
