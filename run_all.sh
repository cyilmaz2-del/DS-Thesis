#!/usr/bin/env bash
# Reproduces every number, table and figure of the thesis from the raw data files.
#
# Requirements: Python 3.13 and the packages in requirements.txt (pip install -r requirements.txt).
# Data (not redistributed, see README.md): data/raw/ (Ken French US and international daily
# 5-factor files, VIX history) and data/raw/holdout/ (US factors from January 2025, WRDS).
set -euo pipefail
cd "$(dirname "$0")"
rm -rf results tables figures latex/tables latex/figures data/panel_h22.parquet   # start from the raw data only
cd src

# 1. data and exploratory analysis
python data.py                 # panel: target + features            -> data/panel_h22.parquet
python eda.py                  # descriptive statistics, EDA figures

# 2. model selection: purged walk-forward validation 1990-2009       -> results/cv/, results/cv_best.csv
for m in Naive HAR GARCH HARL; do python run_cv.py "$m"; done   # HARL: HAR with long lags (benchmark without ML)
python run_cv.py Lasso H A B C D   # H: HAR inputs only (ablation)
for m in RF LightGBM; do python run_cv.py "$m" A B C D; done
python summarize_cv.py

# 3. test 2010-2024 with yearly refits, comparison and analyses
python run_test.py             # selected models                     -> results/test/
python compare.py              # losses, DM, GW, MCS, training vs validation vs test
python error_analysis.py       # errors by regime, shock and factor + figures
python explain.py              # Lasso coefficients, SHAP, grouped permutation importance

# 4. generalisation: other regions 2010-2024 and the 2025-2026 holdout
python external.py
python external_compare.py
python holdout.py us
python holdout.py intl
python holdout.py boot

# 5. robustness checks (appendix)
for step in shocks regimes nothin seeds summary; do python robustness.py "$step"; done

# 6. LaTeX tables and figures
python tables.py
mkdir -p ../latex/figures && cp ../figures/*.pdf ../latex/figures/
