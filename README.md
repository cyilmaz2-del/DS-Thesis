# Forecasting Factor Volatility with Machine Learning (MSc Data Science and Society thesis)

Do Lasso, random forests and gradient-boosted trees forecast next month's volatility of the five
Fama–French factors better than HAR and GJR-GARCH; which information helps; where do the models
fail; and do they generalise to other markets and new data?

## Reproduce
```
pip install -r requirements.txt
bash run_all.sh
```
All random seeds are fixed. `run_all.sh` lists the steps in order; every table in the thesis is
written by `src/tables.py` from the result files.

## Data (not included; see the thesis DSECT statement)
| Folder | Content | Source |
|---|---|---|
| `data/raw/F-F_Research_Data_5_Factors_2x3_daily.CSV` | US daily 5 factors, 1963–2024 | Kenneth R. French Data Library |
| `data/raw/intl/*_5_Factors_Daily.csv` | Europe, Japan, Asia Pacific ex Japan, Developed ex US, North America, 1990–2026 | Kenneth R. French Data Library |
| `data/raw/vix/vix_raw.csv` | daily VIX, 1990–2026 | Cboe Global Markets, via WRDS |
| `data/raw/holdout/F-F_Research_Data_5_Factors_2x3_daily.CSV` | US daily 5 factors from January 2025 (holdout) | WRDS (same Fama–French factors), converted to the French layout |

The regional files already run to September 2026; `external.py` cuts them at December 2024 and `holdout.py` uses January 2025 onwards.

## Code (`src/`)
| Script | What it does | Thesis |
|---|---|---|
| `data.py` | loads the factor files, builds the target (log 22-day realized variance) and feature sets H, A–D | 4.1–4.3 |
| `eda.py` | descriptive statistics and exploratory figures | 5.1 |
| `models.py` | Naive, HAR, HAR-L, GJR-GARCH, Lasso, random forest, LightGBM (one interface) | 4.4 |
| `evaluate.py` | losses (QLIKE, MSE), purged walk-forward procedure, training losses | 4.5–4.6 |
| `run_cv.py`, `summarize_cv.py` | hyperparameter and feature-set selection on 1990–2009 | 5.2 |
| `run_test.py` | test 2010–2024 with yearly refits | 5.2 |
| `compare.py` | Diebold–Mariano, Giacomini–White, Model Confidence Set, pairwise ML tests; training vs validation vs test | 5.2 |
| `explain.py` | Lasso coefficients, SHAP, grouped permutation importance | 5.3 |
| `error_analysis.py` | errors by market regime, volatility shock and factor; figures | 5.4 |
| `external.py`, `external_compare.py` | US-trained models on five other regions, 2010–2024 | 5.5 |
| `holdout.py` | frozen models on January 2025 – August 2026, with block-bootstrap tests | 5.5 |
| `robustness.py` | other shock thresholds, own-variance regimes, no thinning, other seeds | App. B |
| `tables.py`, `style.py` | LaTeX tables; figure style | – |

## Design choices to be able to defend
1. **Target in logs**: realized variance is very right-skewed; its log is nearly symmetric.
2. **Floor on squared returns** at (0.005%)²: returns are rounded to 0.01%, so exact zeros would give log values around −23.
3. **Purging**: 22-day targets overlap, so training rows within 45 calendar days (at least 23 trading days) of an evaluation block are removed.
4. **Thinning**: training uses every 5th trading day; evaluation uses all days (robustness: every day).
5. **Smearing**: variance forecast = exp(log forecast) × centred Duan factor from an inner hold-out; none for Naive and GARCH.
6. **Selection on validation QLIKE only**; the test period 2010–2024 was used more than once during the project (thesis Section 4.9); the 2025–2026 holdout uses the frozen specification.
7. **Tests**: DM with 44 Newey–West lags, conditional Giacomini–White, MCS (block length 22) over the seven main models (four benchmarks incl. HAR-L + three ML), pairwise DM between the ML models and HAR-L; block bootstrap (block length 44) in the short holdout.
9. **Ablation**: set H (Lasso on the three HAR inputs only) separates the effect of longer windows from pooling and the penalty.
10. **`run_all.sh` starts from a clean state** (removes results, tables, figures and the panel), so no stale cache is reused.
8. **International files**: local holidays (all long–short factors exactly 0) are removed, in 1990–2024: Japan 465, North America 53, Asia Pacific ex Japan 6, Europe 4, Developed ex US 3 days (printed by `data.py`). Partial holidays with tiny but non-zero returns remain (e.g. about 120 days for North America in 2010–2024); they move the external results by at most 0.5 percentage points.
11. **HAR-L** (HAR with 66-, 126- and 252-day lags, OLS per factor) is a main benchmark: the long windows of the ML models without ML. It was added after a first test run (see thesis Section 4.9) and is evaluated with exactly the same validation and test procedure as the other models, including the external test and the holdout (estimated on each region's own history, like local HAR).
