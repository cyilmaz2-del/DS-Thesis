"""Interpretability (sub-question 2, thesis Section 5.3): which information drives the forecasts?

The Lasso and the random forest are fitted once on the development period (1964-2009, purged)
with their selected hyperparameters and feature sets, and explained on the test period 2010-2024:
  * Lasso: standardised coefficients
  * random forest: mean |SHAP value| (TreeExplainer, Lundberg & Lee 2017) on 3,000 random test rows
  * grouped permutation importance: increase in test MSE when a whole block of features is
    shuffled across dates WITHIN each factor (10 repetitions), so that level differences between
    factors are not destroyed. Blocks: own history, cross-factor, market variance (duplicates the
    first cross-factor slot for the long-short factors and the own variance for MKT, so it is
    reported separately), and market state (market return, drawdown, average correlation).
Outputs: tables/lasso_coefficients.csv, rf_shap_importance.csv, group_permutation_importance.csv,
figures/fig_explain.pdf
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from data import CROSS, FACTORS, FEATURE_SETS, FEATURES_A, MARKET
from evaluate import train_before
from models import LassoModel, RFModel, design
from run_test import best_set, cfg_for
from style import MODEL_COLORS, plt

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "figures", ROOT / "tables"


cfg = cfg_for  # selected hyperparameters of a model on a feature set


NICE = {"lrv_1": "Own RV, 1 day", "lrv_5": "Own RV, 5 days", "lrv_22": "Own RV, 22 days", "lrv_66": "Own RV, 66 days",
        "lrv_126": "Own RV, 126 days", "lrv_252": "Own RV, 252 days", "lneg_22": "Own downside RV, 22 days",
        "absret_1": "Own |return|, 1 day", "mkt_lrv_5": "Market RV, 5 days", "mkt_lrv_22": "Market RV, 22 days",
        "mkt_ret_22": "Market return, 22 days", "mkt_drawdown": "Market drawdown", "avg_corr_66": "Avg. factor correlation"}
for j in range(1, 5):
    NICE |= {f"x{j}_lrv_5": f"Other factor {j} RV, 5 days", f"x{j}_lrv_22": f"Other factor {j} RV, 22 days",
             f"x{j}_corr_66": f"Corr. with other factor {j}"}
BLOCKS = {"Own history": FEATURES_A, "Cross-factor": CROSS,
          "Market variance": ["mkt_lrv_5", "mkt_lrv_22"],
          "Market state": [c for c in MARKET if c not in ("mkt_lrv_5", "mkt_lrv_22")]}

if __name__ == "__main__":
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    df = panel.dropna(subset=FEATURE_SETS["C"] + ["y"]).reset_index(drop=True)
    train = train_before(df, "2010-01-01")
    test = df[df.date >= "2010-01-01"].reset_index(drop=True)
    sl, sr = best_set("Lasso"), best_set("RF")
    lasso = LassoModel(**cfg("Lasso", sl)).fit(train, FEATURE_SETS[sl])
    rf = RFModel(**cfg("RF", sr)).fit(train, FEATURE_SETS[sr])
    feats = FEATURE_SETS[sl]  # Lasso coefficients refer to the Lasso's feature set

    # Lasso coefficients (on standardised inputs; last 4 = factor dummies)
    coef = pd.Series(lasso.m.coef_[: len(feats)], index=[NICE[f] for f in feats])
    coef = coef[coef.abs() > 1e-6].sort_values()
    coef.round(4).to_csv(TAB / "lasso_coefficients.csv")
    print("Lasso: non-zero", len(coef), "of", len(feats))
    print(coef.round(3).to_string())

    # SHAP for the random forest
    rng = np.random.default_rng(0)
    sub = test.iloc[rng.choice(len(test), 3000, replace=False)]
    X = design(sub, FEATURE_SETS[sr])
    sv = shap.TreeExplainer(rf.m).shap_values(X, check_additivity=False)
    names = [NICE[f] for f in FEATURE_SETS[sr]] + [f"Factor = {f}" for f in FACTORS[1:]]
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    imp.round(4).to_csv(TAB / "rf_shap_importance.csv")
    print(imp.head(12).round(3).to_string())

    # grouped permutation importance
    rows = []
    for name, m in ((f"Lasso ({sl})", lasso), (f"Random forest ({sr})", rf)):
        base = np.mean((test.y - m.predict(test)) ** 2)
        for b, cols in BLOCKS.items():
            cols = [c for c in cols if c in m.feats]
            if not cols:
                continue
            inc = []
            for rep in range(10):
                t2 = test.copy()
                rng = np.random.default_rng(rep)
                for _, idx in t2.groupby("factor", observed=True).indices.items():
                    t2.loc[t2.index[idx], cols] = t2[cols].values[rng.permutation(idx)]
                inc.append(np.mean((t2.y - m.predict(t2)) ** 2) / base - 1)
            rows.append({"model": name, "block": b, "MSE increase (%)": 100 * np.mean(inc), "sd": 100 * np.std(inc)})
    gp = pd.DataFrame(rows)
    gp.round(2).to_csv(TAB / "group_permutation_importance.csv", index=False)
    print(gp.round(2).to_string(index=False))

    # figure: SHAP top 12 (RF) and Lasso coefficients side by side, stacked vertically
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 7.4))
    top = imp.head(12)[::-1]
    axes[0].barh(top.index, top.values, color=MODEL_COLORS[0], height=0.65)
    axes[0].set_xlabel(f"Mean |SHAP value| (log RV units), random forest ({sr})")
    axes[1].barh(coef.index, coef.values, color=[MODEL_COLORS[0] if v > 0 else MODEL_COLORS[1] for v in coef.values], height=0.65)
    axes[1].axvline(0, color="#666666", lw=0.8)
    axes[1].set_xlabel(f"Standardised coefficient, Lasso ({sl})")
    fig.tight_layout()
    fig.savefig(FIG / "fig_explain.pdf")
    fig.savefig(FIG / "fig_explain.png")
