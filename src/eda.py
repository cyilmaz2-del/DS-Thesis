"""Exploratory data analysis (thesis Sections 4.1 and 5.1): descriptive statistics and figures.

Outputs: tables/eda_descriptives.csv, eda_feature_corr.csv and four figures in figures/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from data import FACTORS, FEATURE_SETS, load_daily
from style import FACTOR_COLORS, QUIET, plt

FEATURES_C = FEATURE_SETS["C"]

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

r = load_daily()
panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet").dropna(subset=FEATURES_C + ["y"])

# ---- Table: descriptive statistics of daily returns and the target ----------
rows = []
for f in FACTORS:
    x = r[f]
    p = panel[panel.factor == f]
    rv = np.exp(p["y"])
    # autocorrelation of the target at non-overlapping 22-day lags
    y_m = p.set_index("date")["y"].iloc[::22]
    rows.append({
        "Factor": f,
        "Mean (% p.a.)": x.mean() * 252 * 100,
        "Vol (% p.a.)": x.std() * np.sqrt(252) * 100,
        "Skew (daily)": stats.skew(x),
        "Kurtosis (daily)": stats.kurtosis(x),
        "Skew RV22": stats.skew(rv),
        "Skew log RV22": stats.skew(p["y"]),
        "AC(1 month) log RV22": y_m.autocorr(1),
    })
desc = pd.DataFrame(rows).set_index("Factor").round(2)
desc.to_csv(TAB / "eda_descriptives.csv")
print(desc.to_string())

# ---- Figure 1: rolling annualised volatility over time (vertical panels) ----
vol = np.sqrt(r.pow(2).rolling(22).sum() * 252 / 22) * 100
fig, axes = plt.subplots(len(FACTORS), 1, figsize=(6.3, 8.2), sharex=True)
for ax, f in zip(axes, FACTORS):
    ax.plot(vol.index, vol[f], color=FACTOR_COLORS[f], lw=0.6)
    ax.set_ylabel(f"{f}\n(% p.a.)")
    ax.set_ylim(0, None)
axes[-1].set_xlabel("Date")
fig.suptitle("22-day realized volatility of the five factors, 1963–2024", y=0.995)
fig.tight_layout()
fig.savefig(FIG / "fig_vol_timeseries.pdf")
fig.savefig(FIG / "fig_vol_timeseries.png")

# ---- Figure 2: target distribution, level vs log (MKT as example + pooled) ---
fig, axes = plt.subplots(2, 1, figsize=(6.3, 5.2))
rv_ann = np.exp(panel["y"]) * 12  # annualised variance
axes[0].hist(np.sqrt(rv_ann) * 100, bins=120, color=FACTOR_COLORS["MKT"], alpha=0.85)
axes[0].set_xlabel("Next-22-day realized volatility (% p.a.), all factors pooled")
axes[0].set_ylabel("Factor-days")
axes[1].hist(panel["y"], bins=120, color=FACTOR_COLORS["MKT"], alpha=0.85)
axes[1].set_xlabel("Target: log realized variance over the next 22 days")
axes[1].set_ylabel("Factor-days")
fig.tight_layout()
fig.savefig(FIG / "fig_target_distribution.pdf")
fig.savefig(FIG / "fig_target_distribution.png")

# ---- Figure 3: persistence (autocorrelation of monthly log RV) -------------
fig, ax = plt.subplots(figsize=(6.3, 3.2))
lags = np.arange(1, 37)
for f in FACTORS:
    y_m = panel[panel.factor == f].set_index("date")["y"].iloc[::22]
    ax.plot(lags, [y_m.autocorr(int(k)) for k in lags], color=FACTOR_COLORS[f], label=f, lw=1.6)
ax.set_xlabel("Lag (non-overlapping 22-day periods)")
ax.set_ylabel("Autocorrelation")
ax.set_ylim(0, 1)
ax.legend(ncol=5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig_persistence.pdf")
fig.savefig(FIG / "fig_persistence.png")

# ---- Figure 4: Spearman correlation of each feature with the target --------
corr = panel[FEATURES_C + ["y"]].corr(method="spearman")["y"].drop("y").sort_values()
fig, ax = plt.subplots(figsize=(6.3, 6.4))
ax.barh(corr.index, corr.values, color=[FACTOR_COLORS["MKT"] if c > 0 else FACTOR_COLORS["SMB"] for c in corr.values], height=0.7)
ax.axvline(0, color=QUIET, lw=0.8)
ax.set_xlabel("Spearman correlation with target (pooled, 1964–2024)")
fig.tight_layout()
fig.savefig(FIG / "fig_feature_target_corr.pdf")
fig.savefig(FIG / "fig_feature_target_corr.png")
corr.round(3).to_csv(TAB / "eda_feature_corr.csv")
print(corr.round(2).to_string())
print("panel:", panel.date.min().date(), panel.date.max().date(), len(panel))
