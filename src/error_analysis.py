"""Error analysis and disparate impact on the test period 2010-2024 (thesis Section 5.4).

Where do the models fail, and are errors spread evenly over groups? Groups:
  * market regime at the forecast date: terciles of the market's trailing 22-day
    log realized variance, with cut-offs taken from the development period (pre-2010)
  * volatility shocks: realized variance over the next 22 days more than doubles
    relative to the trailing 22 days (y - lrv_22 > log 2)
  * factor
Bias      = mean(log forecast - log realized variance) of the log forecast (before smearing).
Var ratio = exp(mean(log variance forecast - log realized variance)): the geometric-mean ratio of
            the variance forecast (after smearing) to realized variance; because smearing lifts the
            forecast to the conditional mean, compare models with each other rather than with 1.
Significance: Diebold-Mariano test against HAR within each group (daily mean loss difference over
the group's factor-days, Newey-West with 44 lags), for QLIKE and the log MSE.
Also: the decomposition of each model's total QLIKE gain over HAR into shock and no-shock days.
Outputs: tables/error_by_{regime,shock,factor}.csv and three figures.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from compare import dm_test
from run_test import best_set, label
from style import MODEL_COLORS, QUIET, plt

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "figures", ROOT / "tables"

from run_cv import ML_MODELS as ML_MAIN  # noqa: E402
MODELS = ["Naive_C", "HAR_C", "GARCH_C", "HARL_C"] + [f"{m}_{best_set(m)}" for m in ML_MAIN]
KEY = {m: f"{m}_{best_set(m)}" for m in ML_MAIN}
LABEL = {k: label(k) for k in MODELS}

panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
dev = panel[panel.date < "2010-01-01"].dropna(subset=["mkt_lrv_22"])
cuts = dev.drop_duplicates("date")["mkt_lrv_22"].quantile([1 / 3, 2 / 3]).values

frames = {}
for k in MODELS:
    f = pd.read_parquet(ROOT / "results" / "test" / f"{k}.parquet")
    f = f.merge(panel[["date", "factor", "lrv_22", "mkt_lrv_22"]].assign(factor=lambda d: d.factor.astype(str)),
                on=["date", "factor"], how="left")
    f["regime"] = pd.cut(f["mkt_lrv_22"], [-np.inf, *cuts, np.inf], labels=["Calm", "Normal", "Turbulent"])
    f["shock"] = np.where(f["y"] - f["lrv_22"] > np.log(2), "Shock", "No shock")
    f["err"] = f["yhat"] - f["y"]
    f["verr"] = np.log(f["var_hat"]) - f["y"]  # log variance forecast (incl. smearing) minus log RV
    frames[k] = f


def group_table(by):
    """Losses and bias per group and model, plus losses relative to HAR in the same group."""
    rows = []
    for k, f in frames.items():
        g = f.groupby(by, observed=True)
        rows.append(pd.DataFrame({"model": LABEL[k], "n": g.size(), "QLIKE": g.qlike.mean(), "MSE": g.mse.mean(),
                                  "Bias": g.err.mean(), "Var ratio": np.exp(g.verr.mean())}).reset_index())
    t = pd.concat(rows)
    har = t[t.model == "HAR"].set_index(by)
    t["QLIKE rel. HAR"] = t.QLIKE.values / har.loc[t[by], "QLIKE"].values
    t["MSE rel. HAR"] = t.MSE.values / har.loc[t[by], "MSE"].values
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for by, name in (("regime", "regime"), ("shock", "shock"), ("factor", "factor")):
        t = group_table(by)
        if by in ("regime", "shock"):
            # DM test against HAR within each group: daily mean loss difference over the factor-days in the
            # group (dates without such rows are skipped), Newey-West with 44 lags as in the main comparison
            har = frames["HAR_C"].set_index(["date", "factor"])
            extra = []
            for k, f in frames.items():
                a = f.set_index(["date", "factor"])
                for grp in a[by].dropna().unique():
                    m = a[by] == grp
                    d = (a.loc[m] .qlike - har.loc[a.index[m]].qlike).groupby(level=0).mean()
                    dm = (a.loc[m].mse - har.loc[a.index[m]].mse).groupby(level=0).mean()
                    extra.append({"model": LABEL[k], by: grp,
                                  "DM p QLIKE": np.nan if k == "HAR_C" else dm_test(d, 0 * d)[1],
                                  "DM p MSE": np.nan if k == "HAR_C" else dm_test(dm, 0 * dm)[1]})
            t = t.merge(pd.DataFrame(extra), on=["model", by], how="left")
        if by == "factor":
            # per-factor DM tests against HAR (one observation per date and factor), and QLIKE without 2020
            har = frames["HAR_C"].set_index(["factor", "date"])
            extra = []
            for k, f in frames.items():
                g = f.set_index(["factor", "date"])
                for fac in g.index.get_level_values(0).unique():
                    a, b = g.loc[fac], har.loc[fac]
                    keep = a.index.year != 2020
                    extra.append({"model": LABEL[k], "factor": fac,
                                  "DM p QLIKE": np.nan if k == "HAR_C" else dm_test(a.qlike, b.qlike)[1],
                                  "DM p MSE": np.nan if k == "HAR_C" else dm_test(a.mse, b.mse)[1],
                                  "QLIKE rel. HAR excl. 2020": a.qlike[keep].mean() / b.qlike[keep].mean(),
                                  "DM p QLIKE excl. 2020": np.nan if k == "HAR_C" else dm_test(a.qlike[keep], b.qlike[keep])[1]})
            t = t.merge(pd.DataFrame(extra), on=["model", "factor"], how="left")
        t.round(4).to_csv(TAB / f"error_by_{name}.csv", index=False)
        print(t.round(3).to_string(index=False), "\n")
    print("regime cut-offs (annualised market vol, %):", np.round(np.sqrt(np.exp(cuts) * 12) * 100, 1))
    print("share of shock rows:", (frames["HAR_C"].shock == "Shock").mean().round(3))

    # decomposition: contribution of shock and no-shock days to the total QLIKE (and MSE) gain over HAR,
    # in % of HAR's total loss (the two parts add up to the total gain)
    har = frames["HAR_C"]
    dec = []
    for k, f in frames.items():
        if k == "HAR_C":
            continue
        row = {"model": LABEL[k]}
        for loss in ("qlike", "mse"):
            tot = har[loss].sum()
            for s in ("Shock", "No shock"):
                m = f.shock == s
                row[f"{loss} gain from {s} (%)"] = 100 * (har[loss][m.values].sum() - f[loss][m].sum()) / tot
            row[f"{loss} total gain (%)"] = 100 * (1 - f[loss].sum() / tot)
        dec.append(row)
    pd.DataFrame(dec).round(2).to_csv(TAB / "error_shock_decomposition.csv", index=False)
    print(pd.DataFrame(dec).round(2).to_string(index=False))

    # ---- Figure: predicted vs actual (HAR vs random forest): the required error-pattern plot ----
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 7.6), sharex=True)
    for ax, k in zip(axes, ["HAR_C", f"RF_{best_set('RF')}"]):
        f = frames[k]
        ax.hexbin(f.y, f.yhat, gridsize=45, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        lo, hi = -9.5, -2.5
        ax.plot([lo, hi], [lo, hi], color=QUIET, lw=1, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(LABEL[k])
        ax.set_ylabel("Forecast log RV")
    axes[1].set_xlabel("Actual log RV (next 22 days)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pred_vs_actual.pdf")
    fig.savefig(FIG / "fig_pred_vs_actual.png")

    # ---- Figure: QLIKE relative to HAR by test year ----
    yearly = pd.read_csv(TAB / "test_qlike_by_year.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    for c, k in zip(MODEL_COLORS[2:], ["GARCH_C", "HARL_C", KEY["Lasso"], KEY["RF"], KEY["LightGBM"]]):
        ax.plot(yearly.index, yearly[k] / yearly["HAR_C"], marker="o", ms=4, color=c, label=LABEL[k], lw=1.2)
    ax.axhline(1, color=QUIET, lw=1)
    ax.set_ylabel("QLIKE relative to HAR")
    ax.set_xlabel("Test year")
    ax.set_xticks(yearly.index[::2])
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))  # above the plot
    fig.tight_layout()
    fig.savefig(FIG / "fig_qlike_by_year.pdf")
    fig.savefig(FIG / "fig_qlike_by_year.png")

    # ---- Figure: the COVID-19 episode for the market factor ----
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    win = lambda f: f[(f.factor == "MKT") & (f.date >= "2019-10-01") & (f.date <= "2020-12-31")]  # noqa: E731
    a = win(frames["HAR_C"])
    ann = lambda v: np.sqrt(v * 12) * 100  # noqa: E731  monthly variance -> annualised vol in %
    ax.plot(a.date, ann(np.exp(a.y)), color="#191919", lw=1.6, label="Realized (next 22 days)")
    for c, k in zip(["#f47230", "#6a4ce2", "#f2a600", "#257de0", "#00b894"], ["HAR_C", "GARCH_C", "HARL_C", KEY["RF"], KEY["LightGBM"]]):
        w = win(frames[k])
        ax.plot(w.date, ann(w.var_hat), color=c, lw=1.2, label=LABEL[k])
    ax.set_ylabel("Market volatility (% p.a.)")
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "fig_covid_mkt.pdf")
    fig.savefig(FIG / "fig_covid_mkt.png")
