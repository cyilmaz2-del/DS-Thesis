"""Test-period model comparison (thesis Section 5.2 and Appendix B).

Losses are averaged over the five factors per day, giving one daily loss series per model.
Because 22-day targets overlap, daily loss differences are autocorrelated:
  * Diebold-Mariano (DM) test against HAR with a Newey-West variance, 44 lags (2 x overlap);
  * conditional Giacomini-White (GW) test against HAR, test function (1, d_{t-22}); designed for
    nested models re-estimated on rolling or fixed windows (with the expanding windows used here
    it is, like DM, approximate);
  * Model Confidence Set (MCS, Hansen et al. 2011) at 10%, block bootstrap with block length 44,
    over the MAIN models only (four benchmarks incl. HAR-L + each ML model on its selected set);
  * pairwise DM tests between the three ML models and HAR with long lags (HAR-L), with 95%
    block-bootstrap confidence intervals for the loss differences;
  * gains relative to HAR without 2020 (robustness).
Also writes the comparison of training (in-sample), validation and test losses.
Note: R2_OOS of the log forecast relative to HAR equals the percentage reduction in log MSE.

Outputs (tables/): test_comparison.csv, test_qlike_by_year.csv, train_val_test.csv, ml_pairwise.csv,
test_excl2020.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.bootstrap import MCS
from scipy import stats
from statsmodels.stats.sandwich_covariance import cov_hac

from run_test import main_keys, selected

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)

_RANK = {"Naive": 0, "HAR": 1, "GARCH": 2, "HARL": 3, "Lasso": 4, "RF": 5, "LightGBM": 6}
ORDER = sorted([f"{m}_{s}" for m, s in selected()], key=lambda k: (_RANK[k.split("_")[0]], k))


# ----------------------------------------------------------------------------- helpers
def add_var_mse(f):
    """Squared error of the variance LEVEL (robust to proxy noise, Patton 2011), in (% per month)^2."""
    return f.assign(mse_var=((np.exp(f.y) - f.var_hat) * 1e4) ** 2)


def load(keys=ORDER):
    return {k: add_var_mse(pd.read_parquet(ROOT / "results" / "test" / f"{k}.parquet")) for k in keys}


def daily(frames, loss):
    """Daily cross-factor mean loss, one column per model."""
    return pd.DataFrame({k: f.groupby("date")[loss].mean() for k, f in frames.items()}).dropna()


def dm_test(l_a, l_b, lags=44):
    """Diebold-Mariano test of equal mean loss. Negative statistic = model a has lower loss.
    Returns (statistic, two-sided p-value)."""
    d = (l_a - l_b).values
    res = sm.OLS(d, np.ones_like(d)).fit()
    se = np.sqrt(cov_hac(res, nlags=lags)[0, 0])
    stat = d.mean() / se
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


def gw_test(l_a, l_b, tau=22, lags=44):
    """Conditional Giacomini-White (2006) test of equal predictive ability.

    Test function h_t = (1, d_{t-tau}): the last loss difference that is fully observed when the
    forecast is made (targets overlap tau-1 days). Statistic n * zbar' Omega^-1 zbar ~ chi2(2),
    Omega Newey-West (Bartlett) with `lags` lags. Returns (statistic, p-value).
    """
    d = l_a - l_b
    z = pd.concat([d, d * d.shift(tau)], axis=1).dropna().values
    n = len(z)
    zbar = z.mean(0)
    u = z - zbar
    omega = u.T @ u / n
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k] / n
        omega += (1 - k / (lags + 1)) * (g + g.T)
    stat = n * zbar @ np.linalg.solve(omega, zbar)
    return stat, 1 - stats.chi2.cdf(stat, z.shape[1])


def boot_ci(d, base, block=44, reps=9999, seed=1, level=0.95):
    """Percentile confidence interval for 100 * mean(d) / base (a loss difference in % of a base
    loss), circular moving-block bootstrap with block length 44 (twice the target overlap)."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n] % n
    means = 100 * d[idx].mean(1) / base
    a = (1 - level) / 2
    return np.quantile(means, a), np.quantile(means, 1 - a)


def r2_oos(f, bench):
    """Out-of-sample R^2 of the log forecast relative to a benchmark (here HAR)."""
    return 1 - ((f.y - f.yhat) ** 2).sum() / ((bench.y - bench.yhat) ** 2).sum()


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    frames = load()
    q, m, mv = daily(frames, "qlike"), daily(frames, "mse"), daily(frames, "mse_var")
    rows = []
    for k in ORDER:
        r = {"model": k, "QLIKE": q[k].mean(), "MSE(log)": m[k].mean(),
             "QLIKE gain vs HAR (%)": 100 * (1 - q[k].mean() / q["HAR_C"].mean()),
             "MSE gain vs HAR (%)": 100 * (1 - m[k].mean() / m["HAR_C"].mean()),
             "R2_OOS vs HAR (log, %)": 100 * r2_oos(frames[k], frames["HAR_C"]),
             "MSE var rel HAR": mv[k].mean() / mv["HAR_C"].mean()}
        for name, L in (("QLIKE", q), ("MSE", m), ("MSE var", mv)):
            if k == "HAR_C":
                r[f"DM {name}"] = r[f"p {name}"] = r[f"GW p {name}"] = np.nan
            else:
                r[f"DM {name}"], r[f"p {name}"] = dm_test(L[k], L["HAR_C"])
                r[f"GW p {name}"] = gw_test(L[k], L["HAR_C"])[1]
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("model")
    main = main_keys()
    for name, L in (("QLIKE", q), ("MSE", m)):
        mcs = MCS(L[main], size=0.10, block_size=44, method="R", reps=2000, seed=1)  # block 44 as all other bootstraps
        mcs.compute()
        tab[f"MCS p ({name})"] = mcs.pvalues["Pvalue"].reindex(tab.index)
    tab.round(4).to_csv(TAB / "test_comparison.csv")
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())

    # pairwise DM tests between the ML models (is any ML model better than another?)
    ml = [k for k in main if k.split("_")[0] in ("Lasso", "RF", "LightGBM")] + ["HARL_C"]  # + no-ML long-lag baseline
    pw = []
    for i, a in enumerate(ml):
        for b in ml[i + 1:]:
            row = {"model a": a, "model b": b}
            for name, L in (("QLIKE", q), ("MSE", m), ("MSE var", mv)):
                row[f"DM {name}"], row[f"p {name}"] = dm_test(L[a], L[b])
                # loss of a relative to b in % of b's mean loss (negative = a better), with a 95% block-bootstrap CI
                row[f"diff {name} (%)"] = 100 * (L[a].mean() / L[b].mean() - 1)
                row[f"CI lo {name}"], row[f"CI hi {name}"] = boot_ci(L[a] - L[b], L[b].mean())
            pw.append(row)
    pd.DataFrame(pw).round(4).to_csv(TAB / "ml_pairwise.csv", index=False)
    print(pd.DataFrame(pw).round(3).to_string(index=False))

    # QLIKE per test year (figure and stability analysis)
    yearly = pd.DataFrame({k: f.groupby(f.date.dt.year).qlike.mean() for k, f in frames.items()})
    yearly.round(4).to_csv(TAB / "test_qlike_by_year.csv")

    # robustness: gains vs HAR without 2020 (the COVID year dominates mean QLIKE)
    keep = q.index.year != 2020
    ex = pd.DataFrame({"QLIKE gain vs HAR excl. 2020 (%)": {k: 100 * (1 - q.loc[keep, k].mean() / q.loc[keep, "HAR_C"].mean()) for k in main},
                       "MSE gain vs HAR excl. 2020 (%)": {k: 100 * (1 - m.loc[keep, k].mean() / m.loc[keep, "HAR_C"].mean()) for k in main},
                       "DM p QLIKE excl. 2020": {k: (np.nan if k == "HAR_C" else dm_test(q.loc[keep, k], q.loc[keep, "HAR_C"])[1]) for k in main},
                       "DM p MSE excl. 2020": {k: (np.nan if k == "HAR_C" else dm_test(m.loc[keep, k], m.loc[keep, "HAR_C"])[1]) for k in main},
                       "share of HAR QLIKE from 2020 (%)": {k: 100 * q.loc[~keep, "HAR_C"].sum() / q["HAR_C"].sum() for k in main}})
    ex.round(3).to_csv(TAB / "test_excl2020.csv")
    print(ex.round(2).to_string())

    # training (in-sample, mean over the 15 yearly refits) vs validation vs test
    cv = pd.read_csv(ROOT / "results" / "cv_best.csv")
    out = []
    for k in main_keys():
        mdl, s = k.split("_")
        tr = pd.read_csv(ROOT / "results" / "test" / f"train_{k}.csv")
        v = cv[(cv.model == mdl) & (cv.set == s)].iloc[0]
        out.append({"model": k, "train QLIKE": tr.qlike.mean(), "val QLIKE": v.qlike, "test QLIKE": q[k].mean(),
                    "train MSE": tr.mse.mean(), "val MSE": v.mse, "test MSE": m[k].mean()})
    tvt = pd.DataFrame(out)
    tvt.round(6).to_csv(TAB / "train_val_test.csv", index=False)  # 6 decimals: avoid double rounding in the table
    print(tvt.round(3).to_string(index=False))
