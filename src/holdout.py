"""Holdout on new data, January 2025 onwards (sub-question 4, thesis Section 5.5).

Frozen protocol (the specification is the one selected on validation; run once):
  * models, hyperparameters and feature sets exactly as in results/cv_best.csv;
  * every model is estimated ONCE on all data before 2025 (purged and thinned as in the main
    analysis) and forecasts every day from January 2025 up to the last date whose 22-day
    target is complete; no refits, no re-tuning;
  * training data are the main-analysis files (to December 2024). Returns from January 2025
    come from data/raw/holdout/ ("spliced" series): for the US a WRDS export of the same
    Fama-French factors (the Ken French file used in the main analysis ends in December 2024);
    the regional files (data/raw/intl/) already run to September 2026 and are only cut at 2024
    in external.py;
  * other regions: US-trained ML models against HAR (and HAR-L) estimated on the region's own history;
  * losses and tests as in the main analysis (DM, GW). With only ~415 overlapping days these
    tests over-reject, so significance is judged by a circular moving-block bootstrap of the
    loss difference with block length 44 (twice the target length), which is still somewhat
    anti-conservative in samples this short (independent simulation): treat it as indicative.

Usage: python holdout.py us | intl | boot
Outputs: results/holdout/{us,intl}_predictions.parquet, {us,intl}_summary.csv, boot_pvalues.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare import add_var_mse, dm_test, gw_test
from data import FEATURE_SETS, RAW, add_vix, build_panel, load_daily
from evaluate import score_frame, train_before
from models import GARCHModel, HARLongModel, HARModel, Naive
from run_cv import BENCHMARKS, GRIDS, ML_MODELS
from external import REGIONS
from run_test import best_set, cfg_for, selected

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "holdout"
OUT.mkdir(parents=True, exist_ok=True)
START = "2025-01-01"
NEW = ROOT / "data" / "raw" / "holdout"


# ----------------------------------------------------------------------------- data
def spliced(old_path, new_path):
    """Main-analysis file up to December 2024, newer file from January 2025."""
    old, new = load_daily(old_path), load_daily(new_path)
    return pd.concat([old[old.index < START], new[new.index >= START]])


def us_returns():
    name = "F-F_Research_Data_5_Factors_2x3_daily.CSV"
    return spliced(RAW / name, NEW / name)


def region_returns(fname):
    """Regional factors 1990-2026 from the main-analysis files (they already include 2025-2026)."""
    return load_daily(RAW / "intl" / f"{fname}_5_Factors_Daily.csv")


def holdout_rows(d):
    """Forecast dates in the holdout (targets incomplete at the end are already NaN and dropped)."""
    return d[d.date >= START].reset_index(drop=True)


# ----------------------------------------------------------------------------- evaluation
def summarise(res, bench="HAR_C", group=None):
    """Gains vs the benchmark with DM and GW p-values, on daily cross-factor mean losses."""
    res = add_var_mse(res)
    rows = []
    for g, r in ([(None, res)] if group is None else list(res.groupby(group))):
        L = {loss: r.pivot_table(index="date", columns="model", values=loss, aggfunc="mean").dropna()
             for loss in ("qlike", "mse", "mse_var")}
        for k in L["qlike"].columns:
            row = {"group": g, "model": k, "QLIKE": L["qlike"][k].mean(), "n_days": len(L["qlike"])}
            for loss in ("qlike", "mse", "mse_var"):
                b = L[loss][bench]
                row[f"gain {loss} (%)"] = 100 * (1 - L[loss][k].mean() / b.mean())
                row[f"DM p {loss}"] = np.nan if k == bench else dm_test(L[loss][k], b)[1]
                row[f"GW p {loss}"] = np.nan if k == bench else gw_test(L[loss][k], b)[1]
            rows.append(row)
    return pd.DataFrame(rows)


def ML_KEYS():
    """Each ML model on its validation-selected feature set."""
    return [f"{m}_{best_set(m)}" for m in ML_MODELS]


def boot_p(d, block=44, reps=9999, seed=1):
    """Two-sided p-value for mean(d) = 0, circular moving-block bootstrap of the demeaned series."""
    d = np.asarray(d, float)
    n, u = len(d), d - d.mean()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n] % n
    means = u[idx].mean(1)
    return (np.sum(np.abs(means) >= abs(d.mean())) + 1) / (reps + 1)


# ----------------------------------------------------------------------------- runs
def run_us():
    r = us_returns()
    GARCHModel._returns = r * 100  # GARCH filters through the spliced returns
    panel = add_vix(build_panel(r))
    out = []
    for model, s in selected():
        feats = [] if model in BENCHMARKS else FEATURE_SETS[s]
        d = panel.dropna(subset=FEATURE_SETS[s] + ["y"]).reset_index(drop=True)
        m = GRIDS[model][0](**cfg_for(model, s)).fit(train_before(d, START), feats)
        te = holdout_rows(d)
        out.append(score_frame(te, m.predict(te), m.predict_var(te)).assign(model=f"{model}_{s}"))
        print(model, s, len(te), flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(OUT / "us_predictions.parquet")
    tab = summarise(res).assign(group="US")
    tab.round(4).to_csv(OUT / "us_summary.csv", index=False)
    print(res.date.min().date(), res.date.max().date())
    print(tab.drop(columns="group").round(3).to_string())
    # QLIKE gain vs HAR by year, without the March-April 2025 sell-off, and by factor; HAR bias by factor
    q = res.pivot_table(index=["date", "factor"], columns="model", values="qlike")
    d = q.index.get_level_values("date")
    parts = {"2025": d.year == 2025, "2026": d.year == 2026,
             "excl. Mar-Apr 2025": ~((d >= "2025-03-01") & (d <= "2025-04-30"))}
    parts |= {f: q.index.get_level_values("factor") == f for f in ["MKT", "SMB", "HML", "RMW", "CMA"]}
    per = pd.DataFrame({p: 100 * (1 - q[m].mean() / q[m]["HAR_C"].mean()) for p, m in parts.items()}).T
    per["HAR bias (log)"] = [np.nan] * 3 + [(res[(res.model == "HAR_C") & (res.factor == f)].eval("yhat - y")).mean()
                                            for f in ["MKT", "SMB", "HML", "RMW", "CMA"]]
    per.round(3).to_csv(OUT / "us_by_period.csv")
    print(per.round(1).to_string())


def run_intl():
    us = build_panel(load_daily())  # US training data: the main-analysis file (to December 2024)
    regions = {}
    for k, f in REGIONS.items():
        p = build_panel(region_returns(f))
        regions[k] = p.dropna(subset=FEATURE_SETS["C"] + ["y"]).reset_index(drop=True)
    us_c = us.dropna(subset=FEATURE_SETS["C"] + ["y"]).reset_index(drop=True)
    har_us = HARModel().fit(train_before(us_c, START), [])
    out = []
    for k, d in regions.items():
        te = holdout_rows(d)
        nv = Naive().fit(train_before(d, START), [])
        loc = HARModel().fit(train_before(d, START), [])
        locl = HARLongModel().fit(train_before(d, START), [])  # local HAR-L, estimated like local HAR
        out += [score_frame(te, nv.predict(te), nv.predict_var(te)).assign(model="Naive", region=k),
                score_frame(te, loc.predict(te), loc.predict_var(te)).assign(model="HAR_C", region=k),
                score_frame(te, locl.predict(te), locl.predict_var(te)).assign(model="HARL_C", region=k),
                score_frame(te, har_us.predict(te), har_us.predict_var(te)).assign(model="HAR (US)", region=k)]
    for model in ML_MODELS:
        s = best_set(model)
        feats = FEATURE_SETS[s]
        d_us = us.dropna(subset=feats + ["y"]).reset_index(drop=True)
        m = GRIDS[model][0](**cfg_for(model, s)).fit(train_before(d_us, START), feats)
        for k, d in regions.items():
            te = holdout_rows(d)
            out.append(score_frame(te, m.predict(te), m.predict_var(te)).assign(model=f"{model}_{s}", region=k))
        print(model, s, flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(OUT / "intl_predictions.parquet")
    tab = summarise(res, group="region")
    tab.round(4).to_csv(OUT / "intl_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.date.min().date(), res.date.max().date())
    print(tab.round(3).to_string())


def run_boot():
    """Block-bootstrap p-values for the differences in all three losses against (local) HAR."""
    rows = []
    for name, group in (("us", None), ("intl", "region")):
        res = add_var_mse(pd.read_parquet(OUT / f"{name}_predictions.parquet"))
        for g, r in ([("US", res)] if group is None else res.groupby(group)):
            for loss in ("qlike", "mse", "mse_var"):
                L = r.pivot_table(index="date", columns="model", values=loss, aggfunc="mean").dropna()
                for k in L.columns.drop("HAR_C"):
                    rows.append({"group": g, "model": k, "loss": loss, "boot p": boot_p(L[k] - L["HAR_C"])})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT / "boot_pvalues.csv", index=False)
    # US: ML models against HAR-L (is there a gain beyond the long windows on new data?)
    res = add_var_mse(pd.read_parquet(OUT / "us_predictions.parquet"))
    vs = []
    for loss in ("qlike", "mse", "mse_var"):
        L = res.pivot_table(index="date", columns="model", values=loss, aggfunc="mean").dropna()
        for k in [c for c in L.columns if c.split("_")[0] in ("Lasso", "RF", "LightGBM") and c in ML_KEYS()]:
            vs.append({"model": k, "loss": loss, "diff vs HAR-L (%)": 100 * (L[k].mean() / L["HARL_C"].mean() - 1),
                       "boot p": boot_p(L[k] - L["HARL_C"])})
    pd.DataFrame(vs).round(4).to_csv(OUT / "us_vs_harl.csv", index=False)
    print(pd.DataFrame(vs).round(3).to_string(index=False))
    print(out.pivot_table(index=["loss", "model"], columns="group", values="boot p").round(3).to_string())


if __name__ == "__main__":
    {"us": run_us, "intl": run_intl, "boot": run_boot}[sys.argv[1]]()
