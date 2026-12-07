"""Robustness checks (thesis Appendix B).

  shocks   : error analysis with alternative shock thresholds (1.5x, 2x, 3x the trailing 22-day
             variance) and with shocks measured against the trailing 252-day variance        [cheap]
  regimes  : regimes from the factor's OWN trailing variance instead of the market's      [cheap]
  nothin   : test 2010-2024 with training on EVERY day (no thinning), Lasso/RF/LightGBM   [compute]
  seeds    : test 2010-2024 for random forest and LightGBM with two other random seeds    [compute]
  summary  : collect the variants into tables/robustness_variants.csv

Usage: python robustness.py shocks|regimes|nothin|seeds|summary
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
from compare import dm_test
from data import FEATURE_SETS
from evaluate import TEST_BLOCKS, walk_forward
from run_cv import GRIDS
from run_test import cfg_for, main_keys

ROOT = Path(__file__).resolve().parents[1]
TEST, OUT, TAB = ROOT / "results" / "test", ROOT / "results" / "robustness", ROOT / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def load_test(keys):
    """Test predictions merged with the trailing 22-day log RV (shock and regime definitions)."""
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")[["date", "factor", "lrv_22", "lrv_252"]]
    panel["factor"] = panel.factor.astype(str)
    return {k: pd.read_parquet(TEST / f"{k}.parquet").merge(panel, on=["date", "factor"]) for k in keys}


def with_har(fr):
    """Attach HAR's losses to every model's rows, matched on (date, factor)."""
    har = fr["HAR_C"][["date", "factor", "qlike", "mse"]].rename(columns={"qlike": "qlike_har", "mse": "mse_har"})
    return {k: f.merge(har, on=["date", "factor"], how="inner") for k, f in fr.items()}


def shocks():
    """Shock = next-month variance above `mult` times the trailing 22-day variance."""
    fr = with_har(load_test([k for k in main_keys() if k != "Naive_C"]))
    rows = []
    for base, mult in (("22d", 1.5), ("22d", 2.0), ("22d", 3.0), ("252d", 2.0)):
        for k, f in fr.items():
            s = (f.y - (f.lrv_22 if base == "22d" else f.lrv_252)) > np.log(mult)
            rows.append({"base": base, "threshold": mult, "model": k, "share": s.mean(),
                         "QLIKE rel HAR (shock)": f.qlike[s].mean() / f.qlike_har[s].mean(),
                         "QLIKE rel HAR (no shock)": f.qlike[~s].mean() / f.qlike_har[~s].mean(),
                         "MSE rel HAR (shock)": f.mse[s].mean() / f.mse_har[s].mean()})
    pd.DataFrame(rows).round(3).to_csv(TAB / "robustness_shocks.csv", index=False)


def regimes():
    """Regimes = terciles of each factor's own trailing variance (cut-offs from pre-2010 data)."""
    fr = with_har(load_test([k for k in main_keys() if k != "Naive_C"]))
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    dev = panel[panel.date < "2010-01-01"].dropna(subset=["lrv_22"])
    cuts = {str(f): g.lrv_22.quantile([1 / 3, 2 / 3]).values for f, g in dev.groupby("factor", observed=True)}
    rows = []
    for k, f in fr.items():
        lo, hi = f.factor.map(lambda x: cuts[x][0]), f.factor.map(lambda x: cuts[x][1])
        reg = np.select([f.lrv_22 < lo, f.lrv_22 < hi], ["Calm", "Normal"], "Turbulent")
        for r in ("Calm", "Normal", "Turbulent"):
            s = reg == r
            rows.append({"model": k, "regime (own variance)": r, "share": s.mean(),
                         "QLIKE rel HAR": f.qlike[s].mean() / f.qlike_har[s].mean(),
                         "MSE rel HAR": f.mse[s].mean() / f.mse_har[s].mean()})
    pd.DataFrame(rows).round(3).to_csv(TAB / "robustness_regimes_own.csv", index=False)


def nothin():
    """Train on every trading day instead of every 5th."""
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    evaluate.STEP = 1  # train on every trading day
    for key in [k for k in main_keys() if k.split("_")[0] in ("Lasso", "RF", "LightGBM")]:
        f = OUT / f"nothin_{key}.parquet"
        if f.exists():
            continue
        model, s = key.split("_")
        feats = FEATURE_SETS[s]
        df = panel.dropna(subset=feats + ["y"]).reset_index(drop=True)
        cfg = cfg_for(model, s)
        res = walk_forward(df, lambda: GRIDS[model][0](**cfg), feats, TEST_BLOCKS)
        res.to_parquet(f)
        print(key, "done", flush=True)


def seeds():
    """Test 2010-2024 for the random forest and LightGBM with random seeds 1 and 2 (main: 0)."""
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    for key in [k for k in main_keys() if k.split("_")[0] in ("RF", "LightGBM")]:
        model, s = key.split("_")
        feats = FEATURE_SETS[s]
        df = panel.dropna(subset=feats + ["y"]).reset_index(drop=True)
        for seed in (1, 2):
            f = OUT / f"seed{seed}_{key}.parquet"
            if f.exists():
                continue
            cfg = dict(cfg_for(model, s), seed=seed)
            res = walk_forward(df, lambda: GRIDS[model][0](**cfg), feats, TEST_BLOCKS)
            res.to_parquet(f)
            print(key, "seed", seed, "done", flush=True)


def summary():
    """One row per variant: test losses of the variant against the main specification."""
    m = lambda d: d.groupby("date").mse.mean()  # noqa: E731
    har = pd.read_parquet(TEST / "HAR_C.parquet")
    rows = []
    for f in sorted(OUT.glob("*.parquet")):
        variant, key = f.stem.split("_", 1)
        base = pd.read_parquet(TEST / f"{key}.parquet")
        alt = pd.read_parquet(f)
        rows.append({"variant": variant, "model": key,
                     "QLIKE base": base.qlike.mean(), "QLIKE variant": alt.qlike.mean(),
                     "MSE base": base.mse.mean(), "MSE variant": alt.mse.mean(),
                     "QLIKE gain vs HAR base (%)": 100 * (1 - base.qlike.mean() / har.qlike.mean()),
                     "QLIKE gain vs HAR variant (%)": 100 * (1 - alt.qlike.mean() / har.qlike.mean()),
                     "R2 vs HAR variant (%)": 100 * (1 - alt.mse.sum() / har.mse.sum()),
                     "DM p MSE vs HAR (variant)": dm_test(m(alt), m(har))[1]})
    pd.DataFrame(rows).round(4).to_csv(TAB / "robustness_variants.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    {"shocks": shocks, "regimes": regimes, "nothin": nothin, "seeds": seeds, "summary": summary}[sys.argv[1]]()
