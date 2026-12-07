"""External test (sub-question 4, thesis Section 5.5): do US-trained models generalise to other regions?

Regions (Fama-French developed-market factors, daily, USD, July 1990 onwards):
Europe, Japan, Asia Pacific ex Japan and Developed ex US are fully external; North
America overlaps heavily with the US and is reported as a sanity check.

Design, for each test year 2010-2024:
  * every ML model is refitted on US data only (same configuration, expanding window,
    purged) exactly as in the US test, and then predicts each region's factors unchanged;
  * baselines: Naive (region's own last 22 days), HAR estimated per factor on the
    region's OWN history before that year (local HAR, the reference), HAR with long lags
    estimated the same way (local HAR-L), and HAR with US coefficients (transferred HAR).
Feature set C uses the region's own market factor for the market-state block. The regional
samples are cut at December 2024 here; January 2025 onwards is used only in holdout.py.
Output: results/external/external_predictions.parquet
"""
import time
from pathlib import Path

import pandas as pd

from data import FEATURE_SETS, build_panel, load_daily
from evaluate import TEST_BLOCKS, score_frame, train_before
from models import HARLongModel, HARModel, Naive
from run_cv import GRIDS, ML_MODELS
from run_test import best_set, cfg_for

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "intl"
OUT = ROOT / "results" / "external"
OUT.mkdir(parents=True, exist_ok=True)
REGIONS = {"Europe": "Europe", "Japan": "Japan", "Asia Pacific ex Japan": "Asia_Pacific_ex_Japan",
           "Developed ex US": "Developed_ex_US", "North America": "North_America"}
MODELS = [(m, best_set(m)) for m in ML_MODELS]


def region_panel(name, fname):
    """Forecasting panel of one region, 1990-2024."""
    r = load_daily(RAW / f"{fname}_5_Factors_Daily.csv")
    r = r[r.index <= "2024-12-31"]  # same end as the US sample
    p = build_panel(r)
    p["region"] = name
    return p


if __name__ == "__main__":
    us = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    us["region"] = "US"
    regions = {k: region_panel(k, v) for k, v in REGIONS.items()}
    feats_all = FEATURE_SETS["C"]
    for k, p in regions.items():
        c = p.dropna(subset=feats_all + ["y"])
        print(f"{k}: {c.date.min().date()} to {c.date.max().date()}, {len(c)} factor-days", flush=True)

    for start, end in TEST_BLOCKS:
        cache = OUT / f"year_{start[:4]}.parquet"
        if cache.exists():
            continue
        out = []
        t0 = time.time()
        tests = {}
        for k, p in regions.items():
            d = p.dropna(subset=feats_all + ["y"])
            tests[k] = d[(d.date >= start) & (d.date <= end)].reset_index(drop=True)

        # baselines
        for k, p in regions.items():
            d = p.dropna(subset=feats_all + ["y"]).reset_index(drop=True)
            te = tests[k]
            nv = Naive().fit(train_before(d, start), [])  # region's own last 22 days (no parameters)
            naive = score_frame(te, nv.predict(te), nv.predict_var(te))
            loc = HARModel().fit(train_before(d, start), [])
            locl = HARLongModel().fit(train_before(d, start), [])
            out += [naive.assign(model="Naive", region=k),
                    score_frame(te, loc.predict(te), loc.predict_var(te)).assign(model="HAR (local)", region=k),
                    score_frame(te, locl.predict(te), locl.predict_var(te)).assign(model="HAR-L (local)", region=k)]
        us_c = us.dropna(subset=feats_all + ["y"]).reset_index(drop=True)
        har_us = HARModel().fit(train_before(us_c, start), [])
        for k, te in tests.items():
            out.append(score_frame(te, har_us.predict(te), har_us.predict_var(te)).assign(model="HAR (US)", region=k))

        # ML models trained on US data only
        for model, s in MODELS:
            feats = FEATURE_SETS[s]
            d_us = us.dropna(subset=feats + ["y"]).reset_index(drop=True)
            cfg = cfg_for(model, s)
            m = GRIDS[model][0](**cfg).fit(train_before(d_us, start), feats)
            for k, te in tests.items():
                out.append(score_frame(te, m.predict(te), m.predict_var(te)).assign(model=f"{model} ({s})", region=k))
        pd.concat(out, ignore_index=True).to_parquet(cache)
        print(start[:4], f"{time.time() - t0:.0f}s", flush=True)

    res = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("year_*.parquet"))], ignore_index=True)
    res.to_parquet(OUT / "external_predictions.parquet")
