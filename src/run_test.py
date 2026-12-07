"""Out-of-sample test 2010-2024 (thesis Section 5.2).

Models are refitted at the start of every year on all earlier data (purged, thinned) with the
hyperparameters selected on validation (results/cv_best.csv). Only validation-selected models
go to the test set:
  - the benchmarks Naive, HAR, GJR-GARCH and HAR with long lags (HAR-L, the long windows of
    the ML models without ML);
  - each ML model with its best feature set on validation (sets A-C, available since 1963);
  - for sub-question 2: the Lasso on every feature set A-D and (ablation) on the HAR inputs
    alone (set H).
The in-sample (training) losses of every refit are stored as well (results/test/train_*.csv).

Usage: python run_test.py [MODEL_SET ...]   e.g. python run_test.py RF_C
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from data import FEATURE_SETS
from evaluate import TEST_BLOCKS, walk_forward
from run_cv import BENCHMARKS, GRIDS, ML_MODELS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "test"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {"Naive": "Naive", "HAR": "HAR", "GARCH": "GJR-GARCH", "HARL": "HAR-L", "Lasso": "Lasso",
          "RF": "Random forest", "LightGBM": "LightGBM"}


def best_set(model):
    """Feature set (A, B or C) with the lowest validation QLIKE for this model."""
    best = pd.read_csv(ROOT / "results" / "cv_best.csv")
    g = best[(best.model == model) & best.set.isin(list("ABC"))]
    return g.loc[g.qlike.idxmin(), "set"]


def selected():
    """(model, set) pairs evaluated on the test period, chosen on validation results only."""
    sel = {(m, "C") for m in BENCHMARKS}
    sel |= {(m, best_set(m)) for m in ML_MODELS}
    sel |= {("Lasso", s) for s in "HABCD"}
    return sorted(sel)


def main_keys():
    """Keys of the main comparison: the four benchmarks + each ML model on its selected set."""
    return ["Naive_C", "HAR_C", "GARCH_C", "HARL_C"] + [f"{m}_{best_set(m)}" for m in ML_MODELS]


def label(key):
    """Readable label, e.g. 'RF_C' -> 'Random forest (C)'."""
    m, s = key.split("_")
    return LABELS[m] if m in BENCHMARKS else f"{LABELS[m]} ({s})"


def cfg_for(model, set_name):
    """Selected hyperparameters of a model on a feature set."""
    best = pd.read_csv(ROOT / "results" / "cv_best.csv")
    row = best[(best.model == model) & (best.set == set_name)].iloc[0]
    return json.loads(row.cfg)


if __name__ == "__main__":
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    todo = [tuple(a.split("_")) for a in sys.argv[1:]] or selected()
    for model, set_name in todo:
        f = OUT / f"{model}_{set_name}.parquet"
        if f.exists():
            continue
        cls, cfg, feats = GRIDS[model][0], cfg_for(model, set_name), FEATURE_SETS[set_name]
        df = panel.dropna(subset=feats + ["y"]).reset_index(drop=True)
        t, train = time.time(), []
        res = walk_forward(df, lambda: cls(**cfg), feats, TEST_BLOCKS, train_scores=train)
        res["model"], res["set"] = model, set_name
        res.to_parquet(f)
        pd.DataFrame(train).to_csv(OUT / f"train_{model}_{set_name}.csv", index=False)
        print(f"{model} {set_name} {cfg} {time.time() - t:.0f}s  QLIKE {res.qlike.mean():.4f}  MSE {res.mse.mean():.4f}",
              flush=True)
