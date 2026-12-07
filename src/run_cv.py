"""Hyperparameter selection by purged walk-forward validation, 1990-2009 (thesis Sections 4.5-4.6).

Usage: python run_cv.py MODEL [SET ...]      e.g.  python run_cv.py RF A B C D
Every (model, feature set, configuration) is evaluated on the five validation blocks; results
are cached in results/cv/ so the script can be re-run in parts. Mean validation losses are
collected in results/cv_summary.csv (selection happens in summarize_cv.py).
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import FEATURE_SETS
from evaluate import VAL_BLOCKS, walk_forward
from models import GARCHModel, HARLongModel, HARModel, LassoModel, LGBMModel, Naive, RFModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cv"
OUT.mkdir(parents=True, exist_ok=True)

# model -> (class, hyperparameter grid); the grids are listed in thesis Appendix A
GRIDS = {
    "Naive": (Naive, {}),
    "HAR": (HARModel, {}),
    "GARCH": (GARCHModel, {}),
    "HARL": (HARLongModel, {}),  # HAR with long lags (benchmark without ML)
    "Lasso": (LassoModel, {"alpha": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}),
    "RF": (RFModel, {"max_depth": [6, 12, 20], "min_samples_leaf": [5, 20, 100], "max_features": [0.33, 0.66, 1.0]}),
    "LightGBM": (LGBMModel, {"num_leaves": [3, 7, 31], "min_child_samples": [20, 50, 300], "n_estimators": [100, 200, 600]}),
}
BENCHMARKS = {"Naive", "HAR", "GARCH", "HARL"}  # fixed inputs: evaluated once (stored as set "C")
ML_MODELS = ["Lasso", "RF", "LightGBM"]


def configs(grid):
    """All combinations of a hyperparameter grid."""
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, vals))


def development_panel():
    """Panel restricted to the development period: rows whose 22-day target ends before 2010."""
    panel = pd.read_parquet(ROOT / "data" / "panel_h22.parquet")
    dates = np.sort(panel["date"].unique())
    last_dev = dates[np.searchsorted(dates, np.datetime64("2010-01-01")) - 23]
    return panel[panel["date"] <= last_dev]


def run(model_name, set_name, panel):
    """Validate every configuration of one model on one feature set."""
    cls, grid = GRIDS[model_name]
    feats = FEATURE_SETS[set_name]
    df = panel.dropna(subset=feats + ["y"]).reset_index(drop=True)
    # VIX starts in 1990, so set D needs the first two blocks as training data: validated on 1998-2009
    blocks = VAL_BLOCKS[2:] if set_name == "D" else VAL_BLOCKS
    rows = []
    for i, cfg in enumerate(configs(grid)):
        f = OUT / f"{model_name}_{set_name}_{i}.parquet"
        if not f.exists():
            t = time.time()
            res = walk_forward(df, lambda: cls(**cfg), feats, blocks)
            res.to_parquet(f)
            print(f"{model_name} {set_name} cfg{i} {cfg} {time.time() - t:.0f}s", flush=True)
        res = pd.read_parquet(f)
        rows.append({"model": model_name, "set": set_name, "cfg_id": i, "cfg": json.dumps(cfg),
                     "qlike": res.qlike.mean(), "mse": res.mse.mean(),
                     "qlike_sd_blocks": res.groupby("block").qlike.mean().std(),
                     "mse_sd_blocks": res.groupby("block").mse.mean().std()})
    return rows


if __name__ == "__main__":
    panel = development_panel()
    model = sys.argv[1]
    sets = ["C"] if model in BENCHMARKS else (sys.argv[2:] or list("ABCD"))
    summ = ROOT / "results" / "cv_summary.csv"
    for s in sets:
        rows = run(model, s, panel)
        old = pd.read_csv(summ) if summ.exists() else pd.DataFrame()
        if len(old):
            old = old[~((old.model == model) & (old.set == s))]
        pd.concat([old, pd.DataFrame(rows)]).to_csv(summ, index=False)
