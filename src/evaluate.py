"""Loss functions and the purged walk-forward procedure (thesis Sections 4.5-4.6).

Validation: five 4-year blocks 1990-2009, each predicted by a model trained on all earlier data.
Test:       2010-2024 in yearly blocks, models refitted at the start of every year.
Purging:    targets cover the next 22 trading days, so consecutive targets overlap 21 days.
            Training rows dated within PURGE_DAYS calendar days of an evaluation block are
            dropped, so that no training target reaches into the block.
Thinning:   training rows are kept for every STEP-th trading day only (consecutive rows carry
            almost the same target, so this saves time at little cost; see robustness.py).
"""
import numpy as np
import pandas as pd

PURGE_DAYS = 45  # calendar days purged before an evaluation block; >= 23 trading days in every
                 # market and year (checked, incl. the September 2001 closure)
STEP = 5         # keep every 5th trading day in training

VAL_BLOCKS = [("1990-01-01", "1993-12-31"), ("1994-01-01", "1997-12-31"), ("1998-01-01", "2001-12-31"),
              ("2002-01-01", "2005-12-31"), ("2006-01-01", "2009-12-31")]
TEST_BLOCKS = [(f"{y}-01-01", f"{y}-12-31") for y in range(2010, 2025)]


# ----------------------------------------------------------------------------- losses
def qlike(rv, h):
    """QLIKE loss (Patton, 2011) for realized variance rv and variance forecast h.

    Robust to noise in the realized-variance proxy; penalises under-prediction more than
    over-prediction. Zero for a perfect forecast.
    """
    ratio = rv / h
    return ratio - np.log(ratio) - 1


def mse_log(y, yhat):
    """Squared error in logs: typical accuracy (not robust to proxy noise)."""
    return (y - yhat) ** 2


# ----------------------------------------------------------------------------- splitting
def train_before(df, start, purge_days=PURGE_DAYS, step=None):
    """Training rows for an evaluation block that starts at `start`.

    Keeps rows dated more than `purge_days` calendar days before `start` and thins them to
    every `step`-th trading day (default: the module constant STEP, read at call time so that
    robustness.py can switch thinning off), counted back from the most recent one.
    """
    step = STEP if step is None else step
    cutoff = np.datetime64(start) - np.timedelta64(purge_days, "D")
    dates = np.sort(df.loc[df["date"] < cutoff, "date"].unique())
    keep = dates[::-1][::step]
    return df[df["date"].isin(keep)]


def score_frame(df, yhat, var_hat):
    """Per-row forecasts and losses."""
    rv = np.exp(df["y"].values)
    return pd.DataFrame({"date": df["date"].values, "factor": df["factor"].astype(str).values,
                         "y": df["y"].values, "yhat": yhat, "var_hat": var_hat,
                         "qlike": qlike(rv, var_hat), "mse": mse_log(df["y"].values, yhat)})


def walk_forward(df, make_model, feats, blocks, train_scores=None):
    """Fit on everything before each block (purged, thinned) and forecast the block.

    blocks       list of (start, end) date strings
    train_scores optional list; if given, the in-sample (training) losses of every refit are
                 appended to it, for the comparison of training and test performance.
    Returns the out-of-sample forecasts and losses, one row per (date, factor).
    """
    out = []
    for start, end in blocks:
        tr = train_before(df, start)
        te = df[(df["date"] >= start) & (df["date"] <= end)]
        m = make_model().fit(tr, feats)
        res = score_frame(te, m.predict(te), m.predict_var(te))
        res["block"] = start[:4]
        out.append(res)
        if train_scores is not None:
            ins = score_frame(tr, m.predict(tr), m.predict_var(tr))
            train_scores.append({"block": start[:4], "qlike": ins.qlike.mean(), "mse": ins.mse.mean(),
                                 "n": len(ins)})
    return pd.concat(out, ignore_index=True)
