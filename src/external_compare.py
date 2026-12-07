"""Summarise the external test: losses per region, gains vs local HAR, DM tests (thesis Section 5.5).

Outputs: tables/external_comparison.csv, tables/external_shock.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from compare import dm_test
from run_cv import ML_MODELS
from run_test import best_set

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
ORDER = ["Naive", "HAR (US)", "HAR (local)", "HAR-L (local)"] + [f"{m} ({best_set(m)})" for m in ML_MODELS]
REG = ["Europe", "Japan", "Asia Pacific ex Japan", "Developed ex US", "North America"]

if __name__ == "__main__":
    res = pd.read_parquet(ROOT / "results" / "external" / "external_predictions.parquet")
    res["err"] = res.yhat - res.y
    rows = []
    for reg in REG:
        r = res[res.region == reg]
        q = r.pivot_table(index="date", columns="model", values="qlike", aggfunc="mean").dropna()
        m = r.pivot_table(index="date", columns="model", values="mse", aggfunc="mean").dropna()
        for k in ORDER:
            rr = r[r.model == k]
            dq = dm_test(q[k], q["HAR (local)"]) if k != "HAR (local)" else (np.nan, np.nan)
            dm = dm_test(m[k], m["HAR (local)"]) if k != "HAR (local)" else (np.nan, np.nan)
            rows.append({"region": reg, "model": k, "n": len(rr), "QLIKE": q[k].mean(), "MSE": m[k].mean(),
                         "QLIKE gain vs local HAR (%)": 100 * (1 - q[k].mean() / q["HAR (local)"].mean()),
                         "MSE gain vs local HAR (%)": 100 * (1 - m[k].mean() / m["HAR (local)"].mean()),
                         "DM p QLIKE": dq[1], "DM p MSE": dm[1], "bias": rr.err.mean()})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TAB / "external_comparison.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))
    # QLIKE on shock days (next-month variance > 2x trailing 22-day variance), relative to local HAR
    nv = res[res.model == "Naive"][["date", "factor", "region", "yhat"]].rename(columns={"yhat": "lrv22"})
    r = res.merge(nv, on=["date", "factor", "region"])
    r["shock"] = (r.y - r.lrv22) > np.log(2)
    g = r.groupby(["region", "shock", "model"]).qlike.mean().unstack("model")
    rel = g.div(g["HAR (local)"], axis=0)
    rel.round(3).to_csv(TAB / "external_shock.csv")
    print(rel.round(2).to_string())
