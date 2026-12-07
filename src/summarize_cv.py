"""Select the best configuration per (model, feature set) on mean validation QLIKE
and express validation losses relative to HAR on the same rows (thesis Section 5.2).

Output: results/cv_best.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def summarize():
    """Best configuration per (model, set); gains relative to HAR on the same validation blocks."""
    s = pd.read_csv(ROOT / "results" / "cv_summary.csv")
    best = s.loc[s.groupby(["model", "set"]).qlike.idxmin()].copy()
    har = pd.read_parquet(ROOT / "results" / "cv" / "HAR_C_0.parquet")
    ref = {"full": har, "D": har[har.block >= "1998"]}  # set D is validated on 1998-2009 only
    for loss in ("qlike", "mse"):
        best[f"{loss}_gain_vs_HAR_%"] = [100 * (1 - v / ref["D" if st == "D" else "full"][loss].mean())
                                        for v, st in zip(best[loss], best["set"])]
    # QLIKE of the selected configuration on 1998-2009 only (like-for-like comparison with set D)
    best["qlike_9809"] = [pd.read_parquet(ROOT / "results" / "cv" / f"{m}_{st}_{i}.parquet").query("block >= '1998'").qlike.mean()
                          for m, st, i in zip(best.model, best.set, best.cfg_id)]
    best.sort_values(["set", "qlike"]).to_csv(ROOT / "results" / "cv_best.csv", index=False)
    return best


if __name__ == "__main__":
    best = summarize()
    pd.set_option("display.width", 220)
    cols = ["model", "set", "cfg", "qlike", "qlike_sd_blocks", "mse", "qlike_gain_vs_HAR_%", "qlike_9809"]
    print(best.sort_values(["set", "qlike"])[cols].round(4).to_string(index=False))
