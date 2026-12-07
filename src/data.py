"""Load the Fama-French daily factors and build the forecasting panel (thesis Sections 4.1-4.3).

Target: log realized variance of each factor over the NEXT h = 22 trading days
        y_{i,t} = log( sum_{k=1..22} r_{i,t+k}^2 )
Features use only returns up to and including day t (no look-ahead).

Feature sets (nested, thesis Table 1):
  A  own history  : log realized variances of the factor itself over 1, 5, 22, 66, 126 and
                    252 days, 22-day downside semivariance, last-day absolute return   (8)
  B  cross-factor : A + log RV (5, 22 days) of the four other factors and the 66-day
                    correlations of the factor with each of them                     (+12)
  C  market state : B + market log RV (5, 22 days), trailing 22-day market return,
                    market drawdown from its 252-day high, average pairwise
                    factor correlation (66 days)                                       (+5)
  H  HAR inputs   : the three HAR regressors only (ablation: pooled Lasso on the HAR inputs)
  D  implied vol. : C + VIX features (log implied variance, its 5-day change, gap
                    between implied and realized market variance); 1990 onwards       (+3)

Output: data/panel_h22.parquet (one row per date and factor).
"""
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ["MKT", "SMB", "HML", "RMW", "CMA"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EPS = 1e-10
# French data are rounded to 0.01% (1e-4). A reported 0.00 means |r| < 0.005%; floor squared
# returns at that half-unit so exact zeros do not create extreme values in log features.
SQ_FLOOR = 0.5e-4 ** 2


def load_daily(path: Path = RAW / "F-F_Research_Data_5_Factors_2x3_daily.CSV") -> pd.DataFrame:
    """Daily factor returns in decimals, indexed by date."""
    with open(path) as fh:  # header row position differs between US and international files
        skip = next(i for i, line in enumerate(fh) if "Mkt-RF" in line)
    df = pd.read_csv(path, skiprows=skip, index_col=0)
    df = df[pd.to_numeric(df.index, errors="coerce").notna()]  # drop footer lines
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Mkt-RF": "MKT"}).astype(float) / 100.0
    df = df[FACTORS]
    # International files contain local holidays as rows on which all long-short factors are
    # exactly 0 (the market excess return then only reflects currency moves): drop them.
    holiday = (df[FACTORS[1:]] == 0).all(axis=1)
    if holiday.any():
        print(f"{path.name}: {holiday.sum()} holiday rows removed "
              f"({holiday[holiday.index <= '2024-12-31'].sum()} up to 2024)")
    return df[~holiday]


def _log_rv(sq: pd.DataFrame, window: int) -> pd.DataFrame:
    """Log of the sum of squared returns over the last `window` days, rescaled
    to a 22-day (monthly) variance so that all horizons share one unit."""
    return np.log(sq.rolling(window).sum() * (22.0 / window) + EPS)


def build_panel(r: pd.DataFrame, h: int = 22) -> pd.DataFrame:
    """Long panel (date, factor) with target and all features."""
    sq = (r**2).clip(lower=SQ_FLOOR)
    # target: realized variance over t+1..t+h, aligned to day t
    fwd = sq[::-1].rolling(h).sum()[::-1].shift(-1)
    target = np.log(fwd + EPS)

    own = {f"lrv_{w}": _log_rv(sq, w) for w in (1, 5, 22, 66, 126, 252)}
    # downside semivariance; floored like squared returns, so 22 days without a negative return
    # do not give an artificial log value of about -23
    neg = np.log((sq.where(r < 0, 0.0)).rolling(22).sum().clip(lower=SQ_FLOOR) + EPS)
    absret = r.abs()

    lrv5, lrv22 = own["lrv_5"], own["lrv_22"]
    corr66 = r.rolling(66).corr()  # MultiIndex (date, factor) x factor

    # market-state block (identical for every factor on a given date)
    mret = r["MKT"]
    wealth = (1 + mret).cumprod()
    mstate = pd.DataFrame({
        "mkt_lrv_5": lrv5["MKT"],
        "mkt_lrv_22": lrv22["MKT"],
        "mkt_ret_22": mret.rolling(22).sum(),
        "mkt_drawdown": wealth / wealth.rolling(252).max() - 1,
    })
    avg_corr = []
    for d, block in corr66.groupby(level=0):
        m = block.values
        iu = np.triu_indices(len(FACTORS), 1)
        avg_corr.append((d, np.nanmean(m[iu]) if np.isfinite(m).any() else np.nan))
    mstate["avg_corr_66"] = pd.Series(dict(avg_corr))

    rows = []
    for f in FACTORS:
        others = [o for o in FACTORS if o != f]
        d = pd.DataFrame(index=r.index)
        d["factor"] = f
        d["y"] = target[f]
        for k, v in own.items():
            d[k] = v[f]
        d["lneg_22"] = neg[f]
        d["absret_1"] = absret[f]
        # cross-factor block: x1..x4 are the other four factors (one column per slot in the pooled model)
        for j, o in enumerate(others, 1):
            d[f"x{j}_lrv_5"] = lrv5[o]
            d[f"x{j}_lrv_22"] = lrv22[o]
            d[f"x{j}_corr_66"] = corr66.xs(f, level=1)[o]
        d = d.join(mstate)
        rows.append(d)
    panel = pd.concat(rows).reset_index(names="date")
    panel["factor"] = pd.Categorical(panel["factor"], categories=FACTORS)
    return panel.sort_values(["date", "factor"]).reset_index(drop=True)


def load_vix(path: Path = RAW / "vix" / "vix_raw.csv") -> pd.Series:
    """Daily VIX close. The raw file has duplicate dates (a row without
    open/high/low before the full row); keep the last row per date."""
    v = pd.read_csv(path)
    v["date"] = pd.to_datetime(v["date"], format="%d/%m/%Y")
    v = v.dropna(subset=["vix"]).drop_duplicates("date", keep="last").set_index("date")
    return v["vix"].sort_index()


def add_vix(panel: pd.DataFrame) -> pd.DataFrame:
    """Add VIX features: log implied 22-day variance, its 5-day change, and the
    gap between implied and realized market variance (a variance-risk-premium proxy)."""
    vix = load_vix()
    iv = np.log((vix / 100.0) ** 2 / 12.0)  # implied variance over ~one month
    f = pd.DataFrame({"vix_liv": iv, "vix_dliv_5": iv.diff(5)})
    out = panel.merge(f, left_on="date", right_index=True, how="left")
    out["vix_gap"] = out["vix_liv"] - out["mkt_lrv_22"]
    return out


FEATURES_A = ["lrv_1", "lrv_5", "lrv_22", "lrv_66", "lrv_126", "lrv_252", "lneg_22", "absret_1"]
# cross-factor features by position: x1..x4 = the four OTHER factors in the order MKT, SMB, HML, RMW, CMA
CROSS = [f"x{j}_{k}" for j in range(1, 5) for k in ("lrv_5", "lrv_22", "corr_66")]
MARKET = ["mkt_lrv_5", "mkt_lrv_22", "mkt_ret_22", "mkt_drawdown", "avg_corr_66"]
VIX = ["vix_liv", "vix_dliv_5", "vix_gap"]  # 1990 onwards only
HAR = ["lrv_1", "lrv_5", "lrv_22"]  # HAR regressors (Corsi, 2009), in logs
FEATURE_SETS = {
    "H": HAR,  # ablation only (Lasso): separates the effect of more windows from pooling/penalty
    "A": FEATURES_A,
    "B": FEATURES_A + CROSS,
    "C": FEATURES_A + CROSS + MARKET,
    "D": FEATURES_A + CROSS + MARKET + VIX,
}


if __name__ == "__main__":
    r = load_daily()
    p = add_vix(build_panel(r))
    out = RAW.parent / "panel_h22.parquet"
    p.to_parquet(out)
    print(r.index.min().date(), r.index.max().date(), len(r), "days")
    print(p.shape, "rows x cols; complete rows:", p.dropna().shape[0])
