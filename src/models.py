"""Forecasting models (thesis Section 4.4).

Every model has the same interface:
    model.fit(train_df, feats) -> model
    model.predict(df)          -> forecast of y = log 22-day realized variance (log RV)
    model.predict_var(df)      -> forecast of the variance LEVEL RV (used for QLIKE and the
                                  variance-level MSE)

Benchmarks
    Naive      last 22 days' realized variance (random-walk forecast)
    HAR        heterogeneous autoregressive model in logs, OLS per factor (Corsi, 2009)
    HAR-L      HAR extended with the 66-, 126- and 252-day log variances, OLS per factor
               (the long windows the ML models use, without ML)
    GJR-GARCH  GJR-GARCH(1,1) with Student-t errors on daily returns, per factor
ML models (pooled over the five factors, with four factor dummies)
    Lasso      L1-regularised linear regression
    RF         random forest
    LightGBM   gradient-boosted trees

From log forecast to variance forecast (Duan smearing)
    A model trained on the squared error in logs forecasts the conditional mean of log RV.
    exp(E[log RV]) underestimates E[RV] (Jensen), so the variance forecast is exp(yhat) * c
    with smearing factor c = mean(exp(e - mean(e))), estimated on the residuals e of an inner,
    time-ordered hold-out (last 15% of training dates). Centring the residuals removes the inner
    model's level error on that hold-out (the final model is refitted on all training data, so
    its level is adapted) and keeps only the Jensen correction. The naive forecast and GARCH need
    no smearing: Naive is the variance of the past month itself, GARCH forecasts the variance.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler

from data import FACTORS, HAR, load_daily

INNER_FRAC = 0.15    # last 15% of training dates form the inner hold-out (smearing factor)
INNER_GAP_DAYS = 45  # calendar-day gap before the inner hold-out (>= 23 trading days, see evaluate.py)


# ----------------------------------------------------------------------------- helpers
def inner_split(df):
    """Split a training frame in time order into inner-train and inner hold-out.

    The gap of INNER_GAP_DAYS calendar days prevents leakage through overlapping 22-day targets.
    """
    dates = np.sort(df["date"].unique())
    first_ho = dates[int(len(dates) * (1 - INNER_FRAC))]
    tr = df[df["date"] < first_ho - np.timedelta64(INNER_GAP_DAYS, "D")]
    ho = df[df["date"] >= first_ho]
    return tr, ho


def centred_smear(y, yhat):
    """Centred Duan (1983) smearing factor from log residuals."""
    e = np.asarray(y) - np.asarray(yhat)
    return float(np.mean(np.exp(e - e.mean())))


def design(df, feats):
    """Design matrix for the pooled ML models: features + factor dummies (MKT is the base)."""
    dummies = pd.get_dummies(df["factor"].astype(pd.CategoricalDtype(FACTORS))).values[:, 1:]
    return np.column_stack([df[feats].values, dummies]).astype(np.float32)


# ----------------------------------------------------------------------------- base class
class Base:
    """Common fit/predict logic. Subclasses implement _fit(df, feats) and _predict(df)."""
    name = "base"
    smearing = True

    def fit(self, df, feats):
        if self.smearing:
            # 1) inner model on the first 85% -> smearing factor from the inner hold-out
            tr, ho = inner_split(df)
            self._fit(tr, feats)
            self.smear = centred_smear(ho["y"].values, self._predict(ho))
        else:
            self.smear = 1.0
        # 2) final model on all training data
        self._fit(df, feats)
        return self

    def predict(self, df):
        return self._predict(df)

    def predict_var(self, df):
        return np.exp(self.predict(df)) * self.smear


# ----------------------------------------------------------------------------- benchmarks
class Naive(Base):
    """Next month's variance = realized variance of the last 22 trading days."""
    name = "Naive"
    smearing = False

    def _fit(self, df, feats):
        pass

    def _predict(self, df):
        return df["lrv_22"].values


class HARModel(Base):
    """HAR in logs: y = b0 + b1 log RV(1 day) + b5 log RV(5 days) + b22 log RV(22 days),
    estimated by OLS separately for each factor."""
    name = "HAR"
    cols = HAR

    def _fit(self, df, feats):
        self.m = {f: LinearRegression().fit(g[self.cols].values, g["y"].values)
                  for f, g in df.groupby("factor", observed=True)}

    def _predict(self, df):
        out = np.empty(len(df))
        for f, idx in df.groupby("factor", observed=True).indices.items():
            out[idx] = self.m[f].predict(df[self.cols].values[idx])
        return out


class HARLongModel(HARModel):
    """HAR with the 66-, 126- and 252-day log variances added, OLS per factor: the long windows
    that the ML models use, without regularisation, pooling or non-linearity. Separates the value
    of the extra information from the value of the ML method."""
    name = "HAR-L"
    cols = HAR + ["lrv_66", "lrv_126", "lrv_252"]


class GARCHModel(Base):
    """GJR-GARCH(1,1), zero mean, Student-t errors, per factor (Glosten, Jagannathan & Runkle, 1993).

    Parameters are estimated on daily returns up to the last training date. Forecasts for later
    dates filter through the returns up to each forecast date with these fixed parameters; the
    forecast is the sum of the 1- to 22-day-ahead conditional variances (a variance level).
    """
    name = "GJR-GARCH"
    smearing = False
    _returns = None  # daily returns in percent; holdout.py replaces them with the spliced series

    @classmethod
    def returns(cls):
        if cls._returns is None:
            cls._returns = load_daily() * 100  # percent for numerical stability
        return cls._returns

    def _fit(self, df, feats):
        from arch import arch_model
        r = self.returns()
        last = pd.Timestamp(df["date"].max())
        self.res = {}
        for f in FACTORS:
            am = arch_model(r[f], mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
            self.res[f] = am.fit(last_obs=last + pd.Timedelta(days=1), disp="off")

    def _var(self, df):
        out = np.empty(len(df))
        for f, idx in df.groupby("factor", observed=True).indices.items():
            dates = pd.DatetimeIndex(df["date"].values[idx])
            fc = self.res[str(f)].forecast(horizon=22, start=dates.min(), reindex=False)
            v = fc.variance.sum(axis=1) / 1e4  # percent^2 -> decimal returns
            out[idx] = v.reindex(dates).values
        return out

    def _predict(self, df):
        return np.log(self._var(df))

    def predict_var(self, df):
        return self._var(df)


# ----------------------------------------------------------------------------- ML models
class LassoModel(Base):
    """Lasso on standardised features (penalty alpha tuned on validation)."""
    name = "Lasso"

    def __init__(self, alpha=1e-3):
        self.alpha = alpha

    def _fit(self, df, feats):
        self.feats = feats
        X = design(df, feats)
        self.sc = StandardScaler().fit(X)
        self.m = Lasso(alpha=self.alpha, max_iter=20000).fit(self.sc.transform(X), df["y"].values)

    def _predict(self, df):
        return self.m.predict(self.sc.transform(design(df, self.feats)))


class RFModel(Base):
    """Random forest: 200 trees, each on a 50% subsample; depth, leaf size and feature share tuned."""
    name = "RF"

    def __init__(self, max_depth=10, min_samples_leaf=100, max_features=0.5, n_estimators=200, seed=0):
        self.kw = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features,
                       n_estimators=n_estimators, max_samples=0.5, n_jobs=-1, random_state=seed)

    def _fit(self, df, feats):
        self.feats = feats
        self.m = RandomForestRegressor(**self.kw).fit(design(df, feats), df["y"].values)

    def _predict(self, df):
        return self.m.predict(design(df, self.feats))


class LGBMModel(Base):
    """Gradient-boosted trees (LightGBM); number of leaves, leaf size and number of trees tuned."""
    name = "LightGBM"

    def __init__(self, num_leaves=15, min_child_samples=200, n_estimators=400, learning_rate=0.03, seed=0):
        self.kw = dict(num_leaves=num_leaves, min_child_samples=min_child_samples, n_estimators=n_estimators,
                       learning_rate=learning_rate, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=2)

    def _fit(self, df, feats):
        self.feats = feats
        self.m = lgb.LGBMRegressor(**self.kw).fit(design(df, feats), df["y"].values)

    def _predict(self, df):
        return self.m.predict(design(df, self.feats))
