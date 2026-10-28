"""Forecaster: a small, regularised model suite fitted on pre-open features.

Heads
-----
gap          ridge + gradient-boosting ensemble  -> expected open gap (fraction)
gap / cc q10,q90  quantile boosting              -> 80% prediction intervals
cc_up        logistic + boosting blend           -> P(close > prev close)
intraday_up  logistic + boosting blend           -> P(close > open) from pre-open info
post_open_up logistic + boosting blend           -> P(close > open) once the real gap is known
range        ridge on log range (HAR-style)      -> expected high-low range
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

SEED = 7


def _hgb_reg(**kw):
    return HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_depth=3,
                                         min_samples_leaf=60, l2_regularization=5.0,
                                         random_state=SEED, **kw)


def _hgb_clf():
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.03, max_depth=3,
                                          min_samples_leaf=80, l2_regularization=10.0,
                                          random_state=SEED)


class Prep:
    """Median-impute, standardise and winsorise using train statistics only."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.med = X.median()
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std().replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.cols].fillna(self.med)
        return ((Xf - self.mu) / self.sd).clip(-5, 5).values


class Forecaster:
    def __init__(self, features: list[str]):
        self.features = features

    def fit(self, df: pd.DataFrame) -> "Forecaster":
        d = df.dropna(subset=["gap", "cc", "intraday", "range"])
        X = d[self.features]
        self.prep = Prep().fit(X)
        Z = self.prep.transform(X)
        self.m: dict = {}

        self.m["gap_ridge"] = Ridge(alpha=400.0).fit(Z, d["gap"].values)
        self.m["gap_hgb"] = _hgb_reg().fit(X, d["gap"].values)
        for q in (0.1, 0.9):
            self.m[f"gap_q{q}"] = _hgb_reg(loss="quantile", quantile=q).fit(X, d["gap"].values)
            self.m[f"cc_q{q}"] = _hgb_reg(loss="quantile", quantile=q).fit(X, d["cc"].values)
        self.m["cc_hgb"] = _hgb_reg().fit(X, d["cc"].values)
        self.m["range_ridge"] = Ridge(alpha=30.0).fit(Z, np.log(d["range"].clip(lower=1e-4).values))

        for name, target in (("cc_up", d["cc"] > 0), ("intraday_up", d["intraday"] > 0)):
            y = target.astype(int).values
            self.m[f"{name}_lr"] = LogisticRegression(C=0.02, max_iter=500).fit(Z, y)
            self.m[f"{name}_hgb"] = _hgb_clf().fit(X, y)

        # post-open head additionally sees the realised opening gap
        Xp = X.assign(gap_known=d["gap"].values)
        self.po_prep = Prep().fit(Xp)
        yp = (d["intraday"] > 0).astype(int).values
        self.m["po_lr"] = LogisticRegression(C=0.02, max_iter=500).fit(self.po_prep.transform(Xp), yp)
        self.m["po_hgb"] = _hgb_clf().fit(Xp, yp)
        self.n_train = len(d)
        self.train_end = d.index[-1]
        return self

    def _prob(self, key: str, X, Z) -> np.ndarray:
        return 0.5 * self.m[f"{key}_lr"].predict_proba(Z)[:, 1] + 0.5 * self.m[f"{key}_hgb"].predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        Z = self.prep.transform(X)
        out = pd.DataFrame(index=df.index)
        out["gap_ridge"] = self.m["gap_ridge"].predict(Z)
        out["gap_hgb"] = self.m["gap_hgb"].predict(X)
        out["gap"] = 0.5 * (out["gap_ridge"] + out["gap_hgb"])
        out["gap_lo"] = np.minimum(self.m["gap_q0.1"].predict(X), out["gap"])
        out["gap_hi"] = np.maximum(self.m["gap_q0.9"].predict(X), out["gap"])
        out["cc"] = self.m["cc_hgb"].predict(X)
        out["cc_lo"] = np.minimum(self.m["cc_q0.1"].predict(X), out["cc"])
        out["cc_hi"] = np.maximum(self.m["cc_q0.9"].predict(X), out["cc"])
        out["p_cc_up"] = self._prob("cc_up", X, Z)
        out["p_intraday_up"] = self._prob("intraday_up", X, Z)
        out["range"] = np.exp(self.m["range_ridge"].predict(Z) + 0.045)  # + half log-variance bias fix
        return out

    def predict_post_open(self, df: pd.DataFrame, gap) -> np.ndarray:
        Xp = df[self.features].assign(gap_known=gap)
        Zp = self.po_prep.transform(Xp)
        return 0.5 * self.m["po_lr"].predict_proba(Zp)[:, 1] + 0.5 * self.m["po_hgb"].predict_proba(Xp)[:, 1]

    def explain(self, row: pd.DataFrame, top: int = 8) -> list[dict]:
        """Exact additive contribution of each feature to the expected gap in
        the linear head: coefficient x standardised value."""
        z = self.prep.transform(row[self.features])[0]
        contrib = self.m["gap_ridge"].coef_ * z
        items = []
        for f, zi, c in zip(self.features, z, contrib):
            v = row[f].iloc[0]
            items.append({"feature": f, "value": None if pd.isna(v) else float(v),
                          "z": float(zi), "contribution": float(c)})
        items.sort(key=lambda r: abs(r["contribution"]), reverse=True)
        return items[:top]
