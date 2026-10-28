"""Guards against look-ahead bias in feature construction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import features as F  # noqa: E402


def _series(n=400, seed=0, start="2020-01-01", freq="B"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h, l = np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def _data():
    d = {k: _series(seed=i) for i, k in enumerate(
        ["nifty", "banknifty", "indiavix", "usdinr", "brent", "gold", "spx", "ndx", "vix_us", "dxy", "us10y", "nikkei", "hsi", "es"])}
    return d


def test_features_at_t_ignore_data_from_t_onwards():
    base = _data()
    X1 = F.build_dataset(base)
    t = X1.index[300]
    mutated = {k: v.copy() for k, v in base.items()}
    for k, v in mutated.items():
        v.loc[v.index >= t, ["open", "high", "low", "close"]] *= 1.37  # shock every series from t onward
    X2 = F.build_dataset(mutated)
    cols = F.feature_columns(X1)
    a, b = X1.loc[t, cols].astype(float), X2.loc[t, cols].astype(float)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_next_session_row_is_built_without_targets():
    X = F.build_dataset(_data(), for_next_session=True)
    assert X["gap"].iloc[-1] != X["gap"].iloc[-1]  # NaN target
    assert X[F.feature_columns(X)].iloc[-1].notna().sum() > 30
