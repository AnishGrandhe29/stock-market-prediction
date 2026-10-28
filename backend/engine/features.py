"""Leakage-safe feature engineering.

Convention: the row indexed by trading date ``t`` contains only information that
is knowable *before the NIFTY open on t*:
  * NIFTY / India VIX / BANKNIFTY: values through the close of t-1.
  * Global series (US, Asia, FX, commodities): the latest bar dated strictly
    before t (US close of t-1 happens ~01:30 IST on t, before the Indian open).
Targets are the realised outcomes on day t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = ["gap", "intraday", "cc", "range"]


def next_trading_day(last: pd.Timestamp) -> pd.Timestamp:
    d = last + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _own_features(n: pd.DataFrame, vix: pd.DataFrame | None, bank: pd.DataFrame | None) -> pd.DataFrame:
    c, o, h, l = n["close"], n["open"], n["high"], n["low"]
    prev_c = c.shift(1)
    f = pd.DataFrame(index=n.index)
    f["ret1"] = c.pct_change(fill_method=None)
    f["ret5"] = c.pct_change(5, fill_method=None)
    f["ret20"] = c.pct_change(20, fill_method=None)
    f["prev_gap"] = o / prev_c - 1
    f["prev_intraday"] = c / o - 1
    f["prev_range"] = (h - l) / c
    f["close_pos"] = (c - l) / (h - l).replace(0, np.nan)
    lr = np.log(c).diff()
    f["rv5"] = lr.rolling(5).std()
    f["rv20"] = lr.rolling(20).std()
    f["rv_ratio"] = f["rv5"] / f["rv20"]
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    for w in (20, 50, 200):
        f[f"dist_ma{w}"] = c / c.rolling(w).mean() - 1
    f["rsi14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20)
    f["dd_252"] = c / c.rolling(252, min_periods=60).max() - 1
    if vix is not None:
        v = vix["close"].reindex(n.index).ffill()
        f["ivix"] = v
        f["ivix_chg"] = v.pct_change(fill_method=None)
        f["ivix_z"] = (v - v.rolling(60).mean()) / v.rolling(60).std()
        # implied daily vol vs realised: positive = options market expects more movement
        f["ivix_vs_rv"] = v / 100 / np.sqrt(252) - f["rv20"]
    if bank is not None:
        b = bank["close"].reindex(n.index).ffill()
        f["bank_rel5"] = b.pct_change(5, fill_method=None) - f["ret5"]
    return f.shift(1)  # information through t-1 only


def _global_features(index: pd.DatetimeIndex, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base = pd.DataFrame({"date": index}).sort_values("date")
    spec = {
        "spx": ("ret", "g_spx"), "ndx": ("ret", "g_ndx"), "es": ("ret", "g_es"),
        "vix_us": ("level_chg", "g_vixus"), "dxy": ("ret", "g_dxy"),
        "us10y": ("diff", "g_us10y"), "usdinr": ("ret", "g_usdinr"),
        "brent": ("ret", "g_brent"), "gold": ("ret", "g_gold"),
        "nikkei": ("ret", "g_nikkei"), "hsi": ("ret", "g_hsi"),
    }
    for name, (kind, col) in spec.items():
        if name not in data:
            continue
        s = data[name]["close"]
        r = s.diff() if kind == "diff" else s.pct_change(fill_method=None)
        tmp = r.rename(col).reset_index()
        tmp.columns = ["date", col]
        base = pd.merge_asof(base, tmp.sort_values("date"), on="date",
                             direction="backward", allow_exact_matches=False)
        if name == "spx":  # 5-day US momentum
            m = s.pct_change(5, fill_method=None).rename("g_spx5").reset_index()
            m.columns = ["date", "g_spx5"]
            base = pd.merge_asof(base, m.sort_values("date"), on="date",
                                 direction="backward", allow_exact_matches=False)
    return base.set_index("date")


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    c = pd.DataFrame(index=index)
    c["dow"] = index.dayofweek
    c["is_monday"] = (index.dayofweek == 0).astype(int)
    c["month_end"] = ((index + pd.offsets.BDay(1)).month != index.month).astype(int)
    c["month"] = index.month
    return c


def build_dataset(data: dict[str, pd.DataFrame], for_next_session: bool = False) -> pd.DataFrame:
    """Feature matrix + targets indexed by trading date.

    With ``for_next_session`` an extra row for the upcoming session is appended
    (targets NaN) so the same code path produces the live feature vector.
    """
    n = data["nifty"][["open", "high", "low", "close"]].copy()
    n = n[(n[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if for_next_session:
        n.loc[next_trading_day(n.index[-1])] = np.nan
    own = _own_features(n, data.get("indiavix"), data.get("banknifty"))
    glob = _global_features(n.index, data)
    cal = _calendar(n.index)
    X = pd.concat([own, glob, cal], axis=1)
    prev_c = n["close"].shift(1)
    X["gap"] = n["open"] / prev_c - 1
    X["intraday"] = n["close"] / n["open"] - 1
    X["cc"] = n["close"] / prev_c - 1
    X["range"] = (n["high"] - n["low"]) / n["open"]
    X["open"], X["high"], X["low"], X["close"], X["prev_close"] = n["open"], n["high"], n["low"], n["close"], prev_c
    return X


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = set(TARGETS) | {"open", "high", "low", "close", "prev_close"}
    return [c for c in df.columns if c not in drop]
