"""Market data download + local cache (Yahoo Finance)."""
from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

from .config import CACHE_DIR, START_DATE, TICKERS

log = logging.getLogger(__name__)
CACHE_MAX_AGE_H = 6


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.rename(columns=str.lower)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


def fetch_one(name: str, force: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.csv"
    if path.exists() and not force:
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h < CACHE_MAX_AGE_H:
            return pd.read_csv(path, index_col=0, parse_dates=True)
    try:
        raw = yf.download(TICKERS[name], start=START_DATE, progress=False, auto_adjust=False)
        df = _clean(raw)
        if len(df):
            df.to_csv(path)
            return df
    except Exception as exc:  # network failure -> fall back to stale cache
        log.warning("download failed for %s: %s", name, exc)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    raise RuntimeError(f"No data available for {name}")


def load_all(force: bool = False) -> dict[str, pd.DataFrame]:
    out = {}
    for name in TICKERS:
        try:
            out[name] = fetch_one(name, force)
        except RuntimeError as exc:
            log.warning("%s", exc)
    if "nifty" not in out:
        raise RuntimeError("NIFTY data is required")
    return out
