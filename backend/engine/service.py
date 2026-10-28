"""Glue: load model + data, produce the live pre-market briefing."""
from __future__ import annotations

import json
import math
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from . import data as D, features as F, levels, sentiment, store
from .config import ARTIFACT_DIR, MIN_EDGE_PROB

LABELS = {
    "g_es": "S&P 500 futures overnight", "g_spx": "S&P 500 (US close)", "g_spx5": "S&P 500 5-day momentum",
    "g_ndx": "Nasdaq (US close)", "g_vixus": "US VIX change", "g_dxy": "US Dollar index",
    "g_us10y": "US 10Y yield change", "g_usdinr": "USD/INR move", "g_brent": "Brent crude",
    "g_gold": "Gold", "g_nikkei": "Nikkei", "g_hsi": "Hang Seng", "ret1": "Yesterday's NIFTY return",
    "ret5": "5-day NIFTY return", "ret20": "20-day NIFTY return", "prev_gap": "Yesterday's gap",
    "prev_intraday": "Yesterday's open-to-close", "prev_range": "Yesterday's range",
    "close_pos": "Yesterday's close position in range", "rv5": "5-day realised vol", "rv20": "20-day realised vol",
    "rv_ratio": "Short/long vol ratio", "atr_pct": "ATR %", "dist_ma20": "Distance from 20-DMA",
    "dist_ma50": "Distance from 50-DMA", "dist_ma200": "Distance from 200-DMA", "rsi14": "RSI (14)",
    "macd_hist": "MACD histogram", "bb_pctb": "Bollinger %B", "dd_252": "Drawdown from 1y high",
    "ivix": "India VIX", "ivix_chg": "India VIX change", "ivix_z": "India VIX z-score",
    "ivix_vs_rv": "Implied minus realised vol", "bank_rel5": "Bank Nifty relative strength",
    "dow": "Day of week", "is_monday": "Monday effect", "month_end": "Month-end", "month": "Month",
}

_state: dict = {}


def _model():
    if "fc" not in _state:
        with open(ARTIFACT_DIR / "forecaster.pkl", "rb") as f:
            _state["fc"] = pickle.load(f)
    return _state["fc"]


def evaluation() -> dict:
    p = ARTIFACT_DIR / "evaluation.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _raw(force=False):
    if force or "raw" not in _state or time.time() - _state.get("raw_t", 0) > 900:
        _state["raw"] = D.load_all(force=force)
        _state["raw_t"] = time.time()
    return _state["raw"]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def build_forecast(force: bool = False) -> dict:
    raw = _raw(force)
    fc = _model()
    df = F.build_dataset(raw, for_next_session=True)
    row = df.iloc[[-1]]
    nifty = raw["nifty"]
    last = nifty.iloc[-1]
    prev_close = float(last["close"])
    p = fc.predict(row).iloc[0]

    gap, gap_lo, gap_hi = float(p["gap"]), float(p["gap_lo"]), float(p["gap_hi"])
    sd = max((gap_hi - gap_lo) / 2.563, 1e-4)
    pred_open = prev_close * (1 + gap)
    p_up = float(p["p_cc_up"])
    rng_pct = float(p["range"])
    ev = evaluation().get("metrics", {})
    cc = ev.get("cc_direction", {})
    hist_acc = cc.get("acc_when_conf_0.55") if max(p_up, 1 - p_up) < 0.60 else cc.get("acc_when_conf_0.6")
    reg = levels.classify_regime(row.iloc[0].to_dict())
    pivots = levels.pivots(float(last["high"]), float(last["low"]), prev_close)
    plan = levels.trade_plan(prev_close, pred_open, rng_pct, p_up, float(p["cc"]), hist_acc)

    drivers = []
    for d in fc.explain(row, top=8):
        drivers.append({**d, "label": LABELS.get(d["feature"], d["feature"]),
                        "effect": "bullish" if d["contribution"] > 0 else "bearish",
                        "contribution_bps": d["contribution"] * 1e4})

    snap_cols = ["g_es", "g_spx", "g_ndx", "g_vixus", "g_dxy", "g_us10y", "g_usdinr", "g_brent", "g_gold", "g_nikkei", "g_hsi"]
    snapshot = [{"key": c, "label": LABELS[c], "value": None if pd.isna(row[c].iloc[0]) else float(row[c].iloc[0])}
                for c in snap_cols if c in row]

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "as_of": str(nifty.index[-1].date()),
        "target_date": str(row.index[0].date()),
        "prev_close": prev_close,
        "predicted_open": pred_open,
        "gap": {"pct": gap, "pts": pred_open - prev_close, "lo_pts": prev_close * gap_lo - 0, "hi_pts": prev_close * gap_hi,
                "lo_open": prev_close * (1 + gap_lo), "hi_open": prev_close * (1 + gap_hi),
                "bucket": levels.gap_bucket(gap), "p_gap_up": 1 - _norm_cdf((0 - gap) / sd)},
        "direction": {"p_up": p_up, "label": "Bullish" if p_up >= 0.5 else "Bearish",
                      "confidence": max(p_up, 1 - p_up), "expected_cc_pct": float(p["cc"]),
                      "cc_lo_pct": float(p["cc_lo"]), "cc_hi_pct": float(p["cc_hi"]),
                      "p_intraday_up": float(p["p_intraday_up"]), "edge_threshold": MIN_EDGE_PROB,
                      "hist_accuracy_at_confidence": hist_acc},
        "range": {"pct": rng_pct, "pts": rng_pct * pred_open,
                  "exp_high": pred_open + 0.5 * rng_pct * pred_open, "exp_low": pred_open - 0.5 * rng_pct * pred_open},
        "levels": pivots,
        "regime": reg,
        "plan": plan,
        "drivers": drivers,
        "global_snapshot": snapshot,
        "vix": {"level": None if pd.isna(row["ivix"].iloc[0]) else float(row["ivix"].iloc[0]),
                "z": None if pd.isna(row["ivix_z"].iloc[0]) else float(row["ivix_z"].iloc[0])},
        "model": {"trained_through": str(fc.train_end.date()), "n_train": fc.n_train},
    }
    store.resolve(nifty)
    store.save_forecast(out)
    return out


def post_open(open_price: float) -> dict:
    """Update the intraday call once the real opening price is known (09:15)."""
    raw = _raw()
    fc = _model()
    df = F.build_dataset(raw, for_next_session=True)
    row = df.iloc[[-1]]
    prev_close = float(raw["nifty"]["close"].iloc[-1])
    gap = open_price / prev_close - 1
    p_up = float(fc.predict_post_open(row, gap)[0])
    pre = fc.predict(row).iloc[0]
    rng = float(pre["range"]) * open_price
    conf = max(p_up, 1 - p_up)
    return {"open": open_price, "prev_close": prev_close, "actual_gap_pct": gap,
            "predicted_gap_pct": float(pre["gap"]), "gap_surprise_pct": gap - float(pre["gap"]),
            "p_intraday_up": p_up, "confidence": conf,
            "call": ("LONG" if p_up > 0.5 else "SHORT") if conf >= MIN_EDGE_PROB else "NO TRADE",
            "expected_range_pts": rng, "exp_high": open_price + rng / 2, "exp_low": open_price - rng / 2,
            "note": "Intraday direction after the open has historically shown little edge; treat as a tiebreaker, not a signal."
                    if conf < MIN_EDGE_PROB else "Confidence clears the validated threshold."}


def candles(days: int = 250) -> list[dict]:
    n = _raw()["nifty"].tail(days)
    return [{"time": str(i.date()), "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close)}
            for i, r in n.iterrows()]


def quote() -> dict:
    """Latest NIFTY price (5-minute bars, cached 60s)."""
    if time.time() - _state.get("q_t", 0) < 60 and "q" in _state:
        return _state["q"]
    try:
        h = yf.Ticker("^NSEI").history(period="5d", interval="5m")
        last, prev_day = h.iloc[-1], h[h.index.date < h.index[-1].date()]
        pc = float(prev_day["Close"].iloc[-1]) if len(prev_day) else float(last["Close"])
        q = {"price": float(last["Close"]), "prev_close": pc, "change_pct": float(last["Close"]) / pc - 1,
             "time": str(h.index[-1]), "source": "Yahoo Finance (5m, may be delayed)"}
    except Exception:
        n = _raw()["nifty"]
        q = {"price": float(n["close"].iloc[-1]), "prev_close": float(n["close"].iloc[-2]),
             "change_pct": float(n["close"].iloc[-1] / n["close"].iloc[-2] - 1),
             "time": str(n.index[-1].date()), "source": "Daily close (live quote unavailable)"}
    _state.update(q=q, q_t=time.time())
    return q


def news() -> dict:
    return sentiment.fetch_news()


def history(n: int = 120) -> list[dict]:
    p = ARTIFACT_DIR / "walk_forward_predictions.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p, index_col=0, parse_dates=True).tail(n)
    return [{"date": str(i.date()), "pred_gap_pct": r.gap, "actual_gap_pct": r.gap_act, "p_up": r.p_cc_up,
             "actual_cc_pct": r.cc_act, "pred_range_pct": r.range, "actual_range_pct": r.range_act}
            for i, r in d.iterrows()]


def equity_curves() -> list[dict]:
    p = ARTIFACT_DIR / "backtest.csv"
    if not p.exists():
        return []
    b = pd.read_csv(p, index_col=0, parse_dates=True)
    eq = pd.DataFrame({"model_pre_open": (1 + b["pre_open_ret"]).cumprod(),
                       "model_post_open": (1 + b["post_open_ret"]).cumprod(),
                       "always_long": (1 + b["buy_hold_ret"]).cumprod()})
    eq = eq.iloc[::5]  # thin for payload size
    return [{"date": str(i.date()), **{k: float(v) for k, v in r.items()}} for i, r in eq.iterrows()]


def track_record() -> list[dict]:
    store.resolve(_raw()["nifty"])
    t = store.track_record()
    out = []
    for _, r in t.iterrows():
        scored = pd.notna(r["actual_close"])
        out.append({"date": r["target_date"], "prev_close": r["prev_close"], "pred_open": r["pred_open"],
                    "pred_gap_pct": r["pred_gap"], "p_up": r["p_cc_up"], "actual_open": None if not scored else r["actual_open"],
                    "actual_close": None if not scored else r["actual_close"],
                    "gap_correct": None if not scored else bool(np.sign(r["pred_gap"]) == np.sign(r["actual_open"] / r["prev_close"] - 1)),
                    "direction_correct": None if not scored else bool((r["p_cc_up"] > 0.5) == (r["actual_close"] > r["prev_close"]))})
    return out
