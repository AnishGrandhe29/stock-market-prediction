"""Expanding-window walk-forward evaluation + trade backtest.

Every prediction for a date is made by a model fitted only on strictly earlier
dates. Baselines are scored on exactly the same out-of-sample dates.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import features as F
from .config import ARTIFACT_DIR, MIN_EDGE_PROB, TRADE_COST, WF_MIN_TRAIN_DAYS, WF_STEP_DAYS
from .models import Forecaster

log = logging.getLogger(__name__)


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    cols = F.feature_columns(df)
    d = df.dropna(subset=["gap", "cc", "intraday", "range"]).copy()
    parts = []
    for start in range(WF_MIN_TRAIN_DAYS, len(d), WF_STEP_DAYS):
        train, test = d.iloc[:start], d.iloc[start:start + WF_STEP_DAYS]
        fc = Forecaster(cols).fit(train)
        p = fc.predict(test)
        p["p_post_open_up"] = fc.predict_post_open(test, test["gap"].values)
        # baseline: expanding OLS of the open gap on the overnight S&P 500 futures move
        tr = train[["g_es", "gap"]].dropna()
        lr = LinearRegression().fit(tr[["g_es"]], tr["gap"])
        p["gap_baseline_us"] = lr.predict(test[["g_es"]].fillna(0.0))
        p["range_baseline_atr"] = test["atr_pct"].values
        parts.append(p)
        log.info("walk-forward fold %s -> %s", test.index[0].date(), test.index[-1].date())
    pred = pd.concat(parts)
    act = d[["gap", "intraday", "cc", "range", "prev_close", "open", "close"]].add_suffix("_act")
    return pred.join(act)


def _da(pred, actual) -> float:
    return float((np.sign(pred) == np.sign(actual)).mean())


def _reg(name, p, a):
    return {"model": name, "mae_bps": float((p - a).abs().mean() * 1e4),
            "rmse_bps": float(np.sqrt(((p - a) ** 2).mean()) * 1e4),
            "directional_acc": _da(p, a), "corr": float(np.corrcoef(p, a)[0, 1])}


def _clf(p, y):
    y = y.astype(int)
    return {"accuracy": float(((p > 0.5).astype(int) == y).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "brier_naive": float(((y.mean() - y) ** 2).mean()),
            "base_rate_up": float(y.mean())}


def metrics(r: pd.DataFrame) -> dict:
    out: dict = {"n_test_days": int(len(r)), "test_start": str(r.index[0].date()),
                 "test_end": str(r.index[-1].date())}
    a = r["gap_act"]
    out["gap"] = [
        {"model": "Zero-gap baseline", "mae_bps": float(a.abs().mean() * 1e4),
         "rmse_bps": float(np.sqrt((a ** 2).mean()) * 1e4), "directional_acc": None, "corr": None},
        {"model": "Always gap-up baseline", "mae_bps": None, "rmse_bps": None,
         "directional_acc": float((a > 0).mean()), "corr": None},
        _reg("US-futures beta baseline", r["gap_baseline_us"], a),
        _reg("Ridge", r["gap_ridge"], a),
        _reg("Gradient boosting", r["gap_hgb"], a),
        _reg("Ensemble (production)", r["gap"], a),
    ]
    big = a.abs() > 0.003
    out["gap_big_moves"] = {"n": int(big.sum()), "model_dir_acc": _da(r["gap"][big], a[big]),
                            "always_up_acc": float((a[big] > 0).mean()), "threshold_bps": 30}
    out["gap_interval_coverage_80"] = float(((a >= r["gap_lo"]) & (a <= r["gap_hi"])).mean())
    out["cc_interval_coverage_80"] = float(((r["cc_act"] >= r["cc_lo"]) & (r["cc_act"] <= r["cc_hi"])).mean())

    out["cc_direction"] = _clf(r["p_cc_up"], r["cc_act"] > 0)
    out["intraday_direction_preopen"] = _clf(r["p_intraday_up"], r["intraday_act"] > 0)
    out["intraday_direction_postopen"] = _clf(r["p_post_open_up"], r["intraday_act"] > 0)
    for key, col, act in (("cc_direction", "p_cc_up", r["cc_act"] > 0),
                          ("intraday_direction_preopen", "p_intraday_up", r["intraday_act"] > 0),
                          ("intraday_direction_postopen", "p_post_open_up", r["intraday_act"] > 0)):
        for th in (0.55, 0.60):
            m = (r[col] >= th) | (r[col] <= 1 - th)
            out[key][f"acc_when_conf_{th}"] = float(((r[col][m] > 0.5) == act[m]).mean()) if m.sum() else None
            out[key][f"share_of_days_conf_{th}"] = float(m.mean())

    out["range"] = {"mae_bps_model": float((r["range"] - r["range_act"]).abs().mean() * 1e4),
                    "mae_bps_atr_baseline": float((r["range_baseline_atr"] - r["range_act"]).abs().mean() * 1e4),
                    "corr_model": float(np.corrcoef(r["range"], r["range_act"])[0, 1])}

    bins = pd.cut(r["p_cc_up"], [0, .4, .45, .5, .55, .6, 1.0])
    cal = r.assign(b=bins, y=(r["cc_act"] > 0).astype(int)).groupby("b", observed=True).agg(
        n=("y", "size"), predicted=("p_cc_up", "mean"), realised=("y", "mean"))
    out["calibration_cc"] = [{"bin": str(i), **{k: float(v) for k, v in row.items()}} for i, row in cal.iterrows()]

    by = r.assign(year=r.index.year,
                  gap_hit=(np.sign(r["gap"]) == np.sign(a)).astype(int),
                  cc_hit=((r["p_cc_up"] > .5) == (r["cc_act"] > 0)).astype(int)
                  ).groupby("year").agg(n=("gap_hit", "size"), gap_dir_acc=("gap_hit", "mean"),
                                        cc_dir_acc=("cc_hit", "mean"))
    out["by_year"] = [{"year": int(y), **{k: float(v) for k, v in row.items()}} for y, row in by.iterrows()]
    return out


def backtest(r: pd.DataFrame, threshold: float = MIN_EDGE_PROB, cost: float = TRADE_COST) -> pd.DataFrame:
    """Enter at the open, exit at the close, only when the model is confident.

    pre_open : signal = P(intraday up) known before the open
    post_open: signal uses the real opening gap (known at 09:15)
    """
    out = pd.DataFrame(index=r.index)
    out["buy_hold_ret"] = r["intraday_act"]
    for name, col in (("pre_open", "p_intraday_up"), ("post_open", "p_post_open_up")):
        pos = np.where(r[col] >= threshold, 1, np.where(r[col] <= 1 - threshold, -1, 0))
        out[f"{name}_pos"] = pos
        out[f"{name}_ret"] = pos * r["intraday_act"] - np.abs(pos) * cost
    return out


def _stats(ret: pd.Series, pos=None) -> dict:
    eq = (1 + ret).cumprod()
    active = ret[pos != 0] if pos is not None else ret
    return {"total_return": float(eq.iloc[-1] - 1),
            "sharpe": float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0,
            "max_drawdown": float((eq / eq.cummax() - 1).min()),
            "trades": int((pos != 0).sum()) if pos is not None else int(len(ret)),
            "win_rate": float((active > 0).mean()) if len(active) else None,
            "avg_trade_bps": float(active.mean() * 1e4) if len(active) else None}


def summarise_backtest(bt: pd.DataFrame) -> dict:
    return {"buy_and_hold_open_to_close": _stats(bt["buy_hold_ret"]),
            "pre_open_model": _stats(bt["pre_open_ret"], bt["pre_open_pos"]),
            "post_open_model": _stats(bt["post_open_ret"], bt["post_open_pos"])}


def run_and_save(df: pd.DataFrame) -> dict:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    res = walk_forward(df)
    bt = backtest(res)
    report = {"metrics": metrics(res), "backtest": summarise_backtest(bt),
              "threshold": MIN_EDGE_PROB, "cost_bps": TRADE_COST * 1e4}
    res.to_csv(ARTIFACT_DIR / "walk_forward_predictions.csv")
    bt.to_csv(ARTIFACT_DIR / "backtest.csv")
    (ARTIFACT_DIR / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report
