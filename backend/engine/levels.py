"""Support / resistance and trade-plan construction from a forecast."""
from __future__ import annotations

from .config import MIN_EDGE_PROB


def pivots(h: float, l: float, c: float) -> dict:
    """Classic floor-trader pivots from the previous session."""
    p = (h + l + c) / 3
    return {"R3": h + 2 * (p - l), "R2": p + (h - l), "R1": 2 * p - l, "P": p,
            "S1": 2 * p - h, "S2": p - (h - l), "S3": l - 2 * (h - p)}


def classify_regime(row) -> dict:
    """Rule-based market regime from volatility and trend features."""
    z, d50, d200 = row.get("ivix_z"), row.get("dist_ma50"), row.get("dist_ma200")
    ratio = row.get("rv_ratio")
    if z is not None and z > 1.5 and (ratio or 0) > 1.2:
        label, note = "High-volatility stress", "Implied and realised volatility are rising together; widen stops, cut size."
    elif d50 is not None and d200 is not None and d50 > 0.01 and d200 > 0.02:
        label, note = "Uptrend", "Price above 50 and 200-day averages; dips have historically been bought."
    elif d50 is not None and d200 is not None and d50 < -0.01 and d200 < -0.02:
        label, note = "Downtrend", "Price below 50 and 200-day averages; rallies face selling."
    else:
        label, note = "Range-bound", "No dominant trend; fade extremes, favour mean reversion."
    return {"label": label, "note": note}


def gap_bucket(gap: float) -> str:
    if gap > 0.0035:
        return "Strong gap-up"
    if gap > 0.0012:
        return "Gap-up"
    if gap < -0.0035:
        return "Strong gap-down"
    if gap < -0.0012:
        return "Gap-down"
    return "Flat open"


def trade_plan(prev_close: float, pred_open: float, exp_range_pct: float, p_up: float,
               cc_ret: float, hist_acc_at_conf: float | None) -> dict:
    """Translate probabilities into an actionable but honest plan.

    A directional plan is only issued when P(up) clears the validated edge
    threshold; otherwise the plan is explicit: no trade.
    """
    conf = max(p_up, 1 - p_up)
    rng = exp_range_pct * pred_open
    if conf < MIN_EDGE_PROB:
        return {"action": "NO TRADE", "side": None, "confidence": conf,
                "reason": f"Directional confidence {conf:.0%} is below the {MIN_EDGE_PROB:.0%} threshold "
                          "where the model historically showed an edge. Preserve capital; wait for the open.",
                "expected_range_pts": rng}
    side = "LONG" if p_up > 0.5 else "SHORT"
    sgn = 1 if side == "LONG" else -1
    stop_dist = 0.45 * rng
    entry = pred_open
    plan = {
        "action": f"{side} BIAS", "side": side, "confidence": conf,
        "entry_zone": [entry - 0.1 * rng, entry + 0.1 * rng],
        "stop": entry - sgn * stop_dist,
        "target_1": entry + sgn * 0.5 * rng,
        "target_2": entry + sgn * 0.9 * rng,
        "risk_reward_t1": (0.5 * rng) / stop_dist,
        "expected_range_pts": rng,
        "reason": f"{conf:.0%} probability of a {'higher' if sgn > 0 else 'lower'} close vs previous close"
                  + (f"; historically {hist_acc_at_conf:.0%} correct at this confidence level." if hist_acc_at_conf else "."),
    }
    return plan
