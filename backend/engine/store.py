"""SQLite track record: every forecast is stored before the session and later
scored against what actually happened."""
from __future__ import annotations

import json
import sqlite3

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    target_date TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    prev_close REAL, pred_open REAL, pred_gap REAL, p_cc_up REAL, exp_range REAL,
    payload TEXT NOT NULL,
    actual_open REAL, actual_high REAL, actual_low REAL, actual_close REAL
)"""


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute(SCHEMA)
    return c


def save_forecast(fc: dict) -> None:
    with _conn() as c:
        # never overwrite a forecast that has already been scored
        row = c.execute("SELECT actual_close FROM forecasts WHERE target_date=?", (fc["target_date"],)).fetchone()
        if row and row[0] is not None:
            return
        c.execute("""INSERT INTO forecasts(target_date, created_at, prev_close, pred_open, pred_gap, p_cc_up, exp_range, payload)
                     VALUES(?,?,?,?,?,?,?,?)
                     ON CONFLICT(target_date) DO UPDATE SET created_at=excluded.created_at, prev_close=excluded.prev_close,
                       pred_open=excluded.pred_open, pred_gap=excluded.pred_gap, p_cc_up=excluded.p_cc_up,
                       exp_range=excluded.exp_range, payload=excluded.payload""",
                  (fc["target_date"], fc["generated_at"], fc["prev_close"], fc["predicted_open"],
                   fc["gap"]["pct"], fc["direction"]["p_up"], fc["range"]["pct"], json.dumps(fc)))


def resolve(nifty: pd.DataFrame) -> int:
    """Fill in actual OHLC for past forecast dates once the session is done."""
    n = 0
    with _conn() as c:
        rows = c.execute("SELECT target_date FROM forecasts WHERE actual_close IS NULL").fetchall()
        for (d,) in rows:
            ts = pd.Timestamp(d)
            if ts in nifty.index:
                r = nifty.loc[ts]
                c.execute("UPDATE forecasts SET actual_open=?, actual_high=?, actual_low=?, actual_close=? WHERE target_date=?",
                          (float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), d))
                n += 1
    return n


def track_record(limit: int = 60) -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM forecasts ORDER BY target_date DESC LIMIT ?", c, params=(limit,))
