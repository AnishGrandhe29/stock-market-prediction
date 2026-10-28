"""Central configuration. All paths are relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACT_DIR = ROOT / "models"
DB_PATH = DATA_DIR / "nifty_forecast.db"

START_DATE = "2008-01-01"

# name -> Yahoo Finance ticker
TICKERS = {
    "nifty": "^NSEI",
    "banknifty": "^NSEBANK",
    "indiavix": "^INDIAVIX",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "gold": "GC=F",
    "spx": "^GSPC",
    "ndx": "^IXIC",
    "vix_us": "^VIX",
    "dxy": "DX-Y.NYB",
    "us10y": "^TNX",
    "nikkei": "^N225",
    "hsi": "^HSI",
    "es": "ES=F",
}

# Cost model for the backtest (round trip, as fraction of notional)
TRADE_COST = 0.0004  # 4 bps: brokerage + slippage on index futures
# A trade is only taken when the calibrated probability clears this bar
MIN_EDGE_PROB = 0.56

# Walk-forward evaluation
WF_MIN_TRAIN_DAYS = 1250   # ~5 years before first test
WF_STEP_DAYS = 63          # refit quarterly
