"""
feature_config.py
=================
Single source of truth for every feature column name used by the ACMI++
pipeline.  BOTH training (02_feature_engineering.py) AND inference
(acmi.py → DataPipelineFallback) import from this file.

Rules
-----
- Add a column here first, then implement it in both training and inference.
- Never hardcode column names anywhere else.
- Column ORDER in TECH_FEATURE_COLS is the order preserved by the scaler.
"""

# ──────────────────────────────────────────────────────────────────────────────
# Technical + macro + sentiment features fed into the 60-step sequence
# ──────────────────────────────────────────────────────────────────────────────
TECH_FEATURE_COLS = [
    # Returns
    "ret_1d", "ret_5d", "ret_20d", "log_r1",
    # Normalised price & volume
    "c_norm", "v_norm", "hl_rng", "oc_rng",
    # EMA levels & EMA-ratio (price / EMA − 1)
    "ema5",  "ema10",  "ema20",  "ema50",
    "er5",   "er10",   "er20",   "er50",
    # MACD family
    "macd", "macd_sig", "macd_dif", "adx",
    # Oscillators  ← names match 02_feature_engineering.py exactly
    "rsi_14", "rsi_28", "stoch_k", "stoch_d",
    # Bollinger Bands
    "bb_hi", "bb_lo", "bb_wid", "bb_pct",
    # Volatility / volume
    "atr_14", "vol_20", "vol_60", "obv", "vol_ratio",
    # Distribution
    "skew_20", "kurt_20",
    # Macro (forward-filled; zero when unavailable)
    "mac_vix", "mac_usd_inr", "mac_sp500", "mac_gold",
    # Sentiment (zero when unavailable)
    "news_sentiment", "reddit_sentiment", "combined_sentiment",
]

N_TECH_FEATURES = len(TECH_FEATURE_COLS)   # 42

# ──────────────────────────────────────────────────────────────────────────────
# GIFT NIFTY overnight features fed into OvernightEncoder  (NOT sequenced)
# ──────────────────────────────────────────────────────────────────────────────
GIFT_FEATURE_COLS = [
    "gap_abs",           # GIFT_last_pre_open − NIFTY_prev_close  [index points]
    "gap_pct",           # gap_abs / prev_close                   [fraction]
    "overnight_vol",     # annualised std of overnight log-returns
    "gift_trend_slope",  # linear slope of last N intraday candles
    "gift_momentum_5d",  # 5-day % change in GIFT closing level
    "gap_z_score",       # rolling 20-day z-score of gap_pct
    "data_quality",      # int: 1=intraday  0=daily fallback  -1=no data
]

N_GIFT_FEATURES = len(GIFT_FEATURE_COLS)   # 7

# ──────────────────────────────────────────────────────────────────────────────
# Model hyper-parameters (shared between training and inference)
# ──────────────────────────────────────────────────────────────────────────────
MODEL_CFG = {
    "SEQ_LEN"        : 60,
    "D_MODEL"        : 128,
    "N_HEADS"        : 4,
    "TCN_LAYERS"     : 6,
    "N_REGIMES"      : 5,
    "HORIZONS"       : [1, 5, 20, 60],
    "QUANTILES"      : [0.1, 0.25, 0.5, 0.75, 0.9],
    "N_GIFT_FEATURES": N_GIFT_FEATURES,
}

# Macro tickers used for feature engineering
MACRO_TICKERS = {
    "mac_vix"    : "^VIX",
    "mac_usd_inr": "INR=X",
    "mac_sp500"  : "^GSPC",
    "mac_gold"   : "GLD",
}

# Target column produced by the training pipeline
TARGET_COL = "target_gap_pct"   # (open_D − close_{D-1}) / close_{D-1}
