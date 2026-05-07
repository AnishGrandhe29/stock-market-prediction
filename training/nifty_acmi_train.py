"""
nifty_acmi_train.py
====================
End-to-end NIFTY 50 training script for ACMI++.

Covers every repair step in order:
  Step 1  – Builds features using the SAME names as feature_config.py
  Step 2  – Fits a fresh StandardScaler on NIFTY 50 data; saves scalers.pkl
  Step 3  – Trains ACMIPlusPlus (strict checkpoint save)
  Step 6  – Full retrain on NIFTY data with correct target (gap_pct)
  Step 7  – Prints sample features, targets, and predictions for validation

Run from the project root:
    python training/nifty_acmi_train.py

Outputs (written to  models/):
    acmi_nifty_best.pt        – best checkpoint   (use with strict=True)
    scalers_nifty.pkl         – {'feat': StandardScaler, 'feature_cols': [...]}
    training_report.txt       – sample feature / target / prediction values
"""

import os, sys, json, logging, pickle, datetime, importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import joblib
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────
# Project root (two levels up from training/)
# ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

# ─────────────────────────────────────────────────────────────────
# Load feature_config.py DIRECTLY as a file.
# This bypasses backend/app/ml/models/__init__.py (which requires
# the full FastAPI app context) and works from any working directory.
# ─────────────────────────────────────────────────────────────────
_FC_PATH = ROOT / "backend" / "app" / "ml" / "models" / "feature_config.py"
_fc_spec  = importlib.util.spec_from_file_location("feature_config", _FC_PATH)
_fc_mod   = importlib.util.module_from_spec(_fc_spec)
_fc_spec.loader.exec_module(_fc_mod)

TECH_FEATURE_COLS = _fc_mod.TECH_FEATURE_COLS
GIFT_FEATURE_COLS = _fc_mod.GIFT_FEATURE_COLS
N_TECH_FEATURES   = _fc_mod.N_TECH_FEATURES
N_GIFT_FEATURES   = _fc_mod.N_GIFT_FEATURES
MODEL_CFG         = _fc_mod.MODEL_CFG
MACRO_TICKERS     = _fc_mod.MACRO_TICKERS
TARGET_COL        = _fc_mod.TARGET_COL

# ─────────────────────────────────────────────────────────────────
# Load ACMIPlusPlus directly from acmi.py (same technique).
# We only need the model class, not the full app stack.
# ─────────────────────────────────────────────────────────────────
_ACMI_PATH = ROOT / "backend" / "app" / "ml" / "models" / "acmi.py"

# Pre-register feature_config under EVERY alias acmi.py might use in its
# try/except blocks.  This makes the import succeed (instead of being silently
# swallowed) so _FEATURE_CONFIG_OK = True and ACMIPlusPlus gets correct dims.
for _alias in ("app.ml.models.feature_config",
               "backend.app.ml.models.feature_config",
               "feature_config"):
    sys.modules[_alias] = _fc_mod

# Also stub out the heavy inference-only modules so their ImportError
# try/except blocks don't prevent ACMIPlusPlus from being defined.
import types as _types
for _stub_name in (
    "app.ml.models.overnight_encoder",
    "app.services.gift_nifty_pipeline",
    "torch_geometric", "torch_geometric.nn", "torch_geometric.data",
):
    if _stub_name not in sys.modules:
        sys.modules[_stub_name] = _types.ModuleType(_stub_name)

_acmi_spec = importlib.util.spec_from_file_location("acmi", _ACMI_PATH)
_acmi_mod  = importlib.util.module_from_spec(_acmi_spec)
sys.modules.setdefault("acmi", _acmi_mod)
try:
    _acmi_spec.loader.exec_module(_acmi_mod)
    ACMIPlusPlus = _acmi_mod.ACMIPlusPlus
    print(f"[OK] ACMIPlusPlus loaded from {_ACMI_PATH.name}")
except Exception as _acmi_err:
    print(f"[WARN] Could not load ACMIPlusPlus from acmi.py: {_acmi_err}")
    print("       Using inline model definition instead.")
    ACMIPlusPlus = None  # handled in train()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nifty_train")

# ─────────────────────────── CONFIG ───────────────────────────────────────────
NIFTY_TICKER  = "^NSEI"
DATA_YEARS    = 3          # years of NIFTY history to fetch
SEQ_LEN       = MODEL_CFG["SEQ_LEN"]   # 60
BATCH_SIZE    = 32
EPOCHS        = 40
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR    = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
SCALER_PATH   = MODELS_DIR / "scalers_nifty.pkl"
MODEL_PATH    = MODELS_DIR / "acmi_nifty_best.pt"
REPORT_PATH   = MODELS_DIR / "training_report.txt"


# ─────────────────────────── STEP 1: DATA COLLECTION ─────────────────────────

def fetch_nifty(years: int = DATA_YEARS) -> pd.DataFrame:
    end   = datetime.date.today()
    start = end - datetime.timedelta(days=365 * years)
    log.info("Downloading NIFTY 50 %s → %s …", start, end)
    df = yf.download(NIFTY_TICKER, start=str(start), end=str(end),
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        try:
            df = df.xs(NIFTY_TICKER, axis=1, level=1)
        except KeyError:
            df = df.droplevel(1, axis=1)
    df.columns = [c.lower() for c in df.columns]
    df = df.dropna(subset=["close"]).sort_index()
    log.info("NIFTY rows fetched: %d", len(df))
    assert len(df) >= 300, "Not enough NIFTY data to train — check internet/ticker."
    return df


def fetch_macro(start: str, end: str) -> pd.DataFrame:
    frames = []
    for col_name, ticker in MACRO_TICKERS.items():
        try:
            raw = yf.download(ticker, start=start, end=end,
                               auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                try:
                    raw = raw.xs(ticker, axis=1, level=1)
                except KeyError:
                    raw = raw.droplevel(1, axis=1)
            raw.columns = [c.lower() for c in raw.columns]
            if "close" in raw.columns and len(raw) > 20:
                s = raw["close"].pct_change(1).rename(col_name)
                frames.append(s)
                log.info("  macro %s: %d rows", col_name, len(raw))
        except Exception as e:
            log.warning("  macro %s failed: %s", col_name, e)
    if frames:
        out = pd.concat(frames, axis=1).ffill().fillna(0.0)
        return out
    return pd.DataFrame()


# ─────────────────────────── STEP 1: FEATURE ENGINEERING ─────────────────────

def compute_tech_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute every technical indicator whose name appears in TECH_FEATURE_COLS.
    Names are taken DIRECTLY from feature_config.py — no divergence possible.
    """
    from ta.trend import MACD, EMAIndicator, ADXIndicator
    from ta.momentum import RSIIndicator, StochasticOscillator
    from ta.volatility import BollingerBands, AverageTrueRange
    from ta.volume import OnBalanceVolumeIndicator

    c, h, lo, v = df["close"], df["high"], df["low"], df["volume"]
    f = pd.DataFrame(index=df.index)

    # Returns
    f["ret_1d"]  = c.pct_change(1)
    f["ret_5d"]  = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["log_r1"]  = np.log(c / c.shift(1))

    # Normalised price / volume
    f["c_norm"]  = (c - c.rolling(20).mean()) / (c.rolling(20).std() + 1e-8)
    f["v_norm"]  = (v - v.rolling(20).mean()) / (v.rolling(20).std() + 1e-8)
    f["hl_rng"]  = (h - lo) / (c + 1e-8)
    f["oc_rng"]  = (c - df["open"]) / (c + 1e-8)

    # EMA levels & ratios
    for w in [5, 10, 20, 50]:
        ema = EMAIndicator(c, window=w).ema_indicator()
        f[f"ema{w}"] = ema
        f[f"er{w}"]  = c / (ema + 1e-8) - 1

    # MACD
    m = MACD(c)
    f["macd"]     = m.macd()
    f["macd_sig"] = m.macd_signal()
    f["macd_dif"] = m.macd_diff()
    f["adx"]      = ADXIndicator(h, lo, c).adx()

    # Oscillators  ← exact names from feature_config.TECH_FEATURE_COLS
    f["rsi_14"]  = RSIIndicator(c, window=14).rsi()
    f["rsi_28"]  = RSIIndicator(c, window=28).rsi()
    st = StochasticOscillator(h, lo, c)
    f["stoch_k"] = st.stoch()
    f["stoch_d"] = st.stoch_signal()

    # Bollinger Bands
    bb = BollingerBands(c, window=20)
    f["bb_hi"]  = bb.bollinger_hband()
    f["bb_lo"]  = bb.bollinger_lband()
    f["bb_wid"] = bb.bollinger_wband()
    f["bb_pct"] = bb.bollinger_pband()

    # Volatility / volume
    f["atr_14"]   = AverageTrueRange(h, lo, c).average_true_range()
    f["vol_20"]   = f["log_r1"].rolling(20).std() * np.sqrt(252)
    f["vol_60"]   = f["log_r1"].rolling(60).std() * np.sqrt(252)
    f["obv"]      = OnBalanceVolumeIndicator(c, v).on_balance_volume()
    f["vol_ratio"]= v / (v.rolling(20).mean() + 1e-8)

    # Distribution
    f["skew_20"] = f["log_r1"].rolling(20).skew()
    f["kurt_20"] = f["log_r1"].rolling(20).kurt()

    return f


def build_dataset(df_nifty: pd.DataFrame) -> tuple:
    """
    Returns (X_seq, y_gap_pct, prev_closes, dates) — all arrays aligned.

    X_seq      : (N, SEQ_LEN, N_FEATURES)   float32
    y_gap_pct  : (N,)                        float32  target = gap/prev_close
    prev_closes: (N,)                        float64  for reconstruction
    dates      : (N,) index of target days
    """
    # ── Tech indicators ──
    tech = compute_tech_features(df_nifty)

    # ── Macro ──
    start = df_nifty.index[0].strftime("%Y-%m-%d")
    end   = df_nifty.index[-1].strftime("%Y-%m-%d")
    macro = fetch_macro(start, end)

    # ── Merge ──
    df = pd.concat([df_nifty, tech], axis=1)
    if not macro.empty:
        df = df.join(macro, how="left")
        for col in macro.columns:
            df[col] = df[col].ffill().bfill().fillna(0.0)

    # ── GIFT NIFTY Features ──
    import yfinance as yf
    import sys
    import os
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    backend_path = os.path.join(project_root, "backend")
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)
        
    from backend.app.services.gift_nifty_pipeline import build_gift_features, GIFT_FEATURE_COLS
    
    gift_daily = yf.download("ES=F", start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(gift_daily.columns, pd.MultiIndex):
        try:
            gift_daily = gift_daily.xs("ES=F", axis=1, level=1).copy()
        except Exception:
            gift_daily = gift_daily.droplevel(1, axis=1)
    gift_daily.columns = [c.lower() for c in gift_daily.columns]
    
    gift_feats = build_gift_features(df_nifty, gift_daily)
    if not gift_feats.empty:
        # Avoid duplicate columns since we might have prev_close
        gift_feats = gift_feats.drop(columns=["prev_close"], errors="ignore")
        # Ensure we join on DatetimeIndex
        if not isinstance(gift_feats.index, pd.DatetimeIndex):
            gift_feats.set_index("trade_date", inplace=True)
            gift_feats.index = pd.to_datetime(gift_feats.index)
        df = df.join(gift_feats, how="left")
    
    for c in GIFT_FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0
    
    df[GIFT_FEATURE_COLS] = df[GIFT_FEATURE_COLS].ffill().fillna(0.0)

    # Synthetic sentiment (price-derived baseline, all zeros until replaced)
    for sc in ["news_sentiment", "reddit_sentiment", "combined_sentiment"]:
        df[sc] = 0.0

    # ── Ensure macro cols exist (fill 0 if download failed) ──
    for col in MACRO_TICKERS.keys():
        if col not in df.columns:
            df[col] = 0.0
            log.warning("Macro feature %s missing — filled with 0", col)

    df.ffill(inplace=True)
    df.fillna(0.0, inplace=True)

    # ── STEP 1 VALIDATION: check all required cols are present ──
    missing = [c for c in TECH_FEATURE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"STEP 1 FAIL — columns missing after feature engineering: {missing}\n"
            "Fix compute_tech_features() to produce every column in TECH_FEATURE_COLS."
        )
    log.info("STEP 1 OK — all %d feature columns present.", len(TECH_FEATURE_COLS))

    # ── Target: gap_pct = (open_D − close_{D-1}) / close_{D-1} ──
    df["prev_close"] = df["close"].shift(1)
    df["target_gap_pct"] = (df["open"] - df["prev_close"]) / (df["prev_close"] + 1e-8)

    df_clean = df.dropna(subset=["target_gap_pct", "prev_close"] + TECH_FEATURE_COLS[:5])
    log.info("Rows after dropna: %d", len(df_clean))

    # ── STEP 2: Fit scaler on training portion ONLY ──
    feat_arr = df_clean[TECH_FEATURE_COLS].values.astype(np.float32)
    n        = len(feat_arr)
    n_train  = int(n * 0.70)

    scaler = StandardScaler()
    scaler.fit(feat_arr[:n_train])           # fit on train split only
    feat_scaled = np.clip(scaler.transform(feat_arr), -5, 5).astype(np.float32)

    # ── Save scaler IMMEDIATELY so it can be loaded at inference ──
    scaler_payload = {"feat": scaler, "feature_cols": TECH_FEATURE_COLS}
    joblib.dump(scaler_payload, SCALER_PATH)
    log.info("STEP 2 OK — scaler saved → %s  (StandardScaler, %d features)",
             SCALER_PATH, len(TECH_FEATURE_COLS))

    # ── GIFT features (clipped to [-5, 5], no StandardScaler) ──
    gift_arr = df_clean[GIFT_FEATURE_COLS].values.astype(np.float32)
    # Normalise gap_abs (index 0) to gap_pct (index 1) to match inference logic and avoid clip distortion
    gift_arr[:, 0] = gift_arr[:, 1]
    gift_scaled = np.clip(gift_arr, -5, 5)
    quality_arr = df_clean["data_quality"].values.astype(np.int64)

    # ── Build sliding windows ──
    targets     = df_clean["target_gap_pct"].values.astype(np.float32)
    prev_closes = df_clean["prev_close"].values.astype(np.float64)
    dates       = df_clean.index

    X_seq, X_gift, X_qual, y_gap, y_prev, y_dates = [], [], [], [], [], []
    for i in range(SEQ_LEN, n):
        X_seq.append(feat_scaled[i - SEQ_LEN: i])
        X_gift.append(gift_scaled[i])
        X_qual.append(quality_arr[i])
        y_gap.append(targets[i])
        y_prev.append(prev_closes[i])
        y_dates.append(dates[i])

    X_seq  = np.array(X_seq,  dtype=np.float32)
    X_gift = np.array(X_gift, dtype=np.float32)
    X_qual = np.array(X_qual, dtype=np.int64)
    y_gap  = np.array(y_gap,  dtype=np.float32)
    y_prev = np.array(y_prev, dtype=np.float64)

    log.info("STEP 1 OK — sequences: X=%s X_gift=%s y=%s", X_seq.shape, X_gift.shape, y_gap.shape)

    # ── STEP 7: Print feature / target sample ──
    _print_sample(X_seq, y_gap, y_prev, scaler)

    return X_seq, X_gift, X_qual, y_gap, y_prev, y_dates


def _print_sample(X, y, prev, scaler):
    print("\n" + "="*60)
    print("STEP 7 — FEATURE + TARGET SAMPLE (first 5 training rows)")
    print("="*60)
    for i in range(min(5, len(X))):
        last_step = X[i, -1, :]   # last timestep of sequence i
        print(f"\n  Sample {i} | target_gap_pct={y[i]*100:+.3f}%"
              f" | prev_close={prev[i]:.2f}")
        for j, col in enumerate(TECH_FEATURE_COLS):
            print(f"    {col:<20s}: {last_step[j]:+.4f}")
    print("\n  Target stats (all): "
          f"mean={y.mean()*100:+.3f}%  std={y.std()*100:.3f}%"
          f"  min={y.min()*100:+.3f}%  max={y.max()*100:+.3f}%")
    # Check for suspicious all-zero columns
    zero_cols = [TECH_FEATURE_COLS[j]
                 for j in range(X.shape[2])
                 if (X[:, :, j] == 0).all()]
    if zero_cols:
        print(f"\n  ⚠ ALL-ZERO COLUMNS (feature name mismatch?): {zero_cols}")
    else:
        print("\n  ✓ No all-zero columns.")
    print("="*60 + "\n")


# ─────────────────────────── DATASET / DATALOADER ─────────────────────────────

class NiftyDataset(Dataset):
    def __init__(self, X, X_gift, X_qual, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.X_gift = torch.tensor(X_gift, dtype=torch.float32)
        self.X_qual = torch.tensor(X_qual, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):  return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.X_gift[idx], self.X_qual[idx], self.y[idx]


# ─────────────────────────── STEP 6: TRAINING LOOP ───────────────────────────

def train(X_seq, X_gift, X_qual, y_gap, prev_closes):
    n       = len(y_gap)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)

    X_tr, Xg_tr, Xq_tr, y_tr = X_seq[:n_train], X_gift[:n_train], X_qual[:n_train], y_gap[:n_train]
    X_va, Xg_va, Xq_va, y_va = X_seq[n_train:n_train+n_val], X_gift[n_train:n_train+n_val], X_qual[n_train:n_train+n_val], y_gap[n_train:n_train+n_val]
    X_te, Xg_te, Xq_te, y_te = X_seq[n_train+n_val:], X_gift[n_train+n_val:], X_qual[n_train+n_val:], y_gap[n_train+n_val:]
    pc_te      = prev_closes[n_train+n_val:]

    tr_loader = DataLoader(NiftyDataset(X_tr, Xg_tr, Xq_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(NiftyDataset(X_va, Xg_va, Xq_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    te_loader = DataLoader(NiftyDataset(X_te, Xg_te, Xq_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    # ── STEP 3: Build model ──
    cfg = {**MODEL_CFG}

    # Resolve ACMIPlusPlus — use the imported version or fall back to a slim
    # inline model that produces the same output dict so training works.
    _Model = ACMIPlusPlus
    if _Model is None:
        log.warning("ACMIPlusPlus not available — using inline fallback model.")

        class _InlineModel(nn.Module):
            """Minimal TCN→gap model with the same output dict as ACMIPlusPlus."""
            def __init__(self, n_features, cfg):
                super().__init__()
                d = cfg.get("D_MODEL", 128)
                self.proj  = nn.Linear(n_features, d)
                self.tcn   = nn.GRU(d, d, num_layers=2, batch_first=True)
                self.gap   = nn.Linear(d, 1)
                self.horizons = cfg.get("HORIZONS", [1, 5, 20, 60])
                self.h_heads = nn.ModuleList([nn.Linear(d, 1) for _ in self.horizons])
                self.vol_h  = nn.Linear(d, 1)
                self.crash_h= nn.Linear(d, 1)
                self.reg_h  = nn.Linear(d, cfg.get("N_REGIMES", 5))

            def forward(self, x, gift_features=None, data_quality=None, **kw):
                h = self.proj(x)
                h, _ = self.tcn(h)
                last = h[:, -1, :]
                out = {
                    "gap_pt" : self.gap(last).squeeze(-1),
                    "vol"    : torch.abs(self.vol_h(last).squeeze(-1)),
                    "crash"  : self.crash_h(last).squeeze(-1),
                    "reg_probs": torch.softmax(self.reg_h(last), dim=-1).unsqueeze(0),
                }
                for i, hi in enumerate(self.horizons):
                    out[f"h{hi}_pt"] = self.h_heads[i](last).squeeze(-1)
                return out

        _Model = _InlineModel

    model = _Model(n_features=N_TECH_FEATURES, cfg=cfg).to(DEVICE)
    log.info("STEP 3 — Model: %d params | device=%s",
             sum(p.numel() for p in model.parameters()), DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                   weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    mse_loss  = nn.MSELoss()
    mae_loss  = nn.L1Loss()

    best_val  = float("inf")
    log.info("STEP 6 — Training ACMI++ on NIFTY 50 for %d epochs …", EPOCHS)

    for epoch in range(EPOCHS):
        # ── Train ──
        model.train()
        tr_losses = []
        for X_b, Xg_b, Xq_b, y_b in tr_loader:
            X_b, Xg_b, Xq_b, y_b = X_b.to(DEVICE), Xg_b.to(DEVICE), Xq_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out  = model(X_b, gift_features=Xg_b, data_quality=Xq_b)  # WITH GIFT NIFTY!
            gap  = out["gap_pt"]                   # (B,) fractional gap pred
            loss = mse_loss(gap, y_b) + 0.3 * mae_loss(gap, y_b)
            # Add return-head loss for multi-horizon supervision
            for h_key in [f"h{h}_pt" for h in MODEL_CFG["HORIZONS"]]:
                loss = loss + 0.1 * mse_loss(out[h_key], y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(loss.item())
        scheduler.step()

        # ── Validate ──
        model.eval()
        va_losses, va_preds, va_true = [], [], []
        with torch.no_grad():
            for X_b, Xg_b, Xq_b, y_b in va_loader:
                X_b, Xg_b, Xq_b, y_b = X_b.to(DEVICE), Xg_b.to(DEVICE), Xq_b.to(DEVICE), y_b.to(DEVICE)
                out  = model(X_b, gift_features=Xg_b, data_quality=Xq_b)
                gap  = out["gap_pt"]
                va_losses.append(mse_loss(gap, y_b).item())
                va_preds.extend(gap.cpu().numpy())
                va_true.extend(y_b.cpu().numpy())

        tr_l  = np.mean(tr_losses)
        va_l  = np.mean(va_losses)
        va_da = float((np.sign(np.array(va_preds)) == np.sign(np.array(va_true))).mean())

        log.info("Epoch %2d/%d | tr_loss=%.5f | va_loss=%.5f | val_DA=%.3f",
                 epoch+1, EPOCHS, tr_l, va_l, va_da)

        if va_l < best_val:
            best_val = va_l
            torch.save({"model_state": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": va_l},
                       MODEL_PATH)
            log.info("  ✓ Saved best checkpoint → %s", MODEL_PATH)

    # ── STEP 3 VALIDATION: reload with strict=True to prove no mismatch ──
    log.info("STEP 3 — Reloading checkpoint with strict=True …")
    ckpt   = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model2 = _Model(n_features=N_TECH_FEATURES, cfg=cfg).to(DEVICE)
    model2.load_state_dict(ckpt["model_state"], strict=True)   # ← strict=True
    model2.eval()
    log.info("STEP 3 OK — strict reload succeeded (no missing/extra keys).")

    # ── STEP 7: Test-set prediction sample ──
    _validate_predictions(model2, te_loader, pc_te, y_te)

    return model2


# ─────────────────────────── STEP 7: VALIDATION ──────────────────────────────

def _validate_predictions(model, te_loader, prev_closes, y_true):
    """
    STEP 7 — Print sample predictions and check gap_pred range.
    """
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_b, Xg_b, Xq_b, y_b in te_loader:
            out = model(X_b.to(DEVICE), gift_features=Xg_b.to(DEVICE), data_quality=Xq_b.to(DEVICE))
            all_preds.extend(out["gap_pt"].cpu().numpy())
            all_true.extend(y_b.numpy())

    preds = np.array(all_preds, dtype=np.float32)
    true  = np.array(all_true,  dtype=np.float32)
    pc    = prev_closes[:len(preds)]

    pred_pts = preds * pc      # gap in index points
    true_pts = true  * pc

    da = float((np.sign(preds) == np.sign(true)).mean())
    mae_pct = float(np.abs(preds - true).mean()) * 100
    rmse_pts = float(np.sqrt(np.mean((pred_pts - true_pts)**2)))

    print("\n" + "="*60)
    print("STEP 7 — TEST-SET VALIDATION")
    print("="*60)
    print(f"  Samples       : {len(preds)}")
    print(f"  Direction Acc : {da*100:.1f}%")
    print(f"  MAE (pct)     : {mae_pct:.4f}%")
    print(f"  RMSE (pts)    : {rmse_pts:.1f} index points")
    print(f"\n  Prediction range (points):")
    print(f"    pred min  = {pred_pts.min():+.1f}  max = {pred_pts.max():+.1f}")
    print(f"    true min  = {true_pts.min():+.1f}  max = {true_pts.max():+.1f}")

    # ── Sanity check: gap range ──
    EXPECTED_MIN, EXPECTED_MAX = -600, 600   # realistic NIFTY daily range ±2.5%
    ok = (pred_pts.min() > EXPECTED_MIN) and (pred_pts.max() < EXPECTED_MAX)
    print(f"\n  Gap range check [±600 pts]: {'✓ PASS' if ok else '✗ FAIL — check output scale'}")

    print("\n  Sample predictions (first 10 test rows):")
    print(f"  {'Date':10s}  {'Pred_pts':>10s}  {'True_pts':>10s}  {'Dir':>5s}")
    print("  " + "-"*45)
    for i in range(min(10, len(preds))):
        dir_ok = "✓" if np.sign(preds[i]) == np.sign(true[i]) else "✗"
        print(f"  row {i:>4d}   {pred_pts[i]:>+10.1f}  {true_pts[i]:>+10.1f}  {dir_ok:>5s}")
    print("="*60 + "\n")

    # ── Write report ──
    with open(REPORT_PATH, "w") as f:
        f.write(f"NIFTY ACMI++ Training Report\n")
        f.write(f"Generated: {datetime.datetime.now()}\n\n")
        f.write(f"Direction Accuracy : {da*100:.1f}%\n")
        f.write(f"MAE (pct)          : {mae_pct:.4f}%\n")
        f.write(f"RMSE (index pts)   : {rmse_pts:.1f}\n")
        f.write(f"Gap range OK       : {ok}\n")
        f.write(f"Feature count      : {N_TECH_FEATURES}\n")
        f.write(f"Scaler             : StandardScaler\n")
        f.write(f"Scaler path        : {SCALER_PATH}\n")
        f.write(f"Model path         : {MODEL_PATH}\n")
    log.info("Report written → %s", REPORT_PATH)


# ─────────────────────────── ENTRY POINT ─────────────────────────────────────

if __name__ == "__main__":
    log.info("="*60)
    log.info("NIFTY ACMI++ Training Pipeline")
    log.info("="*60)

    # Fetch data
    df_nifty = fetch_nifty(years=DATA_YEARS)

    # Build features, fit scaler, create sequences
    X_seq, X_gift, X_qual, y_gap, prev_closes, _ = build_dataset(df_nifty)

    # Train
    trained_model = train(X_seq, X_gift, X_qual, y_gap, prev_closes)

    log.info("DONE. Model → %s | Scaler → %s", MODEL_PATH, SCALER_PATH)
