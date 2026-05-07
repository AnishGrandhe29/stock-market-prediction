"""Chapter 3 - Implementation"""

def build_chapter3(doc):
    from gen_report import add_heading, add_paragraph, add_page_break, body, add_table
    add_heading(doc, "CHAPTER 3", 1)
    add_heading(doc, "IMPLEMENTATION", 1)

    add_heading(doc, "3.1 Introduction", 2)
    body(doc, "This chapter describes the complete implementation of the NIFTY 50 Prediction System — a full-stack, production-quality web application built around the ACMI++ (Adaptive Cross-Modal Integration Plus Plus) multimodal deep learning model. The system integrates data engineering, deep learning, a REST API backend, and an interactive frontend dashboard into a single deployable application.")
    body(doc, "The implementation follows a seven-stage pipeline: Data Collection → Feature Engineering → Model Training → Model Export → Backend API → Database Persistence → Frontend Dashboard. Each stage is described in detail below, grounded in the actual source code of the project.")

    add_heading(doc, "3.2 Tools and Platforms", 2)
    body(doc, "The system is implemented entirely using open-source tools and freely available APIs. The backend uses Python 3.10+ with PyTorch 2.0+ as the deep learning framework, FastAPI 0.100+ as the REST API framework, SQLAlchemy 2.0+ with async support for database operations, and APScheduler for background task scheduling. Data is fetched via the yfinance library (Yahoo Finance API) and feedparser (Google News RSS).")
    body(doc, "The frontend is built with Next.js 14 (App Router), TypeScript, Zustand for state management, TanStack Query v5 for server state and caching, Recharts and Lightweight-Charts for data visualization, and Lucide React for icons. The entire UI implements a dark-mode institutional design.")

    add_heading(doc, "3.3 Proposed Methodology", 2)
    add_heading(doc, "3.3.1 System Architecture", 3)
    body(doc, "The system follows a three-tier architecture. Tier 1 (Presentation Layer) is a Next.js 14 application at http://localhost:3000, communicating with the backend via REST API and WebSocket. Tier 2 (Application Logic Layer) is a FastAPI application at http://localhost:8000, exposing versioned REST endpoints under /api/v1/ and a WebSocket endpoint. Tier 3 (Data and Model Layer) consists of the SQLite/PostgreSQL database, trained ACMI++ PyTorch model checkpoint (.pt file), and real-time data feeds.")
    body(doc, "Data Flow: User request → Next.js frontend → REST API call → FastAPI backend → JWT middleware → Route handler → ML Service (ml_service.py) → ACMIPredictor.predict() → yfinance download + GIFT pipeline → Feature scaling + sequence construction → ACMI++ forward pass → Prediction dict → JSON response → Frontend state update → UI re-render.")

    add_heading(doc, "3.3.2 Data Collection Module", 3)
    body(doc, "The data collection module (training/01_data_collection.py) fetches all raw data from external sources. NIFTY 50 OHLCV data is fetched via yfinance with ticker ^NSEI for 3 years (approximately 750 trading days). GIFT NIFTY proxy ETFs are tried in priority order: NIFTYBEES.NS, JUNIORBEES.NS, SETFNIF50.NS — the first returning more than 50 valid rows is used.")
    body(doc, "Anti-Lookahead Gap Construction: For each NIFTY trading date D, the gap_abs = gift_close(D-1) − nifty_close(D-1), ensuring no future data leakage. The gap_z_score is computed as the rolling 20-day z-score of gap_pct. The data_quality flag distinguishes intraday (1), daily fallback (0), and no-data (-1) scenarios.")
    body(doc, "Macro features: VIX (^VIX), USD/INR (INR=X), S&P 500 (^GSPC), and Gold ETF (GLD) daily log-returns are forward-filled to align with NIFTY trading days. Sentiment: Google News RSS is queried with 'nifty 50 indian stock market' via feedparser, and synthetic sentiment scores are derived from price returns using tanh(returns × 50).")

    add_heading(doc, "3.3.3 Feature Engineering Pipeline", 3)
    body(doc, "The feature engineering module (training/02_feature_engineering.py) computes 42 features across five categories:")
    add_table(doc,
        ["Category", "Features", "Description"],
        [
            ["Returns", "ret_1d, ret_5d, ret_20d, log_r1", "1-, 5-, 20-day percentage returns; log-return"],
            ["Price/Vol Norm.", "c_norm, v_norm, hl_rng, oc_rng", "Rolling z-score of price and volume, H-L and O-C ranges"],
            ["EMA Ratios", "ema5/10/20/50, er5/10/20/50", "EMA levels and price/EMA ratio (trend strength)"],
            ["MACD", "macd, macd_sig, macd_dif, adx", "MACD line, signal line, histogram, ADX"],
            ["Oscillators", "rsi_14, rsi_28, stoch_k, stoch_d", "RSI at two windows, Stochastic K and D"],
            ["Bollinger Bands", "bb_hi, bb_lo, bb_wid, bb_pct", "Upper/lower band, width, %B position"],
            ["Volatility/Volume", "atr_14, vol_20, vol_60, obv, vol_ratio", "ATR, rolling volatility, On-Balance Volume"],
            ["Distribution", "skew_20, kurt_20", "Rolling skewness and kurtosis of returns"],
            ["Macro", "mac_vix, mac_usd_inr, mac_sp500, mac_gold", "Global macro daily log-returns"],
            ["Sentiment", "news_sentiment, reddit_sentiment, combined_sentiment", "Synthetic and NLP-derived sentiment scores"],
        ],
        [1.3, 2.0, 2.5]
    )
    body(doc, "")
    body(doc, "The target variable is the opening gap: target_gap = NIFTY_open(D) − NIFTY_close(D-1). This is strictly causal and directly actionable. StandardScaler is fitted on training data only, with values clipped to ±5. Sequences are constructed with a 60-day sliding window.")

    add_heading(doc, "3.3.4 ACMI++ Model Architecture", 3)
    body(doc, "The ACMI++ (Adaptive Cross-Modal Integration Plus Plus) model is implemented in backend/app/ml/models/acmi.py. It fuses four distinct modalities through a CrossModalFusion module with multi-head attention conditioned on market regime detection.")
    body(doc, "Modality 1 – Temporal: A 6-layer TCNEncoder uses dilated causal convolutions (dilations 1, 2, 4, 8, 16, 32) providing a receptive field of 253 > 60 time steps. A 2-layer Transformer Encoder with 4 attention heads and learned positional embeddings follows. The temporal representation is obtained via global average pooling.")
    body(doc, "Modality 2 – Technical: A 2-layer MLP with GELU and LayerNorm encodes the last time step's raw feature vector (current-day technical snapshot).")
    body(doc, "Modality 3 – Graph: When PyTorch Geometric is available, a 2-layer GATv2 operates on a stock relationship graph. Otherwise, a learned ticker embedding table (nn.Embedding(50, D)) encodes stock identity.")
    body(doc, "Modality 4 – Overnight: A dedicated OvernightEncoder takes 7 GIFT NIFTY features as input (gap_abs, gap_pct, overnight_vol, gift_trend_slope, gift_momentum_5d, gap_z_score, data_quality). It applies feature-importance weighting via a learnable softmax vector, a two-layer MLP, and a quality-aware gate scaling output proportionally to data_quality.")
    body(doc, "CrossModalFusion: The four modality vectors are stacked into tokens (B, 4, D). Regime-conditioned bias is added via a learned projection of the 5-class regime probabilities. Multi-head attention is applied across modalities. The fused vector (B, D) is augmented with a residual connection to the temporal modality.")

    add_heading(doc, "3.3.5 Output Heads", 3)
    add_table(doc,
        ["Output Head", "Output Shape", "Description"],
        [
            ["ReturnHead × 4", "(B,) + (B, 5)", "Point + quantile predictions per horizon (1d, 5d, 20d, 60d)"],
            ["GapHead", "(B,) + (B, 5)", "Opening gap point estimate + 5 quantiles"],
            ["VolHead", "(B,)", "Volatility forecast (Softplus activation)"],
            ["CrashHead", "(B,)", "Crash probability (Sigmoid activation)"],
            ["RegimeEngine", "(B, 5)", "5-class market regime probabilities (Softmax)"],
        ],
        [1.5, 1.5, 3.2]
    )

    add_heading(doc, "3.4 Algorithm / Mathematical Modelling", 2)
    add_heading(doc, "3.4.1 Dilated Causal Convolution", 3)
    body(doc, "A standard convolution at time t uses inputs around t (non-causal). A causal convolution restricts to inputs at time ≤ t only. A dilated causal convolution with dilation d uses inputs [t, t-d, t-2d, ..., t-(k-1)d]. With 6 layers and dilations [1,2,4,8,16,32] and kernel size k=3, the receptive field is: RF = 1 + 2 × (k-1) × Σ(dilations) = 1 + 2 × 2 × 63 = 253 time steps, covering the entire 60-step input.")

    add_heading(doc, "3.4.2 Multi-Head Self-Attention", 3)
    body(doc, "For query Q, key K, value V matrices of shape (B, T, d): Attention(Q,K,V) = softmax(QKᵀ / √d_k) × V. Multi-head attention computes attention independently per head then concatenates: MultiHead(Q,K,V) = concat(head₁,...,head_h) × W_O. In the CrossModalFusion, Q=K=V = the 4×D modality token matrix.")

    add_heading(doc, "3.4.3 Quality-Aware Gating in OvernightEncoder", 3)
    body(doc, "The OvernightEncoder maps data_quality ∈ {-1, 0, 1} to quality score q ∈ {0.0, 0.5, 1.0}. The gate scales the encoder output: h = h × q × sigmoid(quality_gate_weight). When data_quality = -1, the output is zeroed and replaced by a learned null token (overnight_null), ensuring the model degrades gracefully when no overnight data is available.")

    add_heading(doc, "3.4.4 Pinball (Quantile Regression) Loss", 3)
    body(doc, "For quantile level q ∈ (0,1), the pinball loss is: L_q(ŷ, y) = q × max(y−ŷ, 0) + (1−q) × max(ŷ−y, 0). Minimising this loss yields a model predicting the q-th quantile of y|x. Five quantiles [0.1, 0.25, 0.5, 0.75, 0.9] are trained jointly with a monotonic ordering constraint to prevent quantile crossing.")

    add_heading(doc, "3.4.5 SHAP Values", 3)
    body(doc, "For a model f and input x with feature set F, the SHAP value for feature i is: φ_i = Σ_{S⊆F\\{i}} [|S|!(|F|-|S|-1)!/|F|!] × [f(S∪{i}) − f(S)]. The system approximates SHAP values by ablation: importance[i] = |f(x) − f(x with feature_i zeroed)|. Combined importance = 0.6 × learned_importance + 0.4 × perturbation_importance.")

    add_heading(doc, "3.5 System Workflow / Process Flow", 2)
    body(doc, "Training Phase Workflow: (1) Execute 01_data_collection.py → raw CSV files; (2) Execute 02_feature_engineering.py → scaled .npy arrays + tech_scaler.pkl; (3) Execute training notebook on Google Colab GPU → acmi_plus_plus.pt checkpoint; (4) Execute 04_export_model.py → production-ready model artifacts.")
    body(doc, "Inference Phase Workflow: (1) FastAPI lifespan startup → ACMIPredictor loads checkpoint; (2) APScheduler triggers daily prediction generation; (3) ACMIPredictor.predict('^NSEI') → yfinance download → feature matrix → GIFT pipeline → ensemble forward pass → prediction dict; (4) SQLAlchemy INSERT into predictions table; (5) WebSocket broadcast to all connected clients; (6) Next.js frontend updates prediction panels.")
    body(doc, "Frontend Workflow: User navigates to http://localhost:3000 → Next.js loads dashboard → TanStack Query fetches /api/v1/predictions/latest → Zustand store updated → PredictionSummary, ModelInsights, and ConfidenceIntervalChart re-render with live data. WebSocket connection receives real-time updates without page reload.")
    add_page_break(doc)
