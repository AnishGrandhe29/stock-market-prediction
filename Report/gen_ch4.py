"""Chapter 4 - Experimentation"""

def build_chapter4(doc):
    from gen_report import add_heading, add_paragraph, add_page_break, body, add_table
    add_heading(doc, "CHAPTER 4", 1)
    add_heading(doc, "EXPERIMENTATION", 1)

    add_heading(doc, "4.1 System Configuration", 2)
    add_heading(doc, "4.1.1 Software Requirements", 3)
    add_table(doc,
        ["Component", "Technology", "Version", "Purpose"],
        [
            ["OS", "Windows 10/11", "—", "Development platform"],
            ["Python", "CPython", "3.10+", "Backend and ML runtime"],
            ["PyTorch", "torch", "2.0+", "Deep learning framework"],
            ["FastAPI", "fastapi", "0.100+", "REST API framework"],
            ["Uvicorn", "uvicorn", "0.23+", "ASGI server"],
            ["SQLAlchemy", "sqlalchemy[asyncio]", "2.0+", "Async ORM"],
            ["yfinance", "yfinance", "0.2+", "Yahoo Finance data API"],
            ["ta", "ta", "0.10+", "Technical indicators"],
            ["scikit-learn", "sklearn", "1.3+", "StandardScaler, metrics"],
            ["APScheduler", "apscheduler", "3.10+", "Background scheduling"],
            ["Node.js", "node", "18+", "Frontend runtime"],
            ["Next.js", "next", "14.2+", "React framework (App Router)"],
            ["TypeScript", "typescript", "5.x", "Static typing"],
            ["TanStack Query", "@tanstack/react-query", "5.17+", "Server state management"],
            ["Zustand", "zustand", "4.5+", "Client state management"],
            ["Recharts", "recharts", "2.10+", "Chart rendering"],
            ["Lightweight-Charts", "lightweight-charts", "4.1+", "TradingView charting"],
        ],
        [1.5, 1.8, 0.8, 2.1]
    )
    add_paragraph(doc, "", space_after=6)
    add_heading(doc, "4.1.2 Hardware Requirements", 3)
    add_table(doc,
        ["Component", "Minimum", "Recommended"],
        [
            ["CPU", "Intel Core i5 (4 cores)", "Intel Core i7 / Ryzen 7 (8 cores)"],
            ["RAM", "8 GB", "16 GB"],
            ["GPU", "Not required (CPU inference)", "NVIDIA GPU with 4 GB VRAM (for training)"],
            ["Storage", "5 GB free", "20 GB free (for data and models)"],
            ["Network", "10 Mbps", "50+ Mbps (for real-time data feeds)"],
            ["OS", "Windows 10, macOS 12, Ubuntu 20.04", "Windows 11, Ubuntu 22.04"],
        ],
        [1.5, 2.5, 2.2]
    )
    add_paragraph(doc, "", space_after=6)
    body(doc, "Training Hardware: The model was trained on Google Colab with NVIDIA T4 GPU (16 GB VRAM). The GPU reduces training time from approximately 4 hours (CPU) to approximately 25 minutes per run on 750 sequential samples.")

    add_heading(doc, "4.2 Dataset Description", 2)
    add_heading(doc, "4.2.1 Primary Dataset — NIFTY 50 OHLCV", 3)
    body(doc, "Source: Yahoo Finance API via yfinance library. Ticker: ^NSEI (NSE NIFTY 50 index). Duration: 3 years of historical data (approximately 750 trading days). Fields: Open, High, Low, Close (auto-adjusted for splits/dividends), Volume. Frequency: Daily.")
    add_heading(doc, "4.2.2 GIFT NIFTY Proxy Dataset", 3)
    body(doc, "Source: Yahoo Finance ETF proxies — NIFTYBEES.NS (primary), JUNIORBEES.NS (fallback 1), SETFNIF50.NS (fallback 2). Seven derived features are computed: gap_abs (absolute gap in index points), gap_pct (percentage gap), overnight_vol (annualised std of overnight log-returns), gift_trend_slope (linear slope of recent gift prices), gift_momentum_5d (5-day percentage change), gap_z_score (rolling 20-day z-score of gap_pct), data_quality flag.")
    add_heading(doc, "4.2.3 Macroeconomic Dataset", 3)
    body(doc, "Source: Yahoo Finance. Tickers: ^VIX (global fear index), INR=X (USD/INR exchange rate), ^GSPC (S&P 500 index), GLD (SPDR Gold ETF). Processing: Daily log-returns computed, forward-filled to align with NIFTY trading calendar.")
    add_heading(doc, "4.2.4 Train / Validation / Test Split", 3)
    add_table(doc,
        ["Split", "Samples", "Approximate Date Range", "Purpose"],
        [
            ["Training", "~525 (70%)", "2021–2024 (first 70%)", "Model parameter fitting"],
            ["Validation", "~112 (15%)", "2024 (next 15%)", "Hyperparameter tuning, early stopping"],
            ["Test", "~113 (15%)", "2024–2025 (final 15%)", "Final unbiased evaluation"],
        ],
        [1.0, 1.2, 2.5, 2.0]
    )
    body(doc, "")
    body(doc, "Time-ordered split with no shuffling is used to prevent look-ahead bias. The same time ordering preserved in the raw data is maintained throughout the training and inference pipeline.")

    add_heading(doc, "4.3 Evaluation Metrics", 2)
    body(doc, "The following evaluation metrics are used to assess model performance:")
    body(doc, "1. Direction Accuracy (%): The fraction of test samples where the predicted opening gap sign matches the actual opening gap sign. Formally: DA = (1/N) × Σ 1[sign(ŷ_i) == sign(y_i)]. This is the primary metric for practical trading usefulness.")
    body(doc, "2. Mean Absolute Error (MAE): MAE = (1/N) × Σ |ŷ_i − y_i|. Reported in index points for gap prediction. Lower is better.")
    body(doc, "3. Root Mean Square Error (RMSE): RMSE = √[(1/N) × Σ (ŷ_i − y_i)²]. More sensitive to large errors than MAE. Reported in index points.")
    body(doc, "4. Mean Absolute Percentage Error (MAPE): MAPE = (100/N) × Σ |ŷ_i − y_i| / |y_i|. Scale-independent metric. Reported as a percentage.")
    body(doc, "5. Quantile Calibration Coverage: For the 10th–90th percentile interval, the fraction of test samples where the actual value falls within the predicted interval. Target: approximately 80%.")
    body(doc, "6. API Response Time: Average time (milliseconds) from request receipt to JSON response delivery. Measured separately for live inference and cached database retrieval.")
    add_page_break(doc)
