"""Chapter 1 & 2 content for final project report."""
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

def build_chapter1(doc):
    from gen_report import add_heading, add_paragraph, add_page_break, body, add_table
    add_heading(doc, "CHAPTER 1", 1)
    add_heading(doc, "INTRODUCTION", 1)
    add_paragraph(doc, "", space_after=4)
    add_heading(doc, "1.1 Background", 2)
    body(doc, "The stock market represents one of the most complex and dynamic systems in modern finance. The NIFTY 50, maintained by the National Stock Exchange (NSE) of India, is the benchmark equity index comprising the fifty largest and most liquid Indian equities across 13 sectors. With NSE's total market capitalisation exceeding ₹300 lakh crore (approximately $3.5 trillion USD) as of 2024, the NIFTY 50 serves as the primary barometer of the Indian economy.")
    body(doc, "Predicting the movement of the NIFTY 50 — even directionally — is a problem of immense practical value. A reliable prediction system that forecasts whether the NIFTY 50 will open higher or lower than the previous session's close, or projects multi-day return ranges, provides a significant informational edge to investors, fund managers, risk analysts, and quantitative trading desks.")
    body(doc, "The efficient market hypothesis (Fama, 1970) argues that all publicly available information is already reflected in current prices, making consistent above-average returns from public data theoretically impossible. However, empirical research has consistently shown that markets exhibit patterns, anomalies, autocorrelation structures, and regime-dependent behaviours that can be partially captured by sufficiently powerful models.")
    body(doc, "Traditional approaches such as ARIMA assume stationarity and linearity — properties violated by real financial markets. Shallow machine learning models improve upon statistical methods but are limited by fixed input structures and single-modality processing. The advent of deep learning — specifically Temporal Convolutional Networks (TCN), Transformer architectures, and Graph Neural Networks (GNN) — has opened new frontiers in financial time-series modelling.")

    add_heading(doc, "1.2 Problem Statement", 2)
    body(doc, "The central problem addressed by this project is multi-dimensional. Stock market prediction is challenging due to the following fundamental difficulties:")
    body(doc, "1. Temporal Complexity: Stock prices exhibit short-term momentum, medium-term mean reversion, and long-term trend cycles — all operating simultaneously across different time scales. A model must capture all of these concurrently.")
    body(doc, "2. Multimodal Nature of Market Data: Market behaviour is driven not only by price and volume data, but also by macroeconomic indicators (VIX, USD/INR exchange rate, S&P 500, gold prices), investor sentiment (news headlines, social media), and critically — pre-market signals from GIFT NIFTY futures that trade before the Indian market opens.")
    body(doc, "3. Overnight Information Gap: The GIFT NIFTY (previously SGX NIFTY), traded at GIFT City, Gujarat from 6:30 AM IST, provides a powerful real-time proxy for where the NIFTY 50 is likely to open. The overnight gap — the difference between the GIFT NIFTY pre-open price and the previous NIFTY 50 close — is underexplored in academic ML models despite its strong empirical predictive power.")
    body(doc, "4. Lack of Interpretability: Black-box predictions are insufficient for financial decision-making. Regulatory requirements (SEBI, MiFID II), institutional risk management frameworks, and end-user trust demand that a prediction system not only output a value but explain why — which features contributed, which market regime was identified, and how confident the system is.")
    body(doc, "5. Real-Time Accessibility: Existing research systems are offline, batch-mode experiments. There is a clear gap between academic model performance and production-grade, real-time web applications serving predictions to non-technical users.")

    add_heading(doc, "1.3 Motivation", 2)
    add_heading(doc, "1.3.1 Economic Significance of NIFTY 50", 3)
    body(doc, "The NIFTY 50 includes companies across financial services, information technology, energy, consumer goods, and healthcare. Derivatives on the NIFTY — futures and options — are among the most actively traded contracts in the world by volume. Even a marginal improvement in prediction accuracy translates into significant economic value for millions of retail participants and thousands of institutional entities.")
    add_heading(doc, "1.3.2 Advancements in Deep Learning", 3)
    body(doc, "The rapid advancement of deep learning architectures — particularly TCN, Transformer-based models, and GNNs — has created new opportunities for financial time-series modelling. These architectures can learn complex nonlinear temporal dependencies from raw data without handcrafted features. Integrating multiple such architectures into a unified multimodal fusion system, as done in the ACMI++ model, represents a frontier area of applied deep learning research.")
    add_heading(doc, "1.3.3 The GIFT NIFTY Signal", 3)
    body(doc, "GIFT NIFTY (formerly SGX NIFTY) is a futures contract traded on the NSE IFSC (International Financial Services Centre) at GIFT City, Gujarat. It trades from 6:30 AM IST, well before the Indian market opens at 9:15 AM IST. The GIFT NIFTY price before market open acts as a proxy for where participants expect the NIFTY 50 to open. This overnight gap signal has empirically been observed to have strong predictive power for the opening tick of the NIFTY 50. Despite its importance, this signal is rarely integrated into academic ML models.")
    add_heading(doc, "1.3.4 Need for Explainability", 3)
    body(doc, "Modern regulatory environments — including SEBI's framework for AI in finance and global equivalents such as MiFID II — increasingly require that automated predictions be explainable. Institutional traders and risk managers cannot rely on pure black-box predictions. The integration of SHAP (SHapley Additive exPlanations) and attention-based modality weights makes this system compliant with the explainability requirements of modern financial applications.")

    add_heading(doc, "1.4 Scope and Objectives", 2)
    body(doc, "The scope of this project is deliberately comprehensive, spanning data engineering, machine learning research, backend software engineering, and frontend web development. The system targets the NIFTY 50 index (^NSEI on Yahoo Finance) with prediction horizons of 1-day, 5-day, 20-day, and 60-day return forecasts. The primary output is the predicted opening gap together with quantile confidence intervals. Secondary outputs include market regime classification, volatility forecast, crash probability, and multi-horizon expected returns.")
    body(doc, "The following technical objectives have been defined and addressed:")
    body(doc, "Objective 1 – Data Pipeline: Build a robust, modular data collection and feature engineering pipeline that ingests NIFTY 50 OHLCV data, GIFT NIFTY proxy data, macro indicators, and sentiment scores. The pipeline must be anti-lookahead by design.")
    body(doc, "Objective 2 – Feature Engineering: Compute a rich set of 42 technical/macro/sentiment features, 7 GIFT NIFTY gap features, and normalize them using StandardScaler to build 60-step temporal sequences.")
    body(doc, "Objective 3 – ACMI++ Architecture: Design and implement the Adaptive Cross-Modal Integration Plus Plus model, fusing four distinct modalities (temporal, technical, graph, overnight) via cross-modal attention conditioned on market regime probabilities.")
    body(doc, "Objective 4 – Multi-Output Prediction: Provide point and quantile predictions (10th, 25th, 50th, 75th, 90th percentile) for all four horizons, plus volatility forecast, crash probability, and cross-modal attention weights.")
    body(doc, "Objective 5 – Explainability: Implement a SHAP-based MultimodalSHAP explainer providing top-10 feature rankings and modality contribution scores.")
    body(doc, "Objective 6 – Production Backend: Build a FastAPI backend with JWT authentication, Google OAuth, async ORM, WebSocket, APScheduler, and a comprehensive REST API.")
    body(doc, "Objective 7 – Interactive Frontend: Build a Next.js 14 frontend with dark-mode institutional dashboard design, real-time updates, and comprehensive visualization pages.")

    add_heading(doc, "1.5 Methodology Overview", 2)
    body(doc, "The system is built around a seven-stage pipeline: (1) Data Collection via Yahoo Finance API and Google News RSS; (2) Feature Engineering computing 42 technical indicators, 7 GIFT gap features, and 4 macro features; (3) Model Training with AdamW optimizer, cosine annealing, multi-task MSE + pinball loss over 50 epochs; (4) Model Export via PyTorch torch.save() and joblib; (5) Backend API serving predictions via FastAPI; (6) Database Persistence via SQLAlchemy async ORM; and (7) Frontend Dashboard via Next.js 14.")

    add_heading(doc, "1.6 Report Organization", 2)
    body(doc, "Chapter 2 – Literature Survey: Reviews ten or more significant prior approaches to stock market prediction, from classical statistical models to multimodal deep learning, with critical analysis and comparative tables.")
    body(doc, "Chapter 3 – Implementation: Describes the complete methodology, system architecture, ACMI++ model design, data pipeline, backend, and frontend in technical detail grounded in the actual codebase.")
    body(doc, "Chapter 4 – Experimentation: Specifies the hardware and software environment, dataset description, and evaluation metrics used.")
    body(doc, "Chapter 5 – Results and Discussion: Presents training outcomes, accuracy metrics, ablation study results, SHAP analysis, and output screenshots.")
    body(doc, "Chapter 6 – Conclusions and Future Scope: Summarises achievements, limitations, and realistic future research directions.")
    add_page_break(doc)


def build_chapter2(doc):
    from gen_report import add_heading, add_paragraph, add_page_break, body, add_table
    add_heading(doc, "CHAPTER 2", 1)
    add_heading(doc, "LITERATURE SURVEY", 1)
    add_paragraph(doc, "", space_after=4)

    add_heading(doc, "2.1 Introduction", 2)
    body(doc, "The problem of stock market prediction has attracted extensive research across multiple disciplines — spanning econometrics, statistics, machine learning, and deep learning. This chapter surveys more than ten significant approaches documented in academic literature, critically evaluating their contributions, methodological assumptions, and limitations. The survey is organised thematically, from classical statistical models to the most recent multimodal deep learning frameworks.")

    add_heading(doc, "2.2 Existing Systems / Related Work", 2)
    add_heading(doc, "2.2.1 ARIMA Models (Box & Jenkins, 1976)", 3)
    body(doc, "The Auto-Regressive Integrated Moving Average (ARIMA) model captures three components: the auto-regressive (AR) component expressing the current value as a linear function of p past values; the integrated (I) component applying d-order differencing to achieve stationarity; and the moving average (MA) component modelling the relationship between the current value and q past forecast errors.")
    body(doc, "Contributions: ARIMA provides a mathematically rigorous, interpretable framework for linear time-series modelling. Its residual diagnostics allow practitioners to verify model adequacy.")
    body(doc, "Limitations: ARIMA assumes linearity and stationarity — both violated by real financial time series. Stock returns exhibit volatility clustering, fat tails, non-constant variance, and structural breaks that ARIMA cannot capture. It processes only univariate data, ignoring the multimodal nature of market-driving information.")

    add_heading(doc, "2.2.2 GARCH and Extensions (Bollerslev, 1986)", 3)
    body(doc, "The Generalised Autoregressive Conditional Heteroskedasticity (GARCH) model treats the conditional variance as a function of p past squared residuals and q past conditional variances. Extensions include EGARCH capturing asymmetric volatility (the leverage effect).")
    body(doc, "Contributions: GARCH models are highly effective at modelling volatility clustering and are widely used in risk management. They are incorporated into hybrid ARIMA-GARCH models to jointly model conditional mean and variance.")
    body(doc, "Limitations: GARCH models are not designed for point prediction of index returns; they model the second moment (variance), not the mean. They remain largely linear in the mean equation and do not leverage alternative data sources.")

    add_heading(doc, "2.2.3 Support Vector Machines (Kim, 2003)", 3)
    body(doc, "Kim (2003) applied Support Vector Machines to stock index prediction using SVM as a classifier to predict the direction of the Korean Stock Price Index (KOSPI). The SVM maps input features to a high-dimensional space using a kernel function and finds the optimal separation hyperplane.")
    body(doc, "Contributions: SVMs showed that financial prediction can be framed as a classification task and achieved direction accuracies meaningfully above random. They are robust to overfitting in high-dimensional spaces due to the margin maximisation objective.")
    body(doc, "Limitations: SVMs require careful feature selection and kernel tuning. They do not naturally handle sequential temporal dependencies; each sample is treated as i.i.d. The kernel trick does not scale well to very large datasets.")

    add_heading(doc, "2.2.4 Random Forest (Khaidem et al., 2016)", 3)
    body(doc, "Khaidem et al. (2016) demonstrated the effectiveness of Random Forest for stock price direction prediction. By training an ensemble of decision trees on technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands), they achieved direction accuracies of approximately 70–80% on historical data.")
    body(doc, "Contributions: Ensemble methods are highly robust, handle missing values well, provide natural feature importance scores, and are less prone to overfitting than single decision trees. Gradient Boosting variants (XGBoost, LightGBM) further improve predictive performance.")
    body(doc, "Limitations: These models are inherently position-agnostic — they do not model the temporal ordering of data points. Building sliding window features is a workaround but suboptimal compared to architectures designed for sequential data.")

    add_heading(doc, "2.2.5 LSTM Networks (Fischer & Krauss, 2018)", 3)
    body(doc, "Fischer and Krauss (2018) published one of the most influential papers on LSTM for stock prediction, training a 2-layer LSTM on S&P 500 constituent data. The LSTM uses a gating mechanism (input gate, forget gate, output gate) to selectively remember and forget information over time sequences, allowing it to model long-term dependencies that standard RNNs cannot capture.")
    body(doc, "Contributions: LSTM became the dominant approach for financial sequence modelling through 2015–2020. It automatically learns temporal dependencies from raw data without explicit lag selection and achieved statistically significant out-of-sample directional prediction.")
    body(doc, "Limitations: LSTMs process data sequentially and cannot be parallelised across the time dimension, making training slow on long sequences. The hidden state bottleneck may not fully capture the complexity of high-dimensional financial time series.")

    add_heading(doc, "2.2.6 Temporal Convolutional Networks (Bai et al., 2018)", 3)
    body(doc, "Bai et al. (2018) introduced TCN and demonstrated its superiority over LSTM on several sequential tasks. TCN uses dilated causal convolutions with exponentially increasing dilation factors (1, 2, 4, 8, 16, 32...), allowing the receptive field to grow exponentially with depth. The causal nature ensures no future leakage. Residual connections prevent vanishing/exploding gradients.")
    body(doc, "Contributions: TCNs can be parallelised across the time dimension, have stable gradients via residual connections, and can capture multi-scale temporal patterns efficiently. They have been shown to outperform LSTM on many time-series benchmarks.")
    body(doc, "Limitations: TCNs require a fixed sequence length. They are less naturally suited to irregular time series or varying sequence lengths without padding strategies.")

    add_heading(doc, "2.2.7 Transformer-Based Models (Vaswani et al., 2017)", 3)
    body(doc, "Vaswani et al. (2017) introduced the Transformer architecture with self-attention, originally for NLP. Its application to time-series data has grown substantially. The self-attention mechanism allows each position in the sequence to attend to all other positions, capturing global dependencies. Variants including Informer and Autoformer adapt the architecture for long-sequence financial forecasting.")
    body(doc, "Contributions: Transformers are highly parallelisable, capture global long-range dependencies, and scale well with model size. Positional embeddings allow explicit encoding of temporal order.")
    body(doc, "Limitations: Standard Transformers have O(n²) attention complexity with respect to sequence length, making them expensive for very long sequences.")

    add_heading(doc, "2.2.8 Graph Neural Networks (Feng et al., 2019)", 3)
    body(doc, "Feng et al. (2019) proposed using GNNs to model the relational structure between stocks. Stocks in the same sector, or with high return correlations, are connected in a graph. GNNs propagate information along edges, allowing each stock's prediction to incorporate information from related stocks.")
    body(doc, "Contributions: GNNs naturally model inter-stock relationships and industry correlations, potentially providing richer input signals than treating each stock in isolation.")
    body(doc, "Limitations: Accurate graph construction is non-trivial. Dynamic markets have evolving correlation structures. The computational overhead of GNN inference can be significant.")

    add_heading(doc, "2.2.9 Sentiment-Augmented Models (Ding et al., 2015)", 3)
    body(doc, "Ding et al. (2015) proposed a neural network model that incorporated structured event representations (subject, relation, object triples) extracted from financial news headlines. They showed that adding news events significantly improved stock return prediction accuracy over models using only price data.")
    body(doc, "Contributions: Integrating sentiment provides a forward-looking signal that complements backward-looking technical indicators.")
    body(doc, "Limitations: News sentiment is inherently lagged and noisy. Fine-grained NLP pipelines for high-quality sentiment extraction are computationally demanding.")

    add_heading(doc, "2.2.10 Macroeconomic Feature Integration (Zhang et al., 2022)", 3)
    body(doc, "Zhang et al. (2022) demonstrated that incorporating macroeconomic variables (interest rates, exchange rates, commodity prices, cross-market index returns) substantially improves individual stock and index prediction. The proposed system includes VIX, USD/INR exchange rate, S&P 500 log-return, and Gold ETF return as macro features.")
    body(doc, "Contributions: Macro features capture systemic risk, global sentiment, and currency effects — factors that fundamentally drive emerging market indices like the NIFTY 50.")

    add_heading(doc, "2.2.11 CNN-LSTM Hybrid Models (Liu et al., 2020)", 3)
    body(doc, "Several researchers (Liu et al., 2020) proposed hybrid CNN-LSTM models where a 1D CNN first extracts local feature maps from price sequences, and an LSTM then models temporal dependencies across the CNN-extracted features. These showed improvement over pure LSTM or CNN baselines on stock prediction tasks.")
    body(doc, "Limitations: The CNN-LSTM combination still processes only a single modality. Fusion of multiple independent data sources remains unaddressed.")

    add_heading(doc, "2.3 Limitations of Existing Systems", 2)
    body(doc, "Based on the comprehensive survey above, the limitations of existing approaches can be grouped into five major categories:")
    body(doc, "1. Modality Limitation: Most approaches process only one or two modalities (price, technical indicators). The proposed system integrates six distinct information sources: OHLCV, technical indicators, macroeconomic data, sentiment, GIFT NIFTY overnight features, and inter-stock relational data.")
    body(doc, "2. Missing Overnight Signal: No surveyed academic paper explicitly models the GIFT NIFTY overnight gap as a first-class model input, despite its well-known practical importance to market participants.")
    body(doc, "3. Single-Horizon Output: Most models predict only next-day direction or return. ACMI++ produces calibrated quantile predictions across four horizons (1-day, 5-day, 20-day, 60-day) simultaneously.")
    body(doc, "4. Interpretability Gap: The majority of deep learning models produce black-box outputs. ACMI++ provides SHAP values, modality attention weights, and natural language explanation summaries.")
    body(doc, "5. Deployment Gap: Research papers present offline experiments. This project delivers a production-quality web application with a real-time API, WebSocket updates, authentication, and an interactive dashboard.")

    # Comparative table
    add_heading(doc, "2.4 Motivation for Proposed System", 2)
    body(doc, "The survey above validates the research gap addressed by this project. ACMI++ is specifically designed to overcome all five categories of limitations identified above. The cross-modal attention fusion conditioned on market regime probabilities is a design pattern not seen in prior published academic work on NIFTY prediction. The explicit, algorithmic integration of the GIFT NIFTY overnight gap signal as a first-class model modality — via a dedicated OvernightEncoder with quality-aware gating — represents the primary novel contribution of this work.")

    add_table(doc,
        ["Method", "Modalities", "Seq. Model", "Interpretability", "Multi-Horizon", "Overnight", "Production"],
        [
            ["ARIMA", "Price", "Linear", "Yes", "No", "No", "No"],
            ["GARCH", "Price", "Variance", "Yes", "No", "No", "No"],
            ["SVM", "Technical", "None", "Partial", "No", "No", "No"],
            ["Random Forest", "Technical", "Windowed", "Feature Imp.", "No", "No", "No"],
            ["LSTM", "Price", "RNN", "No", "No", "No", "No"],
            ["CNN-LSTM", "Price+Tech", "Yes", "No", "No", "No", "No"],
            ["GNN", "Price+Graph", "No", "Partial", "No", "No", "No"],
            ["Sentiment NN", "Price+News", "Partial", "No", "No", "No", "No"],
            ["TCN", "Price", "Yes", "No", "No", "No", "No"],
            ["Transformer", "Any", "Yes", "Attention", "No", "No", "No"],
            ["ACMI++ (Ours)", "6 Sources", "TCN+TF", "SHAP+Attn", "Yes(4)", "Yes", "Yes"],
        ],
        [1.2, 1.0, 0.8, 1.0, 0.85, 0.75, 0.75]
    )

    add_heading(doc, "2.5 Summary", 2)
    body(doc, "The literature survey demonstrates that while significant progress has been made in applying machine learning to stock market prediction, no existing approach simultaneously addresses all five key limitations: multimodal data fusion, overnight pre-market signal integration, multi-horizon probabilistic forecasting, interpretability, and production deployment. The ACMI++ architecture proposed in this project addresses all five limitations in a unified, end-to-end trained system.")
    add_page_break(doc)
