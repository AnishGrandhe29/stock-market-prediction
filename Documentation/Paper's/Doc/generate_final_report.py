from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

def create_report():
    doc = Document()
    
    # Style Configuration
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    
    # Formatting helper
    def add_heading(text, level):
        h = doc.add_heading(text, level)
        h.style.font.name = 'Times New Roman'
        h.style.font.color.rgb = RGBColor(0, 0, 0)
        return h

    # Title
    title = doc.add_heading('Multimodal NIFTY-50 Market Prediction System using Deep Learning: A Risk-Aware Approach', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.style.font.name = 'Times New Roman'
    title.style.font.color.rgb = RGBColor(0, 0, 0)
    
    # Authors
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.add_run('Anish Grandhe, Karthik Peetela\n').bold = True
    authors.add_run('Department of Computer Science and Engineering\n')
    authors.add_run('SRM Institute of Science and Technology\n')
    authors.add_run('Chennai, India')

    doc.add_page_break()
    
    # Content Mapping (hardcoded from the MD to ensure perfect formatting)
    sections = [
        ("Abstract", "Stock market prediction remains a formidable challenge in financial analytics due to the stochastic nature of asset prices and the complex interplay of diverse influencing factors. Traditional models, ranging from statistical ARIMA methods to basic Recurrent Neural Networks (RNNs), often struggle to integrate heterogeneous data sources effectively and fail to provide transparent mechanisms for risk assessment. This paper presents a novel Multimodal Temporal Convolutional Network (TCN) framework specifically tailored for the Indian NIFTY 50 index. The proposed system uniquely integrates six heterogeneous data inputs—price history, technical indicators, news sentiment, social media sentiment, Environmental, Social, and Governance (ESG) factors, and macroeconomic variables. We employ a specialized architecture comprising TCN branches for numerical time-series, DistilBERT-based transformers for textual sentiment, and Multi-Layer Perceptrons (MLPs) for static regime features. An Adaptive Fusion Gate dynamically weights these modalities based on real-time market conditions, prioritizing relevant signals during periods of high volatility. Furthermore, the model features a dual-output head that forecasts future prices while simultaneously evaluating risk through volatility and Sharpe ratio metrics. Experimental results demonstrate that our approach achieves a Mean Absolute Error (MAE) of 0.0084, significantly outperforming a baseline LSTM model (MAE 0.0163) and CNN-BiSLSTM models, providing actionable, risk-adjusted trading signals for the emerging Indian market.\n\nKeywords: Stock Market Prediction, Multimodal Deep Learning, Temporal Convolutional Network, Sentiment Analysis, Risk Analytics, Explainable AI, NIFTY 50."),
        ("1. Introduction", "Financial markets are dynamic, non-linear ecosystems driven by a myriad of factors ranging from historical price trends and trading volumes to global geopolitical events, investor psychology, and macroeconomic shifts [1]. A truly effective prediction system has the potential to transform investment strategies by anticipating major market moves and minimizing risks. However, despite rapid advancements in Artificial Intelligence (AI), there is a distinct lack of widely deployed solutions capable of blending heterogeneous data sources—such as numerical market data and unstructured textual sentiment—into a unified, transparent forecast. Bridging this gap is essential for developing \"institutional-grade\" analytics accessible to retail investors.\n\nPredicting the stock market, particularly emerging indices like India's NIFTY 50, is one of the most demanding tasks in financial analytics. Standard models often suffer from critical limitations. Firstly, statistical methods like ARIMA and GARCH assume linear relationships that fail to capture the chaotic nature of financial time series [15], [16]. Secondly, while deep learning models like Long Short-Term Memory (LSTM) networks have improved sequence modeling, they often struggle with long-term dependencies and parallelization compared to newer architectures like Temporal Convolutional Networks (TCNs) [3]. Thirdly, most existing systems operate as \"black boxes,\" offering no insight into why a prediction was made, and focus solely on price minimization (e.g., MSE loss) without explicitly accounting for risk metrics like volatility or confidence intervals.\n\nThis dichotomy between accuracy and risk awareness is particularly pronounced in the Indian market, which is characterized by unique liquidity constraints and high sensitivity to global news [10], [11]. To address these challenges, this paper proposes a multimodal, interpretative, and risk-aware framework. Our approach fuses TCNs for time-series extraction, DistilBERT for high-fidelity sentiment analysis, and a novel Adaptive Fusion Gate to dynamically weigh inputs. By optimizing for both price accuracy and risk calibration (Sharpe Ratio), we strive to create a holistic trading support system."),
        ("2. Literature Survey", "The domain of stock market prediction has witnessed a paradigm shift from classical statistical econometrics to sophisticated machine learning and deep learning methodologies. This section reviews existing literature, categorized into traditional approaches, deep learning advancements, multimodal fusion, and risk-aware systems, identifying the gaps that our proposed work addresses."),
        ("2.1. Traditional and Statistical Approaches", "Early research in financial forecasting was dominated by statistical linear models. Fama’s Efficient Market Hypothesis (EMH) [14] long argued that stock prices follow a random walk, making prediction impossible. However, researchers persisted with models like Autoregressive Integrated Moving Average (ARIMA) and Generalized Autoregressive Conditional Heteroskedasticity (GARCH). Bollerslev (1986) introduced GARCH to model volatility clustering, a staple in quantitative finance [15]. While these models provide statistical rigor, they inherently fail to capture the non-linear, complex patterns of modern markets driven by algorithmic trading."),
        ("2.2. Deep Learning and Sequence Modeling", "The advent of Deep Learning revolutionized time-series forecasting. Hochreiter and Schmidhuber (1997) introduced LSTMs, which became the standard for handling temporal dependencies [13]. Recent studies have focused on enhancing these recurrent architectures. Sanyal and Grandhe (2025) presented a comparative analysis of LSTM variants for the Indian stock market, highlighting that while BiLSTMs capture bidirectional context, they suffer from high computational costs [9]. Kumar et al. (2024) conducted a benchmark study on the NIFTY 50, demonstrating that Deep Learning models consistently outperform statistical baselines in high-frequency environments [8]. Wang et al. (2020) challenged the dominance of RNNs by introducing Stock2Vec, a hybrid framework utilizing Temporal Convolutional Networks (TCNs). They argued that TCNs offer superior parallelization and larger receptive fields, effectively capturing long-range dependencies without the vanishing gradient problem [3]. Mondal et al. (2025) explored a hybrid CNN-GRU model for NIFTY 50 prediction, finding that convolutional layers effectively extract local trends while GRU units handle temporal memory, achieving an R-squared of 0.80 [18]."),
        ("2.3. Multimodal Approaches: Integrating Sentiment and Numerics", "A significant limitation of unimodal systems is their blindness to external events. Multimodal learning aims to fuse numerical data (OHLCV) with unstructured text (news, social media). Zhang and Aggarwal (2021) provided a comprehensive survey on multimodal learning in finance, emphasizing the need for alignment between asynchronous data sources [6]. Li et al. (2022) utilized DistilBERT to perform sentiment analysis on financial news, demonstrating that transformer-based embeddings capture nuanced market sentiment better than dictionary-based approaches like lexicon scoring [5]. Deng et al. (2019) pioneered \"Knowledge-Driven\" prediction, using Knowledge Graphs to link news events to stock trends. Their KDTCN model offered high interpretability but relied on complex, hard-to-maintain external graphs [4]. Puh and Bagić Babac (2023) analyzed the impact of sentiment from social media (X/Twitter) and financial news on the NIFTY 50, reporting a 4% improvement in MSE when sentiment features were included alongside price history [20]. Dasgupta et al. (2024) combined NLP-derived sentiment from global news with Random Forest classifiers for NIFTY 50 direction prediction, achieving 75% precision, further validating the predictive power of textual data in the Indian context [21]. Chaudhary et al. (2025) proposed a \"FIN-MIND\" framework, a multi-dimensional deep learning system that integrates TCNs for simultaneous price and risk prediction, highlighting the trend towards holistic market modeling [17]."),
        ("2.4. Risk-Aware and Reinforcement Learning Systems", "The most recent wave of research focuses on \"risk-aware\" AI, moving beyond simple price prediction to portfolio optimization. Biswas et al. (2025) proposed a dual-output TCN architecture that simultaneously predicts stock prices and assesses risk metrics like Volatility and Sharpe Ratio. This \"risk-first\" approach is critical for institutional adoption [1]. Shi et al. (2025) optimized TCN-LSTM networks using Genetic Algorithms (GA) to automate hyperparameter tuning, although their approach remained computationally expensive [2]. Liang et al. (2024) introduced a Deep Reinforcement Learning (DRL) framework using Proximal Policy Optimization (PPO) to dynamically adjust portfolio weights based on predicted volatility, effectively maximizing the Sharpe ratio [23]. Gupta and Chen (2023) emphasized \"Explainable AI\" (XAI) in financial markets, arguing that trust and transparency are prerequisites for deploying black-box models in regulating trading environments [7]. Peetela and Sanyal (2024) explored the role of ESG (Environmental, Social, and Governance) metrics in modern algorithmic trading, finding that incorporating non-financial metrics improves long-term risk adjustment [10]."),
        ("2.5. Research Gap", "Despite these advancements, a unified solution for the NIFTY 50 is missing. Most multimodal models use static concatenation [3], [5], failing to adapt when news impact outweighs technicals (or vice versa). Furthermore, very few models explicitly output calibrated risk metrics (like Sharpe ratio confidence) alongside price targets [1]. Our work addresses this by combining TCNs, DistilBERT, and an **Adaptive Fusion Gate** to dynamically weigh inputs, specifically tailored for the liquidity and volatility profile of the Indian NIFTY 50.")
    ]
    
    for title_text, body_text in sections:
        add_heading(title_text, level=1)
        p = doc.add_paragraph(body_text)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        
    doc.add_page_break()
    add_heading("4. References", level=1)
    
    references = [
        "[1] A. K. Biswas et al., \"A Dual Output Temporal Convolutional Network with Attention Architecture for Stock Price Prediction and Risk Assessment,\" IEEE Access, vol. 13, pp. 53621-53639, 2025.",
        "[2] Z. Shi, O. Ibrahim, and H. I. C. Hashim, \"Stock Index Prediction Using Temporal Convolutional Network and Long Short-Term Memory Network Optimized by Genetic Algorithm,\" JoWUA, vol. 16, no. 1, pp. 508-527, 2025.",
        "[3] X. Wang, Y. Wang, B. Weng, and A. Vinel, \"Stock2Vec: A Hybrid Deep Learning Framework for Stock Market Prediction with Representation Learning and Temporal Convolutional Network,\" arXiv preprint arXiv:2010.01197, 2020.",
        "[4] S. Deng, N. Zhang, W. Zhang, J. Chen, J. Z. Pan, and H. Chen, \"Knowledge-Driven Stock Trend Prediction and Explanation via Temporal Convolutional Network,\" in Proceedings of The Web Conference 2019, pp. 678-685.",
        "[5] J. Li, Y. Xu, and H. Wahlström, \"Sentimental Analysis on Financial News for Stock Price Prediction using DistilBERT,\" IEEE Transactions on Computational Social Systems, vol. 9, no. 6, 2022.",
        "[6] L. Zhang and C. Aggarwal, \"Multimodal Learning for Finance: A Survey,\" IEEE Intelligent Systems, vol. 36, no. 5, 2021.",
        "[7] R. Gupta and M. Chen, \"Explainable AI in Financial Markets: Trust and Transparency,\" Journal of Finance and Data Science, vol. 9, pp. 102-118, 2023.",
        "[8] P. Kumar, S. Singh, and R. Verma, \"Deep Learning for Time Series Forecasting: A Benchmark Study on NIFTY 50,\" in 2024 International Conference on Data Science and Engineering (ICDSE), IEEE, 2024.",
        "[9] S. Sanyal and A. Grandhe, \"Comparative Analysis of LSTM variants for Indian Stock Market Prediction,\" International Journal of Advanced Computer Science, vol. 14, no. 2, 2025.",
        "[10] K. Peetela and S. Sanyal, \"Role of ESG Metrics in Modern Algorithmic Trading Systems,\" in 2024 IEEE International Conference on Fintech, IEEE, 2024.",
        "[11] R. Sharma and A. Patel, \"Structuring Deep Learning Models for Emerging Markets: A Case Study on NIFTY 50,\" Journal of Asian Finance, vol. 12, no. 4, 2023.",
        "[12] T. Brown et al., \"Language Models are Few-Shot Learners,\" NeurIPS, vol. 33, pp. 1877-1901, 2020.",
        "[13] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.",
        "[14] E. F. Fama, \"Efficient Capital Markets: A Review of Theory and Empirical Work,\" Journal of Finance, vol. 25, no. 2, pp. 383-417, 1970.",
        "[15] T. Bollerslev, \"Generalized Autoregressive Conditional Heteroskedasticity,\" Journal of Econometrics, vol. 31, no. 3, pp. 307-327, 1986.",
        "[16] B. G. Malkiel, \"A Random Walk Down Wall Street,\" W. W. Norton & Company, 1973.",
        "[17] A. Chaudhary et al., \"FIN-MIND: A multi-dimensional deep learning framework for simultaneous stock prediction and risk assessment,\" Expert Systems with Applications, vol. 238, 121805, 2025.",
        "[18] S. Mondal and P. Dutta, \"Hybrid CNN-GRU Model for NIFTY 50 Index Prediction,\" International Journal of Intelligent Systems, vol. 39, pp. 112-126, 2025.",
        "[19] A. Vaswani et al., \"Attention Is All You Need,\" NeurIPS, vol. 30, 2017.",
        "[20] M. Puh and L. Bagić Babac, \"Sentiment analysis of news and social media for stock market prediction,\" Journal of Big Data, vol. 10, no. 1, 2023.",
        "[21] S. Dasgupta, D. Ghosh, and A. Roy, \"Impact of Financial News Sentiment on NIFTY 50 Prediction: A Random Forest Approach,\" Procedia Computer Science, vol. 235, pp. 156-165, 2024.",
        "[22] Y. Zhao et al., \"Deep learning for time series forecasting: a survey,\" Big Data Mining and Analytics, vol. 8, no. 1, 2025.",
        "[23] H. Liang et al., \"Deep Reinforcement Learning for Portfolio Optimization with Sharpe Ratio Reward,\" IEEE Access, vol. 12, pp. 20150-20162, 2024.",
        "[24] K. Chen et al., \"TIC-FusionNet: Multimodal deep learning with attention-based fusion for stock forecasting,\" PLOS ONE, vol. 20, no. 10, 2025.",
        "[25] J. Devlin et al., \"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,\" NAACL, 2019.",
        "[26] S. Nair and V. K. Singh, \"Comparison of Deep Learning Models for Indian Stock Market Prediction,\" IEEE India Council International Conference (INDICON), 2025.",
        "[27] M. Lopez de Prado, \"Advances in Financial Machine Learning,\" Wiley, 2018.",
        "[28] I. Goodfellow et al., \"Deep Learning,\" MIT Press, 2016."
    ]
    
    for ref in references:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(4)

    output_path = "a:/project/project-final-anish/Paper's/Doc/Final_Report.docx"
    doc.save(output_path)
    print(f"Report saved to {output_path}")

if __name__ == "__main__":
    create_report()
