from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import re

def create_project_report():
    doc = Document()

    # Style Configuration
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    # Title Page
    title = doc.add_paragraph('MULTIMODAL NIFTY-50 MARKET PREDICTION SYSTEM USING DEEP LEARNING')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.runs[0].bold = True
    title.runs[0].font.size = Pt(16)
    
    doc.add_paragraph('\n'*4)
    
    subtitle = doc.add_paragraph('By Anish Grandhe & Karthik Peetela')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(14)

    doc.add_page_break()

    # Content Structure
    chapters = [
        ('1. INTRODUCTION', [
            ('1.1 Overview', 'Financial markets are dynamic ecosystems driven by a myriad of factors ranging from historical price trends to global geopolitical events and investor psychology. Predicting the stock market is one of the most demanding tasks in financial analytics due to the stochastic nature of asset prices. A truly effective prediction system has the potential to transform investment strategies by anticipating major market moves and minimizing risks.'),
            ('1.2 Problem Statement', 'Standard models, such as standalone Recurrent Neural Networks (RNNs) or statistical methods like ARIMA, suffer from critical limitations:\n1. Inability to integrate diverse data.\n2. Lack of Adaptability to changing market regimes.\n3. "Black Box" nature offering no insight.\n4. Risk Ignorance primarily focusing on MSE loss.'),
            ('1.3 Objective', 'The primary objective is to develop a Multimodal, Risk-Aware Prediction Framework tailored for the Indian NIFTY 50 market to:\n- Integrate heterogeneous data (Numerical + Textual + Macro).\n- Ensure adaptability via Adaptive Fusion Gate.\n- Provide interpretability.\n- Quantify risk with confidence intervals.')
        ]),
        ('2. LITERATURE SURVEY', [
            ('2.1 Introduction', 'Stock market prediction has evolved from simple statistical linear models to complex deep learning architectures. This survey analyzes key research papers that have paved the way for modern multimodal prediction systems.'),
            ('2.2 Detailed Paper Review', 
             '2.2.1 A Dual Output TCN with Attention Architecture (Biswas et al., 2025)\n'
             'Specialty: Simultaneous price prediction and risk assessment.\nPros: Directly models risk; TCN parallelization.\nCons: Lacks sentiment data.\n\n'
             '2.2.2 Stock Index Prediction Using GA-Optimized TCN-LSTM (Shi et al., 2025)\n'
             'Specialty: Evolutionary algorithms for hyperparameter tuning.\nPros: Automated tuning.\nCons: High compute cost; black box.\n\n'
             '2.2.3 Stock2Vec (Wang et al., 2020)\n'
             'Specialty: Stock embedding vector space.\nPros: Models correlations.\nCons: Static embeddings.\n\n'
             '2.2.4 Knowledge-Driven Stock Trend Prediction (Deng et al., 2019)\n'
             'Specialty: Knowledge Graphs for explainability.\nPros: Interpretability.\nCons: Complex maintenance.\n\n'
             '2.2.5 Financial News Sentiment Analysis (Li et al., 2022)\n'
             'Specialty: DistilBERT for sentiment.\nPros: Nuanced context.\nCons: Separate module.'),
            ('2.3 Comparative Analysis', 'See Table below.')
        ]),
        ('3. SYSTEM ANALYSIS', [
            ('3.1 Existing System', 'Current systems rely on Unimodal Approaches like Technical Analysis (misses news) or Sentiment Analysis (misses volume). Standard LSTMs often fail to capture very long-term dependencies compared to TCNs.'),
            ('3.2 Proposed System', 'The proposed HDLFE (Hybrid Deep Learning Fusion Engine) addresses these gaps via:\n1. Multimodality (Price, Tech, News, Social, ESG, Macro).\n2. Adaptive Fusion Gating.\n3. Risk Calibration (Quantile Output).')
        ]),
        ('4. METHODOLOGY', [
            ('4.1 System Architecture', 'The system comprises three main stages:\n\n'
             '4.1.1 Data Ingestion\n'
             '- Numerical: OHLCV data from NSE.\n- Technical: RSI, MACD via TA-Lib.\n- Textual: News & Social feeds.\n- Macro/ESG: Inflation, ESG scores.\n\n'
             '4.1.2 Feature Encoding Branches\n'
             '- TCN Branch: Numerical time-series.\n- Transformer Branch: DistilBERT for text.\n- MLP Branch: Static data.\n\n'
             '4.1.3 Adaptive Fusion & Output\n'
             'The Adaptive Fusion Gate dynamically weights inputs based on context. The dual-head output predicts Price and Risk (Volatility).')
        ]),
        ('5. RESULTS AND DISCUSSION', [
            ('5.1 Performance Metrics', 'The model (HDLFE) achieved an MAE of 0.0084 and R2 Score of 0.9968, significantly outperforming benchmark LSTM models (MAE 0.0163).'),
            ('5.2 Risk Analysis', 'Sharpe Ratio: 0.8229. Max Drawdown: -8.82%. The model successfully down-weights technical signals during high-volatility events, avoiding false signals.')
        ]),
        ('6. CONCLUSION', [
            ('', 'This project successfully implements a Multimodal TCN framework for the Indian NIFTY 50 market. By integrating six diverse data sources and employing a novel Adaptive Fusion Gate, we significantly improved prediction accuracy and risk management metrics, moving towards institutional-grade analytics.'),
            ('6.1 Future Work', '- Reinforcement Learning for automated execution.\n- Low-latency optimization.\n- Expansion to global markets.')
        ])
    ]

    for chapter_title, sections in chapters:
        # Chapter Heading
        doc.add_page_break()
        h1 = doc.add_heading(chapter_title, level=1)
        h1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        for section_title, section_text in sections:
            if section_title:
                h2 = doc.add_heading(section_title, level=2)
            if section_text:
                p = doc.add_paragraph(section_text)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    
    # Insert Table in Chapter 2 (Literature Survey)
    # We find the paragraph 'See Table below.' and insert table after it
    # Simplified: Just append table at the end of Chapter 2 content logic or insert specifically.
    # For script simplicity, we append table now as if it belongs to Ch 2.
    
    doc.add_heading('Table 2.1: Comparative Analysis', level=3)
    table = doc.add_table(rows=1, cols=5)
    table.style = 'Table Grid'
    
    headers = ['Feature', 'Biswas (2025)', 'Shi (2025)', 'Deng (2019)', 'Proposed (HDLFE)']
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].runs[0].font.bold = True

    data = [
        ['Code Feature', 'Dual-Output TCN', 'GA-LSTM-TCN', 'KDTCN (KG)', 'Multimodal TCN + Fusion'],
        ['Data Modalities', 'Numerical Only', 'Numerical Only', 'News + KG', 'Price+Tech+News+Social+Macro'],
        ['Risk Awareness', 'High (Sharpe)', 'Low', 'Low', 'High (Quantile Loss)'],
        ['Fusion Method', 'N/A', 'Sequential', 'KG Embedding', 'Adaptive Fusion Gate'],
        ['Target Market', 'US Market', 'Global', 'US (DJIA)', 'Indian NIFTY 50']
    ]

    for row_data in data:
        row_cells = table.add_row().cells
        for i, val in enumerate(row_data):
            row_cells[i].text = val

    save_path = "a:/project/project-final-anish/Paper's/Doc/Project_Report.docx"
    doc.save(save_path)
    print(f"Project Report generated at: {save_path}")

if __name__ == "__main__":
    create_project_report()
