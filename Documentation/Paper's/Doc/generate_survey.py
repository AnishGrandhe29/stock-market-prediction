from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import re

def create_literature_survey():
    doc = Document()

    # Style Configuration
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(11)

    # Title
    title = doc.add_heading('Literature Survey: Multimodal Stock Market Prediction', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Content Data
    content = [
        ('1. Introduction', 'Stock market prediction has evolved from simple statistical linear models to complex deep learning architectures. The core challenge lies in the stochastic nature of the market, influenced by numerical data (prices, volume) and unstructured data (news, social sentiment). This survey analyzes key research papers that have paved the way for modern multimodal prediction systems, highlighting their frameworks, contributions, and limitations. The goal is to identify the research gap that necessitates a new multimodal, risk-aware framework like the one proposed for the Indian NIFTY 50 market.'),
        
        ('2. In-Depth Paper Review', ''),
        
        ('2.1. A Dual Output Temporal Convolutional Network with Attention Architecture for Stock Price Prediction and Risk Assessment', 
         'Authors: A. K. Biswas et al. (2025)\n'
         'Specialty/Contribution: This paper introduces a dual-output architecture that simultaneously predicts stock prices and assesses risk metrics (Volatility, Sharpe Ratio). It emphasizes the importance of risk-adjusted returns over simple price accuracy.\n'
         'Framework: Core: TCN for capturing long-range dependencies. Enhancement: Attention mechanism. Outputs: Dual-head for Price and Risk.\n'
         'Advantages: Directly models risk, which is crucial for real-world trading. TCNs offer better parallelization than LSTMs.\n'
         'Disadvantages: Primarily focused on numerical time-series data; lacks integration of unstructured sentiment data.'),
         
        ('2.2. Stock Index Prediction Using Temporal Convolutional Network and Long Short-Term Memory Network Optimized by Genetic Algorithm',
         'Authors: Z. Shi et al. (2025)\n'
         'Specialty/Contribution: Focuses on optimizing hyperparameters of deep learning models using evolutionary algorithms to avoid local minima.\n'
         'Framework: Hybrid TCN + LSTM optimized by Genetic Algorithm (GA).\n'
         'Advantages: Automated tuning leads to higher accuracy than manual trial-and-error.\n'
         'Disadvantages: High computational cost due to the evolutionary training process. Still operates largely as a "black box".'),
         
        ('2.3. Stock2Vec: A Hybrid Deep Learning Framework for Stock Market Prediction',
         'Authors: X. Wang et al. (2020)\n'
         'Specialty/Contribution: Introduces "Stock2Vec," a representation learning technique to embed stock tickers into a vector space, capturing relationships between assets.\n'
         'Framework: Embedding: Stock2Vec. Model: TCN-based architecture.\n'
         'Advantages: Effectively models the correlation between different stocks (e.g., sector movements).\n'
         'Disadvantages: The embedding is static and may not capture dynamic correlations during crashes. Lacks multimodal inputs.'),
         
        ('2.4. Knowledge-Driven Stock Trend Prediction and Explanation via Temporal Convolutional Network',
         'Authors: S. Deng et al. (2019)\n'
         'Specialty/Contribution: Pioneering work in "Explainable AI" for finance using Knowledge Graphs (KG) to link news events to trends.\n'
         'Framework: Input: Financial News + Knowledge Graph. Model: KDTCN.\n'
         'Advantages: Highly interpretable; can explain *why* a prediction was made. Reacts faster to abrupt news-driven changes.\n'
         'Disadvantages: Complex pipeline utilizing external Knowledge Graphs which are hard to maintain.'),
         
        ('2.5. Sentimental Analysis on Financial News for Stock Price Prediction using DistilBERT',
         'Authors: J. Li et al. (2022)\n'
         'Specialty/Contribution: Demonstrates the power of modern Transformer models (DistilBERT) for extracting high-quality sentiment signals.\n'
         'Framework: NLP Model: DistilBERT. Task: Sentiment Classification.\n'
         'Advantages: Captures nuanced context in language. Computationally more efficient than full BERT.\n'
         'Disadvantages: Often treated as a separate module; not deeply fused with numerical data.'),

        ('3. Comparative Analysis', 'See Table below.'),
        
        ('4. Conclusion and Gap Analysis', 
         'The survey reveals that while significant strides have been made in specific areas—risk assessment (Biswas), optimization (Shi), and explainability (Deng)—there is no single framework that unifies these elements. Existing "Multimodal" systems often rely on static concatenation, failing to adapt when one modality becomes detailed or noisy. Furthermore, most advanced models focus on US markets, ignoring the unique microstructure of emerging markets like India\'s NIFTY 50.\n\n'
         'How we overcome these limitations:\n'
         '1. Dynamic Fusion: Our Adaptive Fusion Gate learns to weight data sources dynamically.\n'
         '2. Holistic Inputs: We integrate 6 distinct sources compared to the standard 2.\n'
         '3. Risk-First Approach: We adopt the dual-head philosophy but enhance it with probabilistic Quantile Loss.')
    ]

    for section_title, section_text in content:
        doc.add_heading(section_title, level=1)
        if section_text:
            p = doc.add_paragraph(section_text)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Add Table
    doc.add_heading('Table 1: Comparative Analysis of Literature', level=2)
    table = doc.add_table(rows=1, cols=6)
    table.style = 'Table Grid'
    
    hdr_cells = table.rows[0].cells
    headers = ['Feature', 'Biswas et al. (2025)', 'Shi et al. (2025)', 'Deng et al. (2019)', 'Li et al. (2022)', 'Proposed Work']
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        # Bold headers
        run = hdr_cells[i].paragraphs[0].runs[0]
        run.font.bold = True

    data = [
        ['Core Feature', 'Dual-Output TCN', 'GA-LSTM-TCN', 'KDTCN (KG)', 'DistilBERT NLP', 'Multimodal TCN + Fusion'],
        ['Data Modalities', 'Numerical Only', 'Numerical Only', 'News + KG + Price', 'Text Only', 'Price+Tech+News+Social+Macro'],
        ['Risk Awareness', 'High (Sharpe)', 'Low', 'Low', 'N/A', 'High (Quantile Loss)'],
        ['Fusion Method', 'N/A', 'Sequential', 'KG Embedding', 'N/A', 'Adaptive Fusion Gate'],
        ['Explainability', 'Medium', 'Low', 'High', 'Medium', 'High (Dashboard)'],
        ['Target Market', 'US Market', 'Global', 'US (DJIA)', 'General', 'Indian NIFTY 50']
    ]

    for row_data in data:
        row_cells = table.add_row().cells
        for i, val in enumerate(row_data):
            row_cells[i].text = val

    doc.save("a:/project/project-final-anish/Paper's/Doc/Literature_Survey.docx")
    print("Literature Survey DOCX generated successfully.")

if __name__ == "__main__":
    create_literature_survey()
