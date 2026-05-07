"""
Report sections: TOC, Lists, Chapters 1-3
Appended to gen_report.py logic
"""
from docx.shared import Pt, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# This file provides the remaining build_* functions.
# Import gen_report and call build() to produce the document.

# ── TABLE OF CONTENTS ─────────────────────────────────────────────────────────

def build_toc(doc):
    from gen_report import add_heading, add_paragraph, add_page_break, set_font
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    add_heading(doc, "TABLE OF CONTENTS", 1)
    add_paragraph(doc, "", space_after=4)

    entries = [
        ("", "Declaration", "ii"),
        ("", "Bonafide Certificate", "iv"),
        ("", "Acknowledgement", "vi"),
        ("", "Abstract", "vii"),
        ("", "Table of Contents", "viii"),
        ("", "List of Figures", "ix"),
        ("", "List of Tables", "x"),
        ("", "List of Abbreviations", "xii"),
        ("Chapter 1", "Introduction", "1"),
        ("1.1", "Background", "2"),
        ("1.2", "Problem Statement", "3"),
        ("1.3", "Motivation", "5"),
        ("1.4", "Scope and Objectives", "7"),
        ("1.5", "Methodology Overview", "9"),
        ("1.6", "Report Organization", "10"),
        ("Chapter 2", "Literature Survey", "12"),
        ("2.1", "Introduction", "12"),
        ("2.2", "Existing Systems / Related Work", "13"),
        ("2.3", "Limitations of Existing Systems", "22"),
        ("2.4", "Motivation for Proposed System", "24"),
        ("2.5", "Summary", "25"),
        ("Chapter 3", "Implementation", "26"),
        ("3.1", "Introduction", "26"),
        ("3.2", "Tools and Platforms", "27"),
        ("3.3", "Proposed Methodology", "28"),
        ("3.4", "Algorithm/Mathematical Modelling", "32"),
        ("3.5", "System Workflow / Process Flow", "36"),
        ("Chapter 4", "Experimentation", "38"),
        ("4.1", "System Configuration", "38"),
        ("4.2", "Dataset Description", "39"),
        ("4.3", "Evaluation Metrics", "41"),
        ("Chapter 5", "Results and Discussion", "43"),
        ("5.1", "Result Analysis", "43"),
        ("5.2", "Output Screenshots", "48"),
        ("Chapter 6", "Conclusions and Future Scope", "52"),
        ("6.1", "Conclusions", "52"),
        ("6.2", "Future Scope", "54"),
        ("", "References", "56"),
        ("", "Appendix", "59"),
    ]

    table = doc.add_table(rows=len(entries), cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, (num, title, page) in enumerate(entries):
        row = table.rows[i]
        is_chapter = num.startswith("Chapter")
        is_main = is_chapter or (num == "" and title in
            ["References","Appendix","List of Figures","List of Tables",
             "List of Abbreviations","Table of Contents","Declaration",
             "Bonafide Certificate","Acknowledgement","Abstract"])

        for ci, val in enumerate([num, title, page]):
            cell = row.cells[ci]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < 2 else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)
            run.bold = is_main

    # Column widths
    for row in table.rows:
        row.cells[0].width = Inches(1.2)
        row.cells[1].width = Inches(3.8)
        row.cells[2].width = Inches(0.6)

    add_page_break(doc)


# ── LIST OF FIGURES ───────────────────────────────────────────────────────────

def build_list_of_figures(doc):
    from gen_report import add_heading, add_paragraph, add_page_break
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, Inches

    add_heading(doc, "LIST OF FIGURES", 1)
    add_paragraph(doc, "", space_after=4)

    figures = [
        ("Figure 1.1", "High-level overview of the NIFTY 50 Prediction System", "2"),
        ("Figure 1.2", "GIFT NIFTY overnight gap signal and NIFTY opening price correlation", "6"),
        ("Figure 2.1", "Comparison of classical vs. deep learning approaches for time-series forecasting", "13"),
        ("Figure 2.2", "LSTM vanishing gradient problem visualization", "16"),
        ("Figure 2.3", "TCN dilated causal convolution receptive field", "17"),
        ("Figure 2.4", "Transformer self-attention mechanism", "18"),
        ("Figure 3.1", "End-to-end system architecture of the proposed application", "28"),
        ("Figure 3.2", "Data flow diagram — from raw source to prediction output", "29"),
        ("Figure 3.3", "Feature engineering pipeline stages (11 stages)", "30"),
        ("Figure 3.4", "ACMI++ multimodal deep learning architecture", "31"),
        ("Figure 3.5", "TCN (Temporal Convolutional Network) block with dilated causal convolution", "32"),
        ("Figure 3.6", "Transformer Encoder with positional embeddings", "33"),
        ("Figure 3.7", "Cross-Modal Fusion attention mechanism (4 modalities)", "34"),
        ("Figure 3.8", "OvernightEncoder architecture with quality-gated output", "35"),
        ("Figure 3.9", "Regime Engine classification into 5 market states", "35"),
        ("Figure 3.10", "SHAP explainability pipeline", "36"),
        ("Figure 3.11", "FastAPI backend route hierarchy", "37"),
        ("Figure 3.12", "Next.js frontend dashboard layout", "37"),
        ("Figure 3.13", "System workflow / process flow diagram", "38"),
        ("Figure 4.1", "Anti-lookahead GIFT NIFTY gap feature construction", "40"),
        ("Figure 4.2", "StandardScaler normalization and ±5 clipping", "41"),
        ("Figure 5.1", "Training and validation loss curves over 50 epochs", "44"),
        ("Figure 5.2", "Direction accuracy over training epochs", "44"),
        ("Figure 5.3", "Prediction vs. actual NIFTY opening values (test set sample)", "45"),
        ("Figure 5.4", "SHAP feature importance bar chart — top 10 features", "46"),
        ("Figure 5.5", "Modality attention weights visualization (4 modalities)", "46"),
        ("Figure 5.6", "Confidence interval chart for 1-day, 5-day, 20-day, 60-day horizons", "47"),
        ("Figure 5.7", "NIFTY 50 Prediction Dashboard — Main screen", "48"),
        ("Figure 5.8", "XAI Explainability Panel — SHAP and modality weights", "49"),
        ("Figure 5.9", "TradingView-style OHLCV chart with AI prediction overlay", "50"),
        ("Figure 5.10", "Prediction history page with direction accuracy metrics", "51"),
    ]

    table = doc.add_table(rows=len(figures), cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (num, title, page) in enumerate(figures):
        row = table.rows[i]
        for ci, val in enumerate([num, title, page]):
            cell = row.cells[ci]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < 2 else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(11)
    for row in table.rows:
        row.cells[0].width = Inches(1.3)
        row.cells[1].width = Inches(4.0)
        row.cells[2].width = Inches(0.5)
    add_page_break(doc)


# ── LIST OF TABLES ────────────────────────────────────────────────────────────

def build_list_of_tables(doc):
    from gen_report import add_heading, add_paragraph, add_page_break
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, Inches

    add_heading(doc, "LIST OF TABLES", 1)
    add_paragraph(doc, "", space_after=4)

    tables = [
        ("Table 2.1", "Comparative survey of stock prediction approaches", "22"),
        ("Table 2.2", "Limitations of surveyed research methods", "23"),
        ("Table 3.1", "Technical indicator feature set (42 features)", "30"),
        ("Table 3.2", "GIFT NIFTY overnight feature set (7 features)", "31"),
        ("Table 3.3", "Macro feature set (4 features)", "31"),
        ("Table 3.4", "ACMI++ model hyperparameter configuration", "32"),
        ("Table 3.5", "REST API endpoints and their descriptions", "37"),
        ("Table 3.6", "Frontend page and component structure", "38"),
        ("Table 4.1", "Software requirements", "38"),
        ("Table 4.2", "Hardware requirements", "39"),
        ("Table 4.3", "Training dataset statistics", "39"),
        ("Table 5.1", "Prediction accuracy metrics — GIFT baseline vs ACMI++", "43"),
        ("Table 5.2", "Baseline vs. ACMI++ model comparison", "44"),
        ("Table 5.3", "SHAP feature importance — top 10 features", "46"),
        ("Table 5.4", "API performance testing results", "47"),
        ("Table 5.5", "Frontend rendering performance metrics", "47"),
        ("Table 5.6", "Feature comparison: Existing systems vs. proposed system", "51"),
    ]

    table = doc.add_table(rows=len(tables), cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (num, title, page) in enumerate(tables):
        row = table.rows[i]
        for ci, val in enumerate([num, title, page]):
            cell = row.cells[ci]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < 2 else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(11)
    for row in table.rows:
        row.cells[0].width = Inches(1.3)
        row.cells[1].width = Inches(4.0)
        row.cells[2].width = Inches(0.5)
    add_page_break(doc)


# ── LIST OF ABBREVIATIONS ─────────────────────────────────────────────────────

def build_list_of_abbreviations(doc):
    from gen_report import add_heading, add_paragraph, add_page_break
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, Inches

    add_heading(doc, "LIST OF ABBREVIATIONS", 1)
    add_paragraph(doc, "", space_after=4)

    abbrs = [
        ("ACMI++", "Adaptive Cross-Modal Integration Plus Plus"),
        ("ADX",    "Average Directional Index"),
        ("API",    "Application Programming Interface"),
        ("ARIMA",  "Auto-Regressive Integrated Moving Average"),
        ("ATR",    "Average True Range"),
        ("BB",     "Bollinger Bands"),
        ("CNN",    "Convolutional Neural Network"),
        ("CORS",   "Cross-Origin Resource Sharing"),
        ("CPU",    "Central Processing Unit"),
        ("DB",     "Database"),
        ("DL",     "Deep Learning"),
        ("EMA",    "Exponential Moving Average"),
        ("GELU",   "Gaussian Error Linear Unit"),
        ("GIFT",   "Gujarat International Finance Tec-City"),
        ("GNN",    "Graph Neural Network"),
        ("GPU",    "Graphics Processing Unit"),
        ("HTTP",   "Hypertext Transfer Protocol"),
        ("JWT",    "JSON Web Token"),
        ("LSTM",   "Long Short-Term Memory"),
        ("MACD",   "Moving Average Convergence Divergence"),
        ("MAE",    "Mean Absolute Error"),
        ("MAPE",   "Mean Absolute Percentage Error"),
        ("ML",     "Machine Learning"),
        ("MLP",    "Multi-Layer Perceptron"),
        ("NIFTY",  "National Index Fifty"),
        ("NSE",    "National Stock Exchange"),
        ("OBV",    "On-Balance Volume"),
        ("OHLCV",  "Open, High, Low, Close, Volume"),
        ("REST",   "Representational State Transfer"),
        ("RMSE",   "Root Mean Square Error"),
        ("RNN",    "Recurrent Neural Network"),
        ("RSI",    "Relative Strength Index"),
        ("SEBI",   "Securities and Exchange Board of India"),
        ("SHAP",   "SHapley Additive exPlanations"),
        ("TCN",    "Temporal Convolutional Network"),
        ("TF",     "Transformer"),
        ("UI",     "User Interface"),
        ("VIX",    "Volatility Index"),
        ("XAI",    "Explainable Artificial Intelligence"),
    ]

    table = doc.add_table(rows=len(abbrs), cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (abbr, full) in enumerate(abbrs):
        row = table.rows[i]
        p0 = row.cells[0].paragraphs[0]
        r0 = p0.add_run(abbr)
        r0.font.name = "Times New Roman"; r0.font.size = Pt(11); r0.bold = True
        p1 = row.cells[1].paragraphs[0]
        r1 = p1.add_run(full)
        r1.font.name = "Times New Roman"; r1.font.size = Pt(11)
    for row in table.rows:
        row.cells[0].width = Inches(1.5)
        row.cells[1].width = Inches(4.3)
    add_page_break(doc)
