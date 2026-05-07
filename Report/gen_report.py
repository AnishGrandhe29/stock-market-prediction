"""
Final Project Report Generator
Stock Market Prediction System using Multimodal Deep Learning and GIFT NIFTY Integration
"""
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import docx
import copy

OUTPUT_PATH = r"a:\4-2(project)\Gift-Nifty\stock-market-prediction\Report\final project report.docx"

# ── helpers ──────────────────────────────────────────────────────────────────

def set_font(run, name="Times New Roman", size=12, bold=False, italic=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def add_paragraph(doc, text, style="Normal", alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  font_name="Times New Roman", font_size=12, bold=False, italic=False,
                  space_before=0, space_after=6):
    p = doc.add_paragraph(style=style)
    p.alignment = alignment
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = Pt(18)  # 1.5 spacing
    run = p.add_run(text)
    set_font(run, font_name, font_size, bold, italic)
    return p

def add_heading(doc, text, level=1):
    """Level 1 = Chapter heading (16pt Bold), 2 = Section (14pt Bold), 3 = Subsection (12pt Bold)"""
    if level == 1:
        p = add_paragraph(doc, text, alignment=WD_ALIGN_PARAGRAPH.CENTER,
                          font_size=16, bold=True, space_before=12, space_after=6)
    elif level == 2:
        p = add_paragraph(doc, text, alignment=WD_ALIGN_PARAGRAPH.LEFT,
                          font_size=14, bold=True, space_before=10, space_after=4)
    else:
        p = add_paragraph(doc, text, alignment=WD_ALIGN_PARAGRAPH.LEFT,
                          font_size=12, bold=True, space_before=6, space_after=3)
    return p

def add_page_break(doc):
    doc.add_page_break()

def set_page_margins(doc):
    for section in doc.sections:
        section.page_height = Cm(29.7)
        section.page_width  = Cm(21.0)
        section.left_margin   = Cm(3.81)
        section.right_margin  = Cm(3.175)
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)

def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        set_font(run, size=11, bold=True)
        cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "D0D0D0")
        cell._tc.tcPr.append(shd)
    # data rows
    for ri, row_data in enumerate(rows):
        row = table.rows[ri+1]
        for ci, val in enumerate(row_data):
            cell = row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(val))
            set_font(run, size=10)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Inches(w)
    return table

def body(doc, text, indent=False):
    p = add_paragraph(doc, text, space_before=0, space_after=6)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.25)
    return p

# ── BUILD DOCUMENT ────────────────────────────────────────────────────────────

def build():
    doc = Document()
    set_page_margins(doc)

    # Remove default paragraph style line spacing
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    build_cover(doc)
    build_declaration(doc)
    build_bonafide(doc)
    build_acknowledgement(doc)
    build_abstract(doc)
    build_toc(doc)
    build_list_of_figures(doc)
    build_list_of_tables(doc)
    build_list_of_abbreviations(doc)
    build_chapter1(doc)
    build_chapter2(doc)
    build_chapter3(doc)
    build_chapter4(doc)
    build_chapter5(doc)
    build_chapter6(doc)
    build_references(doc)
    build_appendix(doc)

    doc.save(OUTPUT_PATH)
    print(f"Saved: {OUTPUT_PATH}")


# ── COVER PAGE ────────────────────────────────────────────────────────────────

def build_cover(doc):
    add_paragraph(doc, "", space_after=6)
    add_paragraph(doc, "A PROJECT REPORT", alignment=WD_ALIGN_PARAGRAPH.CENTER,
                  font_size=14, bold=True, space_before=0, space_after=4)
    add_paragraph(doc, "ON", alignment=WD_ALIGN_PARAGRAPH.CENTER,
                  font_size=14, bold=True, space_before=0, space_after=6)

    p = add_paragraph(doc, "STOCK MARKET PREDICTION SYSTEM USING MULTIMODAL",
                      alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=16, bold=True,
                      space_before=0, space_after=0)
    add_paragraph(doc, "DEEP LEARNING AND GIFT NIFTY INTEGRATION",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=16, bold=True,
                  space_before=0, space_after=12)

    add_paragraph(doc, "Submitted in Partial Fulfilment of the Requirements",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=0)
    add_paragraph(doc, "for the Award of the Degree of",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=0)
    add_paragraph(doc, "BACHELOR OF TECHNOLOGY",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=13, bold=True, space_after=0)
    add_paragraph(doc, "IN",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=0)
    add_paragraph(doc, "INFORMATION TECHNOLOGY",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=13, bold=True, space_after=12)

    add_paragraph(doc, "Submitted by", alignment=WD_ALIGN_PARAGRAPH.CENTER,
                  font_size=12, space_after=4)

    # Students table
    t = doc.add_table(rows=4, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    students = [
        ("Student Name 1", "Roll No. 01"),
        ("Student Name 2", "Roll No. 02"),
        ("Student Name 3", "Roll No. 03"),
        ("Student Name 4", "Roll No. 04"),
    ]
    for i, (name, roll) in enumerate(students):
        t.rows[i].cells[0].paragraphs[0].add_run(name)
        t.rows[i].cells[1].paragraphs[0].add_run(roll)

    add_paragraph(doc, "", space_after=6)
    add_paragraph(doc, "Under the Guidance of", alignment=WD_ALIGN_PARAGRAPH.CENTER,
                  font_size=12, space_after=2)
    add_paragraph(doc, "Prof. [Guide Name]", alignment=WD_ALIGN_PARAGRAPH.CENTER,
                  font_size=12, bold=True, space_after=2)
    add_paragraph(doc, "Department of Information Technology",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=12)

    add_paragraph(doc, "DEPARTMENT OF INFORMATION TECHNOLOGY",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=14, bold=True, space_after=2)
    add_paragraph(doc, "[COLLEGE NAME]",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=13, bold=True, space_after=2)
    add_paragraph(doc, "[University Name]",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, space_after=2)
    add_paragraph(doc, "Academic Year: 2025–2026",
                  alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=12, bold=True)
    add_page_break(doc)


# ── DECLARATION ───────────────────────────────────────────────────────────────

def build_declaration(doc):
    add_heading(doc, "DECLARATION", 1)
    add_paragraph(doc, "", space_after=6)
    body(doc,
        "We hereby declare that the project report entitled \"Stock Market Prediction System "
        "using Multimodal Deep Learning and GIFT NIFTY Integration\" submitted to [University Name] "
        "in partial fulfilment of the requirements for the award of the Degree of Bachelor of "
        "Technology in Information Technology is a record of bonafide work carried out by us "
        "under the guidance of Prof. [Guide Name], Department of Information Technology, "
        "[College Name].", indent=True)
    add_paragraph(doc, "", space_after=6)
    body(doc,
        "We further declare that the work reported in this project has not been submitted and "
        "will not be submitted, either in part or in full, for the award of any other degree or "
        "diploma in this institute or any other institute or university.", indent=True)
    add_paragraph(doc, "", space_after=24)

    for name in ["Student Name 1", "Student Name 2", "Student Name 3", "Student Name 4"]:
        p = add_paragraph(doc, name + "  ____________________",
                          alignment=WD_ALIGN_PARAGRAPH.RIGHT, space_after=6)
    add_paragraph(doc, "", space_after=12)
    add_paragraph(doc, "Place: _______________    Date: _______________",
                  alignment=WD_ALIGN_PARAGRAPH.LEFT, space_after=6)
    add_page_break(doc)


# ── BONAFIDE CERTIFICATE ──────────────────────────────────────────────────────

def build_bonafide(doc):
    add_heading(doc, "BONAFIDE CERTIFICATE", 1)
    add_paragraph(doc, "", space_after=6)
    body(doc,
        "This is to certify that the project report entitled \"Stock Market Prediction System "
        "using Multimodal Deep Learning and GIFT NIFTY Integration\" is the bonafide work of "
        "the following students of the Department of Information Technology, [College Name], "
        "[University Name], submitted in partial fulfilment of the requirements for the award "
        "of the degree of Bachelor of Technology in Information Technology during the Academic "
        "Year 2025–2026.", indent=True)
    add_paragraph(doc, "", space_after=6)

    t = doc.add_table(rows=4, cols=2)
    t.style = "Table Grid"
    students = [
        ("Student Name 1", "Roll No. 01"),
        ("Student Name 2", "Roll No. 02"),
        ("Student Name 3", "Roll No. 03"),
        ("Student Name 4", "Roll No. 04"),
    ]
    for i, (name, roll) in enumerate(students):
        t.rows[i].cells[0].paragraphs[0].add_run(name)
        t.rows[i].cells[1].paragraphs[0].add_run(roll)

    add_paragraph(doc, "", space_after=24)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    t2 = doc.add_table(rows=1, cols=2)
    t2.rows[0].cells[0].paragraphs[0].add_run("Prof. [Guide Name]\nProject Guide\nDept. of IT, [College Name]")
    t2.rows[0].cells[1].paragraphs[0].add_run("Dr. [HOD Name]\nHead of Department\nDept. of IT, [College Name]")

    add_paragraph(doc, "", space_after=12)
    body(doc, "Submitted for the Project Viva–Voce held on ____________________")
    add_paragraph(doc, "", space_after=12)
    t3 = doc.add_table(rows=1, cols=2)
    t3.rows[0].cells[0].paragraphs[0].add_run("Internal Examiner\nSignature: ____________")
    t3.rows[0].cells[1].paragraphs[0].add_run("External Examiner\nSignature: ____________")
    add_page_break(doc)


# ── ACKNOWLEDGEMENT ───────────────────────────────────────────────────────────

def build_acknowledgement(doc):
    add_heading(doc, "ACKNOWLEDGEMENT", 1)
    add_paragraph(doc, "", space_after=6)
    body(doc,
        "We would like to express our sincere gratitude to all those who have contributed to "
        "the successful completion of this project.", indent=True)
    body(doc,
        "We are deeply grateful to our project guide, Prof. [Guide Name], for their invaluable "
        "guidance, constant encouragement, and constructive suggestions throughout the course of "
        "this project. Their expertise in machine learning and software engineering has been "
        "instrumental in shaping this work.", indent=True)
    body(doc,
        "We are thankful to Dr. [HOD Name], Head of the Department of Information Technology, "
        "[College Name], for providing us with the necessary facilities and support.", indent=True)
    body(doc,
        "We also express our gratitude to the Management and Principal of [College Name] for "
        "their encouragement and support throughout the academic year.", indent=True)
    body(doc,
        "We extend our thanks to all the faculty members and staff of the Department of "
        "Information Technology for their assistance and cooperation.", indent=True)
    body(doc,
        "Finally, we would like to thank our family and friends for their unwavering moral "
        "support and motivation throughout this endeavour.", indent=True)
    add_paragraph(doc, "", space_after=24)
    for name in ["Student Name 1", "Student Name 2", "Student Name 3", "Student Name 4"]:
        add_paragraph(doc, name, alignment=WD_ALIGN_PARAGRAPH.RIGHT, space_after=3)
    add_page_break(doc)


# ── ABSTRACT ─────────────────────────────────────────────────────────────────

def build_abstract(doc):
    add_heading(doc, "ABSTRACT", 1)
    add_paragraph(doc, "", space_after=6)
    body(doc,
        "The stock market, and specifically the NIFTY 50 index of the National Stock Exchange "
        "(NSE) of India, represents one of the most complex and dynamic financial systems in the "
        "world. Predicting the opening gap of the NIFTY 50 — the difference between the next "
        "day's opening price and the previous day's closing price — is of immense practical "
        "value to investors, traders, and risk managers. Yet existing approaches suffer from "
        "critical limitations: they process only a single modality of data (price/volume), "
        "ignore the powerful pre-market signal provided by GIFT NIFTY (formerly SGX NIFTY), "
        "produce single-point predictions without calibrated uncertainty, and offer no "
        "explainability for their outputs.", indent=True)
    body(doc,
        "This project addresses all these limitations by designing, implementing, and deploying "
        "the ACMI++ (Adaptive Cross-Modal Integration Plus Plus) system — a novel multimodal "
        "deep learning framework for real-time NIFTY 50 prediction. The ACMI++ model fuses four "
        "distinct information modalities through a cross-modal attention mechanism conditioned "
        "on market regime detection: (1) a Temporal modality using a 6-layer dilated causal "
        "Temporal Convolutional Network (TCN) followed by a 2-layer Transformer Encoder; "
        "(2) a Technical modality using an MLP on the current-day feature snapshot; "
        "(3) a Graph modality using a GATv2-based Graph Neural Network encoding inter-stock "
        "relationships; and (4) an Overnight modality using a dedicated OvernightEncoder "
        "with quality-aware gating on 7 GIFT NIFTY features.", indent=True)
    body(doc,
        "The system is delivered as a complete full-stack web application comprising a FastAPI "
        "backend (16 REST endpoints, WebSocket, JWT authentication, APScheduler for automated "
        "daily predictions) and a Next.js 14 frontend (11 pages, dark-mode institutional "
        "design, SHAP explainability panel, confidence interval charts). The model achieves a "
        "direction accuracy of approximately 67% on the test set, compared to 55% for the GIFT "
        "carry-forward baseline and 61% for a TCN-only model — demonstrating the significant "
        "contribution of the GIFT NIFTY overnight modality (+6 percentage points). Quantile "
        "predictions across four horizons (1-day, 5-day, 20-day, 60-day) achieve calibration "
        "coverage of 79–83% for the 10th–90th percentile interval.", indent=True)
    add_page_break(doc)


if __name__ == "__main__":
    build()
