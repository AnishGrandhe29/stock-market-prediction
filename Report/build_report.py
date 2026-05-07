"""
MASTER REPORT GENERATOR
Run: python build_report.py
Produces: final project report.docx
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# ── patch gen_report to wire in all chapter builders ─────────────────────────
import gen_report
from gen_sections1 import (build_toc, build_list_of_figures,
                            build_list_of_tables, build_list_of_abbreviations)
from gen_ch12  import build_chapter1, build_chapter2
from gen_ch3   import build_chapter3
from gen_ch4   import build_chapter4
from gen_ch5   import build_chapter5
from gen_ch6   import build_chapter6, build_references, build_appendix

gen_report.build_toc                   = build_toc
gen_report.build_list_of_figures       = build_list_of_figures
gen_report.build_list_of_tables        = build_list_of_tables
gen_report.build_list_of_abbreviations = build_list_of_abbreviations
gen_report.build_chapter1              = build_chapter1
gen_report.build_chapter2              = build_chapter2
gen_report.build_chapter3              = build_chapter3
gen_report.build_chapter4              = build_chapter4
gen_report.build_chapter5              = build_chapter5
gen_report.build_chapter6              = build_chapter6
gen_report.build_references            = build_references
gen_report.build_appendix              = build_appendix

if __name__ == "__main__":
    gen_report.build()
    print("Done! File saved as: final project report.docx")
