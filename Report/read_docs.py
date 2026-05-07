import docx
import sys

def read_doc(path):
    try:
        doc = docx.Document(path)
        print(f"\n{'='*80}")
        print(f"FILE: {path}")
        print(f"{'='*80}")
        for i, para in enumerate(doc.paragraphs):
            if para.text.strip():
                print(f"[{i}] STYLE={para.style.name!r:40s} TEXT={para.text[:250]!r}")
        print(f"\nTotal tables: {len(doc.tables)}")
        for ti, table in enumerate(doc.tables):
            print(f"\n--- Table {ti} ---")
            for row in table.rows:
                for cell in row.cells:
                    txt = cell.text.strip()
                    if txt:
                        print(f"  Cell: {txt[:100]!r}")
    except Exception as e:
        print(f"ERROR reading {path}: {e}", file=sys.stderr)

read_doc(r'a:\4-2(project)\Gift-Nifty\stock-market-prediction\Report\C14_REPORT_V2.docx')
read_doc(r'a:\4-2(project)\Gift-Nifty\stock-market-prediction\Report\Format.docx')
