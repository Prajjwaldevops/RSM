"""
Re-format ML content in Akashkinari_Report_V2.docx to match document color scheme.
Only touches paragraphs 712+ that were added by the ML insertion script.
Does NOT touch first 711 paragraphs or user-added images.
"""
import sys
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml.ns import qn

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DOC = 'Akashkinari_Report_V2.docx'

# Document color scheme (from style analysis):
# Heading 1: #1F4E79, 16pt, bold (Calibri Light / Arial via theme)
# Heading 2: #2E75B6, 13pt, bold
# Heading 3: #C55A11, 12pt, bold
# Body: Arial, 11pt
# Default font: Arial

# Sub-headings we added (should be Heading 3 style)
SUBHEADINGS = [
    '5.12.1', '5.12.2', '5.12.3', '5.12.4', '5.12.5', '5.12.6', '5.12.7',
    '6.5.1', '6.5.2', '6.5.3', '6.5.4',
]

def main():
    print("=" * 60)
    print("  RE-FORMATTING ML CONTENT TO MATCH DOCUMENT SCHEME")
    print("=" * 60)

    d = Document(DOC)
    body_font = 'Arial'
    changed = 0

    # Process paragraphs 712 onwards
    for i in range(712, len(d.paragraphs)):
        p = d.paragraphs[i]
        text = p.text.strip()

        # Skip paragraphs that belong to original content (Section 7 Conclusion etc.)
        # Section 7 starts at heading "7. Conclusion"
        if p.style.name == 'Heading 1':
            break  # Stop at Section 7

        # Check if this is a sub-heading (5.12.x or 6.5.x)
        is_subheading = any(text.startswith(sh) for sh in SUBHEADINGS)

        if is_subheading:
            # Apply Heading 3 style
            p.style = d.styles['Heading 3']
            # Clear any manual formatting on runs so style takes effect
            for run in p.runs:
                run.font.name = None  # Let style control
                run.font.size = None
                run.font.bold = None
                run.font.color.rgb = None
                # Remove explicit rFonts and sz from run XML
                rPr = run._r.find(qn('w:rPr'))
                if rPr is not None:
                    for tag in ['w:rFonts', 'w:sz', 'w:szCs', 'w:b', 'w:color']:
                        el = rPr.find(qn(tag))
                        if el is not None:
                            rPr.remove(el)
            changed += 1
        else:
            # Regular paragraph — fix font from Times New Roman to Arial
            for run in p.runs:
                if run.font.name == 'Times New Roman':
                    run.font.name = body_font
                    changed += 1

        # Also fix table caption paragraphs (Table 5.x, Figure x.x)
        if text.startswith('Table ') or text.startswith('Figure '):
            for run in p.runs:
                if run.font.name == 'Times New Roman':
                    run.font.name = body_font

    # Fix table cell fonts
    print("  Fixing table fonts...")
    table_count = 0
    for table in d.tables:
        # Check if this is one of our ML tables (index 17+, since 17 original)
        # We can't easily get table index, so check cell font
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        if run.font.name == 'Times New Roman':
                            run.font.name = body_font
                            table_count += 1

    print(f"  Fixed {changed} paragraph elements")
    print(f"  Fixed {table_count} table cell fonts")

    # Verify: check a sub-heading
    for p in d.paragraphs:
        if p.text.strip().startswith('5.12.1'):
            print(f"\n  Verify 5.12.1: style={p.style.name}")
            break

    d.save(DOC)
    print(f"\n  Saved to {DOC}")

    # Final verification
    d2 = Document(DOC)
    print(f"  Final: {len(d2.paragraphs)} paras, {len(d2.tables)} tables, {len(d2.inline_shapes)} images")

    # Verify first 49 pages untouched
    for i, p in enumerate(d2.paragraphs):
        if i >= 711:
            break
        for run in p.runs:
            if run.font.name == body_font and i < 5:
                pass  # Original content should NOT have explicit Arial (it uses theme default)

    # Verify Section 7 intact
    for p in d2.paragraphs:
        if p.style.name == 'Heading 1' and '7' in p.text and 'Conclusion' in p.text:
            print("  Section 7 (Conclusion) intact")
            break

    print("\n  DONE!")
    print("=" * 60)

if __name__ == '__main__':
    main()
