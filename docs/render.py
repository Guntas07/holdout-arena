"""Optional PDF build. Run from the repository root with reportlab installed."""
from pathlib import Path
import os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

font = os.environ.get("ARENA_FONT", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf")
pdfmetrics.registerFont(TTFont("Serif", font))

base = Path(__file__).resolve().parent
pdf = Canvas(str(base.parent / "Holdout-Arena.pdf"), pagesize=(612, 792), invariant=1)
pdf.setAuthor("Holdout")
y = 740
for row in (base / "brief.md").read_text(encoding="utf-8").splitlines():
    size, step, x = 12.3, 16, 50
    if row.startswith("# "):
        row = row[2:]
        size, step = 22, 25
        pdf.setTitle(row)
    elif row.startswith("## "):
        row = row[3:]
        size, step = 15, 19
    elif not row:
        y -= 11
        continue
    elif row.startswith("  "):
        row = row.strip()
        x += 7
    if pdf.stringWidth(row, "Serif", size) + x > 568 or y < 36:
        raise ValueError(f"Text outside page margins: {row}")
    pdf.setFont("Serif", size)
    pdf.drawString(x, y, row)
    y -= step
pdf.save()
