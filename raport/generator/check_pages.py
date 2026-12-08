"""Verifică PDF-ul: spațiul gol de la sfârșitul fiecărei pagini și randează paginile
ca imagini pentru inspecție.
    raport\\generator\\venv\\Scripts\\python.exe raport\\generator\\check_pages.py raport\\X.pdf dosar_imagini
"""
import os
import sys

import fitz

pdf, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
doc = fitz.open(pdf)
H = doc[0].rect.height
for i, page in enumerate(doc):
    blocks = [b for b in page.get_text("blocks") if b[3] < H - 50]     # fără numărul paginii
    imgs = [page.get_image_bbox(x) for x in page.get_images(full=True)]
    bottoms = [b[3] for b in blocks] + [r.y1 for r in imgs if r.is_valid]
    low = max(bottoms) if bottoms else 0
    gap = (H - 57 - low) / (H - 114) * 100
    nxt = doc[i + 1].get_text("text").strip().split("\n")[0][:50] if i + 1 < len(doc) else ""
    first = page.get_text("text").strip().split("\n")[0][:50]
    flag = " <<< GOL" if gap > 18 else ""
    print(f"p{i + 1:02d} gol {gap:4.0f}%  incepe: {first!r:52} urm: {nxt!r}{flag}")
    page.get_pixmap(dpi=55).save(os.path.join(out, f"p{i + 1:02d}.png"))
