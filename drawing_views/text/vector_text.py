"""PDF text layer -> text lines with font information (vector PDFs)."""
from __future__ import annotations
import pymupdf as fitz

_DOCS = {}


def _doc(path):
    d = _DOCS.get(path)
    if d is None:
        d = fitz.open(path)
        _DOCS.clear()
        _DOCS[path] = d
    return d


def layer_lines(page):
    """text lines of the page's text layer: dict(text, bbox (pt, visible page space), font, size, dir).
    A PDF 'line' whose spans are far apart (table rows written as one line) is split at the gaps."""
    if not page.source or not page.source.lower().endswith(".pdf"):
        return [dict(text=t.text, bbox=t.bbox, font=None, size=t.size, dir="h") for t in page.texts]
    p = _doc(page.source)[page.index]
    rot = p.rotation_matrix if p.rotation else None
    out = []
    d = p.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP)
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            dx, dy = ln.get("dir", (1, 0))
            vertical = abs(dy) > abs(dx)
            groups = []
            for sp in ln["spans"]:
                if not sp["text"].strip():
                    if groups:
                        groups[-1]["gap_space"] = True
                    continue
                bb = fitz.Rect(sp["bbox"])
                if rot is not None:
                    bb = bb * rot
                    bb.normalize()
                size = sp.get("size", 0) or (bb.height)
                if groups:
                    g = groups[-1]
                    gb = g["bbox"]
                    gap = (bb.y0 - gb.y1) if vertical else (bb.x0 - gb.x1)
                    if gap <= 1.2 * max(size, 1):
                        sep = " " if (g.get("gap_space") or gap > 0.25 * size) else ""
                        g["text"] += sep + sp["text"].strip()
                        g["bbox"] = gb | bb
                        g["gap_space"] = False
                        continue
                groups.append(dict(text=sp["text"].strip(), bbox=bb, font=sp.get("font"), size=size,
                                   dir="v" if vertical else "h", flags=sp.get("flags")))
            for g in groups:
                r = g["bbox"]
                g["bbox"] = (r.x0, r.y0, r.x1, r.y1)
                g.pop("gap_space", None)
                out.append(g)
    return out
