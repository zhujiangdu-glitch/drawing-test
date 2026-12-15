"""PDF ingestion using PyMuPDF."""
from __future__ import annotations
import re
import numpy as np
import pymupdf as fitz
from .model import PageInput, VectorContent, TextSpan, ImageItem


def _dash_kind(d) -> int:
    if not d:
        return 0
    nums = [float(x) for x in re.findall(r"[-\d.]+", d.split("]")[0])]
    nums = [x for x in nums if x > 0]
    if not nums:
        return 0
    if len(nums) >= 4:
        return 2
    return 1


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0, 1, n + 1)[:, None]
    P = [np.array([p.x, p.y]) for p in (p0, p1, p2, p3)]
    pts = ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t * t * P[2] + (t ** 3) * P[3]
    return pts


def extract_vector(page) -> VectorContent:
    segs, width, color, dash, pid, curve, paths = [], [], [], [], [], [], []
    mat = page.rotation_matrix if page.rotation else None
    for k, d in enumerate(page.get_drawings()):
        typ = d.get("type") or ""
        w = float(d.get("width") or 0.0)
        col = d.get("color") or d.get("fill") or (0, 0, 0)
        col = tuple(col[:3]) if len(col) >= 3 else (col[0],) * 3
        dk = _dash_kind(d.get("dashes"))
        pts_all = []
        n0 = len(segs)

        def add(a, b, is_curve=False):
            if mat is not None:
                a, b = a * mat, b * mat
            segs.append((a.x, a.y, b.x, b.y)); width.append(w); color.append(col)
            dash.append(dk); pid.append(k); curve.append(is_curve)
            pts_all.append((a.x, a.y)); pts_all.append((b.x, b.y))

        for it in d["items"]:
            op = it[0]
            if op == "l":
                add(it[1], it[2])
            elif op == "c":
                pts = _bezier(it[1], it[2], it[3], it[4])
                for a, b in zip(pts[:-1], pts[1:]):
                    add(fitz.Point(*a), fitz.Point(*b), True)
            elif op == "re":
                r = it[1]
                q = [r.tl, r.tr, r.br, r.bl]
                for i in range(4):
                    add(q[i], q[(i + 1) % 4])
            elif op == "qu":
                q = it[1]
                q = [q.ul, q.ur, q.lr, q.ll]
                for i in range(4):
                    add(q[i], q[(i + 1) % 4])
        r = d["rect"]
        if mat is not None:
            r = r * mat
        paths.append(dict(rect=(r.x0, r.y0, r.x1, r.y1), fill="f" in typ, stroke="s" in typ,
                          n_items=len(d["items"]), closed=bool(d.get("closePath")),
                          seg_range=(n0, len(segs)), width=w, color=col))
    segs = np.array(segs, float).reshape(-1, 4)
    return VectorContent(segs=segs, width=np.array(width, float), color=np.array(color, float).reshape(-1, 3),
                         dash=np.array(dash, int), path_id=np.array(pid, int), curve=np.array(curve, bool),
                         paths=paths)


def _rot(page, bb):
    """PyMuPDF returns text/image/drawing coords in the unrotated page space; map to the visible page."""
    if not page.rotation:
        return tuple(bb)
    r = fitz.Rect(bb) * page.rotation_matrix
    r.normalize()
    return (r.x0, r.y0, r.x1, r.y1)


def extract_text(page):
    out = []
    d = page.get_text("dict")
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            for sp in ln["spans"]:
                t = sp.get("text", "")
                if not t.strip():
                    continue
                bb = _rot(page, sp["bbox"])
                out.append(TextSpan(bbox=tuple(bb), text=t, size=float(sp.get("size", 0))))
    return out


def extract_images(page):
    out = []
    for info in page.get_image_info(xrefs=True):
        bb = info.get("bbox")
        if bb:
            out.append(ImageItem(bbox=_rot(page, bb), xref=info.get("xref", 0)))
    return out


def classify_page(page, vc: VectorContent, images) -> str:
    """vector vs raster (scanned) page."""
    area = page.rect.width * page.rect.height
    img_cov = sum(max(0, (i.bbox[2] - i.bbox[0])) * max(0, (i.bbox[3] - i.bbox[1])) for i in images) / area
    n = len(vc.segs)
    if n < 40 and img_cov > 0.3:
        return "raster"
    if img_cov > 0.6 and n < 200:
        return "raster"
    return "vector"


def load_pdf(path, pages=None, force_kind=None):
    doc = fitz.open(path)
    out = []
    for i, page in enumerate(doc):
        if pages is not None and i not in pages:
            continue
        vc = extract_vector(page)
        texts = extract_text(page)
        images = extract_images(page)
        kind = force_kind or classify_page(page, vc, images)

        def render(dpi, _page=page):
            pix = _page.get_pixmap(dpi=int(round(dpi)), alpha=False, colorspace=fitz.csRGB)
            return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()

        out.append(PageInput(index=i, width=page.rect.width, height=page.rect.height, kind=kind,
                             vector=vc, texts=texts, images=images, render=render, source=path))
    return out
