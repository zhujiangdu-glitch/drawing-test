"""Raster pipeline v2 for real scanned / plotted drawings (JPG, PNG, scanned PDF).

Design (no line-weight assumption: many plots have almost equal thick/thin widths):
  1. binarize, deskew, inner frame; drop frame band, zone ticks, outside margin
  2. two-pass OCR (0 deg + 90 deg) -> text lines (Chinese + digits)
  3. non-drawing regions: frame-attached grid tables (title block, parameter table, corner boxes),
     big filled blobs (redaction boxes), note blocks (技术要求 / 其余 / numbered note lines)
  4. annotation primitives: arrowheads -> dimension lines + extension lines, leaders ending at text,
     GD&T frames (small ruled boxes with text), text
  5. geometry = remaining ink -> clusters -> views
  6. annotation attribution (shared attribute_raster) -> main bbox = geometry + own annotations
"""
from __future__ import annotations
import os
import re
import numpy as np
import cv2
from .config import Config
from .geometry import box_union, box_gap, box_inter_area, box_area, UnionFind
from .layout import detect_frame_from_lines
from .ingest.model import TextSpan
from .textutil import merge_lines
from . import views as V
from .raster_pipeline import binarize, estimate_skew, axis_lines, get_ocr, _xf_box

CJK = re.compile(r"[\u4e00-\u9fff]")
NOTE_KEYS = re.compile(r"(技术要求|其余|未注|注[:：]|说明)")
LABEL_KEYS = re.compile(r"^\s*(([A-Z]\s*[-–—]\s*[A-Z])|([A-Z]\s*向.*)|(.*放大.*)|(局部.*)|(.*剖.*)|"
                        r"(.*视图.*)|([IVX]{1,4}|[ⅠⅡⅢⅣⅤⅥ])|(.*修形.*)|(.*修缘.*)|(详图.*)|(.*比例.*))\s*$")


# ----------------------------------------------------------------------------------------- OCR
def ocr_two_pass(gray):
    """OCR at 0 deg and on the image rotated 90 deg (vertical dimension texts), merged.
    Set DV_OCR_CACHE=<dir> to cache results per image (development)."""
    import os, hashlib, pickle
    cdir = os.environ.get("DV_OCR_CACHE")
    if cdir:
        key = hashlib.md5(gray.tobytes()).hexdigest()
        fp = os.path.join(cdir, key + ".pkl")
        if os.path.exists(fp):
            return pickle.load(open(fp, "rb"))
        r = _ocr_two_pass(gray)
        os.makedirs(cdir, exist_ok=True)
        pickle.dump(r, open(fp, "wb"))
        return r
    return _ocr_two_pass(gray)


def _ocr_two_pass(gray):
    ocr = get_ocr()
    H, W = gray.shape
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = []
    res, _ = ocr(bgr)
    for box, txt, sc in (res or []):
        b = np.array(box, float)
        out.append(dict(bbox=np.array([b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()]),
                        text=txt, score=float(sc), rot=0))
    rot = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    res, _ = ocr(rot)
    for box, txt, sc in (res or []):
        b = np.array(box, float)
        xs, ys = b[:, 1], H - 1 - b[:, 0]
        out.append(dict(bbox=np.array([xs.min(), ys.min(), xs.max(), ys.max()]), text=txt, score=float(sc), rot=90))
    # a 90-deg result is only trusted for tall boxes (vertical text); a 0-deg result for wide boxes
    keep = []
    for t in out:
        w, h = t["bbox"][2] - t["bbox"][0], t["bbox"][3] - t["bbox"][1]
        vertical = h > 1.3 * w
        t["vertical"] = vertical
        if t["rot"] == 90 and not vertical and len(t["text"]) > 1:
            continue
        if t["rot"] == 0 and vertical and len(t["text"]) > 2 and not CJK.search(t["text"]):
            t["score"] *= 0.8          # 0-deg reading of vertical text is usually garbled
        keep.append(t)
    keep.sort(key=lambda t: -(t["score"] + 0.02 * len(t["text"])))
    final = []
    for t in keep:
        dup = False
        for f in final:
            ia = box_inter_area(t["bbox"], f["bbox"])
            if ia > 0.5 * min(box_area(t["bbox"]), box_area(f["bbox"])):
                f["bbox"] = box_union([f["bbox"], t["bbox"]]) if ia > 0.8 * box_area(t["bbox"]) else f["bbox"]
                dup = True
                break
        if not dup:
            final.append(t)
    return [TextSpan(bbox=tuple(float(v) for v in t["bbox"]), text=t["text"],
                     size=float(min(t["bbox"][2] - t["bbox"][0], t["bbox"][3] - t["bbox"][1])), source="ocr")
            for t in final if t["score"] >= 0.5]


def _glyph_img(ink, box, n=32):
    """normalised glyph signature: tight crop stretched to n x n (aspect differs between text sizes),
    strokes thickened and blurred so thin single-stroke fonts still correlate."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    sub = ink[max(0, y0):y1, max(0, x0):x1]
    if sub.size == 0 or sub.sum() == 0:
        return None
    ys, xs = np.nonzero(sub)
    sub = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    sub = cv2.dilate(sub, np.ones((3, 3), np.uint8))
    g = cv2.resize(sub, (n, n), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (7, 7), 0)
    g -= g.mean()
    nn = np.linalg.norm(g)
    return g / nn if nn > 0 else None


def _indicator_desc(letter, attr):
    letter = (letter or "").strip()
    for a_ in attr:
        lab = (a_.get("label") or "").strip()
        if letter and letter != "?" and re.match(rf"^{re.escape(letter)}\s*([向\-–]|$)", lab):
            return f"{letter}: view-direction / section indicator for view '{lab}'"
    return f"{letter or '?'}: view-direction / section indicator"


def _read_indicator_letters(texts, view_label, ink):
    """placeholder glyphs ("?") next to arrows: compare with the leading letter of view labels on the same
    page (K向, A-A ...), whose glyph the OCR did read; same drafter, same font."""
    refs = []
    for vi, ids in view_label.items():
        for i in ids:
            t = texts[i]
            m = re.match(r"\s*([A-Z])", t.text)
            if not m:
                continue
            b = [int(round(v)) for v in t.bbox]
            sub = ink[b[1]:b[3], b[0]:b[2]].astype(np.uint8)
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            if n_ < 2:
                continue
            ks = sorted(range(1, n_), key=lambda k: st_[k][0])
            ks = [k for k in ks if st_[k][4] >= 10]
            if not ks:
                continue
            x0 = st_[ks[0]][0]
            x1 = x0 + st_[ks[0]][2]
            for k in ks[1:]:                      # pieces of the same letter overlap it in x
                if st_[k][0] < x1 - 1:
                    x1 = max(x1, st_[k][0] + st_[k][2])
            g = _glyph_img(ink, (b[0] + x0, b[1], b[0] + x1, b[3]))
            if g is not None:
                refs.append((m.group(1), g))
    if not refs:
        return
    for t in texts:
        if t.text != "?" or getattr(t, "source", "") != "glyph":
            continue
        g = _glyph_img(ink, t.bbox)
        if g is None:
            continue
        sc = {}
        for ch, rg in refs:
            sc[ch] = max(sc.get(ch, -1.0), float((rg * g).sum()))
        order = sorted(sc.items(), key=lambda kv: -kv[1])
        if order[0][1] >= 0.7 and (len(order) == 1 or order[0][1] - order[1][1] >= 0.15):
            t.text = order[0][0]


# ----------------------------------------------------------------------------------------- tables
def frame_attached_tables(ink, frame, Spx, band):
    """Grid tables attached to the frame (title block, parameter table, corner boxes).

    Closed white cells formed by long axis lines are grown from the frame border: a cell joins the
    table when it is rectangular and touches the frame or an already accepted cell. Cells of the
    drawing area (the huge background component) are never accepted."""
    H, W = ink.shape
    fx0, fy0, fx1, fy1 = [int(round(v)) for v in frame]
    L = max(25, int(0.012 * Spx))
    hm = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    vm = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    lines = ((hm | vm) > 0).astype(np.uint8)
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cv2.rectangle(lines, (fx0, fy0), (fx1, fy1), 1, max(3, band // 2))
    inside = np.zeros_like(lines)
    inside[fy0:fy1 + 1, fx0:fx1 + 1] = 1
    bg = ((lines == 0) & (inside > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if n <= 1:
        return np.zeros_like(ink), []
    main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    farea = (fx1 - fx0) * (fy1 - fy0)
    tol = max(8, int(0.004 * Spx))             # cell-to-cell (one ruling line apart)
    tol_e = max(6, int(0.003 * Spx))           # cell-to-frame: must share the frame line itself
    cells = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if k == main or a < 60 or w < 8 or h < 8:
            continue
        if a > 0.15 * farea:
            continue
        sub = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = max(cv2.contourArea(c) for c in cs) if cs else 0
        rect = filled / max(1.0, w * h)
        cells.append(dict(k=k, box=np.array([x, y, x + w, y + h], float), rect=rect))
    acc = set()
    edge = lambda b: (b[0] <= fx0 + tol_e or b[1] <= fy0 + tol_e or b[2] >= fx1 - tol_e or b[3] >= fy1 - tol_e)
    for i, c in enumerate(cells):
        if c["rect"] >= 0.85 and edge(c["box"]):
            acc.add(i)
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(cells):
            if i in acc or c["rect"] < 0.85:
                continue
            for j in list(acc):
                d = cells[j]["box"]
                b = c["box"]
                gx = max(b[0] - d[2], d[0] - b[2])
                gy = max(b[1] - d[3], d[1] - b[3])
                ox = min(b[2], d[2]) - max(b[0], d[0])
                oy = min(b[3], d[3]) - max(b[1], d[1])
                if (gx <= tol and oy > 0.3 * min(b[3] - b[1], d[3] - d[1])) or \
                   (gy <= tol and ox > 0.3 * min(b[2] - b[0], d[2] - d[0])):
                    acc.add(i); changed = True
                    break
    # a table group must have several cells (a single rectangle touching the frame could be a view)
    mask = np.zeros_like(ink)
    if not acc:
        return mask, []
    boxes = [cells[i]["box"] for i in acc]
    uf = UnionFind(len(boxes))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if box_gap(boxes[i], boxes[j]) <= tol:
                uf.union(i, j)
    groups = {}
    for i, l in enumerate(uf.labels()):
        groups.setdefault(l, []).append(i)
    acc_l = list(acc)
    regions = []
    for g in groups.values():
        if len(g) < 2:
            # a lone frame-attached rectangle is still a table if it is small (corner code box)
            b = boxes[g[0]]
            if min(b[2] - b[0], b[3] - b[1]) > 0.06 * Spx:
                continue
        for i in g:
            k = cells[acc_l[i]]["k"]
            x, y, w, h = st[k, :4]
            mask[y:y + h, x:x + w] |= (lab[y:y + h, x:x + w] == k).astype(np.uint8)
            mask[y:y + h, x:x + w] = 1        # cell interior incl. text holes
        regions.append(box_union([boxes[i] for i in g]))
    mask = cv2.dilate(mask, np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) & inside
    return mask, regions


def filled_blobs(ink, Spx):
    """large solid ink blobs (redaction boxes, logos): not drawing content."""
    k = max(5, int(0.006 * Spx))
    op = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    m = np.zeros_like(ink)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= (0.02 * Spx) ** 2 and a >= 0.7 * w * h:
            m[y:y + h, x:x + w] = 1
            out.append([x, y, x + w, y + h])
    return cv2.dilate(m, np.ones((5, 5), np.uint8)), out


# ----------------------------------------------------------------------------------------- strokes
def stroke_width(ink):
    """typical (thin) stroke width in px = mode of 2*distance on the medial ridge."""
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (ink > 0)
    w = 2 * dt[ridge]
    if len(w) < 50:
        return 2.0
    h, e = np.histogram(np.clip(w, 0, 30), bins=60, range=(0, 30))
    return float(max(1.5, e[int(np.argmax(h))] + 0.25))


def axis_segments(mask, min_len, split_thr=None):
    """horizontal / vertical straight runs: list of dict(o='h'|'v', p, a, b, t, box) in px.
    With split_thr, a run is cut where its local thickness crosses split_thr (an extension line that
    continues a thick outline edge becomes its own thin piece)."""
    out = []
    for o in ("h", "v"):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1) if o == "h" else (1, min_len))
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            L = w if o == "h" else h
            t = a / max(1, L)
            if t > 14:
                continue
            pieces = [(0, L, t)]
            if split_thr is not None and L >= 2 * min_len:
                sub = (lab[y:y + h, x:x + w] == i)
                prof = sub.sum(axis=0 if o == "h" else 1).astype(float)
                ks = max(3, int(min_len // 2) | 1)
                sm = np.convolve(prof, np.ones(ks) / ks, mode="same")
                cls = sm >= split_thr
                pieces = []
                st_ = 0
                for q in range(1, L + 1):
                    if q == L or cls[q] != cls[st_]:
                        pieces.append([st_, q, float(prof[st_:q].mean())])
                        st_ = q
                # absorb short pieces into the previous one
                merged = []
                for pc in pieces:
                    if merged and (pc[1] - pc[0] < min_len or merged[-1][1] - merged[-1][0] < min_len):
                        a0 = merged[-1]
                        tot = (a0[1] - a0[0]) * a0[2] + (pc[1] - pc[0]) * pc[2]
                        merged[-1] = [a0[0], pc[1], tot / max(1, pc[1] - a0[0])]
                    else:
                        merged.append(pc)
                pieces = merged
            for (q0, q1, tq) in pieces:
                if o == "h":
                    out.append(dict(o=o, p=float(cen[i][1]), a=float(x + q0), b=float(x + q1), t=tq,
                                    box=np.array([x + q0, y, x + q1, y + h], float)))
                else:
                    out.append(dict(o=o, p=float(cen[i][0]), a=float(y + q0), b=float(y + q1), t=tq,
                                    box=np.array([x, y + q0, x + w, y + q1], float)))
    return out


def find_arrowheads(mask, sw, Spx):
    """filled, slender triangles. Opening with a disk wider than any line keeps only filled shapes."""
    d = int(round(1.8 * sw)) | 1
    op = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(op, connectivity=8)
    arrows = []
    lo, hi = 0.6 * d, 0.02 * Spx
    for i in range(1, n):
        x, y, w, h, a = st[i]
        m = max(w, h)
        if not (lo <= m <= hi) or a > 0.8 * w * h:
            continue
        # look at the full arrow on the original mask: grow the core blob a little
        pad = int(2 * sw + m)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        c = np.array(cen[i], float)
        rh = _run(mask, c, (1, 0), int(0.05 * Spx)) + _run(mask, c, (-1, 0), int(0.05 * Spx))
        rv = _run(mask, c, (0, 1), int(0.05 * Spx)) + _run(mask, c, (0, -1), int(0.05 * Spx))
        # orientation = direction of the longer ink run through the arrow (arrow body + its line)
        if max(rh, rv) < 1.3 * min(rh, rv):
            o = None                    # ambiguous (e.g. arrow sitting on a crossing)
        else:
            o = "h" if rh > rv else "v"
        arrows.append(dict(c=c, box=np.array([x, y, x + w, y + h], float), size=m, o=o, run=max(rh, rv)))
    return arrows, d


def _run(mask, c, dvec, cap, gap=2):
    H, W = mask.shape
    x, y = c
    n, miss = 0, 0
    for k in range(1, cap):
        xi, yi = int(round(x + dvec[0] * k)), int(round(y + dvec[1] * k))
        if not (0 <= xi < W and 0 <= yi < H):
            break
        y0, y1 = max(0, yi - 1), min(H, yi + 2)
        x0, x1 = max(0, xi - 1), min(W, xi + 2)
        if mask[y0:y1, x0:x1].any():
            n = k; miss = 0
        else:
            miss += 1
            if miss > gap:
                break
    return n


def thin_thick_threshold(segs, sw):
    """valley of the length-weighted thickness histogram of axis runs between sw and 2*sw."""
    if not segs:
        return 1.25 * sw
    T = np.array([s["t"] for s in segs]); L = np.array([s["b"] - s["a"] for s in segs])
    bins = np.arange(0.8 * sw, 2.2 * sw, 0.15)
    h, e = np.histogram(T, bins=bins, weights=L)
    if len(h) < 3:
        return 1.25 * sw
    k0 = int(np.argmax(h[: max(1, int(len(h) * 0.45))]))      # thin peak
    rest = h[k0 + 1:]
    if not len(rest):
        return 1.25 * sw
    kv = k0 + 1 + int(np.argmin(rest[: max(1, len(rest) - 1)]))
    if h[kv] <= 0.01 * h[k0] and kv < len(h) - 1 and h[kv + 1:].sum() > 0:
        # lower edge of the first non-empty bin after the valley
        kk = kv
        while kk < len(h) and h[kk] <= 0.01 * h[k0]:
            kk += 1
        return float(e[kk]) if kk < len(e) else 1.25 * sw
    return 1.25 * sw


def dimension_strokes(work, arrows, sw, Spx):
    """axis segments that are dimension / leader lines (thin, collinear with an arrowhead) and
    extension lines (perpendicular to a dimension line, ending just past it near one of its
    arrowheads; only the part up to the first junction with other strokes is taken, because an
    extension line often runs straight into a collinear outline edge).
    Returns (erase_mask, segs, dim_idx, ext_idx)."""
    min_len = max(20, int(0.008 * Spx))
    segs0 = axis_segments(work, min_len)
    thick_thr = thin_thick_threshold(segs0, sw)
    segs = axis_segments(work, min_len, split_thr=thick_thr)
    if not segs or not arrows:
        return np.zeros_like(work), segs, set(), set()
    arr = lambda S, k: np.array([q[k] for q in S])
    P, A, B, T = arr(segs, "p"), arr(segs, "a"), arr(segs, "b"), arr(segs, "t")
    O = np.array([q["o"] == "h" for q in segs])
    P0, A0, B0 = arr(segs0, "p"), arr(segs0, "a"), arr(segs0, "b")
    O0 = np.array([q["o"] == "h" for q in segs0])
    over = 0.022 * Spx
    dim, hits = set(), []
    for ar in arrows:
        cx, cy = ar["c"]
        r = ar["size"]
        tol = max(1.2 * sw, 0.45 * r)
        hh = np.where(O & (np.abs(P - cy) <= tol) & (A <= cx + r) & (B >= cx - r))[0] if ar["o"] in ("h", None) else []
        vv = np.where(~O & (np.abs(P - cx) <= tol) & (A <= cy + r) & (B >= cy - r))[0] if ar["o"] in ("v", None) else []
        for i in list(hh) + list(vv):
            if T[i] < thick_thr:          # dimension / leader lines are thin lines
                dim.add(int(i)); hits.append((int(i), ar))
    # unsplit runs that are (mostly) dimension lines
    dim0 = set()
    for j in range(len(segs0)):
        L = B0[j] - A0[j]
        cov = sum(max(0.0, min(B[i], B0[j]) - max(A[i], A0[j])) for i in dim
                  if O[i] == O0[j] and abs(P[i] - P0[j]) <= 2 * sw)
        if cov >= 0.5 * L:
            dim0.add(j)
    ext, ext_part = set(), {}
    for i, ar in hits:
        s = segs[i]
        cx, cy = ar["c"]
        r = ar["size"]
        along = cx if s["o"] == "h" else cy
        lp = s["p"]
        perp = np.where((O0 != (s["o"] == "h")) & (np.abs(P0 - along) <= r + 3 * sw))[0]
        for j in perp:
            if j in dim0 or j in ext:
                continue
            d_end = min(abs(A0[j] - lp), abs(B0[j] - lp))
            crosses = A0[j] - 2 * sw <= lp <= B0[j] + 2 * sw
            if not (crosses and d_end <= over and (B0[j] - A0[j]) > 1.5 * d_end):
                continue
            near_a = abs(A0[j] - lp) <= abs(B0[j] - lp)
            start = A0[j] if near_a else B0[j]
            cut = None
            jun = np.where((O0 == (s["o"] == "h")) & (A0 <= P0[j] + 1.5 * sw) & (B0 >= P0[j] - 1.5 * sw))[0]
            # the end beyond the dimension line must be free (an outline edge hit by a leader arrow
            # ends in a corner instead)
            if any(abs(P0[q] - start) <= 2.5 * sw for q in jun if q not in dim0 and q != j):
                continue
            for q in jun:
                if q in dim0:
                    continue
                pos = P0[q]
                if not (A0[j] - sw <= pos <= B0[j] + sw) or abs(pos - lp) <= 3 * sw:
                    continue
                if near_a and pos > lp:
                    cut = pos if cut is None else min(cut, pos)
                elif not near_a and pos < lp:
                    cut = pos if cut is None else max(cut, pos)
            if cut is None:
                ext.add(int(j)); ext_part[int(j)] = (A0[j] - 1, B0[j] + 1)
            else:
                lo_, hi_ = (start - 1, cut - 1.5 * sw) if near_a else (cut + 1.5 * sw, start + 1)
                if hi_ - lo_ > 2 * sw:
                    ext.add(int(j)); ext_part[int(j)] = (lo_, hi_)
    er = np.zeros_like(work)
    pad = int(np.ceil(sw))
    items = [(segs[i], None) for i in dim] + [(segs0[j], ext_part[j]) for j in ext]
    for sg, part in items:
        b = sg["box"].copy()
        if part is not None:
            if sg["o"] == "h":
                b[0], b[2] = max(b[0], part[0]), min(b[2], part[1])
            else:
                b[1], b[3] = max(b[1], part[0]), min(b[3], part[1])
        b = b.astype(int)
        if sg["o"] == "h":
            cv2.rectangle(er, (b[0] - 1, b[1] - pad // 2), (b[2] + 1, b[3] + pad // 2), 1, -1)
        else:
            cv2.rectangle(er, (b[0] - pad // 2, b[1] - 1), (b[2] + pad // 2, b[3] + 1), 1, -1)
    for ar in arrows:
        b = ar["box"].astype(int)
        g = int(sw)
        cv2.rectangle(er, (b[0] - g, b[1] - g), (b[2] + g, b[3] + g), 1, -1)
    return er, segs, dim, ext


def dashed_chains(mask, sw, Spx, thick_thr, ref=None):
    """centre / hidden lines: >=3 thin collinear axis pieces separated by short empty gaps.
    Returns list of chains, each a list of seg dicts."""
    min_len = max(12, int(0.004 * Spx))
    segs = [q for q in axis_segments(mask, min_len) if q["t"] < thick_thr]
    groups = {}
    for q in segs:
        groups.setdefault((q["o"], int(round(q["p"] / max(2.0, sw)))), []).append(q)
    # merge neighbouring position bins
    keys = sorted(groups)
    chains = []
    used = set()
    for k in keys:
        if k in used:
            continue
        pool = list(groups[k])
        for dk in (-1, 1):
            k2 = (k[0], k[1] + dk)
            if k2 in groups and k2 not in used:
                pool += groups[k2]; used.add(k2)
        used.add(k)
        pool.sort(key=lambda q: q["a"])
        cur = [pool[0]]
        maxgap = 0.015 * Spx
        ref_ = mask if ref is None else ref

        def real_gap(q0, q1):
            # a dash gap is (nearly) empty in the original ink; a solid line cut by an erased
            # crossing stroke is not
            a0, a1 = int(q0["b"]) + 1, int(q1["a"]) - 1
            if a1 <= a0:
                return False
            p_ = int(round((q0["p"] + q1["p"]) / 2))
            r_ = max(1, int(sw / 2))
            if q0["o"] == "h":
                strip = ref_[max(0, p_ - r_):p_ + r_ + 1, a0:a1]
                cov = strip.max(axis=0).mean() if strip.size else 1.0
            else:
                strip = ref_[a0:a1, max(0, p_ - r_):p_ + r_ + 1]
                cov = strip.max(axis=1).mean() if strip.size else 1.0
            return cov < 0.6

        for q in pool[1:]:
            g = q["a"] - cur[-1]["b"]
            if 2.5 * sw <= g <= maxgap and real_gap(cur[-1], q):
                cur.append(q)
            elif g < 2.5 * sw and not real_gap(cur[-1], q) if g >= 2 else g < 2:
                cur[-1] = dict(cur[-1], b=max(cur[-1]["b"], q["b"]),
                               box=box_union([cur[-1]["box"], q["box"]]))
            else:
                if len(cur) >= 3:
                    chains.append(cur)
                cur = [q]
        if len(cur) >= 3:
            chains.append(cur)
    return chains


# ----------------------------------------------------------------------------------------- notes
NUMBERED = re.compile(r"^\s*\d{1,2}\s*([、，,)）]|[.．](?!\d))")


def note_regions(texts, ink, Spx):
    """text-only notes that never belong to a view: 技术要求 blocks, numbered note lines, long CJK
    sentences, the general roughness note (其余 + its symbol). Returns (mask, note_text_ids)."""
    ids = set()
    for i, t in enumerate(texts):
        tx = t.text.strip()
        n_cjk = len(CJK.findall(tx))
        if NOTE_KEYS.search(tx) or NUMBERED.match(tx):
            ids.add(i)
        elif n_cjk >= 8:
            # a long sentence is a general note only inside a multi-line block; a single line with a
            # leader (e.g. "键槽中心线与齿槽中心线对齐") annotates a view
            b = t.bbox
            h = b[3] - b[1]
            for j, u in enumerate(texts):
                if j != i and len(CJK.findall(u.text)) >= 3 and abs(u.bbox[0] - b[0]) <= 3 * h and \
                        0 <= min(abs(u.bbox[1] - b[3]), abs(b[1] - u.bbox[3])) <= 0.9 * h:
                    ids.add(i)
                    break
    # a line directly under a note line with the same left edge continues the note
    changed = True
    while changed:
        changed = False
        for i, t in enumerate(texts):
            if i in ids:
                continue
            b = t.bbox
            h = b[3] - b[1]
            for j in list(ids):
                c = texts[j].bbox
                if 0 <= b[1] - c[3] <= 0.8 * h and abs(b[0] - c[0]) <= 3 * h and len(CJK.findall(t.text)) >= 3:
                    ids.add(i); changed = True
                    break
    m = np.zeros_like(ink)
    H, W = ink.shape
    for i in sorted(ids):
        b = np.array(texts[i].bbox, float)
        h = b[3] - b[1]
        pad = 0.15 * h
        if "其余" in texts[i].text:
            # general roughness note: the symbol and its value sit right next to the word
            pad = 1.2 * h
            for j, u in enumerate(texts):
                if j != i and box_gap(b, u.bbox) <= 1.2 * h:
                    b = box_union([b, u.bbox]); ids.add(j)
        x0, y0, x1, y1 = [int(round(v)) for v in (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)]
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 1
    # ink components mostly inside a note region belong to the note
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if m.any() and n > 1:
        inside = np.bincount(lab.ravel(), weights=m.ravel().astype(float), minlength=n)
        frac = inside / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        sel = (frac > 0.5) & (np.maximum(st[:, 2], st[:, 3]) < 0.08 * Spx)
        sel[0] = False
        m = np.maximum(m, sel[lab].astype(np.uint8))
    return m, ids


# ----------------------------------------------------------------------------------------- clusters
def rect_holes(sub, texts_local, min_area=80):
    """enclosed white regions of a binary patch: list of (box, rect_ratio, has_text)."""
    inv = (sub == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H, W = sub.shape
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < min_area or x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        has_t = any(x <= (t[0] + t[2]) / 2 <= x + w and y <= (t[1] + t[3]) / 2 <= y + h for t in texts_local)
        cs, _ = cv2.findContours((lab[y:y + h, x:x + w] == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        filled = max(cv2.contourArea(c) for c in cs) if cs else a     # text inside a cell is an island
        out.append((np.array([x, y, x + w, y + h], float), filled / max(1.0, w * h), has_t))
    return out


def is_gdt_frame(sub, texts_local, Spx):
    """feature-control frames / datum boxes: a row or column of >=2 ruled rectangular cells of
    equal thickness, holding text or symbols."""
    H, W = sub.shape
    if min(H, W) > 0.07 * Spx:
        return False
    holes = [h for h in rect_holes(sub, texts_local) if h[1] >= 0.85]
    if len(holes) < 2:
        return False
    hs = np.array([min(b[2] - b[0], b[3] - b[1]) for b, _, _ in holes])
    if hs.max() > 1.35 * hs.min():
        return False
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in holes)
    return area >= 0.25 * H * W


def run_raster_v2(page, cfg: Config):
    import time as _t
    t0 = _t.time()
    if page.meta.get("image_dpi"):
        dpi = min(float(page.meta["image_dpi"]), 5200.0 * 72.0 / max(page.width, page.height))
    else:
        dpi = min(max(cfg.raster_dpi, 300), 5200.0 * 72.0 / max(page.width, page.height))
    s = dpi / 72.0
    rgb = page.render(dpi)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink0 = binarize(gray)
    H, W = ink0.shape
    Spx = min(H, W)
    debug = {"engine": "raster_v2", "analysis_dpi": round(dpi, 1)}
    ang = estimate_skew(ink0)
    debug["skew_deg"] = round(ang, 3)
    M = None
    if abs(ang) > 0.08:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        gray = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        ink0 = binarize(gray)
    Minv = cv2.invertAffineTransform(M) if M is not None else None
    ink = ink0
    from . import step_log
    _log = step_log.enabled()
    if _log:
        from . import step_snaps as SN
        _tm = step_log.StageTimer()
        step_log.snapshot("binarize", lambda st: SN.raster_binarize(st, rgb, gray, ink0, dpi, ang, M is not None, page),
                          stage_seconds=_tm.lap(), params=dict(analysis_dpi=round(dpi, 1)))
    # ---- frame
    paper = float(np.median(gray))
    faint = ((gray < paper - 30) | (ink > 0)).astype(np.uint8)
    hl, vl, _, _ = axis_lines(faint, max(40, W // 25))
    fr = detect_frame_from_lines(hl, vl, W, H, min_cov=0.5)
    if fr["found"]:
        frame = np.array(fr["rect"], float)
    else:
        ys, xs = np.where(ink > 0)
        frame = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float) if len(xs) else np.array([0, 0, W, H], float)
    fx0, fy0, fx1, fy1 = frame.astype(int)
    band = max(6, int(0.004 * Spx))
    keep = np.zeros_like(ink)
    keep[fy0 + band:fy1 - band, fx0 + band:fx1 - band] = 1
    ink_in = ink * keep
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink_in, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touch = x <= fx0 + band + 1 or y <= fy0 + band + 1 or x + w >= fx1 - band - 1 or y + h >= fy1 - band - 1
        if touch and max(w, h) < 0.04 * Spx:
            ink_in[lab == i] = 0
    if _log:
        step_log.snapshot("frame", lambda st: SN.raster_frame(st, ink, ink_in, frame, fr["found"], band),
                          stage_seconds=_tm.lap())
    # ---- OCR
    texts_raw = []
    if cfg.use_ocr:
        try:
            texts_raw = ocr_two_pass(gray)
        except Exception as e:
            debug["ocr_error"] = str(e)
    for t in page.texts:
        b = np.array(t.bbox) * s
        if M is not None:
            b = _xf_box(b, M)
        texts_raw.append(TextSpan(bbox=tuple(b), text=t.text, size=t.size * s, source="pdf"))
    texts = merge_lines(texts_raw, gap_factor=0.6)
    # tighten OCR boxes to the ink they hold (detector boxes are loose, merged 0/90 deg boxes more so)
    for t in texts:
        b = np.array(t.bbox).astype(int)
        x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[2] + 1), min(H, b[3] + 1)
        sub = ink_in[y0:y1, x0:x1]
        if sub.size and sub.sum() > 10:
            ys_, xs_ = np.nonzero(sub)
            t.bbox = (float(x0 + xs_.min()), float(y0 + ys_.min()), float(x0 + xs_.max() + 1), float(y0 + ys_.max() + 1))
    debug["n_text_lines"] = len(texts)
    if _log:
        _t_ocr = _tm.lap()
    # ---- non-drawing regions
    tab_mask, tab_regions = frame_attached_tables(ink, frame, Spx, band)
    fill_mask, fills = filled_blobs(ink_in, Spx)
    note_mask, note_ids = note_regions(texts, ink_in, Spx)
    debug["tables_px"] = [[int(v) for v in r] for r in tab_regions]
    debug["filled_blobs_px"] = [[int(v) for v in r] for r in fills]
    debug["note_lines"] = [texts[i].text for i in sorted(note_ids)][:20]
    excl = ((tab_mask | fill_mask | note_mask) > 0).astype(np.uint8)
    ink_d = ink_in * (1 - excl)                     # drawing-area ink
    in_excl = lambda b: excl[int(np.clip((b[1] + b[3]) / 2, 0, H - 1)), int(np.clip((b[0] + b[2]) / 2, 0, W - 1))] > 0
    free = [i for i, t in enumerate(texts) if i not in note_ids and not in_excl(t.bbox)
            and fx0 <= (t.bbox[0] + t.bbox[2]) / 2 <= fx1 and fy0 <= (t.bbox[1] + t.bbox[3]) / 2 <= fy1]
    # view-direction indicator letters OCR misses (a lone "K" beside an arrow): an isolated
    # glyph-sized blob next to an arrowhead / arrow shaft becomes a placeholder text
    if free:
        tm0 = np.zeros_like(ink)
        for i in range(len(texts)):
            b = np.array(texts[i].bbox).astype(int)
            cv2.rectangle(tm0, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), 1, -1)
        th_med = float(np.median([min(texts[i].bbox[2] - texts[i].bbox[0], texts[i].bbox[3] - texts[i].bbox[1]) for i in free]))
        ink0 = ink_d * (1 - tm0)
        sw0 = stroke_width(ink0)
        arrows0, _ = find_arrowheads(ink0, sw0, Spx)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink0, connectivity=8)
        arrow_labs = set()
        for ar in arrows0:
            ab = ar["box"].astype(int)
            pl = lab_[ab[1]:ab[3] + 1, ab[0]:ab[2] + 1]
            arrow_labs |= set(np.unique(pl[pl > 0]).tolist())
        arrow_labs = np.array(sorted(arrow_labs), np.int32)
        added = 0
        if os.environ.get("DV_DBG_G"):
            print("DBGG th_med", th_med, [ (a_["box"].tolist(), a_.get("o"), a_.get("run")) for a_ in arrows0 if 3600 < a_["box"][0] < 3900 and 800 < a_["box"][1] < 1000])
            for k in range(1, n_):
                if 3700 < st_[k][0] < 3850 and 800 < st_[k][1] < 950:
                    print("DBGG comp", st_[k])
        for k in range(1, n_):
            x, y, w, h, a = st_[k]
            if not (0.7 * th_med <= h <= 1.6 * th_med and 0.3 * h <= w <= 1.3 * h):
                continue
            gb = np.array([x, y, x + w, y + h], float)
            # isolated: nothing else within half a text height except an arrow
            r_ = int(0.5 * h)
            y0_, y1_, x0_, x1_ = max(0, y - r_), min(H, y + h + r_), max(0, x - r_), min(W, x + w + r_)
            pl = lab_[y0_:y1_, x0_:x1_]
            others = (pl > 0) & (pl != k) & ~np.isin(pl, arrow_labs)
            if others.sum() > 3 * h:
                continue
            near_arrow = False
            for ar in arrows0:
                ab = ar["box"]
                L = max(ar.get("run", 0), ab[2] - ab[0], ab[3] - ab[1])
                # the arrow's shaft extends from the head; accept the glyph beside head or shaft
                e = np.array([ab[0] - L, ab[1] - L, ab[2] + L, ab[3] + L]) if ar.get("o") is None else (
                    np.array([ab[0] - L, ab[1] - 1.5 * h, ab[2] + L, ab[3] + 1.5 * h]) if ar["o"] == "h" else
                    np.array([ab[0] - 1.5 * h, ab[1] - L, ab[2] + 1.5 * h, ab[3] + L]))
                if box_inter_area(gb, e) > 0.5 * box_area(gb):
                    near_arrow = True
                    break
            if not near_arrow:
                continue
            texts.append(TextSpan(bbox=tuple(float(v) for v in gb), text="?", size=float(min(w, h)), source="glyph"))
            if os.environ.get("DV_DBG_G"):
                print("DBGG glyph", gb.tolist())
            free.append(len(texts) - 1)
            added += 1
        debug["indicator_glyphs"] = added
    tbox = np.zeros_like(ink)
    for i in free:
        b = np.array(texts[i].bbox).astype(int)
        cv2.rectangle(tbox, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), 1, -1)
    # glyph pieces the OCR box clipped (brackets, tolerance stacks): small components right next to
    # a text box, along its reading direction
    tb_free = [np.array(texts[i].bbox, float) for i in free]
    if tb_free:
        rest_ = ink_d * (1 - tbox)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(rest_, connectivity=8)
        TB = np.array(tb_free)
        TH = np.minimum(TB[:, 2] - TB[:, 0], TB[:, 3] - TB[:, 1])
        VERT = (TB[:, 3] - TB[:, 1]) > 1.3 * (TB[:, 2] - TB[:, 0])
        for k in range(1, n_):
            x, y, w, h, a = st_[k]
            if max(w, h) > 1.6 * TH.max():
                continue
            cb = np.array([x, y, x + w, y + h], float)
            gx = np.maximum(0, np.maximum(TB[:, 0] - cb[2], cb[0] - TB[:, 2]))
            gy = np.maximum(0, np.maximum(TB[:, 1] - cb[3], cb[1] - TB[:, 3]))
            along = np.where(VERT, gy, gx)
            across = np.where(VERT, gx, gy)
            ok = (along <= 0.35 * TH) & (across <= 0.05 * TH) & (max(w, h) <= 1.6 * TH) & \
                 (np.where(VERT, h, w) <= 0.6 * TH)          # thin along the reading direction
            if ok.any():
                tbox[y:y + h, x:x + w] |= (lab_[y:y + h, x:x + w] == k).astype(np.uint8)
    work = ink_d * (1 - tbox)
    if _log:
        step_log.snapshot("tables", lambda st: SN.raster_regions(st, ink_in, tab_mask, tab_regions, fill_mask, fills,
                                                                 note_mask, note_ids, texts, excl),
                          stage_seconds=_tm.lap())
        step_log.snapshot("text", lambda st: SN.raster_text(st, ink_d, tbox, texts, free, debug), stage_seconds=_t_ocr,
                          params=dict(ocr=bool(cfg.use_ocr), passes="0° + 90°"))
    # ---- annotation strokes
    sw = stroke_width(work)
    arrows, _ = find_arrowheads(work, sw, Spx)
    er, segs, dim, ext = dimension_strokes(work, arrows, sw, Spx)
    geom = work * (1 - er)
    debug.update(stroke_px=round(sw, 2), arrows=len(arrows), dim_lines=len(dim), ext_lines=len(ext))
    if _log:
        step_log.snapshot("annotations", lambda st: SN.raster_annotations(st, work, er, arrows, dim, ext, sw),
                          stage_seconds=_tm.lap())
    # ---- clusters
    # dashed centre / hidden lines are kept out of clustering: aligned views share collinear centre
    # lines (e.g. a detail sketch drawn on the axis of another view), which would chain them together
    thick_thr = thin_thick_threshold(axis_segments(work, max(20, int(0.008 * Spx))), sw)
    chains = dashed_chains(geom, sw, Spx, thick_thr, ref=work)
    cmask = np.zeros_like(geom)
    pieces = []
    for ch in chains:
        for q in ch:
            b = q["box"].astype(int)
            cv2.rectangle(cmask, (b[0] - 1, b[1] - 1), (b[2] + 1, b[3] + 1), 1, -1)
            pieces.append(q)
    debug["dashed_chains"] = len(chains)
    geom_all = geom
    geom = geom * (1 - cmask)
    gap = max(3, int(0.006 * Spx))
    dil = cv2.dilate(geom, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    cl_lab = np.where(geom > 0, lab, 0).astype(np.int32)
    texts_b = [np.array(t.bbox, float) for t in texts]
    views, dropped = [], []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        sub = (cl_lab[y:y + h, x:x + w] == i).astype(np.uint8)
        npx = int(sub.sum())
        if npx == 0:
            continue
        ys, xs = np.where(sub)
        bb = np.array([x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1], float)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        reason = None
        if max(bw, bh) < 0.05 * Spx:
            reason = "too_small"
        elif min(bw, bh) < max(4, 0.006 * Spx):
            reason = "line_like"
        else:
            tl = [t - np.array([x, y, x, y]) for t in texts_b if box_inter_area(t, bb) > 0.5 * box_area(t)]
            sub_full = ((ink_d[y:y + h, x:x + w] > 0) & (cv2.dilate(sub, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)) > 0)).astype(np.uint8)
            if is_gdt_frame(sub_full, tl, Spx):
                reason = "gdt_frame"
        if reason:
            dropped.append(dict(bbox=bb, reason=reason, lab=i))
        else:
            views.append(dict(bbox=bb, lab=i, npx=npx))
    # clusters lying inside a larger cluster's box are parts of that view (e.g. a keyway outline
    # separated from the shaft outline by removed dimension lines)
    views.sort(key=lambda v: -box_area(v["bbox"]))
    merged = []
    for v in views:
        host = None
        for m in merged:
            if box_inter_area(v["bbox"], m["bbox"]) >= 0.7 * box_area(v["bbox"]) and box_area(m["bbox"]) >= 3 * box_area(v["bbox"]):
                host = m
                break
        if host is None:
            v["labs"] = [v["lab"]]
            merged.append(v)
        else:
            host["labs"].append(v["lab"])
            host["bbox"] = box_union([host["bbox"], v["bbox"]])
            host["npx"] += v["npx"]
    views = merged
    # dashed pieces go back to the view whose box (plus a short overhang) holds them
    ov = 0.02 * Spx
    piece_lab = np.zeros(geom.shape, np.int32)
    for q in pieces:
        b = q["box"]
        best, bo = None, 0.0
        for v in views:
            vb = v["bbox"]
            e = np.array([vb[0] - ov, vb[1] - ov, vb[2] + ov, vb[3] + ov])
            ia = box_inter_area(b, e) / max(1.0, box_area(b))
            ia2 = box_inter_area(b, vb) / max(1.0, box_area(b))
            sc = ia + ia2
            if ia >= 0.8 and sc > bo:
                best, bo = v, sc
        if best is not None:
            bb_ = q["box"].astype(int)
            sl = (slice(max(0, bb_[1] - 1), bb_[3] + 2), slice(max(0, bb_[0] - 1), bb_[2] + 2))
            piece_lab[sl][geom_all[sl] > 0] = best["labs"][0]
            best["bbox"] = box_union([best["bbox"], q["box"]])
    cl_lab = np.where(piece_lab > 0, piece_lab, cl_lab).astype(np.int32)
    geom = geom_all
    debug["n_geometry_clusters"] = len(views)
    vgeom = np.zeros_like(geom)
    for v in views:
        vgeom[np.isin(cl_lab, v["labs"])] = 1
    if _log:
        step_log.snapshot("cluster", lambda st: SN.raster_clusters(st, geom, cl_lab, views, dropped, chains),
                          stage_seconds=_tm.lap())
        step_log.snapshot("geometry_views", lambda st: SN.raster_geometry(st, ink_in, vgeom, views), stage_seconds=0.0)
    gboxes = [v["bbox"] for v in views]
    view_label, _ = V.attach_texts(texts, free, [], gboxes, Spx)
    _read_indicator_letters(texts, view_label, ink_in)
    from .attribution import attribute_raster
    attr, eng = attribute_raster(gboxes, vgeom, ink_d, excl, frame, texts, view_label, Spx, free,
                                 many_text_is_table=False, never_truncate=True) if views else ([], None)
    # ---- pixel ownership (clean crops): geometry, owned annotation components, owned text
    own = np.full((H, W), -1, np.int16)
    if eng is not None:
        for ci, o in enumerate(eng.owner):
            if o is None:
                continue
            c = eng.C[ci]
            if "pts" in c:
                P = c["pts"].astype(int)
                own[P[:, 1], P[:, 0]] = o
            for ti in c["text_ids"]:
                b = np.array(texts[ti].bbox).astype(int)
                y0, y1, x0, x1 = max(0, b[1] - 3), b[3] + 4, max(0, b[0] - 3), b[2] + 4
                patch = own[y0:y1, x0:x1]
                patch[(ink_d[y0:y1, x0:x1] > 0)] = o
        for vi, v in enumerate(views):
            own[np.isin(cl_lab, v["labs"])] = vi
        # tiny specks (decimal points, dots of un-OCR'd digits) are below the component size limit:
        # they go to the owner of the nearest owned ink
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink_d, connectivity=8)
        tiny = np.zeros(n_, bool)
        lim_ = max(6, 0.004 * Spx)
        tiny[1:] = np.maximum(st_[1:, 2], st_[1:, 3]) < lim_
        if tiny.any():
            src = (own < 0).astype(np.uint8)
            dist, lbl = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys0, xs0 = np.nonzero(src == 0)
            lut = np.full(lbl.max() + 1, -1, np.int32)
            lut[lbl[ys0, xs0]] = own[ys0, xs0]
            r_ = 0.006 * Spx
            for i in np.flatnonzero(tiny):
                x, y, w, h, _a = st_[i]
                m_ = (lab_[y:y + h, x:x + w] == i) & (own[y:y + h, x:x + w] < 0)
                if not m_.any():
                    continue
                d_ = dist[y:y + h, x:x + w][m_]
                if d_.min() > r_:
                    continue
                k_ = int(np.argmin(d_))
                o_ = lut[lbl[y:y + h, x:x + w][m_][k_]]
                if o_ >= 0:
                    own[y:y + h, x:x + w][m_] = o_
    # ---- output records
    def to_pt(b):
        if Minv is not None:
            b = _xf_box(np.array(b, float), Minv)
        return np.array(b, float) / s

    def pts_to_pt(P):
        P = np.asarray(P, np.float32).reshape(-1, 2)
        if Minv is not None:
            P = cv2.transform(P[None], Minv)[0]
        return P / s

    recs = []
    for vi, v in enumerate(views):
        a_ = attr[vi]
        flags = ["raster_estimate", "raster_v2"]
        cfs = []
        for c in a_["conflicts"]:
            c = dict(c)
            if c.get("bbox") is not None:
                c["bbox"] = to_pt(c["bbox"])
            cfs.append(c)
            f = V.CONFLICT_FLAGS[c["type"]]
            if f not in flags:
                flags.append(f)
        if cfs:
            flags.append("main_bbox_unresolved_conflict")
        if a_["excluded"]:
            flags.append("own_annotation_excluded")
        if a_.get("restored"):
            # own annotation kept although it makes the rectangle overlap something else:
            # use the clean crop (pixel ownership mask) / hull for exact separation
            flags.append("own_annotation_kept_overlap_use_mask")
        kind = "raster"
        if re.search(r"修形|修缘|示意", a_["label"] or ""):
            kind = "auxiliary_sketch"
            flags.append("auxiliary_sketch")
        Bg = to_pt(v["bbox"])
        hull = [[round(float(x), 1), round(float(y), 1)] for x, y in pts_to_pt(a_["hull"])]
        recs.append(dict(bbox=to_pt(a_["main"]), geom=Bg, hull=hull,
                         geom_hull=[[Bg[0], Bg[1]], [Bg[2], Bg[1]], [Bg[2], Bg[3]], [Bg[0], Bg[3]]],
                         core=Bg, label=a_["label"],
                         label_box=to_pt(a_["label_box"]) if a_["label_box"] is not None else None,
                         label_in_bbox=a_["label_in_bbox"], kind=kind, n_annotations=a_["n_annotations"],
                         texts=a_["texts"][:30], conflicts=cfs,
                         excluded=[dict(desc=e["desc"], bbox=to_pt(e["bbox"])) for e in a_["excluded"]],
                         restored=[dict(desc=e["desc"], bbox=to_pt(e["bbox"])) for e in a_.get("restored", [])],
                         strict=to_pt(a_["strict"]) if a_.get("restored") else None,
                         detached=[dict(desc=_indicator_desc(e["desc"], attr), bbox=to_pt(e["bbox"])) for e in a_.get("detached", [])],
                         actions=a_["actions"], flags=flags,
                         confidence=min(0.7, V.conflict_confidence(cfs))))
    tables = V.mask_regions(cv2.dilate((tab_mask | fill_mask), np.ones((3, 3), np.uint8)), s) if Minv is None else []
    debug["seconds_core"] = round(_t.time() - t0, 2)
    if cfg.debug:
        dbg = cv2.cvtColor((255 - ink * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        dbg = (dbg * 0.35 + 165).astype(np.uint8)
        dbg[(excl > 0) & (ink > 0)] = (200, 200, 255)
        dbg[(tbox > 0) & (ink_d > 0)] = (0, 200, 255)
        dbg[(er > 0) & (work > 0)] = (0, 0, 230)
        dbg[geom > 0] = (90, 90, 90)
        dbg[vgeom > 0] = (0, 0, 0)
        cv2.rectangle(dbg, (fx0, fy0), (fx1, fy1), (255, 0, 0), 3)
        for v in views:
            b = v["bbox"].astype(int)
            cv2.rectangle(dbg, (b[0], b[1]), (b[2], b[3]), (255, 0, 255), 4)
        for d in dropped:
            if d["reason"] == "gdt_frame":
                b = d["bbox"].astype(int)
                cv2.rectangle(dbg, (b[0], b[1]), (b[2], b[3]), (0, 160, 0), 3)
        debug["_img"] = dbg
    res = V.make_output(page, recs, cfg.render_dpi, method="raster", frame=to_pt(frame) if fr["found"] else None,
                        tables=tables,
                        dropped=[dict(bbox=[round(float(q), 2) for q in to_pt(d["bbox"])], reason=d["reason"])
                                 for d in dropped if d["reason"] != "too_small"], debug=debug)
    res["_own"] = dict(own=own, scale=s, M=M)
    return res
