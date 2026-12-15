"""Text recognition for one page: regions -> tables/cells -> OCR (or PDF text layer) -> structure."""
from __future__ import annotations
import re
import time
import numpy as np
import cv2
from .config import TextConfig
from . import preprocess as P
from . import tables as T
from .ocr import OcrEngine, Rec
from .normalize import tidy, fix_dimension, canon
from . import lexicon as LX
from . import structure as S
from . import record as R


class PageText:
    """state of one page; px coordinates are in the analysis image (after deskew)."""

    def __init__(self, page, page_result, cfg: TextConfig, recorder=None):
        self.page = page
        self.res = page_result or {}
        self.cfg = cfg
        self.rec = recorder
        self.ocr = OcrEngine(cfg)
        self.timing = {}
        self.corrections = []

    # ------------------------------------------------------------------ geometry helpers
    def to_pt(self, b):
        """px bbox in analysis image -> PDF points (undoing deskew)."""
        x0, y0, x1, y1 = b
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        if self.Minv is not None:
            pts = pts @ self.Minv[:, :2].T + self.Minv[:, 2]
        pts = pts / self.s
        return [round(float(pts[:, 0].min()), 2), round(float(pts[:, 1].min()), 2),
                round(float(pts[:, 0].max()), 2), round(float(pts[:, 1].max()), 2)]

    def pt_to_px(self, b):
        x0, y0, x1, y1 = [v * self.s for v in b]
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        if self.M is not None:
            pts = pts @ self.M[:, :2].T + self.M[:, 2]
        return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))

    # ------------------------------------------------------------------ step 1: image
    def prepare(self):
        t = time.time()
        page = self.page
        native = page.meta.get("image_dpi")
        if page.kind == "raster" and native:
            img = page.render(native)
            src_dpi = float(native)
        else:
            src_dpi = float(self.cfg.analysis_dpi)
            area_in2 = (page.width / 72.0) * (page.height / 72.0)
            if area_in2 * src_dpi ** 2 > self.cfg.max_analysis_px:
                src_dpi = (self.cfg.max_analysis_px / area_in2) ** 0.5
            img = page.render(src_dpi)
        dpi = src_dpi
        up = 1.0
        target = self.cfg.analysis_dpi
        if page.kind == "raster" and src_dpi < 0.95 * target:
            up = target / src_dpi
            area = img.shape[0] * img.shape[1] * up * up
            if area > self.cfg.max_analysis_px:
                up = (self.cfg.max_analysis_px / (img.shape[0] * img.shape[1])) ** 0.5
            if up > 1.01:
                img = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                bl = cv2.GaussianBlur(img, (0, 0), 0.8 * up)
                img = cv2.addWeighted(img, 1.4, bl, -0.4, 0)
                dpi = src_dpi * up
        gray = P.to_gray(img)
        ink = P.page_ink(gray)
        angle = 0.0
        self.M = self.Minv = None
        if self.cfg.deskew and page.kind == "raster":
            angle = P.estimate_skew(ink)
            if abs(angle) > 0.08:
                gray, M = P.rotate(gray, angle)
                ink = P.page_ink(gray)
                self.M = M
                self.Minv = cv2.invertAffineTransform(M)
        self.gray, self.ink = gray, ink
        self.dpi = dpi
        self.s = dpi / 72.0
        self.ppm = dpi / 25.4
        self.src_dpi, self.upsample, self.skew = src_dpi, up, angle
        self.timing["prepare"] = round(time.time() - t, 2)
        R.snap(self.rec, "text_preprocess", "文字识别：预处理", lambda st: R.snap_preprocess(st, self))

    # ------------------------------------------------------------------ step 2: tables / regions
    def view_boxes(self):
        vs = self.res.get("views") or []
        geo, main = [], []
        for v in vs:
            g = v.get("geometry_bbox_pt") or v.get("bbox_pt")
            m = v.get("bbox_pt") or g
            if g:
                geo.append((v, self.pt_to_px(g)))
            if m:
                main.append((v, self.pt_to_px(m)))
        return geo, main

    def find_tables(self):
        t = time.time()
        geo, main = self.view_boxes()
        shrink_v = []
        for v, b in geo:
            w, h = b[2] - b[0], b[3] - b[1]
            shrink_v.append((v, (b[0] + 0.03 * w, b[1] + 0.03 * h, b[2] - 0.03 * w, b[3] - 0.03 * h)))
        if self.page.kind == "vector" and self.page.vector is not None and len(self.page.vector.segs):
            grid = self._vector_grid()
            self.hmask = self.vmask = None
            h, v, _ = T.ruling_mask(self.ink, self.ppm)
            self.hmask, self.vmask = h, v
            tabs, _ = T.detect_tables(self.ink, self.ppm, exclude_boxes=(), grid=grid)
        else:
            tabs, m = T.detect_tables(self.ink, self.ppm, exclude_boxes=())
            self.hmask, self.vmask = m["h"], m["v"]
        H, W = self.gray.shape
        page_tables, view_tables = [], []
        for tb in tabs:
            # drop absurd 'cells' (big closed areas bounded by frame / long dimension lines)
            tb["cells"] = [c for c in tb["cells"] if (c["bbox"][2] - c["bbox"][0]) < 0.45 * W
                           and (c["bbox"][3] - c["bbox"][1]) < 0.3 * H
                           and (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]) < 0.035 * W * H
                           and (c["bbox"][2] - c["bbox"][0]) < 15 * (c["bbox"][3] - c["bbox"][1])]
            if not tb["cells"]:
                continue
            T.grid_indices(tb["cells"], tol=max(3, 0.9 * self.ppm))
            B = np.array([c["bbox"] for c in tb["cells"]])
            tb["bbox"] = (int(B[:, 0].min()), int(B[:, 1].min()), int(B[:, 2].max()), int(B[:, 3].max()))
            tb["n_rows"] = len(set(c["row"] for c in tb["cells"]) | set(c["row"] + c["rowspan"] - 1 for c in tb["cells"]))
            cx, cy = (tb["bbox"][0] + tb["bbox"][2]) / 2, (tb["bbox"][1] + tb["bbox"][3]) / 2
            inside = [v for v, b in main if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]] + \
                [v for v, b in shrink_v if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
            if inside or len(tb["cells"]) < 2:
                tb["view"] = inside[0]["id"] if inside else None
                view_tables.append(tb)
            else:
                page_tables.append(tb)
        self.page_tables = page_tables
        self.view_tables = view_tables
        # GD&T feature-control frames: small cells in one row (horizontal frame) or one column (frame drawn
        # rotated by 90 deg); a composite frame (2 rows / 2 columns) is split into its single frames
        self.gdt_frames = []
        ppm = self.ppm
        for tb in view_tables:
            cs = [c for c in tb["cells"] if 3 * ppm < min(c["bbox"][2] - c["bbox"][0], c["bbox"][3] - c["bbox"][1]) < 12 * ppm]
            if len(cs) < 2 or len(cs) > 12 or len(cs) < 0.8 * len(tb["cells"]):
                continue
            for orient in ("h", "v"):
                key = (lambda c: (c["bbox"][1] + c["bbox"][3]) / 2) if orient == "h" else (lambda c: (c["bbox"][0] + c["bbox"][2]) / 2)
                lines = []
                for c in sorted(cs, key=key):
                    if lines and abs(key(c) - key(lines[-1][-1])) < 1.0 * ppm:
                        lines[-1].append(c)
                    else:
                        lines.append([c])
                ok = []
                for ln in lines:
                    if len(ln) < 2:
                        continue
                    if orient == "h":
                        ln.sort(key=lambda c: c["bbox"][0])
                        th = [c["bbox"][3] - c["bbox"][1] for c in ln]
                        w0 = ln[0]["bbox"][2] - ln[0]["bbox"][0]
                    else:
                        ln.sort(key=lambda c: -c["bbox"][3])       # rotated frame reads bottom -> top
                        th = [c["bbox"][2] - c["bbox"][0] for c in ln]
                        w0 = ln[0]["bbox"][3] - ln[0]["bbox"][1]
                    if max(th) - min(th) < 0.25 * max(th) and 0.6 * th[0] <= w0 <= 1.6 * th[0]:
                        ok.append(ln)
                if ok and sum(len(l) for l in ok) >= 0.8 * len(cs):
                    for ln in ok:
                        B = np.array([c["bbox"] for c in ln])
                        self.gdt_frames.append(dict(cells=ln, orient=orient, view=tb.get("view"),
                                                    bbox=(int(B[:, 0].min()), int(B[:, 1].min()), int(B[:, 2].max()), int(B[:, 3].max()))))
                    break
        self.timing["tables"] = round(time.time() - t, 2)

    def _vector_grid(self):
        vc = self.page.vector
        H, W = self.gray.shape
        m = np.zeros((H, W), np.uint8)
        segs = vc.segs * self.s
        if self.M is not None:
            pass
        L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        ax = (np.abs(segs[:, 1] - segs[:, 3]) < 0.5) | (np.abs(segs[:, 0] - segs[:, 2]) < 0.5)
        keep = ax & (L >= 2.0 * self.ppm) & (vc.dash == 0)
        for x0, y0, x1, y1 in segs[keep].round().astype(int):
            cv2.line(m, (x0, y0), (x1, y1), 255, 3)
        e = max(2, int(round(0.35 * self.ppm)))
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        return m

    # ------------------------------------------------------------------ step 3: cell OCR jobs
    def _cell_jobs(self, cell, jobs, tag, rot=0):
        x0, y0, x1, y1 = cell["bbox"]
        ins = max(2, int(round(0.25 * self.ppm)))
        x0i, y0i, x1i, y1i = x0 + ins, y0 + ins, x1 - ins, y1 - ins
        if x1i - x0i < 4 or y1i - y0i < 4:
            cell["lines"] = []
            return
        g = self.gray[y0i:y1i, x0i:x1i]
        ink = self.ink[y0i:y1i, x0i:x1i].copy()
        # remove ruling-line residue: only components touching the crop border that are long & thin
        n0, lab0, st0, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        Hc, Wc = ink.shape
        thin = max(3, int(0.45 * self.ppm))
        g = g.copy()
        for k in range(1, n0):
            x, y, w, h, a = st0[k]
            touches = x <= 1 or y <= 1 or x + w >= Wc - 1 or y + h >= Hc - 1
            if not touches:
                continue
            if (w >= 0.7 * Wc and h <= thin) or (h >= 0.7 * Hc and w <= thin) or (a <= thin * thin and (w <= 2 or h <= 2)):
                m = lab0 == k
                ink[m] = 0
                g[m] = 255
        ink = P.clean_specks(ink, max(2, int(0.02 * self.ppm ** 2)))
        if rot:
            ink = P.rotate90(ink, rot)
            g = P.rotate90(g, rot)
        cell["lines"] = []
        if ink.mean() > 0.55 * 255:
            cell["redacted"] = True       # filled / blacked-out block
            return
        if ink.sum() / 255 < max(6, 0.03 * self.ppm ** 2):
            return
        # a lone diagonal stroke = "not applicable" marker
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n == 2:
            w, h = st[1, 2], st[1, 3]
            if w > 0.6 * ink.shape[1] and h > 0.6 * ink.shape[0] and st[1, 4] < 0.08 * w * h:
                cell["slash"] = True
                return
        lines = P.split_text_lines(ink, min_h=max(3, int(0.6 * self.ppm)))
        ch, cw = ink.shape
        for (a, b) in lines:
            row = ink[a:b]
            lh = b - a
            segs = P.split_segments(row, max_gap=max(2.5 * lh, 4 * self.ppm))
            for (sx0, sx1) in segs:
                pad = max(2, int(0.15 * lh))
                ya, yb = max(0, a - pad), min(ch, b + pad)
                xa, xb = max(0, sx0 - pad), min(cw, sx1 + pad)
                crop = g[ya:yb, xa:xb]
                bb = (x0i + xa, y0i + ya, x0i + xb, y0i + yb) if not rot else (x0i, y0i, x1i, y1i)
                vertical = (yb - ya) > 1.8 * (xb - xa) and (yb - ya) > 2.2 * self.ppm * 2.5
                jobs.append(dict(crop=crop, bbox=bb, vertical=vertical, owner=cell, tag=tag,
                                 ink=ink[ya:yb, xa:xb]))

    # ------------------------------------------------------------------ step 3b: page-level detection
    def _page_jobs(self, jobs):
        """text detection on the unmodified page (whitening areas changes DBNet scores nearby); boxes that
        fall into table cells / GD&T frames (read cell by cell) or onto text-layer spans are dropped."""
        g = self.gray
        blocked = []
        for tb in self.page_tables + self.gdt_frames:
            for c in tb["cells"]:
                blocked.append(c["bbox"])
        if self.page.kind == "vector" and self.page.texts and not getattr(self, "_ocr_vector_text", False):
            for sp in self.page.texts:
                blocked.append(self.pt_to_px(sp.bbox))
        B = np.array(blocked, float).reshape(-1, 4)
        boxes, scores = self.ocr.detect(g, min_score=0.4)
        self.det_n = len(boxes)
        for q, sc in zip(boxes, scores):
            q = q.astype(np.float32)
            w = float(np.linalg.norm(q[1] - q[0])); h = float(np.linalg.norm(q[3] - q[0]))
            if w < 3 or h < 3:
                continue
            bb = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
            if len(B):
                area = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                ix = np.clip(np.minimum(B[:, 2], bb[2]) - np.maximum(B[:, 0], bb[0]), 0, None)
                iy = np.clip(np.minimum(B[:, 3], bb[3]) - np.maximum(B[:, 1], bb[1]), 0, None)
                if (ix * iy).sum() > 0.5 * area:
                    continue
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in self._balloon_boxes):
                continue
            dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            Mq = cv2.getPerspectiveTransform(q, dst)
            crop = cv2.warpPerspective(g, Mq, (int(round(w)), int(round(h))), flags=cv2.INTER_CUBIC, borderValue=255)
            vertical = h > 1.5 * w
            if not vertical and h > 1.4 * 2.0 * self.ppm:
                # a detection that covers two stacked lines (stacked tolerances): split by projection
                ink = P.ink_otsu(crop)
                lines = P.split_text_lines(ink, min_h=max(3, int(0.08 * h)))
                if len(lines) >= 2 and all((b1 - a1) >= 0.22 * h for a1, b1 in lines):
                    for a1, b1 in lines:
                        pad = max(1, int(0.12 * (b1 - a1)))
                        ya, yb = max(0, a1 - pad), min(crop.shape[0], b1 + pad)
                        sbb = (bb[0], bb[1] + (bb[3] - bb[1]) * ya / h, bb[2], bb[1] + (bb[3] - bb[1]) * yb / h)
                        jobs.append(dict(crop=crop[ya:yb], bbox=sbb, vertical=False, owner=None, tag="page",
                                         det_score=float(sc), split=True))
                    continue
            jobs.append(dict(crop=crop, bbox=bb, vertical=vertical, owner=None, tag="page", det_score=float(sc)))

    def _balloon_jobs(self, jobs):
        """item balloons / circled datum letters: small rings with a short text inside (often missed by
        the text detector because a single digit is too small a 'line')."""
        self._balloon_boxes = []
        ink = self.ink
        cs, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return
        ppm = self.ppm
        blocked = [c["bbox"] for tb in self.page_tables + self.gdt_frames for c in tb["cells"]]
        for c, h in zip(cs, hier[0]):
            if h[3] < 0:
                continue
            x, y, w, hh = cv2.boundingRect(c)
            d = (w + hh) / 2
            if not (3.0 * ppm <= d <= 14 * ppm) or abs(w - hh) > 0.15 * d:
                continue
            A = cv2.contourArea(c); Pm = cv2.arcLength(c, True)
            if Pm <= 0 or 4 * np.pi * A / (Pm * Pm) < 0.82:
                continue
            cx, cy = x + w / 2, y + hh / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in blocked):
                continue
            m = np.zeros((hh, w), np.uint8)
            cv2.drawContours(m, [c - [x, y]], -1, 255, -1)
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=2)
            inside = (ink[y:y + hh, x:x + w] > 0) & (m > 0)
            fr = inside.mean()
            if fr < 0.01 or fr > 0.35:
                continue
            ys, xs = np.nonzero(inside)
            bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            if (by1 - by0) < 0.3 * hh:
                continue
            g = self.gray[y:y + hh, x:x + w].copy()
            g[m == 0] = 255
            pad = 3
            crop = g[max(0, by0 - pad):by1 + pad, max(0, bx0 - pad):bx1 + pad]
            bb = (x, y, x + w, y + hh)
            self._balloon_boxes.append(bb)
            jobs.append(dict(crop=crop, bbox=bb, vertical=False, owner=None, tag="balloon"))

    def _gdt_jobs(self, jobs):
        from .gdt import classify_symbol
        for fr in self.gdt_frames:
            fr["symbol"] = None
            for i, c in enumerate(fr["cells"]):
                if i == 0:
                    x0, y0, x1, y1 = c["bbox"]
                    ins = max(2, int(round(0.3 * self.ppm)))
                    sub = self.ink[y0 + ins:y1 - ins, x0 + ins:x1 - ins]
                    if fr.get("orient") == "v":
                        sub = P.rotate90(sub, -1)
                    fr["symbol"] = classify_symbol(sub, self.ppm)
                    c["lines"] = []
                    continue
                self._cell_jobs(c, jobs, "gdt", rot=-1 if fr.get("orient") == "v" else 0)

    # ------------------------------------------------------------------ step 4: recognition
    def run_ocr(self, include_page=True):
        t = time.time()
        jobs = []
        for ti, tb in enumerate(self.page_tables):
            for c in tb["cells"]:
                if self.page.kind == "vector" and c.get("layer_lines"):
                    continue
                self._cell_jobs(c, jobs, "cell")
        self._gdt_jobs(jobs)
        self._balloon_boxes = []
        if include_page:
            self._balloon_jobs(jobs)
            self._page_jobs(jobs)
        # build recognition crops (vertical text -> 3 interpretations)
        crops, back = [], []
        for k, j in enumerate(jobs):
            cr = j["crop"]
            if cr.size == 0 or min(cr.shape[:2]) < 3:
                continue
            if j["vertical"]:
                crops.append(P.rotate90(cr, -1)); back.append((k, "cw"))
                crops.append(P.rotate90(cr, 1)); back.append((k, "ccw"))
                ink = j.get("ink")
                if ink is None:
                    ink = P.ink_otsu(cr)
                st = P.stack_vertical_chars(cr, ink)
                if st is not None:
                    crops.append(st); back.append((k, "stack"))
            else:
                crops.append(cr); back.append((k, "h"))
        recs = self.ocr.recognize(crops)
        self._dbg_crops = (crops, back, jobs)
        best = {}
        for (k, how), r in zip(back, recs):
            if k not in best or r.conf > best[k][0].conf:
                best[k] = (r, how)
        items = []
        for k, j in enumerate(jobs):
            if k not in best:
                continue
            r, how = best[k]
            txt = tidy(r.text)
            if not txt:
                continue
            it = dict(text=txt, raw=r.text, conf=round(r.conf, 4), bbox=j["bbox"], source="ocr",
                      orientation=how, tag=j["tag"], cands=r.cands)
            if j["tag"] == "page" and r.conf < self.cfg.min_line_conf:
                continue
            if j["tag"] == "balloon":
                if r.conf < 0.8 or not re.fullmatch(r"[0-9A-Z]{1,3}", canon(txt)):
                    continue
                it["kind"] = "balloon"
            if j["tag"] == "page" and len(canon(txt)) <= 1 and r.conf < 0.8:
                continue
            if j["owner"] is not None:
                j["owner"]["lines"].append(it)
            else:
                items.append(it)
        self.page_items = items
        self.n_crops = len(crops)
        self.timing["ocr"] = round(time.time() - t, 2)

    # ------------------------------------------------------------------ vector text layer
    def vector_text(self):
        """text-layer lines (with fonts) in analysis px; table cells get their lines directly."""
        from .vector_text import layer_lines
        lines = layer_lines(self.page)
        items = []
        for ln in lines:
            b = self.pt_to_px(ln["bbox"])
            items.append(dict(text=tidy(ln["text"]), raw=ln["text"], conf=1.0, bbox=b, source="pdf_text",
                              font=ln.get("font"), size=ln.get("size"), orientation=ln.get("dir", "h"), tag="page"))
        # assign to table cells
        rest = []
        for it in items:
            c = self._cell_of(it["bbox"])
            if c is not None:
                c.setdefault("layer_lines", []).append(it)
            else:
                rest.append(it)
        for tb in self.page_tables + self.gdt_frames:
            for c in tb["cells"]:
                c["lines"] = list(c.get("layer_lines", []))
        self.layer_items = rest

    def _cell_of(self, b):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for tb in self.page_tables + self.gdt_frames:
            x0, y0, x1, y1 = tb["bbox"]
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            for c in tb["cells"]:
                q = c["bbox"]
                if q[0] <= cx <= q[2] and q[1] <= cy <= q[3]:
                    return c
        return None

    # ------------------------------------------------------------------ step 5: post-processing
    def postprocess(self):
        lex = self.cfg.lexicon

        def fix(it, ctx):
            if it.get("source") != "ocr":
                return
            t0 = it["text"]
            t = t0
            if ctx == "view":
                t = fix_dimension(t)
            if lex and it["conf"] < self.cfg.lexicon_conf and it.get("cands"):
                pc = LX.prefer_candidate(it["cands"])
                if pc and canon(pc[0]) != canon(t):
                    self.corrections.append(dict(kind="lexicon_candidate", before=t, after=pc[0],
                                                 bbox_pt=self.to_pt(it["bbox"])))
                    t = tidy(pc[0])
            if lex:
                cats = None
                whole = ctx in ("cell",)
                t, ch = LX.correct(t, it["conf"], threshold=self.cfg.lexicon_conf, categories=cats, whole_only=whole)
                if ch:
                    for c in ch:
                        c["bbox_pt"] = self.to_pt(it["bbox"])
                    self.corrections.extend(ch)
            t = LX.normalize_standard(t)
            if t != t0:
                it["text_before_correction"] = t0
                it["text"] = t
        for tb in self.page_tables + self.gdt_frames:
            for c in tb["cells"]:
                for it in c.get("lines", []):
                    fix(it, "cell")
        self._post_fix = fix


def recognize_page(page, page_result=None, cfg: TextConfig = None, recorder=None, artifact_path=None):
    cfg = cfg or TextConfig()
    t0 = time.time()
    pt = PageText(page, page_result, cfg, recorder)
    pt.prepare()
    pt.find_tables()
    use_layer = page.kind == "vector" and len(page.texts) > 0
    if use_layer:
        pt.vector_text()
    R.snap(recorder, "text_regions", "文字识别：表格与区域检测", lambda st: R.snap_tables(st, pt))
    pt.run_ocr(include_page=(not use_layer) or cfg.vector_ocr_fallback)
    if use_layer:
        # text-layer items first; OCR items only where no text layer exists (SHX / outlined text)
        for it in pt.page_items:
            it["source"] = "ocr_fallback"
        pt.page_items = pt.layer_items + [it for it in pt.page_items if it["conf"] >= 0.75]
    pt.postprocess()
    R.snap(recorder, "text_ocr", "文字识别：OCR 行识别", lambda st: R.snap_ocr(st, pt))
    out = S.build(pt)
    out["method"] = "pdf_text_layer" + ("+ocr_fallback" if cfg.vector_ocr_fallback else "") if use_layer else "ocr"
    out["seconds"] = round(time.time() - t0, 2)
    out["timing"] = pt.timing
    if artifact_path:
        try:
            out["artifact"] = R.save_regions_image(pt, out, artifact_path)
        except Exception as e:
            out["artifact_error"] = str(e)
    R.snap(recorder, "text_structure", "文字识别：结构化结果", lambda st: R.snap_structure(st, pt, out))
    return out
