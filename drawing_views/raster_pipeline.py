"""View segmentation for scanned / raster PDF pages (image processing fallback)."""
from __future__ import annotations
import numpy as np
import cv2
from .config import Config
from .geometry import box_union, box_gap, box_inter_area, box_area, box_contains, UnionFind
from .layout import detect_frame_from_lines
from .ingest.model import TextSpan
from .textutil import merge_lines
from . import views as V
from .attribution import attribute_raster

_OCR = None


def get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def binarize(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(otsu, 200)
    ink = (g < thr).astype(np.uint8)
    ad = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 18)
    ink = ((ink > 0) | ((ad > 0) & (g < 225))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] < 6
    small[0] = False
    ink[small[lab]] = 0
    return ink


def estimate_skew(ink):
    H, W = ink.shape
    k = max(30, W // 15)
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(h, connectivity=8)
    angs, ws = [], []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_WIDTH] < W * 0.4:
            continue
        ys, xs = np.where(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
        if len(xs) < 50:
            continue
        a = np.polyfit(xs, ys, 1)[0]
        angs.append(np.degrees(np.arctan(a))); ws.append(st[i, cv2.CC_STAT_WIDTH])
    if not angs:
        return 0.0
    return float(np.median(angs))


def axis_lines(ink, min_len_px):
    """long horizontal/vertical thin lines -> (h_lines[y,x0,x1], v_lines[x,y0,y1], hmask, vmask)"""
    H, W = ink.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (int(min_len_px), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(min_len_px)))
    # close tiny breaks (noise / light lines) before the long opening
    hi = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
    vi = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    # tolerate residual skew / 1px jitter: dilate across the line direction first
    hi = cv2.dilate(hi, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    vi = cv2.dilate(vi, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
    hm = cv2.morphologyEx(hi, cv2.MORPH_OPEN, hk) & cv2.dilate(ink, np.ones((3, 3), np.uint8))
    vm = cv2.morphologyEx(vi, cv2.MORPH_OPEN, vk) & cv2.dilate(ink, np.ones((3, 3), np.uint8))
    # bridge small breaks
    hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    vm = cv2.morphologyEx(vm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    hl, vl = [], []
    for m, out, horiz in ((hm, hl, True), (vm, vl, False)):
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            L = w if horiz else h
            thick = a / max(L, 1)
            if thick > 12:      # filled bars / blobs, not lines
                continue
            if horiz:
                out.append((cen[i][1], x, x + w))
            else:
                out.append((cen[i][0], y, y + h))
    return np.array(hl, float).reshape(-1, 3), np.array(vl, float).reshape(-1, 3), hm, vm


def cell_mask_raster(frame, line_img, ink, big_frac=0.12):
    H, W = line_img.shape
    x0, y0, x1, y1 = [int(round(v)) for v in frame]
    img = line_img.copy()
    cv2.rectangle(img, (x0, y0), (x1, y1), 1, 3)
    inside = np.zeros_like(img)
    cv2.rectangle(inside, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), 1, -1)
    bg = ((img == 0) & (inside > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if n <= 1:
        return np.zeros_like(img)
    areas = st[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    farea = max(1, (x1 - x0) * (y1 - y0))
    keep = np.zeros(n, bool)
    ink_rest = ink & (line_img == 0)
    for k in range(1, n):
        if k == main or st[k, cv2.CC_STAT_AREA] < 20:
            continue
        if st[k, cv2.CC_STAT_AREA] > big_frac * farea:
            x, y, w, h = st[k, :4]
            sub = lab[y:y + h, x:x + w] == k
            # big enclosed region holding real geometry -> drawing area, not a table
            if (ink_rest[y:y + h, x:x + w] & sub).sum() > 0.01 * sub.sum():
                continue
        keep[k] = True
    mask = keep[lab].astype(np.uint8)
    if mask.any():
        dil = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        mask = np.maximum(mask, ((img > 0) & (dil > 0)).astype(np.uint8))
    return mask


def run_raster(page, cfg: Config):
    if page.meta.get("image_dpi"):
        # direct image input: analyse at the native resolution (no resampling), capped for speed
        dpi = min(float(page.meta["image_dpi"]), 5200.0 * 72.0 / max(page.width, page.height))
    else:
        dpi = min(cfg.raster_dpi, 3000.0 * 72.0 / max(page.width, page.height))
    s = dpi / 72.0
    rgb = page.render(dpi)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink0 = binarize(gray)
    H, W = ink0.shape
    Spx = min(H, W)
    debug = {}
    # ---------------- deskew
    ang = estimate_skew(ink0)
    debug["skew_deg"] = round(ang, 3)
    M = None
    if abs(ang) > 0.08:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        gray = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        ink0 = binarize(gray)
    Minv = cv2.invertAffineTransform(M) if M is not None else None
    ink = ink0.copy()
    from . import step_log
    _log = step_log.enabled()
    if _log:
        from . import step_snaps as SN
        _tm = step_log.StageTimer()
        step_log.snapshot("binarize", lambda st: SN.raster_binarize(st, rgb, gray, ink0, dpi, ang, M is not None, page),
                          stage_seconds=_tm.lap(), params=dict(analysis_dpi=round(dpi, 1), engine="raster_pipeline"))
    # ---------------- frame
    paper = float(np.median(gray))
    faint = ((gray < paper - 30) | (ink > 0)).astype(np.uint8)     # light frame lines too
    hl, vl, hm, vm = axis_lines(faint, max(40, W // 25))
    fr = detect_frame_from_lines(hl, vl, W, H, min_cov=0.5)
    if fr["found"]:
        frame = np.array(fr["rect"], float)
    else:
        ys, xs = np.where(ink > 0)
        frame = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float) if len(xs) else np.array([0, 0, W, H], float)
    debug["frame_px"] = frame.round(1).tolist()
    fx0, fy0, fx1, fy1 = frame.astype(int)
    band = max(6, int(0.004 * Spx))
    keep = np.zeros_like(ink)
    keep[fy0 + band:fy1 - band, fx0 + band:fx1 - band] = 1
    # pixels on frame lines / outside frame
    ink_in = ink * keep
    # zone ticks / stuff touching the inner border band
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink_in, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touch = x <= fx0 + band + 1 or y <= fy0 + band + 1 or x + w >= fx1 - band - 1 or y + h >= fy1 - band - 1
        if touch and max(w, h) < 0.04 * Spx:
            ink_in[lab == i] = 0
    if _log:
        step_log.snapshot("frame", lambda st: SN.raster_frame(st, ink, ink_in, frame, fr["found"], band),
                          stage_seconds=_tm.lap())
    # ---------------- text
    texts_px = []
    if cfg.use_ocr:
        try:
            res, _ = get_ocr()(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            for box, txt, sc in (res or []):
                b = np.array(box, float)
                texts_px.append(TextSpan(bbox=(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()),
                                         text=txt, size=float(np.ptp(b[:, 1])), source="ocr"))
        except Exception as e:      # OCR unavailable -> heuristics only
            debug["ocr_error"] = str(e)
    for t in page.texts:     # PDF text layer of OCR'd scans
        b = np.array(t.bbox) * s
        if M is not None:
            b = _xf_box(b, M)
        texts_px.append(TextSpan(bbox=tuple(b), text=t.text, size=t.size * s, source="pdf"))
    texts_px_early = [t.bbox for t in texts_px]
    # ---------------- tables / title block (lines connected to the frame)
    hl2, vl2, hm2, vm2 = axis_lines(ink_in, max(25, Spx // 40))
    lines = ((hm2 | vm2) > 0).astype(np.uint8) & ink_in
    # table lines = axis lines physically connected to the frame lines (no dilation across gaps,
    # so extension lines that stop short of the border are not mistaken for table rulings)
    allh = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, Spx // 40), 1)))
    allv = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, Spx // 40))))
    frame_px_img = np.zeros_like(ink)
    cv2.rectangle(frame_px_img, (fx0, fy0), (fx1, fy1), 1, 2 * band)
    all_lines = (((allh | allv) > 0) | ((lines > 0))).astype(np.uint8)
    all_lines = cv2.morphologyEx(all_lines, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    seed = all_lines & frame_px_img
    n, lab, st, _ = cv2.connectedComponentsWithStats(all_lines, connectivity=8)
    hit = np.unique(lab[seed > 0])
    hit = hit[hit > 0]
    table_lines = (np.isin(lab, hit) & (keep > 0)).astype(np.uint8) if len(hit) else np.zeros_like(ink)
    cells = cell_mask_raster(frame, table_lines, ink_in)
    # floating grids (tables not attached to the frame): rows/cols spanning the whole component
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(lines, np.ones((5, 5), np.uint8)), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) < 0.15 * Spx or min(w, h) < 0.03 * Spx:
            continue
        inb_h = [l for l in hl2 if x - 3 <= l[1] and l[2] <= x + w + 3 and y - 3 <= l[0] <= y + h + 3 and l[2] - l[1] >= 0.7 * w]
        inb_v = [l for l in vl2 if y - 3 <= l[1] and l[2] <= y + h + 3 and x - 3 <= l[0] <= x + w + 3 and l[2] - l[1] >= 0.7 * h]
        n_txt = sum(1 for t in texts_px_early if x <= (t[0] + t[2]) / 2 <= x + w and y <= (t[1] + t[3]) / 2 <= y + h)
        txt_area = sum(box_inter_area(t, (x, y, x + w, y + h)) for t in texts_px_early)
        if len(inb_h) >= 3 and len(inb_v) >= 2 and n_txt >= 6 and txt_area >= 0.12 * w * h:
            cells[y:y + h, x:x + w] = 1
            debug.setdefault("floating_tables_px", []).append([int(x), int(y), int(x + w), int(y + h)])
    tmask = cv2.dilate(cells, np.ones((5, 5), np.uint8))
    # components mostly inside table mask -> removed
    work = ink_in.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    if tmask.any():
        inside_cnt = np.bincount(lab.ravel(), weights=tmask.ravel().astype(float), minlength=n)
        frac = inside_cnt / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        rm = frac > 0.6
        rm[0] = False
        work[rm[lab]] = 0
    text_mask = np.zeros_like(work)
    for t in texts_px:
        b = np.array(t.bbox).astype(int)
        cv2.rectangle(text_mask, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), 1, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    if text_mask.any():
        inside_cnt = np.bincount(lab.ravel(), weights=text_mask.ravel().astype(float), minlength=n)
        frac = inside_cnt / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        big = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) > 0.12 * Spx
        rm = (frac > 0.85) & ~big
        rm[0] = False
        work[rm[lab]] = 0
    # text table cells (e.g. floating tables) : not handled separately here
    if _log:
        _t_pre = _tm.lap()
        step_log.snapshot("tables", lambda st: SN.raster_regions(st, ink_in, cells, [], None, [], None, [], texts_px, None,
                                                                 work_after=work), stage_seconds=_t_pre)
        step_log.snapshot("text", lambda st: SN.raster_text(st, ink_in, text_mask, texts_px, None, debug),
                          stage_seconds=0.0, params=dict(ocr=bool(cfg.use_ocr)))
    # ---------------- stroke width -> core (thick visible outlines) vs soft (thin lines)
    work, n_dims = remove_dimensions(work, Spx, debug)
    core, soft, distinct = split_thickness(work, Spx)
    if distinct:
        # guard: if the thick-only mask fragments the views much more than plain ink does, drop the split
        def n_big(mask, g):
            dd = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
            nn, _, ss, _ = cv2.connectedComponentsWithStats(dd, connectivity=8)
            return int(np.sum(np.maximum(ss[1:, 2], ss[1:, 3]) >= cfg.min_view_frac * Spx + 2 * g))
        g0 = max(3, int(cfg.gap_merge_frac * Spx))
        nc, na = n_big(core, g0), n_big(work, max(3, int(0.7 * g0)))
        debug["clusters_thick_vs_all"] = [nc, na]
        if nc > 1.5 * max(na, 1) + 1:
            core, soft, distinct = work, np.zeros_like(work), False
    debug["width_distinct"] = bool(distinct)
    if _log:
        step_log.snapshot("widths", lambda st: SN.raster_widths(st, work, core, soft, distinct, n_dims),
                          stage_seconds=_tm.lap())
    # ---------------- clustering
    gap = max(3, int(cfg.gap_merge_frac * Spx * (1.0 if distinct else 0.7)))
    minv = cfg.min_view_frac * Spx
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    dil = cv2.dilate(core, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        sub = core[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)
        ys, xs = np.where(sub)
        if not len(xs):
            continue
        boxes.append(dict(bbox=np.array([x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1], float),
                          npx=len(xs)))
    # soft bridges: thin components (outline pieces / hatching) touching several thick clusters
    if distinct and len(boxes) > 1:
        # map dilated-component label -> box index (boxes were built in label order 1..n-1, skipping empties)
        idx_of = {}
        bi = 0
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if (core[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).any():
                idx_of[i] = bi; bi += 1
        uf = UnionFind(len(boxes))
        sl_n, sl_lab, sl_st, _ = cv2.connectedComponentsWithStats(soft, connectivity=8)
        for j in range(1, sl_n):
            x, y, w, h, a = sl_st[j]
            straight = max(w, h) / max(1, min(w, h)) > 12   # long straight thin line: only bridges close clusters
            sub = sl_lab[y:y + h, x:x + w] == j
            sub = cv2.dilate(sub.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            hit = np.unique(lab[y:y + h, x:x + w][sub & (dil[y:y + h, x:x + w] > 0)])
            hit = [idx_of[t] for t in hit if t in idx_of]
            for t in hit[1:]:
                if straight and box_gap(boxes[hit[0]]["bbox"], boxes[t]["bbox"]) > 0.03 * Spx:
                    continue
                uf.union(hit[0], t)
        labs = uf.labels()
        debug["soft_bridge_merges"] = int(len(boxes) - len(set(labs)))
        if len(set(labs)) < len(boxes):
            g = {}
            for i, l in enumerate(labs):
                g.setdefault(l, []).append(boxes[i])
            boxes = [dict(bbox=box_union([x["bbox"] for x in grp]), npx=sum(x["npx"] for x in grp)) for grp in g.values()]
    boxes = merge_boxes(boxes, gap)
    clusters, dropped = [], []
    for b in boxes:
        bb = b["bbox"]
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        reason = None
        touch = (bb[0] <= fx0 + band + 3 or bb[1] <= fy0 + band + 3 or bb[2] >= fx1 - band - 3 or bb[3] >= fy1 - band - 3)
        if max(w, h) < minv:
            reason = "too_small"
        elif touch and fr["found"] and max(w, h) < 0.15 * Spx:
            reason = "touches_frame"
        elif min(w, h) < max(4, 0.006 * Spx):
            reason = "degenerate_line"
        elif max(w, h) < 0.08 * Spx and any(box_gap(bb, q) <= 0.02 * Spx for q in debug.get("_blobs", [])):
            reason = "arrow_annotation"      # e.g. cutting-plane arrow + letter
        elif max(w, h) / max(1.0, min(w, h)) > 10 and min(w, h) < 0.025 * Spx:
            reason = "line_like"
        elif _texty(bb, texts_px, Spx):
            reason = "text_like"
        elif b["npx"] < 0.004 * w * h and min(w, h) > 0.2 * Spx:
            reason = "too_sparse"
        if reason:
            dropped.append(dict(bbox=bb, reason=reason))
        else:
            clusters.append(b)
    if _log:
        step_log.snapshot("cluster", lambda st: SN.raster_clusters(st, core, None, clusters, dropped, []),
                          stage_seconds=_tm.lap())
    # ---------------- soft inclusion
    n, lab, st, _ = cv2.connectedComponentsWithStats(soft, connectivity=8)
    records = []
    for c in clusters:
        cb = c["bbox"]
        size = max(cb[2] - cb[0], cb[3] - cb[1])
        ov = float(np.clip(cfg.soft_overhang_frac * size, cfg.soft_overhang_min * s, cfg.soft_overhang_max * s))
        bb = cb.copy()
        for i in range(1, n):
            x, y, w, h, a = st[i]
            sb = np.array([x, y, x + w, y + h], float)
            if box_inter_area(sb, cb) <= 0:
                continue
            ys, xs = np.where(lab[y:y + h, x:x + w] == i)
            xs = xs + x; ys = ys + y
            ins = (xs >= cb[0]) & (xs <= cb[2]) & (ys >= cb[1]) & (ys <= cb[3])
            if ins.mean() < cfg.soft_inside_ratio:
                continue
            lim = cb + np.array([-ov, -ov, ov, ov])
            ok = (xs >= lim[0]) & (xs <= lim[2]) & (ys >= lim[1]) & (ys <= lim[3])
            if ok.any():
                bb = box_union([bb, [xs[ok].min(), ys[ok].min(), xs[ok].max() + 1, ys[ok].max() + 1]])
        records.append(dict(bbox_px=bb, core_px=cb))
    # ---------------- main boxes (geometry + own annotation) in work-pixel space
    def to_pt(b):
        if Minv is not None:
            b = _xf_box(np.array(b, float), Minv)
        return np.array(b, float) / s

    def pts_to_pt(P):
        P = np.asarray(P, np.float32).reshape(-1, 2)
        if Minv is not None:
            P = cv2.transform(P[None], Minv)[0]
        return P / s

    if _log:
        step_log.snapshot("geometry_views", lambda st: SN.raster_geometry(st, ink_in, None, records, key="bbox_px"),
                          stage_seconds=_tm.lap())
    texts_m = merge_lines([TextSpan(bbox=tuple(t.bbox), text=t.text, size=t.size, source=t.source) for t in texts_px])
    inb = []
    for i, t in enumerate(texts_m):
        cx, cy = int((t.bbox[0] + t.bbox[2]) / 2), int((t.bbox[1] + t.bbox[3]) / 2)
        in_t = 0 <= cy < tmask.shape[0] and 0 <= cx < tmask.shape[1] and tmask[cy, cx] > 0
        in_f = fx0 <= cx <= fx1 and fy0 <= cy <= fy1
        if not in_t and in_f:
            inb.append(i)
    gboxes = [r["bbox_px"] for r in records]
    view_label, _ = V.attach_texts(texts_m, inb, [], gboxes, Spx)
    attr, _eng = attribute_raster(gboxes, work, ink_in, tmask, frame, texts_m, view_label, Spx, inb) if records else ([], None)
    out_records = []
    for vi, r in enumerate(records):
        a_ = attr[vi]
        Bg = to_pt(r["bbox_px"])
        M_pt = to_pt(a_["main"])
        flags = ["raster_estimate"]
        if not distinct:
            flags.append("no_line_weight_contrast")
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
        ex = [dict(desc=e["desc"], bbox=to_pt(e["bbox"])) for e in a_["excluded"]]
        hull = [[round(float(x), 1), round(float(y), 1)] for x, y in pts_to_pt(a_["hull"])]
        bx = Bg
        out_records.append(dict(
            bbox=M_pt, geom=Bg, hull=hull, geom_hull=[[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]],
            core=to_pt(r["core_px"]), label=a_["label"],
            label_box=to_pt(a_["label_box"]) if a_["label_box"] is not None else None,
            label_in_bbox=a_["label_in_bbox"], kind="raster", n_annotations=a_["n_annotations"],
            texts=a_["texts"][:30], conflicts=cfs, excluded=ex,
            actions=a_["actions"], flags=flags,
            confidence=min(0.6 if distinct else 0.45, V.conflict_confidence(cfs))))
    tables = []
    if cells.any():
        cs, _ = cv2.findContours((cells > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if cv2.contourArea(c) < 200:
                continue
            c = cv2.approxPolyDP(c, 3.0, True)[:, 0].astype(float)
            if Minv is not None:
                c = cv2.transform(c[None], Minv)[0]
            tables.append([[round(x / s, 1), round(y / s, 1)] for x, y in c])
    frame_pt = to_pt(frame) if fr["found"] else None
    if cfg.debug:
        debug["_masks"] = dict(ink=ink, ink_in=ink_in, work=work, core=core, soft=soft, cells=cells,
                               text_mask=text_mask, boxes_pre=[b["bbox"] for b in boxes], s=s)
        dbg = cv2.cvtColor((255 - ink * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        dbg[ink_in > 0] = (150, 150, 150)
        dbg[(work > 0)] = (0, 160, 0)
        dbg[(core > 0)] = (0, 0, 0)
        dbg[(cells > 0) & (ink == 0)] = (200, 200, 255)
        dbg[(text_mask > 0) & (ink > 0) & (work == 0)] = (0, 200, 255)
        cv2.rectangle(dbg, (fx0, fy0), (fx1, fy1), (255, 0, 0), 3)
        for c in clusters:
            b = c["bbox"].astype(int)
            cv2.rectangle(dbg, (b[0], b[1]), (b[2], b[3]), (255, 0, 255), 2)
        for d in dropped:
            b = d["bbox"].astype(int)
            cv2.rectangle(dbg, (b[0], b[1]), (b[2], b[3]), (0, 140, 255), 1)
        debug["_img"] = dbg
    return V.make_output(page, out_records, cfg.render_dpi, method="raster", frame=frame_pt, tables=tables,
                         dropped=[dict(bbox=[round(float(v), 2) for v in to_pt(d["bbox"])], reason=d["reason"])
                                  for d in dropped], debug=debug)


def remove_dimensions(work, Spx, debug):
    """Raster version of arrowhead -> dimension line -> extension line removal."""
    opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(opened, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        m = max(w, h)
        if 0.003 * Spx <= m <= 0.025 * Spx and 0.25 * w * h <= a <= 0.75 * w * h:
            ys, xs = np.where(lab[y:y + h, x:x + w] == i)
            pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
            (_, (rw, rh), _) = cv2.minAreaRect(pts)
            el = max(rw, rh) / max(1.0, min(rw, rh))
            tri_area, _ = cv2.minEnclosingTriangle(pts[:, None, :])
            if 1.4 <= el <= 6 and tri_area > 0 and a / tri_area >= 0.6:   # filled triangle = arrowhead
                blobs.append((x, y, x + w, y + h))
    debug["_blobs"] = blobs
    if not blobs:
        return work, 0
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    img = (255 - work * 255).astype(np.uint8)
    segs = lsd.detect(img)[0]
    if segs is None:
        return work, 0
    segs = segs.reshape(-1, 4).astype(float)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = L > 0.01 * Spx
    segs, L = segs[keep], L[keep]
    if not len(segs):
        return work, 0
    ang = np.mod(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0]), np.pi)
    dim = np.zeros(len(segs), bool)
    tips = []
    for (x0, y0, x1, y1) in blobs:
        pad = 4
        e1 = (segs[:, 0] >= x0 - pad) & (segs[:, 0] <= x1 + pad) & (segs[:, 1] >= y0 - pad) & (segs[:, 1] <= y1 + pad)
        e2 = (segs[:, 2] >= x0 - pad) & (segs[:, 2] <= x1 + pad) & (segs[:, 3] >= y0 - pad) & (segs[:, 3] <= y1 + pad)
        m = (e1 | e2) & (L > 2.0 * max(x1 - x0, y1 - y0)) & (L < 0.5 * Spx)
        dim |= m
        if m.any():
            tips.append(((x0 + x1) / 2, (y0 + y1) / 2, ang[np.where(m)[0][0]]))
    # extension lines: perpendicular segments passing through an arrow position, ending close to it
    over = 0.02 * Spx
    ext = np.zeros(len(segs), bool)
    from .geometry import point_seg_dist, angle_diff
    for (tx, ty, ta) in tips:
        d = point_seg_dist(tx, ty, segs)
        dend = np.minimum(np.hypot(segs[:, 0] - tx, segs[:, 1] - ty), np.hypot(segs[:, 2] - tx, segs[:, 3] - ty))
        ext |= (d < 6) & (angle_diff(ang, ta) > np.radians(70)) & (dend < over) & ~dim
    rm = np.zeros_like(work)
    for sgm in segs[dim | ext]:
        p = sgm.round().astype(int)
        cv2.line(rm, (p[0], p[1]), (p[2], p[3]), 1, 5)
    for (x0, y0, x1, y1) in blobs:
        cv2.rectangle(rm, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), 1, -1)
    # only erase thin pixels (do not cut thick outlines that the line overlaps)
    thick = cv2.dilate(opened, np.ones((3, 3), np.uint8))
    out = work.copy()
    out[(rm > 0) & ((thick == 0) | (np.isin(lab, [])))] = 0
    debug["raster_dims_removed"] = int((dim | ext).sum())
    debug["raster_arrow_blobs"] = len(blobs)
    return out, int((dim | ext).sum())


def split_thickness(work, Spx):
    """Split ink into thick strokes (visible outlines) and thin strokes (dims, centre/hidden lines, hatching)."""
    dt = cv2.distanceTransform(work, cv2.DIST_L2, 3)
    # stroke width samples on ridge pixels
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (work > 0)
    widths = 2 * dt[ridge]
    if len(widths) < 100:
        return work, np.zeros_like(work), False
    # bimodality test on stroke widths (Otsu split); require a clear thick/thin contrast
    wv = np.clip(widths, 0, 30)
    hist = np.histogram(wv, bins=60, range=(0, 30))[0].astype(float)
    centers = np.linspace(0.25, 29.75, 60)
    best = None
    for t in range(1, 59):
        w0, w1 = hist[:t].sum(), hist[t:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (hist[:t] * centers[:t]).sum() / w0; m1 = (hist[t:] * centers[t:]).sum() / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if best is None or var > best[0]:
            best = (var, centers[t], m0, m1, w1 / (w0 + w1))
    if best is None:
        return work, np.zeros_like(work), False
    _, thr, m0, m1, upper = best
    if not (m1 >= 2.2 * m0 and 0.15 <= upper <= 0.85 and m0 >= 1.0):
        return work, np.zeros_like(work), False
    d = max(3, int(np.floor(thr)))
    d += (d + 1) % 2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, k)
    frac = opened.sum() / max(1, work.sum())
    if 0.12 < frac < 0.9:
        # thick structures must be elongated (lines), not just arrowheads / bold text
        n, lab, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        big = np.max(np.maximum(st[1:, 2], st[1:, 3])) if n > 1 else 0
        if big > 0.08 * Spx:
            core = cv2.dilate(opened, np.ones((3, 3), np.uint8)) & work
            # remove tiny thick blobs (arrowheads, dots) from core
            n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
            small = np.maximum(st[:, 2], st[:, 3]) < 0.012 * Spx
            small[0] = False
            core[small[lab]] = 0
            soft = work & (1 - core)
            return core, soft, True
    return work, np.zeros_like(work), False


def merge_boxes(boxes, gap):
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        n = len(boxes)
        uf = UnionFind(n)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = boxes[i]["bbox"], boxes[j]["bbox"]
                if box_contains(a, b, 2) or box_contains(b, a, 2):
                    uf.union(i, j)
                elif box_inter_area(a, b) > 0.3 * min(box_area(a), box_area(b)):
                    uf.union(i, j)
        lab = uf.labels()
        if len(set(lab)) < n:
            changed = True
            g = {}
            for i, l in enumerate(lab):
                g.setdefault(l, []).append(boxes[i])
            boxes = [dict(bbox=box_union([x["bbox"] for x in grp]), npx=sum(x["npx"] for x in grp)) for grp in g.values()]
    return boxes


def _texty(bb, texts, Spx):
    a = box_area(bb)
    cov = sum(box_inter_area(bb, t.bbox) for t in texts)
    return cov > 0.5 * a and max(bb[2] - bb[0], bb[3] - bb[1]) < 0.1 * Spx


def _xf_box(b, M):
    pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float)
    p = cv2.transform(pts[None], M)[0]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
