"""Per-view crops: plain crop of the main bbox, and a 'clean' crop re-rendered from the PDF content
stream with only the elements that belong to that view."""
from __future__ import annotations
import os
import numpy as np
import cv2


def _crop(img, box_pt, dpi, margin_pt):
    """crop exactly the main bbox, then add a margin of pure white around it, so the margin can never
    contain neighbouring elements."""
    s = dpi / 72.0
    H, W = img.shape[:2]
    x0 = int(np.floor(box_pt[0] * s)); y0 = int(np.floor(box_pt[1] * s))
    x1 = int(np.ceil(box_pt[2] * s)); y1 = int(np.ceil(box_pt[3] * s))
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(W, x1), min(H, y1)
    c = img[y0:y1, x0:x1].copy()
    m = int(round(margin_pt * s))
    if m > 0:
        c = cv2.copyMakeBorder(c, m, m, m, m, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return c


def vector_ownership(vp):
    """per drawing-path owner and per merged-text owner: view index in reading order, or -1."""
    own = vp.ownership
    seg_owner = own["seg_owner"]
    pid = vp.vc.path_id
    npaths = len(vp.vc.paths)
    path_owner = np.full(npaths, -1, int)
    mixed = []
    for k in range(npaths):
        labs = seg_owner[pid == k]
        if not len(labs):
            continue
        vals, cnt = np.unique(labs, return_counts=True)
        owned = [(c, v) for v, c in zip(vals, cnt) if v >= 0]
        if not owned:
            continue
        owned.sort(reverse=True)
        path_owner[k] = owned[0][1]
        if len(owned) > 1:
            mixed.append(k)
    return path_owner, own["text_owner"], mixed


def merged_text_span_owner(vp, text_owner):
    """span (dict-span) index -> owner, via merged-line members."""
    n = len(vp.page.texts)
    out = np.full(n, -2, int)   # -2 = unknown
    for li, t in enumerate(vp.texts):
        for m in getattr(t, "members", []):
            out[m] = text_owner[li]
    return out


class CropWriter:
    def __init__(self, crops_dir, dpi=250, margin_pt=6.0):
        self.dir = crops_dir
        self.dpi = dpi
        self.margin = margin_pt
        os.makedirs(crops_dir, exist_ok=True)

    def write_page(self, path, page, res, vp, own=None):
        stem = os.path.splitext(os.path.basename(path))[0]
        pno = page.index + 1
        img = page.render(self.dpi)
        views = res["views"]
        info = []
        clean_full = {}
        po = None
        notes = []
        if vp is not None and page.kind == "vector":
            from .pdfobjects import PageObjects, map_trace_chars_to_spans
            try:
                po = PageObjects(path, page.index)
            except Exception as e:
                po = None
                notes.append(f"content stream parse failed: {e}")
            if po is not None and not po.ok:
                notes.append("content mapping unavailable: " + "; ".join(po.problems))
                po = None
        if po is not None:
            path_owner, text_owner, mixed = vector_ownership(vp)
            seg_owner2 = _seg_owner_with_symbols(vp, notes)
            pid = vp.vc.path_id
            for k in range(len(vp.vc.paths)):
                if path_owner[k] >= 0:
                    continue
                vs = set(int(v) for v in seg_owner2[pid == k] if v >= 0)
                if len(vs) == 1:
                    path_owner[k] = vs.pop()
            mixed_owners = {}
            for k in mixed:
                mixed_owners[k] = set(int(v) for v in vp.ownership["seg_owner"][vp.vc.path_id == k] if v >= 0)
            path_owner, text_owner = _symbol_group_refine(vp, path_owner, text_owner, notes)
            if mixed:
                notes.append(f"{len(mixed)} painted paths contain segments of several owners (kept in the clean crop of every view owning a part)")
            span_owner_m = merged_text_span_owner(vp, text_owner)
            g2s = map_trace_chars_to_spans(po)
            glyph_owner = np.array([span_owner_m[s] if s >= 0 else -2 for s in g2s])
            # pipeline page.texts order == dict span order? verified by count
            if len(span_owner_m) != len(po.spans):
                notes.append("span count mismatch; clean crops skipped")
                po = None
        for v in views:
            vid = v["id"]
            box = v["bbox_pt"]
            plain = _crop(img, box, self.dpi, self.margin)
            pf = os.path.join(self.dir, f"{stem}_p{pno}_V{vid}.png")
            cv2.imwrite(pf, cv2.cvtColor(plain, cv2.COLOR_RGB2BGR))
            rec = dict(id=vid, label=v["label"], plain=pf, clean=None, conflicts=v.get("conflicts", []),
                       flags=v["flags"], excluded=v.get("excluded_annotations", []))
            if po is not None:
                vi = v.get("view_index", vid - 1)
                keep_d = set(np.where(path_owner == vi)[0].tolist())
                for k in mixed:
                    if vi in mixed_owners.get(k, ()):
                        keep_d.add(int(k))
                keep_g = set(np.where(glyph_owner == vi)[0].tolist())
                cimg = po.render_subset(keep_d, keep_g, self.dpi)
                clean = _crop(cimg, box, self.dpi, self.margin)
                cf = os.path.join(self.dir, f"{stem}_p{pno}_V{vid}_clean.png")
                cv2.imwrite(cf, cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
                rec["clean"] = cf
            elif own is not None:
                vi = v.get("view_index", vid - 1)
                cimg = _raster_clean(img, own, vi)
                clean = _crop(cimg, box, self.dpi, self.margin)
                cf = os.path.join(self.dir, f"{stem}_p{pno}_V{vid}_clean.png")
                cv2.imwrite(cf, cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
                rec["clean"] = cf
            info.append(rec)
        return info, notes


def _raster_clean(img, own, vi):
    """raster pages: keep only pixels owned by view vi (ownership map from the raster engine)."""
    m = (own["own"] == vi).astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    if own.get("M") is not None:
        Minv = cv2.invertAffineTransform(own["M"])
        m = cv2.warpAffine(m, Minv, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = np.full_like(img, 255)
    out[m > 0] = img[m > 0]
    return out


def _font(size):
    from PIL import ImageFont
    paths = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    fp = next((f for f in paths if os.path.exists(f)), None)
    return ImageFont.truetype(fp, size) if fp else ImageFont.load_default()


def _status(r):
    bad = "main_bbox_unresolved_conflict" in r["flags"]
    exc = "own_annotation_excluded" in r["flags"]
    if bad:
        return "冲突检查：有未解决冲突", (190, 0, 0)
    if exc:
        return "冲突检查：无外来元素，但本视图有标注被排除", (170, 110, 0)
    return "冲突检查：干净", (0, 120, 0)


def contact_sheet(info, out_path, title="", with_clean=True, cell_w=1000):
    """one PNG: rows = views; columns = plain crop (+ clean crop)."""
    from PIL import Image, ImageDraw
    font, sfont, tfont = _font(34), _font(26), _font(42)
    cols = 2 if (with_clean and any(r["clean"] for r in info)) else 1
    gap, label_h, colhead = 24, 56, 44 if cols == 2 else 0
    rows = []
    for r in info:
        ims = [Image.open(r["plain"]).convert("RGB")]
        if cols == 2:
            ims.append(Image.open(r["clean"]).convert("RGB") if r["clean"] else None)
        sc = []
        for im in ims:
            if im is None:
                sc.append(None); continue
            k = cell_w / im.width
            sc.append(im.resize((cell_w, max(1, int(round(im.height * k)))), Image.LANCZOS))
        rows.append(sc)
    head = 90 if title else 10
    total_h = head + colhead + sum(label_h + max(im.height for im in row if im is not None) + gap for row in rows)
    total_w = gap + cols * (cell_w + gap)
    sheet = Image.new("RGB", (total_w, total_h), "white")
    dr = ImageDraw.Draw(sheet)
    if title:
        dr.text((gap, 22), title, fill="black", font=tfont)
    y = head
    if cols == 2:
        dr.text((gap + 6, y + 4), "① 原图裁剪（严格按主框裁剪 + 纯白边，不做任何处理）", fill=(60, 60, 60), font=sfont)
        dr.text((gap + cell_w + gap + 6, y + 4), "② 干净版（同一区域，只保留归属于该视图的元素）", fill=(60, 60, 60), font=sfont)
        y += colhead
    for r, row in zip(info, rows):
        name = f"V{r['id']}" + (f"  {r['label']}" if r["label"] else "")
        st, col = _status(r)
        dr.text((gap, y + 6), name, fill="black", font=font)
        w = dr.textlength(name, font=font)
        dr.text((gap + w + 40, y + 10), f"[{st}]", fill=col, font=sfont)
        y += label_h
        rh = max(im.height for im in row if im is not None)
        for ci, im in enumerate(row):
            x = gap + ci * (cell_w + gap)
            if im is None:
                continue
            sheet.paste(im, (x, y))
            dr.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=(190, 190, 190))
        y += rh + gap
    sheet.save(out_path)
    return out_path


# ----------------------------------------------------------------------------------------------
def _seg_owner_with_symbols(vp, notes):
    """segment owners, plus unowned small symbols (balloon / item circles, datum boxes ...) that touch
    something owned by exactly one view (directly or through other such symbols)."""
    from .geometry import candidate_pairs, seg_seg_dist
    own = vp.ownership["seg_owner"].copy()
    segs = vp.segs
    S = vp.S
    loose = np.where((own < 0) & ~np.isin(vp.label, ["frame", "table"]))[0]
    if not len(loose):
        return own
    # components of loose segments (any contact)
    from .geometry import UnionFind
    uf = UnionFind(len(loose))
    tol = max(1.0, vp.tol)
    pi, pj = candidate_pairs(vp.bb[loose], tol)
    if len(pi):
        d = seg_seg_dist(segs[loose[pi]], segs[loose[pj]])
        for a, b in zip(pi[d <= tol], pj[d <= tol]):
            uf.union(int(a), int(b))
    lab = np.array(uf.labels())
    comp_of = {}
    for k, l in enumerate(lab):
        comp_of.setdefault(int(l), []).append(int(loose[k]))
    comps = []
    for ids in comp_of.values():
        ids = np.array(ids)
        b = np.array([vp.bb[ids][:, 0].min(), vp.bb[ids][:, 1].min(), vp.bb[ids][:, 2].max(), vp.bb[ids][:, 3].max()])
        if max(b[2] - b[0], b[3] - b[1]) <= 0.15 * S:
            comps.append(ids)
    owned_idx = np.where(own >= 0)[0]
    if not len(owned_idx) or not comps:
        return own

    def touching_views(ids):
        views = set()
        # owned segments near this component
        cb = vp.bb[ids]
        cbb = np.array([cb[:, 0].min(), cb[:, 1].min(), cb[:, 2].max(), cb[:, 3].max()])
        cand = owned_idx[(vp.bb[owned_idx][:, 2] >= cbb[0] - tol) & (vp.bb[owned_idx][:, 0] <= cbb[2] + tol) &
                         (vp.bb[owned_idx][:, 3] >= cbb[1] - tol) & (vp.bb[owned_idx][:, 1] <= cbb[3] + tol)]
        if len(cand):
            ii, jj = np.meshgrid(np.arange(len(ids)), np.arange(len(cand)), indexing="ij")
            d = seg_seg_dist(segs[ids[ii.ravel()]], segs[cand[jj.ravel()]]).reshape(len(ids), len(cand))
            hit = cand[(d <= tol).any(0)]
            views = set(int(v) for v in own[hit])
        return views

    comp_views = [touching_views(ids) for ids in comps]
    # propagate through touching loose components
    cbbs = []
    for ids in comps:
        cb = vp.bb[ids]
        cbbs.append(np.array([cb[:, 0].min(), cb[:, 1].min(), cb[:, 2].max(), cb[:, 3].max()]))
    for _ in range(4):
        changed = False
        for i in range(len(comps)):
            for j in range(len(comps)):
                if i == j:
                    continue
                a, b = cbbs[i], cbbs[j]
                if a[2] < b[0] - tol or a[0] > b[2] + tol or a[3] < b[1] - tol or a[1] > b[3] + tol:
                    continue
                ii, jj = np.meshgrid(np.arange(len(comps[i])), np.arange(len(comps[j])), indexing="ij")
                d = seg_seg_dist(segs[comps[i][ii.ravel()]], segs[comps[j][jj.ravel()]])
                if (d <= tol).any() and not comp_views[i] >= comp_views[j]:
                    comp_views[i] = comp_views[i] | comp_views[j]
                    changed = True
        if not changed:
            break
    n_added = 0
    for ids, vs in zip(comps, comp_views):
        if len(vs) == 1:
            own[ids] = next(iter(vs))
            n_added += 1
    if n_added:
        notes.append(f"{n_added} unowned small symbols attached to the view they touch (clean crops only)")
    return own


def _text_owner_with_symbols(vp, text_owner, seg_owner):
    """unowned text inside a symbol (balloon number) whose strokes got the symbol's owner."""
    from .geometry import box_inter_area, box_area
    out = text_owner.copy()
    pid = vp.vc.path_id
    for ti, t in enumerate(vp.texts):
        if out[ti] >= 0:
            continue
        tb = np.array(t.bbox, float)
        ta = box_area(tb)
        if ta <= 0:
            continue
        # segments whose bbox is inside the text box expanded a bit (symbol outline around the text)
        e = 0.6 * max(2.0, tb[3] - tb[1])
        ex = tb + np.array([-e, -e, e, e])
        m = (vp.bb[:, 0] >= ex[0]) & (vp.bb[:, 2] <= ex[2]) & (vp.bb[:, 1] >= ex[1]) & (vp.bb[:, 3] <= ex[3])
        owners = set(int(v) for v in seg_owner[m] if v >= 0)
        if len(owners) == 1 and m.sum() >= 8:     # surrounded by a symbol outline
            out[ti] = owners.pop()
    return out


# ----------------------------------------------------------------------------------------------
def _symbol_group_refine(vp, path_owner, text_owner, notes):
    """clean-crop only refinement. Groups connected small annotation paths that contain no view
    geometry ('symbol groups': datum symbols, GD&T frames, boxed dimensions ...).
      (a) if a group's paths carry several owners, or an unowned path, every path/text of the group
          takes the owner of the segments touching the group from outside (e.g. datum box + stem +
          triangle), when that is a single view;
      (b) an unowned group whose frame encloses a small owned symbol (e.g. GD&T cell around the
          perpendicularity symbol) takes that symbol's owner.
    Returns (path_owner, text_owner) copies."""
    from .geometry import candidate_pairs, seg_seg_dist, UnionFind
    path_owner = path_owner.copy()
    text_owner = text_owner.copy()
    own0 = vp.ownership["seg_owner"]
    pid = vp.vc.path_id
    npth = int(pid.max()) + 1 if len(pid) else 0
    if npth == 0:
        return path_owner, text_owner
    tol = max(1.0, vp.tol)
    uf = UnionFind(npth)
    ok = ~np.isin(vp.label, ["frame", "table"])
    idx = np.where(ok)[0]
    pi, pj = candidate_pairs(vp.bb[idx], tol)
    if len(pi):
        d = seg_seg_dist(vp.segs[idx[pi]], vp.segs[idx[pj]])
        for a, b in zip(idx[pi[d <= tol]], idx[pj[d <= tol]]):
            uf.union(int(pid[a]), int(pid[b]))
    P = {}
    for k in range(npth):
        ids = np.where(pid == k)[0]
        if not len(ids):
            continue
        bb = vp.bb[ids]
        P[k] = dict(bb=np.array([bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()]),
                    core="core" in set(vp.label[ids]), bad=bool(np.isin(vp.label[ids], ["frame", "table"]).all()))
    comps = {}
    for k in P:
        comps.setdefault(uf.find(k), []).append(k)
    groups = []
    for ks in comps.values():
        if any(P[k]["core"] or P[k]["bad"] for k in ks):
            continue
        bbs = np.array([P[k]["bb"] for k in ks])
        cb = np.array([bbs[:, 0].min(), bbs[:, 1].min(), bbs[:, 2].max(), bbs[:, 3].max()])
        if max(cb[2] - cb[0], cb[3] - cb[1]) > 0.12 * vp.S:
            continue
        owners = set(int(path_owner[k]) for k in ks if k < len(path_owner) and path_owner[k] >= 0)
        segs = np.where(np.isin(pid, ks))[0]
        groups.append(dict(paths=ks, bb=cb, owners=owners, segs=segs))

    def inside(inner, outer, e=0.5):
        return (inner[0] >= outer[0] - e and inner[2] <= outer[2] + e and
                inner[1] >= outer[1] - e and inner[3] <= outer[3] + e)

    n_fix = 0
    for g in groups:
        target = None
        # (a) outside touching segments
        gs = g["segs"]
        others = np.where(ok & ~np.isin(pid, g["paths"]))[0]
        if len(gs) and len(others):
            cb = g["bb"]
            cand = others[(vp.bb[others][:, 2] >= cb[0] - tol) & (vp.bb[others][:, 0] <= cb[2] + tol) &
                          (vp.bb[others][:, 3] >= cb[1] - tol) & (vp.bb[others][:, 1] <= cb[3] + tol)]
            if len(cand):
                ii, jj = np.meshgrid(np.arange(len(gs)), np.arange(len(cand)), indexing="ij")
                d = seg_seg_dist(vp.segs[gs[ii.ravel()]], vp.segs[cand[jj.ravel()]]).reshape(len(gs), len(cand))
                hit = cand[(d <= tol).any(0)]
                ov = set(int(v) for v in own0[hit] if v >= 0)
                if len(ov) == 1:
                    target = ov.pop()
        # (a2) nothing outside touches the group, but its own paths disagree: majority owner by length
        if target is None and len(g["owners"]) >= 2:
            from collections import Counter
            cnt = Counter()
            for k in g["paths"]:
                if k < len(path_owner) and path_owner[k] >= 0:
                    ids = np.where(pid == k)[0]
                    cnt[int(path_owner[k])] += float(np.hypot(vp.segs[ids][:, 2] - vp.segs[ids][:, 0],
                                                              vp.segs[ids][:, 3] - vp.segs[ids][:, 1]).sum())
            if cnt:
                (v1, l1), *rest = cnt.most_common()
                if not rest or l1 >= 2 * rest[0][1]:
                    target = v1
        # (b) enclosed owned symbol (another group strictly inside this one)
        if target is None and not g["owners"]:
            ov = set()
            for h in groups:
                if h is g or not h["owners"]:
                    continue
                if inside(h["bb"], g["bb"]) and not inside(g["bb"], h["bb"]):
                    ov |= h["owners"]
            if len(ov) == 1:
                target = ov.pop()
        if target is None:
            continue
        cur = set(int(path_owner[k]) for k in g["paths"] if k < len(path_owner))
        changed = False
        if cur != {target}:
            for k in g["paths"]:
                if k < len(path_owner):
                    path_owner[k] = target
            changed = True
        for ti, t in enumerate(vp.texts):
            tb = np.array(t.bbox, float)
            if inside(tb, g["bb"], 1.0) and text_owner[ti] != target:
                text_owner[ti] = target
                changed = True
        if changed:
            n_fix += 1
    if n_fix:
        notes.append(f"{n_fix} symbol groups (datum / GD&T frames ...) made consistent (clean crops only)")
    return path_owner, text_owner
