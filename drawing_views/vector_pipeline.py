"""View segmentation for vector (CAD exported) PDF pages."""
from __future__ import annotations
import re
import numpy as np
import cv2
from .config import Config
from .geometry import (connected_segments, seg_bboxes, point_seg_dist, seg_seg_dist, candidate_pairs,
                       box_union, box_gap, box_inter_area, box_area, box_contains, clip_seg_to_box,
                       seg_angle, angle_diff, UnionFind)
from .layout import detect_frame_from_lines, cell_regions
from . import views as V

# segment labels
FRAME, TABLE, TEXT, ANNO, CORE, SOFT, NOISE, ABOX = "frame", "table", "text", "anno", "core", "soft", "noise", "annobox"

LABEL_RE = re.compile(r"(VIEW|SECTION|DETAIL|SCALE|视图|剖|局部|放大|向视|比例|^\s*[A-Z]\s*[-–]\s*[A-Z]\s*$)", re.I)


class VectorPage:
    def __init__(self, page, cfg: Config):
        self.page, self.cfg = page, cfg
        vc = page.vector
        self.vc = vc
        self.W, self.H = page.width, page.height
        self.S = min(self.W, self.H)
        self.tol = max(cfg.connect_tol_min, cfg.connect_tol_frac * self.S)
        n = len(vc.segs)
        self.label = np.array([""] * n, dtype=object)
        self.sub = np.array([""] * n, dtype=object)   # annotation subtype
        self.segs = vc.segs
        self.length = np.hypot(vc.segs[:, 2] - vc.segs[:, 0], vc.segs[:, 3] - vc.segs[:, 1])
        self.ang = seg_angle(vc.segs) if n else np.zeros(0)
        self.bb = seg_bboxes(vc.segs) if n else np.zeros((0, 4))
        from .textutil import merge_lines
        self.texts = merge_lines(page.texts)
        self.text_label = [""] * len(self.texts)
        self.debug = {}

    # ------------------------------------------------------------------ helpers
    def free(self):
        return self.label == ""

    def axis_masks(self):
        dx = np.abs(self.segs[:, 2] - self.segs[:, 0]); dy = np.abs(self.segs[:, 3] - self.segs[:, 1])
        h = (dy <= 0.35) & (dx > 0.5)
        v = (dx <= 0.35) & (dy > 0.5)
        return h, v

    # ------------------------------------------------------------------ 1 frame
    def find_frame(self):
        s = self.segs
        h, v = self.axis_masks()
        hl = np.stack([(s[h, 1] + s[h, 3]) / 2, np.minimum(s[h, 0], s[h, 2]), np.maximum(s[h, 0], s[h, 2])], 1)
        vl = np.stack([(s[v, 0] + s[v, 2]) / 2, np.minimum(s[v, 1], s[v, 3]), np.maximum(s[v, 1], s[v, 3])], 1)
        fr = detect_frame_from_lines(hl, vl, self.W, self.H)
        self.frame_found = fr["found"]
        if fr["found"]:
            self.frame = np.array(fr["rect"], float)
        else:
            self.frame = np.array([0, 0, self.W, self.H], float)
        self.debug["frame"] = self.frame.tolist()
        x0, y0, x1, y1 = self.frame
        t = max(1.5, self.tol)
        mx = (s[:, 0] + s[:, 2]) / 2; my = (s[:, 1] + s[:, 3]) / 2
        outside = (mx < x0 - t) | (mx > x1 + t) | (my < y0 - t) | (my > y1 + t)
        on_frame = np.zeros(len(s), bool)
        if fr["found"]:
            for xv in (x0, x1):
                on_frame |= v & (np.abs(mx - xv) <= t)
            for yv in (y0, y1):
                on_frame |= h & (np.abs(my - yv) <= t)
            # zone ticks: short perpendicular segments touching the frame from inside
            short = self.length < 0.03 * self.S
            near = np.zeros(len(s), bool)
            for xv in (x0, x1):
                near |= h & (np.minimum(np.abs(s[:, 0] - xv), np.abs(s[:, 2] - xv)) <= t)
            for yv in (y0, y1):
                near |= v & (np.minimum(np.abs(s[:, 1] - yv), np.abs(s[:, 3] - yv)) <= t)
            on_frame |= short & near & self._isolated_tick_mask(short & near)
        self.label[outside | on_frame] = FRAME
        # text outside the frame
        for i, t_ in enumerate(self.texts):
            cx = (t_.bbox[0] + t_.bbox[2]) / 2; cy = (t_.bbox[1] + t_.bbox[3]) / 2
            if cx < x0 or cx > x1 or cy < y0 or cy > y1:
                self.text_label[i] = FRAME

    def _isolated_tick_mask(self, cand):
        """a tick is a segment that does not connect to anything else except the frame."""
        out = np.zeros(len(self.segs), bool)
        idx = np.where(cand)[0]
        others = np.where(~cand)[0]
        if not len(idx):
            return out
        x0, y0, x1, y1 = self.frame
        for i in idx:
            s = self.segs[i]
            # far endpoint (away from frame)
            ends = [(s[0], s[1]), (s[2], s[3])]
            dists = [min(abs(px - x0), abs(px - x1), abs(py - y0), abs(py - y1)) for px, py in ends]
            fx, fy = ends[int(np.argmax(dists))]
            near = (np.abs(self.bb[others, 0] - fx) < 50) & (np.abs(self.bb[others, 1] - fy) < 50)
            cand_o = others[near]
            if len(cand_o) == 0 or point_seg_dist(fx, fy, self.segs[cand_o]).min() > self.tol:
                out[i] = True
        return out

    # ------------------------------------------------------------------ 2 tables / title block
    def find_tables(self):
        h, v = self.axis_masks()
        free = self.free()
        axis = np.where((h | v) & free)[0]
        x0, y0, x1, y1 = self.frame
        t = max(2.0, 1.5 * self.tol)
        self.table_mask = None
        if not len(axis):
            return
        labels = connected_segments(self.segs[axis], self.tol)
        comps = {}
        for k, l in zip(axis, labels):
            comps.setdefault(l, []).append(k)
        table_lines = []
        floating = []
        for l, ids in comps.items():
            ids = np.array(ids)
            s = self.segs[ids]
            touch = False
            if self.frame_found:
                ex = np.concatenate([s[:, [0, 1]], s[:, [2, 3]]])
                touch = bool(np.any((np.abs(ex[:, 0] - x0) <= t) | (np.abs(ex[:, 0] - x1) <= t) |
                                    (np.abs(ex[:, 1] - y0) <= t) | (np.abs(ex[:, 1] - y1) <= t)))
            nh, nv = int(h[ids].sum()), int(v[ids].sum())
            if touch and (nh + nv) >= 2:
                table_lines.append(ids)
            elif nh >= 2 and nv >= 2:
                floating.append(ids)
        all_lines = np.concatenate(table_lines) if table_lines else np.zeros(0, int)
        scale = min(3.0, 2400.0 / max(self.W, self.H))
        self.mask_scale = scale
        other = np.where(free)[0]
        other_pts = (self.segs[other][:, :2] + self.segs[other][:, 2:]) / 2 if len(other) else None
        if len(all_lines):
            mask = cell_regions(self.frame, self.segs[all_lines], self.W, self.H, scale, other_points=other_pts)
        else:
            mask = np.zeros((int(np.ceil(self.H * scale)) + 2, int(np.ceil(self.W * scale)) + 2), np.uint8)
        # floating boxes: feature control frames, datum boxes, floating tables
        abox = np.zeros_like(mask)
        tb = np.array([t_.bbox for t_ in self.texts]) if self.texts else np.zeros((0, 4))
        for ids in floating:
            kind = self._classify_floating(ids, tb, scale)
            if kind is None:
                continue
            bb = box_union(self.bb[ids])
            p = (bb * scale).round().astype(int)
            if kind == "table":
                cv2.rectangle(mask, (p[0], p[1]), (p[2], p[3]), 255, -1)
            else:
                cv2.rectangle(abox, (p[0], p[1]), (p[2], p[3]), 255, -1)
        self.table_mask = mask
        self.abox_mask = abox
        self.debug["n_table_components"] = len(table_lines)
        # apply masks to segments (segment entirely inside -> masked) and texts
        d = max(1, int(round(1.5 * scale)))
        mask_d = cv2.dilate(mask, np.ones((2 * d + 1, 2 * d + 1), np.uint8))
        abox_d = cv2.dilate(abox, np.ones((2 * d + 1, 2 * d + 1), np.uint8))
        for m, lab in ((mask_d, TABLE), (abox_d, ABOX)):
            if not m.any():
                continue
            idx = np.where(self.free())[0]
            if not len(idx):
                continue
            s = self.segs[idx]
            ok = np.ones(len(idx), bool)
            for tt in (0.0, 0.5, 1.0):
                px = ((s[:, 0] + tt * (s[:, 2] - s[:, 0])) * scale).astype(int).clip(0, m.shape[1] - 1)
                py = ((s[:, 1] + tt * (s[:, 3] - s[:, 1])) * scale).astype(int).clip(0, m.shape[0] - 1)
                ok &= m[py, px] > 0
            self.label[idx[ok]] = lab
            for i, t_ in enumerate(self.texts):
                if self.text_label[i]:
                    continue
                cx = int((t_.bbox[0] + t_.bbox[2]) / 2 * scale); cy = int((t_.bbox[1] + t_.bbox[3]) / 2 * scale)
                if 0 <= cy < m.shape[0] and 0 <= cx < m.shape[1] and m[cy, cx]:
                    self.text_label[i] = lab

    def _classify_floating(self, ids, tb, scale):
        bb = box_union(self.bb[ids])
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        if w < 2 or h < 2:
            return None
        # rasterise component alone, find closed cells
        pad = 2
        sc = max(scale, 2.0)
        Wp, Hp = int(w * sc) + 2 * pad + 2, int(h * sc) + 2 * pad + 2
        img = np.zeros((Hp, Wp), np.uint8)
        for s in self.segs[ids]:
            p = ((s - np.array([bb[0], bb[1], bb[0], bb[1]])) * sc + pad).round().astype(int)
            cv2.line(img, (p[0], p[1]), (p[2], p[3]), 255, 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats((img == 0).astype(np.uint8), connectivity=4)
        cells = []
        for k in range(1, n):
            x, y, cw, ch, a = st[k]
            if x == 0 or y == 0 or x + cw >= Wp or y + ch >= Hp:
                continue   # outside region
            cells.append((bb[0] + (x - pad) / sc, bb[1] + (y - pad) / sc,
                          bb[0] + (x + cw - pad) / sc, bb[1] + (y + ch - pad) / sc))
        if not cells:
            return None
        with_text = 0
        for c in cells:
            ca = box_area(c)
            cov = sum(box_inter_area(c, t_) for t_ in tb) / max(ca, 1e-6)
            if cov >= 0.2:
                with_text += 1
        frac = with_text / len(cells)
        tiling = sum(box_area(c) for c in cells) / max(w * h, 1e-6)   # cells must tile the component
        if tiling < 0.8:
            return None
        if max(w, h) < 0.3 * self.S and frac >= 0.6:
            return "annobox"
        if len(cells) >= 4 and frac >= 0.6:
            return "table"
        return None

    # ------------------------------------------------------------------ 3 text
    def remove_text(self):
        idx = np.where(self.free())[0]
        if not len(idx) or not self.texts:
            return
        tb = np.array([t_.bbox for t_ in self.texts], float)
        e = 1.0
        tb = tb + np.array([-e, -e, e, e])
        bb = self.bb[idx]
        # segment bbox inside some text bbox
        inside = np.zeros(len(idx), bool)
        for t_ in tb:
            inside |= (bb[:, 0] >= t_[0]) & (bb[:, 1] >= t_[1]) & (bb[:, 2] <= t_[2]) & (bb[:, 3] <= t_[3])
        self.label[idx[inside]] = TEXT
        # filled glyph-like paths overlapping text (fonts converted to paths)

    # ------------------------------------------------------------------ 4 annotations
    def find_annotations(self):
        vc = self.vc
        amax = self.cfg.arrow_max_frac * self.S
        arrows = []
        for k, p in enumerate(vc.paths):
            if not p["fill"]:
                continue
            a0, b0 = p["seg_range"]
            if b0 - a0 < 2:
                continue
            # split a filled path into sub-polygons (one path may hold many arrowheads)
            subs, start = [], a0
            for q in range(a0 + 1, b0):
                if np.hypot(*(vc.segs[q, :2] - vc.segs[q - 1, 2:])) > 0.05:
                    subs.append((start, q)); start = q
            subs.append((start, b0))
            for a, b in subs:
                if b - a < 2 or b - a > 40:
                    continue
                pts = np.concatenate([vc.segs[a:b, :2], vc.segs[a:b, 2:]])
                r = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
                w, h = r[2] - r[0], r[3] - r[1]
                if max(w, h) > amax or max(w, h) < 0.8:
                    continue
                if not np.all(np.isin(self.label[a:b], ["", TEXT])):
                    continue
                c = pts.mean(0)
                d = np.hypot(*(pts - c).T)
                tip = pts[np.argmax(d)]
                axis = tip - c
                elong = max(w, h) / max(min(w, h), 1e-3)
                # elongation along the arrow axis (rotation invariant)
                u = axis / max(np.hypot(*axis), 1e-6)
                along = np.ptp(pts @ u); across = np.ptp(pts @ np.array([-u[1], u[0]]))
                elong = along / max(across, 1e-3)
                arrows.append(dict(path=k, seg=(a, b), rect=r, tip=tip, c=c,
                                   ang=float(np.mod(np.arctan2(axis[1], axis[0]), np.pi)), elong=elong))
        arrows = self._group_arrows(arrows, amax)
        self.arrows = arrows
        for ar in arrows:
            for a, b in ar["segs"]:
                self.label[a:b] = ANNO
                self.sub[a:b] = "arrow"
        self.debug["n_arrows"] = len(arrows)
        # dimension / leader lines: segment end touches an arrowhead and is collinear with it
        free = np.where(self.free())[0]
        s = self.segs[free]
        dimset = set()
        for ar in arrows:
            if ar["elong"] < 1.3:      # dots / squares: terminators without direction
                ang_ok = np.ones(len(free), bool)
            else:
                ang_ok = angle_diff(self.ang[free], ar["ang"]) < np.radians(20)
            r = np.array(ar["rect"]) + np.array([-1.0, -1.0, 1.0, 1.0])
            e1 = (s[:, 0] >= r[0]) & (s[:, 0] <= r[2]) & (s[:, 1] >= r[1]) & (s[:, 1] <= r[3])
            e2 = (s[:, 2] >= r[0]) & (s[:, 2] <= r[2]) & (s[:, 3] >= r[1]) & (s[:, 3] <= r[3])
            alen = max(ar["rect"][2] - ar["rect"][0], ar["rect"][3] - ar["rect"][1])
            dend_tip = np.minimum(np.hypot(s[:, 0] - ar["tip"][0], s[:, 1] - ar["tip"][1]),
                                  np.hypot(s[:, 2] - ar["tip"][0], s[:, 3] - ar["tip"][1]))
            through = (point_seg_dist(ar["tip"][0], ar["tip"][1], s) < 0.8) & (dend_tip <= 3 * alen)
            hit = (e1 | e2 | through) & ang_ok & (self.length[free] < 0.6 * max(self.W, self.H))
            for i in free[hit]:
                dimset.add(int(i))
        dims = np.array(sorted(dimset), int)
        # dimension lines are drawn in the thin line class: reject candidates clearly thicker
        # than the typical candidate (those are outline edges that an arrow tip happens to touch)
        if len(dims) >= 3:
            self.w_dim = float(np.median(self.vc.width[dims]))
            dims = dims[self.vc.width[dims] <= 1.25 * self.w_dim + 1e-6]
        else:
            self.w_dim = None
        self.label[dims] = ANNO
        self.sub[dims] = "dim"
        self._propagate_chains(dims)
        dims = np.where(self.sub == "dim")[0]
        # extension lines
        pts = [self.segs[dims][:, :2], self.segs[dims][:, 2:]] if len(dims) else []
        tips = np.array([ar["tip"] for ar in arrows]).reshape(-1, 2)
        P = np.concatenate(pts + [tips]) if len(dims) else tips
        dimang = np.concatenate([self.ang[dims], self.ang[dims], [ar["ang"] for ar in arrows]]) if len(dims) else \
            np.array([ar["ang"] for ar in arrows])
        over = min(max(0.012 * self.S, 6.0), 15.0)
        free = np.where(self.free())[0]
        if len(P) and len(free):
            s = self.segs[free]
            bbf = self.bb[free]
            for (px, py), pa in zip(P, dimang):
                near = (bbf[:, 0] - 2 <= px) & (bbf[:, 2] + 2 >= px) & (bbf[:, 1] - 2 <= py) & (bbf[:, 3] + 2 >= py)
                if not near.any():
                    continue
                ii = np.where(near)[0]
                d = point_seg_dist(px, py, s[ii])
                perp = angle_diff(self.ang[free[ii]], pa) > np.radians(70)
                dend = np.minimum(np.hypot(s[ii, 0] - px, s[ii, 1] - py), np.hypot(s[ii, 2] - px, s[ii, 3] - py))
                ok = (d < max(1.0, self.tol)) & perp & (dend <= over)
                if self.w_dim is not None:
                    ok &= self.vc.width[free[ii]] <= 1.25 * self.w_dim + 1e-6
                self.label[free[ii[ok]]] = ANNO
                self.sub[free[ii[ok]]] = "ext"

    def _group_arrows(self, arrows, amax):
        """fans of tiny triangles (filled dots / arrowheads exported piecewise) -> one terminator."""
        n = len(arrows)
        if n < 2:
            for a in arrows:
                a["segs"] = [a["seg"]]
            return arrows
        uf = UnionFind(n)
        R = np.array([a["rect"] for a in arrows], float)
        for i in range(n):
            ov = (R[:, 0] <= R[i, 2] + 0.3) & (R[:, 2] >= R[i, 0] - 0.3) & (R[:, 1] <= R[i, 3] + 0.3) & (R[:, 3] >= R[i, 1] - 0.3)
            for j in np.where(ov)[0]:
                if j > i:
                    uf.union(i, j)
        lab = uf.labels()
        out = []
        for l in np.unique(lab):
            mem = [arrows[i] for i in np.where(lab == l)[0]]
            if len(mem) == 1:
                mem[0]["segs"] = [mem[0]["seg"]]
                out.append(mem[0]); continue
            pts = np.concatenate([np.concatenate([self.vc.segs[a:b, :2], self.vc.segs[a:b, 2:]]) for a, b in
                                  (m["seg"] for m in mem)])
            r = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
            if max(r[2] - r[0], r[3] - r[1]) > amax:
                for m in mem:
                    m["segs"] = [m["seg"]]
                out.extend(mem); continue
            c = pts.mean(0)
            d = np.hypot(*(pts - c).T)
            tip = pts[np.argmax(d)]
            axis = tip - c
            u = axis / max(np.hypot(*axis), 1e-6)
            elong = np.ptp(pts @ u) / max(np.ptp(pts @ np.array([-u[1], u[0]])), 1e-3)
            out.append(dict(path=mem[0]["path"], seg=mem[0]["seg"], segs=[m["seg"] for m in mem], rect=r, tip=tip,
                            c=c, ang=float(np.mod(np.arctan2(axis[1], axis[0]), np.pi)), elong=elong))
        return out

    def _propagate_chains(self, seeds):
        """extend dim/leader marks along curve pieces / leader landings connected end-to-end."""
        if not len(seeds):
            return
        frontier = list(seeds)
        it = 0
        while frontier and it < 60:
            it += 1
            new = []
            free = np.where(self.free())[0]
            if not len(free):
                break
            fs = self.segs[free]
            for i in frontier:
                si = self.segs[i]
                for (px, py) in ((si[0], si[1]), (si[2], si[3])):
                    # endpoints of free segments that coincide with this endpoint
                    d1 = np.hypot(fs[:, 0] - px, fs[:, 1] - py)
                    d2 = np.hypot(fs[:, 2] - px, fs[:, 3] - py)
                    m = np.where((d1 < 0.3) | (d2 < 0.3))[0]
                    if len(m) != 1:
                        continue          # junction or nothing: stop
                    j = free[m[0]]
                    same_style = (self.vc.path_id[j] == self.vc.path_id[i]) or (
                        abs(self.vc.width[j] - self.vc.width[i]) < 0.05 and
                        np.allclose(self.vc.color[j], self.vc.color[i], atol=0.05))
                    if not same_style:
                        continue
                    smooth = angle_diff(self.ang[j], self.ang[i]) < np.radians(35)
                    landing = self.length[j] < 0.06 * self.S
                    if getattr(self, "w_dim", None) is not None and self.vc.width[j] > 1.25 * self.w_dim + 1e-6:
                        continue
                    if smooth or landing:
                        # do not walk into geometry: other end must not be a junction
                        self.label[j] = ANNO; self.sub[j] = "dim"
                        new.append(j)
            frontier = new

    # ------------------------------------------------------------------ 5 core / soft
    def classify_widths(self):
        idx = np.where(self.free())[0]
        if not len(idx):
            self.w_out = 0
            return
        w = np.round(self.vc.width[idx] / 0.05) * 0.05
        L = self.length[idx]
        tot = L.sum()
        uniq = np.unique(w)
        lens = {u: L[w == u].sum() for u in uniq}
        solid_lens = {u: L[(w == u) & (self.vc.dash[idx] == 0)].sum() for u in uniq}
        cands = [u for u in uniq if solid_lens[u] >= 0.15 * tot]
        w_out = max(cands) if cands else max(lens, key=lens.get)
        self.w_out = float(w_out)
        solid = self.vc.dash[idx] == 0
        # width of dimension lines (thin line class) if dimensions were detected
        dims = np.where(self.sub == "dim")[0]
        w_thin = float(np.median(self.vc.width[dims])) if len(dims) >= 3 else None
        if w_thin is not None and w_out > 1.15 * w_thin:
            thr = 1.15 * w_thin
        else:
            # split solid widths at the largest ratio gap (classes with >= 3% of the length only)
            sw = sorted(u for u in uniq if solid_lens[u] >= 0.03 * tot)
            thr = 0.0
            if len(sw) >= 2:
                ratios = [(sw[i + 1] / max(sw[i], 1e-6), i) for i in range(len(sw) - 1)]
                r, i = max(ratios)
                if r >= 1.25:
                    thr = (sw[i] + sw[i + 1]) / 2
        self.width_distinct = thr > 0
        core = solid & (self.vc.width[idx] >= thr - 1e-6)
        self.label[idx[core]] = CORE
        self.label[idx[~core]] = SOFT
        self.debug["w_out"] = self.w_out
        self.debug["width_distinct"] = self.width_distinct

    # ------------------------------------------------------------------ 6 clustering
    def cluster(self):
        core = np.where(self.label == CORE)[0]
        S = self.S
        clusters = []
        if len(core):
            lab = connected_segments(self.segs[core], self.tol)
            groups = {}
            for i, l in zip(core, lab):
                groups.setdefault(l, []).append(i)
            clusters = [np.array(g) for g in groups.values()]
        clusters = [dict(ids=g, bbox=box_union(self.bb[g]), kind="vector") for g in clusters]
        clusters = self._merge_clusters(clusters)
        # raster images inside the drawing area (e.g. shaded isometric views)
        for im in self.page.images:
            bb = np.array(im.bbox, float)
            if box_area(bb) < (self.cfg.min_view_frac * S) ** 2:
                continue
            if not box_contains(self.frame, bb, 2):
                continue
            if self._in_mask(self.table_mask, bb):
                continue
            tb = self._trim_image_bbox(bb)
            if tb is None:
                continue
            clusters.append(dict(ids=np.zeros(0, int), bbox=tb, kind="image"))
        clusters = self._merge_clusters(clusters)
        # filter
        out, dropped = [], []
        minv = self.cfg.min_view_frac * S
        for c in clusters:
            w, h = c["bbox"][2] - c["bbox"][0], c["bbox"][3] - c["bbox"][1]
            reason = None
            if max(w, h) < minv:
                reason = "too_small"
            elif min(w, h) < 2.0:
                reason = "degenerate_line"
            elif c["kind"] == "vector" and len(c["ids"]) < 3:
                reason = "too_few_segments"
            elif c["kind"] == "vector" and self._texty(c):
                reason = "text_like"
            if reason:
                c["drop_reason"] = reason
                dropped.append(c)
                if len(c["ids"]):
                    self.label[c["ids"]] = NOISE
            else:
                out.append(c)
        self.clusters = out
        self.dropped = dropped

    def _texty(self, c):
        bb = c["bbox"]
        if not self.texts:
            return False
        a = box_area(bb)
        cov = sum(box_inter_area(bb, t_.bbox) for t_ in self.texts)
        return cov > 0.5 * a and max(bb[2] - bb[0], bb[3] - bb[1]) < 0.08 * self.S

    def _in_mask(self, mask, bb):
        if mask is None or not mask.any():
            return False
        sc = self.mask_scale
        p = (np.array(bb) * sc).astype(int)
        sub = mask[max(0, p[1]):p[3] + 1, max(0, p[0]):p[2] + 1]
        return sub.size > 0 and (sub > 0).mean() > 0.5

    def _trim_image_bbox(self, bb):
        dpi = 100
        img = self.page.render(dpi)
        sc = dpi / 72.0
        p = (bb * sc).astype(int)
        sub = img[max(0, p[1]):p[3], max(0, p[0]):p[2]]
        if sub.size == 0:
            return None
        ink = sub.min(2) < 235
        if ink.mean() < 0.01:
            return None
        ys, xs = np.where(ink)
        return np.array([bb[0] + xs.min() / sc, bb[1] + ys.min() / sc, bb[0] + (xs.max() + 1) / sc,
                         bb[1] + (ys.max() + 1) / sc])

    def _merge_clusters(self, clusters):
        S = self.S
        gap = self.cfg.gap_merge_frac * S
        soft_bridge = np.where((self.label == SOFT) & (self.vc.dash != 2))[0]
        changed = True
        while changed and len(clusters) > 1:
            changed = False
            n = len(clusters)
            uf = UnionFind(n)
            boxes = np.array([c["bbox"] for c in clusters])
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = boxes[i], boxes[j]
                    if box_contains(a, b, 1.0) or box_contains(b, a, 1.0):
                        uf.union(i, j); continue
                    inter = box_inter_area(a, b)
                    if inter > 0.3 * min(box_area(a), box_area(b)):
                        uf.union(i, j); continue
                    if box_gap(a, b) <= gap and self._seg_gap(clusters[i], clusters[j]) <= gap:
                        uf.union(i, j); continue
            # soft bridges (hidden lines / hatching joining parts of one view)
            if len(soft_bridge) and n > 1:
                for k in soft_bridge:
                    sk = self.segs[k]
                    touched = []
                    for i in range(n):
                        if box_gap(boxes[i], self.bb[k]) > self.tol or not len(clusters[i]["ids"]):
                            continue
                        d = seg_seg_dist(np.repeat(sk[None], len(clusters[i]["ids"]), 0), self.segs[clusters[i]["ids"]])
                        if d.min() <= self.tol:
                            touched.append(i)
                    if len(touched) >= 2:
                        sizes = [max(boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]) for i in touched]
                        if self.length[k] < 0.5 * min(sizes):
                            for i in touched[1:]:
                                uf.union(touched[0], i)
            lab = uf.labels()
            if len(set(lab)) < n:
                changed = True
                new = {}
                for i, l in enumerate(lab):
                    new.setdefault(l, []).append(clusters[i])
                clusters = []
                for grp in new.values():
                    ids = np.concatenate([g["ids"] for g in grp]).astype(int)
                    kinds = {g["kind"] for g in grp}
                    clusters.append(dict(ids=ids, bbox=box_union([g["bbox"] for g in grp]),
                                         kind="vector" if "vector" in kinds else "image"))
        return clusters

    def _seg_gap(self, ca, cb):
        if not len(ca["ids"]) or not len(cb["ids"]):
            return box_gap(ca["bbox"], cb["bbox"])
        a, b = self.segs[ca["ids"]], self.segs[cb["ids"]]
        # restrict to segments near the other box
        g = self.cfg.gap_merge_frac * self.S + 1
        ea = cb["bbox"] + np.array([-g, -g, g, g]); eb = ca["bbox"] + np.array([-g, -g, g, g])
        ba, bb_ = seg_bboxes(a), seg_bboxes(b)
        a = a[(ba[:, 2] >= ea[0]) & (ba[:, 0] <= ea[2]) & (ba[:, 3] >= ea[1]) & (ba[:, 1] <= ea[3])]
        b = b[(bb_[:, 2] >= eb[0]) & (bb_[:, 0] <= eb[2]) & (bb_[:, 3] >= eb[1]) & (bb_[:, 1] <= eb[3])]
        if not len(a) or not len(b):
            return np.inf
        if len(a) * len(b) > 4e6:
            return box_gap(ca["bbox"], cb["bbox"])
        ii, jj = np.meshgrid(np.arange(len(a)), np.arange(len(b)), indexing="ij")
        return float(seg_seg_dist(a[ii.ravel()], b[jj.ravel()]).min())

    # ------------------------------------------------------------------ 7 soft geometry + views
    def build_views(self):
        cfg = self.cfg
        soft = np.where(self.label == SOFT)[0]
        views = []
        for c in self.clusters:
            core_bb = c["bbox"].copy()
            size = max(core_bb[2] - core_bb[0], core_bb[3] - core_bb[1])
            ov = float(np.clip(cfg.soft_overhang_frac * size, cfg.soft_overhang_min, cfg.soft_overhang_max))
            lim = core_bb + np.array([-ov, -ov, ov, ov])
            bb = core_bb.copy()
            used = []
            for k in soft:
                if box_gap(self.bb[k], core_bb) > self.tol:
                    continue
                inside = clip_seg_to_box(self.segs[k], core_bb + np.array([-self.tol] * 2 + [self.tol] * 2))
                if inside is None:
                    continue
                Lin = np.hypot(inside[2] - inside[0], inside[3] - inside[1])
                if Lin < cfg.soft_inside_ratio * self.length[k] - 1e-6:
                    continue
                lim_k = lim
                if self._touches_anno_outside(k, core_bb):
                    lim_k = core_bb      # cutting-plane line: ends carry arrows -> clip at the outline
                cl = clip_seg_to_box(self.segs[k], lim_k)
                if cl is None:
                    continue
                bb = box_union([bb, [min(cl[0], cl[2]), min(cl[1], cl[3]), max(cl[0], cl[2]), max(cl[1], cl[3])]])
                used.append(k)
            views.append(dict(bbox=bb, core_bbox=core_bb, seg_ids=c["ids"], soft_ids=np.array(used, int),
                              kind=c["kind"]))
        self.views = views

    def _touches_anno_outside(self, k, core_bb):
        if not hasattr(self, "_anno_idx"):
            self._anno_idx = np.where(self.label == ANNO)[0]
        ai = self._anno_idx
        if not len(ai):
            return False
        s = self.segs[k]
        for (px, py) in ((s[0], s[1]), (s[2], s[3])):
            if core_bb[0] <= px <= core_bb[2] and core_bb[1] <= py <= core_bb[3]:
                continue
            near = (np.abs(self.bb[ai, 0] - px) < 40) & (np.abs(self.bb[ai, 1] - py) < 40)
            if near.any() and point_seg_dist(px, py, self.segs[ai[near]]).min() <= 2 * self.tol:
                return True
        return False

    # ------------------------------------------------------------------ run
    def run(self):
        from . import step_log
        if not step_log.enabled():
            self.find_frame()
            self.find_tables()
            self.remove_text()
            self.find_annotations()
            self.classify_widths()
            self.cluster()
            self.build_views()
            return V.finalize_vector(self)
        from . import step_snaps as SN
        tm = step_log.StageTimer()
        self.find_frame()
        step_log.snapshot("frame", lambda st: SN.vector_frame(st, self), stage_seconds=tm.lap(),
                          params=dict(connect_tol_pt=round(self.tol, 2)))
        self.find_tables()
        step_log.snapshot("tables", lambda st: SN.vector_tables(st, self), stage_seconds=tm.lap())
        self.remove_text()
        step_log.snapshot("text", lambda st: SN.vector_text(st, self), stage_seconds=tm.lap(),
                          params=dict(source="PDF 文字层"))
        self.find_annotations()
        step_log.snapshot("annotations", lambda st: SN.vector_annotations(st, self), stage_seconds=tm.lap())
        self.classify_widths()
        step_log.snapshot("widths", lambda st: SN.vector_widths(st, self), stage_seconds=tm.lap())
        self.cluster()
        step_log.snapshot("cluster", lambda st: SN.vector_cluster(st, self), stage_seconds=tm.lap(),
                          params=dict(gap_merge_frac=self.cfg.gap_merge_frac, min_view_frac=self.cfg.min_view_frac))
        self.build_views()
        step_log.snapshot("geometry_views", lambda st: SN.vector_geometry_views(st, self), stage_seconds=tm.lap())
        return V.finalize_vector(self)


def run_vector(page, cfg: Config):
    return VectorPage(page, cfg).run()
