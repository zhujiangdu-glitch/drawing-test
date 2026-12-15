"""Assign annotation (dimensions, leaders, notes, texts, view names) to views, build the *main*
bbox (view geometry + everything that belongs to the view) and run an explicit conflict check.

The engine is generic (works on 'clusters' with a bbox and a hit-test callback) so that the vector
and the raster pipeline share it.

cluster = dict(kind='dim'|'geom'|'text'|'label', bbox=np4, cand={view: (cost, strong)},
               hit=callable(M)->bool, text_ids=[...], desc=str)
"""
from __future__ import annotations
import os
import re
import numpy as np
from .geometry import box_union, box_inter_area, box_gap, box_area


def clip_len(segs, box):
    """vectorised Liang-Barsky: length of each segment inside box."""
    if len(segs) == 0:
        return np.zeros(0)
    x1, y1, x2, y2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx, dy = x2 - x1, y2 - y1
    t0 = np.zeros(len(segs)); t1 = np.ones(len(segs)); ok = np.ones(len(segs), bool)
    for p, q in ((-dx, x1 - box[0]), (dx, box[2] - x1), (-dy, y1 - box[1]), (dy, box[3] - y1)):
        par = np.abs(p) < 1e-12
        ok &= ~(par & (q < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(par, 0.0, q / np.where(par, 1.0, p))
        t0 = np.where(~par & (p < 0), np.maximum(t0, r), t0)
        t1 = np.where(~par & (p > 0), np.minimum(t1, r), t1)
    ok &= t0 <= t1
    return np.where(ok, (t1 - t0) * np.hypot(dx, dy), 0.0)


def sample_points(sg, step, cap=2500):
    """points along segments (endpoints + every `step` pt)."""
    L = np.hypot(sg[:, 2] - sg[:, 0], sg[:, 3] - sg[:, 1])
    step = max(step, L.sum() / cap)
    n = np.maximum(1, np.ceil(L / step).astype(int))
    pts = [sg[:, :2], sg[:, 2:]]
    for k in range(1, int(n.max())):
        m = n > k
        if not m.any():
            break
        t = (k / n[m])[:, None]
        pts.append(sg[m, :2] + t * (sg[m, 2:] - sg[m, :2]))
    return np.unique(np.concatenate(pts).round(1), axis=0)


def _too_big(c, gb, S):
    """a text / annotation cluster far larger than the view cannot be that view's own annotation"""
    if c["kind"] not in ("dim", "geom"):
        return False
    cw, ch = c["bbox"][2] - c["bbox"][0], c["bbox"][3] - c["bbox"][1]
    vw, vh = gb[2] - gb[0], gb[3] - gb[1]
    return max(cw, ch) > 3.0 * max(vw, vh) + 0.05 * S


def align_score(cb, vb):
    """how well the cluster's projection lies within the view's extent on x or y (0..1)."""
    ox = min(cb[2], vb[2]) - max(cb[0], vb[0])
    oy = min(cb[3], vb[3]) - max(cb[1], vb[1])
    fx = max(0.0, ox) / max(cb[2] - cb[0], 1e-6)
    fy = max(0.0, oy) / max(cb[3] - cb[1], 1e-6)
    return max(fx, fy)


class Engine:
    def __init__(self, geom_boxes, clusters, geom_conflicts, limit=None):
        """geom_conflicts(v, M) -> list of dict(type=..., owner=..., desc=...)  (owner-independent items)"""
        self.G = [np.asarray(b, float) for b in geom_boxes]
        self.C = clusters
        self.geom_conflicts = geom_conflicts
        self.limit = None if limit is None else np.asarray(limit, float)
        self.n = len(self.G)
        self.cb = np.array([c["bbox"] for c in clusters], float).reshape(-1, 4)
        self.owner = []
        for c in clusters:
            if c["cand"]:
                self.owner.append(min(c["cand"], key=lambda v: c["cand"][v][0]))
            else:
                self.owner.append(None)
            c["primary"] = self.owner[-1]
        self._gc, self._hc = {}, {}
        self.actions = []

    # ---------------------------------------------------------------- boxes
    def box(self, v):
        bs = [self.G[v]] + [self.C[i]["bbox"] for i, o in enumerate(self.owner) if o == v]
        M = box_union(bs)
        if self.limit is not None:       # nothing of a view lies outside the drawing frame
            lim = self.limit
            M = np.array([max(M[0], min(lim[0], self.G[v][0])), max(M[1], min(lim[1], self.G[v][1])),
                          min(M[2], max(lim[2], self.G[v][2])), min(M[3], max(lim[3], self.G[v][3]))])
        return M

    def _key(self, v, M):
        return (v,) + tuple(np.round(M, 2))

    def hits(self, M):
        k = tuple(np.round(M, 2))
        if k in self._hc:
            return self._hc[k]
        inner = np.asarray(M, float) + np.array([0.5, 0.5, -0.5, -0.5])
        out = []
        if len(self.cb):
            m = (self.cb[:, 0] < inner[2]) & (self.cb[:, 2] > inner[0]) & (self.cb[:, 1] < inner[3]) & (self.cb[:, 3] > inner[1])
            for i in np.where(m)[0]:
                if self.C[i]["hit"](inner):
                    out.append(int(i))
        self._hc[k] = out
        return out

    def conflicts(self, v, M=None):
        M = self.box(v) if M is None else M
        k = self._key(v, M)
        if k not in self._gc:
            self._gc[k] = self.geom_conflicts(v, np.asarray(M, float) + np.array([0.5, 0.5, -0.5, -0.5]))
        out = list(self._gc[k])
        for i in self.hits(M):
            if self.owner[i] != v:
                c = self.C[i]
                o = self.owner[i]
                if o is None and c.get("primary") == v and c["kind"] != "label":
                    continue          # own annotation that was trimmed away: reported separately
                if o is None:
                    t = {"text": "stray_text", "label": "stray_text", "dim": "stray_annotation",
                         "geom": "stray_geometry"}[c["kind"]]
                else:
                    t = "other_view_label" if c["kind"] == "label" else "other_view_annotation"
                out.append(dict(type=t, owner=o, cluster=i, desc=c.get("desc", ""), bbox=c["bbox"]))
        return out

    HARD = ("other_view_geometry", "frame_or_table", "stray_geometry")

    def parts(self):
        hard = soft = 0.0
        for v in range(self.n):
            for c in self.conflicts(v):
                if c["type"] in self.HARD:
                    hard += 1 + 0.02 * min(c.get("n", 0), 100)
                else:
                    soft += 1
        pen = 0.0
        for i, c in enumerate(self.C):
            o = self.owner[i]
            if o != c["primary"]:
                if o is None:
                    pen += 0.5 if (c["kind"] == "label" or not c["cand"].get(c["primary"], (0, False))[1]) else 3.0
                else:
                    pen += 1.0
        return hard, soft, pen

    def objective(self):
        h, s_, p = self.parts()
        return (h + s_) * 1000.0 + p

    # ---------------------------------------------------------------- resolution
    def resolve(self, max_iter=60):
        cur = self.objective()
        for _ in range(max_iter):
            involved = set()
            bad_views = []
            for v in range(self.n):
                cf = self.conflicts(v)
                if cf:
                    bad_views.append(v)
                    for c in cf:
                        if c.get("cluster") is not None:
                            involved.add(c["cluster"])
            if not bad_views:
                break
            for i, o in enumerate(self.owner):
                if o in bad_views and (self.C[i]["kind"] == "label" or not self.C[i].get("strong_only", False)):
                    involved.add(i)
            best = None
            h0 = self.parts()[0]
            for i in involved:
                c = self.C[i]
                old = self.owner[i]
                opts = [x for x in c["cand"] if x != old]
                if old is not None:
                    opts.append(None)
                for x in opts:
                    self.owner[i] = x
                    val = self.objective()
                    h1 = self.parts()[0]
                    self.owner[i] = old
                    if x is None and old is not None:
                        strong = c["kind"] != "label" and c["cand"].get(old, (0, False))[1]
                        if strong and h1 >= h0 - 1e-9:      # never trim a strongly attached dimension for a soft conflict
                            continue
                    if val < cur - 1e-9 and (best is None or val < best[0]):
                        best = (val, i, x, old)
            if best is None:
                break
            cur, i, x, old = best
            self.owner[i] = x
            c = self.C[i]
            what = {"label": "view name", "text": "text", "dim": "dimension/annotation", "geom": "loose geometry"}[c["kind"]]
            self.actions.append(dict(cluster=i, kind=c["kind"], desc=c.get("desc", ""),
                                     from_view=old, to_view=x,
                                     action=("dropped" if x is None else "reassigned") + f" {what}"))
        return self.owner


# ====================================================================== vector builder
def _pt_box_gap(tb, bbs):
    dx = np.maximum(0.0, np.maximum(tb[0], bbs[:, 0]) - np.minimum(tb[2], bbs[:, 2]))
    dy = np.maximum(0.0, np.maximum(tb[1], bbs[:, 1]) - np.minimum(tb[3], bbs[:, 3]))
    return np.hypot(dx, dy)


def _dist_pts_to_segs(P, segs, bbs, lim):
    """min distance of each point to segs (inf if farther than lim)."""
    from .geometry import point_seg_dist
    out = np.full(len(P), np.inf)
    if len(segs) == 0 or len(P) == 0:
        return out
    lo, hi = P.min(0) - lim, P.max(0) + lim
    sel = np.where((bbs[:, 2] >= lo[0]) & (bbs[:, 0] <= hi[0]) & (bbs[:, 3] >= lo[1]) & (bbs[:, 1] <= hi[1]))[0]
    if len(sel) == 0:
        return out
    s = segs[sel]
    step = max(1, 3_000_000 // len(sel))
    for a in range(0, len(P), step):
        p = P[a:a + step]
        d = point_seg_dist(p[:, 0:1], p[:, 1:2], s[None, :, :])
        out[a:a + step] = d.min(1)
    return out


def _dist_pts_to_box(P, b):
    dx = np.maximum(0.0, np.maximum(b[0] - P[:, 0], P[:, 0] - b[2]))
    dy = np.maximum(0.0, np.maximum(b[1] - P[:, 1], P[:, 1] - b[3]))
    return np.hypot(dx, dy)


def attribute_vector(vp, views, view_label):
    """returns per-view dict(main=bbox, conflicts, actions, texts, hull, label ...)"""
    from .vector_pipeline import ANNO, ABOX, CORE, SOFT, NOISE, FRAME, TABLE
    from .geometry import connected_segments, seg_bboxes
    S, tol = vp.S, vp.tol
    nv = len(views)
    segs, bb = vp.segs, vp.bb
    n = len(segs)
    own = np.full(n, -1, int)
    for vi, v in enumerate(views):
        own[v["seg_ids"].astype(int)] = vi
        own[v["soft_ids"].astype(int)] = vi
    geo_ids = [np.concatenate([v["seg_ids"], v["soft_ids"]]).astype(int) for v in views]
    gsegs = [segs[i] for i in geo_ids]
    gbbs = [bb[i] for i in geo_ids]
    is_img = [v["kind"] == "image" for v in views]
    Gbox = [np.asarray(v["bbox"], float) for v in views]
    texts = vp.texts
    th_of = lambda t: max(2.0, t.bbox[3] - t.bbox[1])

    # ---------------- free texts
    label_ids = set()
    for ids in view_label.values():
        label_ids.update(ids)
    free_txt = [i for i, l in enumerate(vp.text_label) if l in ("", "text", "annobox") and i not in label_ids]

    # ---------------- loose segment components
    # annotation segments (ANNO/ABOX) and loose geometry (CORE/SOFT/NOISE not owned by a view) are connected
    # separately; small geometry bits that touch an annotation (balloon circles, section letters) join it.
    from .geometry import candidate_pairs, seg_seg_dist, UnionFind
    loose_all = np.where(np.isin(vp.label, [ANNO, ABOX, CORE, SOFT, NOISE]) & (own < 0))[0]
    ext_ids = loose_all[vp.sub[loose_all] == "ext"]
    loose = loose_all[vp.sub[loose_all] != "ext"]
    comps = []
    if len(loose):
        isanno = np.isin(vp.label[loose], [ANNO, ABOX])
        uf = UnionFind(len(loose))
        ctol = max(2.0, 2 * tol)
        lb = bb[loose]
        pi, pj = candidate_pairs(lb, ctol)
        if len(pi):
            from .geometry import point_seg_dist
            A_, B_ = segs[loose[pi]], segs[loose[pj]]
            d = seg_seg_dist(A_, B_)
            # T / L junctions only: an endpoint of one segment must touch the other (plain X crossings of
            # e.g. a leader and a dimension line do not join them)
            e = np.minimum.reduce([point_seg_dist(A_[:, 0], A_[:, 1], B_), point_seg_dist(A_[:, 2], A_[:, 3], B_),
                                   point_seg_dist(B_[:, 0], B_[:, 1], A_), point_seg_dist(B_[:, 2], B_[:, 3], A_)])
            ok = (d <= ctol) & (e <= 1.5 * ctol)
            pi, pj = pi[ok], pj[ok]
        same = isanno[pi] == isanno[pj] if len(pi) else np.zeros(0, bool)
        for a_, b_ in zip(pi[same], pj[same]):
            uf.union(int(a_), int(b_))
        lab0 = np.array(uf.labels())
        # extents of geometry components
        ext = {}
        for k, l in enumerate(lab0):
            ext.setdefault(l, []).append(k)
        small_geom = set()
        for l, ks in ext.items():
            if not isanno[ks[0]]:
                b_ = box_union(lb[ks])
                if max(b_[2] - b_[0], b_[3] - b_[1]) <= 0.05 * S:
                    small_geom.add(l)
        for a_, b_ in zip(pi[~same], pj[~same]):
            g_, an_ = (a_, b_) if not isanno[a_] else (b_, a_)
            if lab0[g_] in small_geom:
                uf.union(int(g_), int(an_))
        lab = uf.labels()
        g = {}
        for k, l in zip(loose, lab):
            g.setdefault(l, []).append(int(k))
        for ids in g.values():
            ids = np.array(ids)
            comps.append(dict(ids=ids, texts=[], bbox=box_union(bb[ids]),
                              is_dim=bool(np.isin(vp.label[ids], [ANNO, ABOX]).any())))
    # ---------------- attach texts to components (and to already attached texts)
    attached = {}
    if comps and free_txt:
        cid = np.concatenate([[ci] * len(c["ids"]) for ci, c in enumerate(comps)]).astype(int)
        allids = np.concatenate([c["ids"] for c in comps])
        allbb = bb[allids]
        isa = np.array([comps[ci]["is_dim"] for ci in cid])
        for ti in free_txt:
            t = texts[ti]
            tb = np.array(t.bbox, float)
            g_ = _pt_box_gap(tb, allbb)
            g_ = g_ + np.where(isa, 0.0, 0.5 * th_of(t))     # prefer annotation components
            k = int(np.argmin(g_))
            if g_[k] <= 1.2 * th_of(t):
                attached[ti] = int(cid[k])
        for ti in free_txt:           # second pass: text lines stacked on an attached text
            if ti in attached:
                continue
            t = texts[ti]
            tb = np.array(t.bbox, float)
            best, bg = None, np.inf
            for tj, ci in attached.items():
                u = texts[tj]
                if abs(th_of(u) - th_of(t)) > 0.5 * th_of(t):
                    continue
                gg = box_gap(tb, u.bbox)
                if gg < bg:
                    best, bg = ci, gg
            if best is not None and bg <= 0.8 * th_of(t):
                attached[ti] = best
        for ti, ci in attached.items():
            comps[ci]["texts"].append(ti)
    clusters = []

    def mk_hit(seg_arr, tids):
        tb = [(np.array(texts[t].bbox, float), box_area(texts[t].bbox)) for t in tids]

        def hit(M):
            if len(seg_arr) and (clip_len(seg_arr, M) > 0.5).any():
                return True
            for b, a in tb:
                if a > 0 and box_inter_area(b, M) > 0.3 * a:
                    return True
            return False
        return hit

    def comp_cluster(ids, tids, is_dim):
        bbx = [box_union(bb[ids])] + [np.array(texts[t].bbox, float) for t in tids]
        P = sample_points(segs[ids], 4.0)
        desc = " ".join(texts[t].text.strip() for t in sorted(tids, key=lambda t: (texts[t].bbox[1], texts[t].bbox[0])))[:60]
        return dict(kind="dim" if is_dim else "geom", bbox=box_union(bbx), P=P, strong_lim=0.015 * S,
                    weak_lim=0.06 * S, text_ids=list(tids), desc=desc or ("dimension" if is_dim else "geometry"),
                    hit=mk_hit(segs[ids], tids), seg_ids=ids)

    for c in comps:
        clusters.append(comp_cluster(c["ids"], c["texts"], c["is_dim"]))
    n_comp_clusters = len(clusters)
    # extension lines: one cluster per line (anchored at the view geometry they point at); dimension units
    # inherit the view of the extension lines they touch (arrow tips resting on them)
    ext_cluster_of = {}
    for k in ext_ids:
        ec = comp_cluster(np.array([int(k)]), [], True)
        ec["desc"] = "extension line"
        ec["is_ext"] = True
        ext_cluster_of[int(k)] = len(clusters)
        clusters.append(ec)
    links = []        # (dimension cluster index, anchor cluster index): dim inherits the anchor's views
    if (len(ext_ids) or len(comps)) and len(loose) + len(ext_ids) > 1:
        from .geometry import point_seg_dist as _psd
        seg_cl = {}
        for ci, c in enumerate(comps):
            for k in c["ids"]:
                seg_cl[int(k)] = ci
        seg_cl.update(ext_cluster_of)
        allk = np.concatenate([loose, ext_ids]).astype(int)
        ct = max(2.0, 2 * tol)
        pi, pj = candidate_pairs(bb[allk], ct)
        if len(pi):
            A_, B_ = segs[allk[pi]], segs[allk[pj]]
            d = seg_seg_dist(A_, B_)
            e = np.minimum.reduce([_psd(A_[:, 0], A_[:, 1], B_), _psd(A_[:, 2], A_[:, 3], B_),
                                   _psd(B_[:, 0], B_[:, 1], A_), _psd(B_[:, 2], B_[:, 3], A_)])
            ok = (d <= ct) & (e <= 1.5 * ct)
            for a_, b_ in zip(allk[pi[ok]], allk[pj[ok]]):
                ca, cb = seg_cl[int(a_)], seg_cl[int(b_)]
                if ca == cb:
                    continue
                for x, y in ((ca, cb), (cb, ca)):
                    if clusters[x]["kind"] == "dim" and not clusters[x].get("is_ext"):
                        links.append((x, y))
    for k_ in ext_ids:
        pass
    # view labels
    for vi, ids in view_label.items():
        ids = sorted(ids, key=lambda i: (texts[i].bbox[1], texts[i].bbox[0]))
        b = box_union([texts[i].bbox for i in ids])
        clusters.append(dict(kind="label", bbox=b, P=None, text_ids=list(ids),
                             desc=" / ".join(texts[i].text.strip() for i in ids), hit=mk_hit(np.zeros((0, 4)), ids),
                             seg_ids=np.zeros(0, int), fixed={vi: (0.0, True)}))
    # ---------------- candidate views per cluster
    for c in clusters:
        cand = {}
        if c["kind"] == "label":
            cand = dict(c["fixed"])
        else:
            for vi in range(nv):
                d = np.inf
                gb = Gbox[vi]
                if box_gap(c["bbox"], gb) <= c["weak_lim"] + 1e-6:
                    if is_img[vi]:
                        d = float(_dist_pts_to_box(c["P"], gb).min())
                    else:
                        d = float(_dist_pts_to_segs(c["P"], gsegs[vi], gbbs[vi], c["weak_lim"]).min())
                inside = (c["bbox"][0] >= gb[0] - 1 and c["bbox"][1] >= gb[1] - 1 and
                          c["bbox"][2] <= gb[2] + 1 and c["bbox"][3] <= gb[3] + 1)
                if inside:
                    d = 0.0
                if d <= c["weak_lim"] and not _too_big(c, gb, S):
                    al = align_score(c["bbox"], gb)
                    cost = d * (1.0 + (1.0 - al)) + 0.01 * box_gap(c["bbox"], gb) + (0.0 if inside else 0.001)
                    cand[vi] = (cost, d <= c["strong_lim"])
        c["cand"] = cand
    for ci, ei in set(links):
        c, e = clusters[ci], clusters[ei]
        for v_, (cst, st) in e["cand"].items():
            cur = c["cand"].get(v_)
            val = (cst + 0.1, st)
            if cur is None or val[0] < cur[0]:
                c["cand"][v_] = val
    # orphan clusters (no candidate view, e.g. a boxed dimension text next to its dimension line) adopt
    # the views of the nearest cluster that has one
    for _ in range(3):
        changed = False
        for c in clusters:
            if c["kind"] == "label" or c["P"] is None:
                continue
            if any(st for _, st in c["cand"].values()):
                continue
            lim = 0.025 * S if c["kind"] != "text" else 0.8 * (c["bbox"][3] - c["bbox"][1])
            best, bg = None, np.inf
            for o in clusters:
                if o is c or not o["cand"] or o["kind"] == "label":
                    continue
                g_ = box_gap(c["bbox"], o["bbox"])
                if g_ <= lim and g_ < bg:
                    best, bg = o, g_
            if best is not None:
                for v_, (cst, _) in best["cand"].items():
                    new_c = cst + bg
                    cur = c["cand"].get(v_)
                    if cur is None or new_c < cur[0] - 1e-9:
                        c["cand"][v_] = (new_c, False)
                        changed = True
        if not changed:
            break
    split = []
    for ci, c in enumerate(clusters):
        if c["kind"] == "geom" and len(c["seg_ids"]) > 1 and sum(1 for v_ in c["cand"].values() if v_[1]) >= 2 \
                and not c["text_ids"]:
            split.append(ci)
    if split:
        new_cl = [c for ci, c in enumerate(clusters) if ci not in split]
        for ci in split:
            for k in clusters[ci]["seg_ids"]:
                sc = comp_cluster(np.array([k]), [], False)
                sc["cand"] = {}
                for vi in range(nv):
                    gb = Gbox[vi]
                    if box_gap(sc["bbox"], gb) > sc["weak_lim"]:
                        continue
                    if is_img[vi]:
                        d = float(_dist_pts_to_box(sc["P"], gb).min())
                    else:
                        d = float(_dist_pts_to_segs(sc["P"], gsegs[vi], gbbs[vi], sc["weak_lim"]).min())
                    if d <= sc["weak_lim"]:
                        sc["cand"][vi] = (d * (1 + (1 - align_score(sc["bbox"], gb))), d <= sc["strong_lim"])
                new_cl.append(sc)
        clusters = new_cl

    def geom_conflicts(v, inner):
        out = []
        for u in range(nv):
            if u == v:
                continue
            if is_img[u]:
                if box_inter_area(inner, Gbox[u]) > 4.0:
                    out.append(dict(type="other_view_geometry", owner=u, desc="image of view", bbox=Gbox[u]))
                continue
            gb = gbbs[u]
            if not len(gb):
                continue
            m = (gb[:, 2] > inner[0]) & (gb[:, 0] < inner[2]) & (gb[:, 3] > inner[1]) & (gb[:, 1] < inner[3])
            if m.any():
                L = clip_len(gsegs[u][m], inner)
                if (L > 0.5).any():
                    out.append(dict(type="other_view_geometry", owner=u, desc=f"{int((L > 0.5).sum())} segments", bbox=Gbox[u],
                                    n=int((L > 0.5).sum())))
        if hard_ids is not None and len(hard_ids):
            inner = inner + np.array([1.0, 1.0, -1.0, -1.0])      # tangent contact with a table line is not an overlap
            hb = bb[hard_ids]
            m = (hb[:, 2] > inner[0]) & (hb[:, 0] < inner[2]) & (hb[:, 3] > inner[1]) & (hb[:, 1] < inner[3])
            if m.any():
                L = clip_len(segs[hard_ids][m], inner)
                if (L > 1.5).any():
                    out.append(dict(type="frame_or_table", owner=None, desc=f"{int((L > 1.5).sum())} segments", bbox=inner,
                                    n=int((L > 1.5).sum())))
        return out

    hard_ids = np.where(np.isin(vp.label, [FRAME, TABLE]))[0]
    # table text / frame text lying inside a main box also counts
    for i, l in enumerate(vp.text_label):
        if l in ("frame", "table"):
            b = np.array(texts[i].bbox, float)
            clusters.append(dict(kind="text", bbox=b, P=None, text_ids=[i], desc="[" + l + "] " + texts[i].text.strip()[:40],
                                 hit=mk_hit(np.zeros((0, 4)), [i]), seg_ids=np.zeros(0, int), cand={}, fixed={}))
    eng = Engine(Gbox, clusters, geom_conflicts, limit=(vp.frame if getattr(vp, 'frame_found', False) else None))
    from . import step_log as _sl
    _own_before = list(eng.owner) if _sl.enabled() else None
    _tm = _sl.StageTimer()
    eng.resolve()
    if _own_before is not None:
        from . import step_snaps as _SN
        _secs = _tm.lap()
        _sl.snapshot("attribution", lambda st: _SN.attr_vector(st, vp, eng, _own_before, "before"))
        _sl.snapshot("conflicts", lambda st: _SN.attr_vector(st, vp, eng, _own_before, "after"), stage_seconds=_secs)
    # ---------------- results
    res = []
    for vi in range(nv):
        M = eng.box(vi)
        own_cl = [i for i, o in enumerate(eng.owner) if o == vi]
        cf = eng.conflicts(vi, M)
        lab_cl = [i for i in range(len(clusters)) if clusters[i]["kind"] == "label" and clusters[i]["cand"].get(vi)]
        pts = []
        if len(geo_ids[vi]):
            P = np.concatenate([gsegs[vi][:, :2], gsegs[vi][:, 2:]])
            pts.append(np.clip(P, Gbox[vi][:2], Gbox[vi][2:]))
        else:
            b = Gbox[vi]
            pts.append(np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]))
        texts_in = []
        n_dims = 0
        for i in own_cl:
            c = clusters[i]
            if c["kind"] == "dim":
                n_dims += 1
            if len(c["seg_ids"]):
                pts.append(np.concatenate([segs[c["seg_ids"], :2], segs[c["seg_ids"], 2:]]))
            for t in c["text_ids"]:
                b = texts[t].bbox
                pts.append(np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]]))
                if c["kind"] != "label" and texts[t].text.strip() != "?":
                    texts_in.append(texts[t].text.strip())
        P = np.concatenate(pts).astype(np.float32)
        hull = [[round(float(x), 1), round(float(y), 1)] for x, y in __import__("cv2").convexHull(P)[:, 0]]
        lab_txt, lab_box, lab_in = "", None, False
        if lab_cl:
            lc = clusters[lab_cl[0]]
            lab_txt, lab_box, lab_in = lc["desc"], lc["bbox"], eng.owner[lab_cl[0]] == vi
        excluded = [dict(desc=c["desc"], bbox=c["bbox"]) for i, c in enumerate(clusters)
                    if c.get("primary") == vi and eng.owner[i] is None and c["kind"] not in ("label",)
                    and c["cand"].get(vi, (0, False))[1]]
        res.append(dict(excluded=excluded, main=M, conflicts=cf, hull=hull, label=lab_txt, label_box=lab_box, label_in_bbox=lab_in,
                        n_annotations=n_dims, texts=texts_in,
                        actions=[a for a in eng.actions if a["from_view"] == vi or a["to_view"] == vi],
                        cluster_names={i: clusters[i] for i in own_cl}))
    # ---------------- element ownership (for clean crops)
    seg_own = own.copy()
    txt_own = np.full(len(texts), -1, int)
    for vi, v in enumerate(views):
        if v["kind"] == "image":
            pass
    for i, c in enumerate(clusters):
        o = eng.owner[i]
        if o is None:
            continue
        if len(c["seg_ids"]):
            seg_own[np.asarray(c["seg_ids"], int)] = o
        for t in c["text_ids"]:
            txt_own[t] = o
    ownership = dict(seg_owner=seg_own, text_owner=txt_own, n_views=nv)
    return res, eng, ownership


# ====================================================================== raster builder (work-pixel space)
def _roman_guess(pts, bbox):
    """count the vertical strokes of a serif roman numeral made only of I's (I, II, III)."""
    P = np.asarray(pts, int)
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h = y1 - y0
    if h < 6:
        return ""
    ym0, ym1 = y0 + int(0.35 * h), y0 + int(0.65 * h)
    sel = P[(P[:, 1] >= ym0) & (P[:, 1] <= ym1)]
    if not len(sel):
        return ""
    cols = np.zeros(x1 - x0 + 2, bool)
    cols[sel[:, 0] - x0] = True
    runs = int(np.sum(cols[1:] & ~cols[:-1]) + cols[0])
    # a stroke's middle is narrow; reject shapes whose middle band is wide (not an I-stroke)
    widths = np.diff(np.flatnonzero(np.diff(np.r_[0, cols.astype(int), 0])))[::2]
    if 1 <= runs <= 3 and len(widths) and widths.max() <= 0.35 * h:
        return "I" * runs
    return ""


def attribute_raster(views_px, work_after, ink_in, tmask, frame_px, texts, view_label, Spx, text_free,
                     many_text_is_table=True, never_truncate=False):
    """views_px: list of geometry boxes (px). work_after: view ink (after dimension removal). ink_in: all ink inside
    the frame (without frame / table pixels). tmask: table cell mask. texts: merged OCR lines (px TextSpan).
    text_free: indices of texts that may be annotation (not in tables)."""
    import cv2
    H, W = work_after.shape
    nv = len(views_px)
    G = [np.asarray(b, float) for b in views_px]
    gm = []
    for b in G:
        m = np.zeros_like(work_after)
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
        m[y0:y1 + 3, x0:x1 + 3] = work_after[y0:y1 + 3, x0:x1 + 3]
        gm.append(m)
    geom_any = np.zeros_like(work_after)
    for m in gm:
        geom_any |= m
    gint = [cv2.integral(m.astype(np.uint8)) for m in gm]
    tint = cv2.integral((tmask > 0).astype(np.uint8))

    def count(integ, box):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return 0
        return int(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])

    label_ids = set()
    for ids in view_label.values():
        label_ids.update(ids)
    free = [i for i in text_free if i not in label_ids]
    th_of = lambda t: max(4.0, min(t.bbox[3] - t.bbox[1], t.bbox[2] - t.bbox[0]))   # vertical text too
    # ---------------- rest-of-ink components
    tm = np.zeros_like(work_after)
    for i in range(len(texts)):
        b = [int(round(v)) for v in texts[i].bbox]
        cv2.rectangle(tm, (b[0] - 1, b[1] - 1), (b[2] + 1, b[3] + 1), 1, -1)
    rest = ((ink_in > 0) & (geom_any == 0) & (tm == 0) & (tmask == 0)).astype(np.uint8)
    dil = cv2.dilate(rest, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    comps = []
    min_dim = max(6, 0.004 * Spx)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) < min_dim:
            continue
        ys, xs = np.where((lab[y:y + h, x:x + w] == i) & (rest[y:y + h, x:x + w] > 0))
        if len(xs) < 8:
            continue
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        comps.append(dict(pts=pts, bbox=np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max() + 1, pts[:, 1].max() + 1]),
                          texts=[]))
    clusters = []
    # attach texts
    attached = {}
    if comps and free:
        cb = np.array([c["bbox"] for c in comps])
        for ti in free:
            t = texts[ti]
            tb = np.array(t.bbox, float)
            g_ = _pt_box_gap(tb, cb)
            lim_t = 1.0 * th_of(t)
            best_k, best_d = None, np.inf
            near = np.where(g_ <= lim_t)[0]
            # glyph fragments OCR left out (brackets, stacked deviations) are part of the text,
            # not the component that the text belongs to
            glyph = [int(k) for k in near if comps[k].get("into") is None and
                     max(cb[k][2] - cb[k][0], cb[k][3] - cb[k][1]) <= 1.6 * lim_t and
                     min(cb[k][2] - cb[k][0], cb[k][3] - cb[k][1]) <= 0.6 * lim_t and g_[k] <= 0.35 * lim_t]
            for k in near:
                if int(k) in glyph:
                    continue
                # bbox gap is only a pre-filter: measure the real distance to the component's ink
                P = comps[k]["pts"]
                P = P[:: max(1, len(P) // 4000)]
                dx = np.maximum(0, np.maximum(tb[0] - P[:, 0], P[:, 0] - tb[2]))
                dy = np.maximum(0, np.maximum(tb[1] - P[:, 1], P[:, 1] - tb[3]))
                d = float(np.min(np.hypot(dx, dy))) if len(P) else np.inf
                if d < best_d:
                    best_k, best_d = int(k), d
            if os.environ.get("DV_DBG_T") and os.environ["DV_DBG_T"] in t.text:
                print("DBGT", t.text, tb, lim_t, best_k, best_d, [ (int(k), comps[k]["bbox"].tolist()) for k in np.where(g_ <= lim_t)[0]])
            if best_k is not None and best_d <= lim_t:
                # a text that is at least as close to view geometry (e.g. inside a datum / tolerance
                # frame drawn as geometry) is not part of this annotation component
                r_ = int(max(2, best_d))
                gx0, gy0 = max(0, int(tb[0]) - r_), max(0, int(tb[1]) - r_)
                gx1, gy1 = min(W, int(tb[2]) + r_ + 1), min(H, int(tb[3]) + r_ + 1)
                if geom_any[gy0:gy1, gx0:gx1].any() and best_d > 2:
                    ys_, xs_ = np.nonzero(geom_any[gy0:gy1, gx0:gx1])
                    xs_ = xs_ + gx0; ys_ = ys_ + gy0
                    dxg = np.maximum(0, np.maximum(tb[0] - xs_, xs_ - tb[2]))
                    dyg = np.maximum(0, np.maximum(tb[1] - ys_, ys_ - tb[3]))
                    if float(np.min(np.hypot(dxg, dyg))) < 0.8 * best_d:
                        continue
                attached[ti] = best_k
                root = best_k
                while comps[root].get("into") is not None:
                    root = comps[root]["into"]
                for k in glyph:
                    if k != root:
                        comps[k]["into"] = root
        for ti, k in attached.items():
            while comps[k].get("into") is not None:      # fragment merged into another component
                k = comps[k]["into"]
            attached[ti] = k
            comps[k]["texts"].append(ti)

    def mk_hit(pts, tids):
        step = max(1, len(pts) // 3000)
        P = pts[::step] if len(pts) else pts
        need = max(3, int(0.004 * len(P)))
        tb = [(np.array(texts[t].bbox, float), box_area(texts[t].bbox)) for t in tids]

        def hit(M):
            if len(P):
                inn = ((P[:, 0] >= M[0]) & (P[:, 0] <= M[2]) & (P[:, 1] >= M[1]) & (P[:, 1] <= M[3])).sum()
                if inn >= need:
                    return True
            for b, a in tb:
                if a > 0 and box_inter_area(b, M) > 0.3 * a:
                    return True
            return False
        return hit

    comp_lab_ok = True
    for vi, ids in view_label.items():
        ids = sorted(ids, key=lambda i: (texts[i].bbox[1], texts[i].bbox[0]))
        b = box_union([texts[i].bbox for i in ids])
        # stacked label parts OCR does not read (roman numeral + bar over "放大", "A" over "1:2" ...):
        # small text-free components right above / below the label and centred on it
        lpts = []
        lth = float(np.median([th_of(texts[i]) for i in ids]))
        prefix = ""
        grown = True
        if os.environ.get("DV_DBG_L"):
            print("DBGL", vi, b, lth, [(k, c["bbox"].tolist(), c.get("into"), len(c["texts"])) for k, c in enumerate(comps)
                                    if box_gap(c["bbox"], b) < 3 * lth])
        while grown and comp_lab_ok:
            grown = False
            for k, c in enumerate(comps):
                if c.get("into") is not None or c["texts"]:
                    continue
                cbx = c["bbox"]
                w_, h_ = cbx[2] - cbx[0], cbx[3] - cbx[1]
                cx_ = (cbx[0] + cbx[2]) / 2
                if h_ > 1.5 * lth or w_ > max(2.0 * (b[2] - b[0]), 2 * lth):
                    continue
                if not (b[0] - 0.5 * lth <= cx_ <= b[2] + 0.5 * lth):
                    continue
                gap_v = max(b[1] - cbx[3], cbx[1] - b[3])
                if gap_v > 0.8 * lth or gap_v < -2 or cbx[0] < b[0] - 1.2 * lth or cbx[2] > b[2] + 1.2 * lth:
                    continue
                if h_ > 0.5 * lth and cbx[3] <= b[1] + 2:       # numeral-like piece above the label
                    prefix = _roman_guess(c["pts"], cbx) or prefix
                c["into"] = "label"
                lpts.append(c["pts"])
                b = box_union([b, cbx])
                grown = True
        cl = dict(kind="label", bbox=b, P=None, text_ids=list(ids), seg_ids=np.zeros(0, int),
                  desc=((prefix + " ") if prefix else "") + " / ".join(texts[i].text.strip() for i in ids),
                  hit=mk_hit(np.concatenate(lpts) if lpts else np.zeros((0, 2), np.float32), ids),
                  fixed={vi: (0.0, True)})
        if lpts:
            cl["pts"] = np.concatenate(lpts)
        clusters.append(cl)
    for c in comps:
        if c.get("into") is not None and c["into"] != "label":
            r = comps[c["into"]]
            while r.get("into") is not None and r["into"] != "label":
                r = comps[r["into"]]
            r["pts"] = np.concatenate([r["pts"], c["pts"]])
            r["bbox"] = box_union([r["bbox"], c["bbox"]])
    for c in comps:
        if c.get("into") is not None:
            continue
        bbx = [c["bbox"]] + [np.array(texts[t].bbox, float) for t in c["texts"]]
        pts = c["pts"]
        step = max(1, len(pts) // 2000)
        # view-direction / section indicators (arrow + single capital letter) may sit well away from
        # the view they are drawn on
        indicator = bool(c["texts"]) and all(re.fullmatch(r"\s*[A-Z?]\s*", texts[t].text) for t in c["texts"]) and \
            max(c["bbox"][2] - c["bbox"][0], c["bbox"][3] - c["bbox"][1]) <= 0.05 * Spx
        clusters.append(dict(kind="dim", bbox=box_union(bbx), P=pts[::step],
                             strong_lim=(0.08 if indicator else 0.012) * Spx, weak_lim=(0.1 if indicator else 0.025) * Spx,
                             text_ids=list(c["texts"]), seg_ids=np.zeros(0, int),
                             desc=" ".join(texts[t].text.strip() for t in c["texts"])[:60] or "annotation",
                             hit=mk_hit(pts, c["texts"]), pts=pts, indicator=indicator))
    for ti in free:
        if ti in attached:
            continue
        t = texts[ti]
        b = np.array(t.bbox, float)
        h = th_of(t)
        P = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]], [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]], np.float32)
        clusters.append(dict(kind="text", bbox=b, P=P, strong_lim=max(0.5 * h, 2.0), weak_lim=1.0 * h, text_ids=[ti],
                             desc=t.text.strip()[:60], hit=mk_hit(np.zeros((0, 2), np.float32), [ti]),
                             seg_ids=np.zeros(0, int)))
    # distance transforms of each view's geometry (cropped)
    dts = []
    for vi in range(nv):
        lim = int(0.1 * Spx) + 4
        x0, y0, x1, y1 = G[vi]
        cx0, cy0 = max(0, int(x0) - lim), max(0, int(y0) - lim)
        cx1, cy1 = min(W, int(x1) + lim), min(H, int(y1) + lim)
        crop = (gm[vi][cy0:cy1, cx0:cx1] == 0).astype(np.uint8)
        dt = cv2.distanceTransform(crop, cv2.DIST_L2, 3) if crop.size else None
        dts.append((dt, cx0, cy0))
    for c in clusters:
        cand = {}
        if c["kind"] == "label":
            cand = dict(c["fixed"])
        else:
            for vi in range(nv):
                gb = G[vi]
                d = np.inf
                if box_gap(c["bbox"], gb) <= c["weak_lim"]:
                    dt, cx0, cy0 = dts[vi]
                    if dt is not None:
                        px = np.clip((c["P"][:, 0] - cx0).astype(int), 0, dt.shape[1] - 1)
                        py = np.clip((c["P"][:, 1] - cy0).astype(int), 0, dt.shape[0] - 1)
                        outside = (c["P"][:, 0] < cx0) | (c["P"][:, 0] >= cx0 + dt.shape[1]) | \
                                  (c["P"][:, 1] < cy0) | (c["P"][:, 1] >= cy0 + dt.shape[0])
                        dd = dt[py, px]
                        dd[outside] = np.inf
                        d = float(dd.min())
                inside = (c["bbox"][0] >= gb[0] - 2 and c["bbox"][1] >= gb[1] - 2 and
                          c["bbox"][2] <= gb[2] + 2 and c["bbox"][3] <= gb[3] + 2)
                if inside:
                    d = 0.0
                if d <= c["weak_lim"] and not _too_big(c, gb, Spx):
                    al = align_score(c["bbox"], gb)
                    cand[vi] = (d * (1.0 + (1.0 - al)) + 0.01 * box_gap(c["bbox"], gb), d <= c["strong_lim"])
        if many_text_is_table and c["kind"] == "dim" and len(c["text_ids"]) >= 3:
            cand = {}                  # many text lines on one ink component = an (undetected) table / note block
        if c["kind"] != "label":      # scans: annotation cannot reach far away from its view
            for vi in list(cand):
                gb = G[vi]
                reach = max(0.10 * Spx, 0.35 * max(gb[2] - gb[0], gb[3] - gb[1]))
                eb = gb + np.array([-reach, -reach, reach, reach])
                b = c["bbox"]
                if not (b[0] >= eb[0] and b[1] >= eb[1] and b[2] <= eb[2] and b[3] <= eb[3]):
                    del cand[vi]
        c["cand"] = cand
        if os.environ.get("DV_DBG_C") and 3600 < c["bbox"][0] < 3800 and 800 < c["bbox"][1] < 950:
            print("DBGC", c["kind"], c["bbox"], c.get("strong_lim"), c.get("weak_lim"), cand, Spx)
    for _ in range(3):      # orphans adopt a neighbour's views
        changed = False
        for c in clusters:
            if c["kind"] == "label" or c["P"] is None or any(st_ for _, st_ in c["cand"].values()):
                continue
            lim = 0.012 * Spx if c["kind"] != "text" else 0.6 * (c["bbox"][3] - c["bbox"][1])
            best, bg = None, np.inf
            for o in clusters:
                if o is c or not o["cand"] or o["kind"] == "label":
                    continue
                g_ = box_gap(c["bbox"], o["bbox"])
                if g_ <= lim and g_ < bg:
                    best, bg = o, g_
            if best is not None:
                for v_, (cst, _) in best["cand"].items():
                    nc = cst + bg
                    cur = c["cand"].get(v_)
                    if cur is None or nc < cur[0] - 1e-9:
                        c["cand"][v_] = (nc, False)
                        changed = True
        if not changed:
            break
    for c in clusters:           # scans: annotation cannot reach far away from its view (also after adoption)
        if c["kind"] == "label":
            continue
        for vi in list(c["cand"]):
            gb = G[vi]
            reach = max(0.10 * Spx, 0.35 * max(gb[2] - gb[0], gb[3] - gb[1]))
            eb = gb + np.array([-reach, -reach, reach, reach])
            b = c["bbox"]
            if not (b[0] >= eb[0] and b[1] >= eb[1] and b[2] <= eb[2] and b[3] <= eb[3]):
                del c["cand"][vi]
        c["primary"] = None
    # table texts (inside M -> conflict)
    for i, t in enumerate(texts):
        if i not in set(text_free) and i not in label_ids:
            b = np.array(t.bbox, float)
            clusters.append(dict(kind="text", bbox=b, P=None, text_ids=[i], desc="[table] " + t.text.strip()[:40],
                                 hit=mk_hit(np.zeros((0, 2), np.float32), [i]), seg_ids=np.zeros(0, int), cand={}, fixed={}))

    def geom_conflicts(v, inner):
        out = []
        for u in range(nv):
            if u == v:
                continue
            n_ = count(gint[u], inner)
            if n_ >= max(25, 0.0008 * Spx * 4):
                out.append(dict(type="other_view_geometry", owner=u, desc=f"{n_} px", bbox=G[u], n=n_ // 40))
        n_t = count(tint, inner + np.array([2, 2, -2, -2]))
        if n_t >= 60:
            out.append(dict(type="frame_or_table", owner=None, desc="table/title block", bbox=inner, n=n_t // 40))
        return out

    eng = Engine(G, clusters, geom_conflicts, limit=frame_px)
    from . import step_log as _sl
    _own_before = list(eng.owner) if _sl.enabled() else None
    _tm = _sl.StageTimer()
    eng.resolve()
    _snap_ctx = (ink_in, texts) if _own_before is not None else None
    # a view-direction indicator (arrow + letter) is reported separately instead of widening the
    # view box over foreign content
    detached = {}
    for i, c in enumerate(clusters):
        v = eng.owner[i]
        if v is None or not c.get("indicator"):
            continue
        n_with = len(eng.conflicts(v))
        eng.owner[i] = None
        eng._hc.clear()
        if len(eng.conflicts(v)) < n_with:
            detached.setdefault(v, []).append(dict(desc=c["desc"], bbox=c["bbox"]))
            c["detached_from"] = v
        else:
            eng.owner[i] = v
        eng._hc.clear()
    restored = {}
    strict = [eng.box(vi) for vi in range(nv)]     # resolver's box before own annotations are put back
    if never_truncate:
        # a view's own (strongly attached) annotation is never cut off to keep a box clean:
        # put it back and report the resulting overlap as a conflict instead
        for i, c in enumerate(clusters):
            pv = c.get("primary")
            if eng.owner[i] is None and pv is not None and c["kind"] != "label" and c["cand"].get(pv, (0, False))[1] \
                    and c.get("detached_from") is None:
                eng.owner[i] = pv
                restored.setdefault(pv, []).append(dict(desc=c["desc"], bbox=c["bbox"]))
        if restored:
            eng._hc.clear()
    res = []
    for vi in range(nv):
        M = eng.box(vi)
        own_cl = [i for i, o in enumerate(eng.owner) if o == vi]
        cf = eng.conflicts(vi, M)
        pts = []
        ys, xs = np.where(gm[vi] > 0)
        if len(xs):
            st_ = max(1, len(xs) // 3000)
            pts.append(np.stack([xs[::st_], ys[::st_]], 1).astype(np.float32))
        texts_in = []
        n_dims = 0
        for i in own_cl:
            c = clusters[i]
            if c["kind"] == "dim":
                n_dims += 1
            if "pts" in c:
                pts.append(c["pts"][::max(1, len(c["pts"]) // 1000)])
            for t in c["text_ids"]:
                b = texts[t].bbox
                pts.append(np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]], np.float32))
                if c["kind"] != "label" and texts[t].text.strip() != "?":
                    texts_in.append(texts[t].text.strip())
        P = np.concatenate(pts).astype(np.float32) if pts else np.array([[G[vi][0], G[vi][1]], [G[vi][2], G[vi][3]]], np.float32)
        hull = cv2.convexHull(P)[:, 0]
        lab_cl = [i for i in range(len(clusters)) if clusters[i]["kind"] == "label" and clusters[i]["cand"].get(vi)]
        lab_txt, lab_box, lab_in = "", None, False
        if lab_cl:
            lc = clusters[lab_cl[0]]
            lab_txt, lab_box, lab_in = lc["desc"], lc["bbox"], eng.owner[lab_cl[0]] == vi
        excluded = [dict(desc=c["desc"], bbox=c["bbox"]) for i, c in enumerate(clusters)
                    if c.get("primary") == vi and eng.owner[i] is None and c["kind"] != "label"
                    and c["cand"].get(vi, (0, False))[1] and c.get("detached_from") is None]
        res.append(dict(main=M, conflicts=cf, hull=hull, label=lab_txt, label_box=lab_box, label_in_bbox=lab_in,
                        n_annotations=n_dims, texts=texts_in, excluded=excluded, restored=restored.get(vi, []), strict=strict[vi], detached=detached.get(vi, []),
                        actions=[a for a in eng.actions if a["from_view"] == vi or a["to_view"] == vi]))
    if _snap_ctx is not None:
        from . import step_snaps as _SN
        _secs = _tm.lap()
        _sl.snapshot("attribution", lambda st: _SN.attr_raster(st, eng, _own_before, _snap_ctx, "before"))
        _sl.snapshot("conflicts", lambda st: _SN.attr_raster(st, eng, _own_before, _snap_ctx, "after"), stage_seconds=_secs)
    return res, eng
