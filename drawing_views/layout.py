"""Frame / title-block / table detection helpers shared by vector and raster pipelines."""
from __future__ import annotations
import numpy as np
import cv2


def _group_positions(pos, lo, hi, tol=1.0):
    """group axis lines by position; return list of (position, union_length, intervals)."""
    order = np.argsort(pos)
    groups = []
    for i in order:
        if groups and abs(pos[i] - groups[-1]["p"]) <= tol:
            g = groups[-1]
            g["idx"].append(i)
        else:
            groups.append(dict(p=pos[i], idx=[i]))
    out = []
    for g in groups:
        iv = sorted(zip(lo[g["idx"]], hi[g["idx"]]))
        merged = []
        for a, b in iv:
            if merged and a <= merged[-1][1] + 2.0:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        L = sum(b - a for a, b in merged)
        out.append(dict(p=float(np.median(pos[g["idx"]])), length=L, intervals=merged, idx=g["idx"]))
    return out


def detect_frame_from_lines(h_lines, v_lines, W, H, min_cov=0.6, band=0.3):
    """h_lines: (N,3) y,x0,x1 ; v_lines: (M,3) x,y0,y1. Returns dict(rect, found) rect=(x0,y0,x1,y1)."""
    res = dict(found=False, rect=None, sides={})
    hg = _group_positions(h_lines[:, 0], h_lines[:, 1], h_lines[:, 2]) if len(h_lines) else []
    vg = _group_positions(v_lines[:, 0], v_lines[:, 1], v_lines[:, 2]) if len(v_lines) else []
    vc = [g for g in vg if g["length"] >= min_cov * H]
    hc = [g for g in hg if g["length"] >= min_cov * W]
    def strong(cands):
        if not cands:
            return cands
        m = max(g["length"] for g in cands)
        return [g for g in cands if g["length"] >= 0.85 * m]
    left = max(strong([g for g in vc if g["p"] < band * W]), key=lambda g: g["p"], default=None)
    right = min(strong([g for g in vc if g["p"] > (1 - band) * W]), key=lambda g: g["p"], default=None)
    top = bottom = None
    if left is not None and right is not None:
        def main_iv(g):
            # overall extent of the long intervals (tolerates breaks caused by noise)
            ivs = [iv for iv in g["intervals"] if iv[1] - iv[0] > 0.05 * H] or g["intervals"]
            return [min(iv[0] for iv in ivs), max(iv[1] for iv in ivs)]
        li, ri = main_iv(left), main_iv(right)
        ty, by = (li[0] + ri[0]) / 2, (li[1] + ri[1]) / 2
        # snap to an H line if there is one nearby
        span = right["p"] - left["p"]
        near_t = [g for g in hg if abs(g["p"] - ty) < 4 and g["length"] > 0.4 * span]
        near_b = [g for g in hg if abs(g["p"] - by) < 4 and g["length"] > 0.4 * span]
        if near_t:
            top = max(near_t, key=lambda g: g["p"])
        if near_b:
            bottom = min(near_b, key=lambda g: g["p"])
        top_y = top["p"] if top else ty
        bot_y = bottom["p"] if bottom else by
    else:
        top = max(strong([g for g in hc if g["p"] < band * H]), key=lambda g: g["p"], default=None)
        bottom = min(strong([g for g in hc if g["p"] > (1 - band) * H]), key=lambda g: g["p"], default=None)
        top_y = top["p"] if top else None
        bot_y = bottom["p"] if bottom else None
    sides = dict(left=left["p"] if left else None, right=right["p"] if right else None,
                 top=top_y, bottom=bot_y)
    n_found = sum(v is not None for v in sides.values())
    if n_found >= 3:
        res["found"] = True
        res["rect"] = (sides["left"] if sides["left"] is not None else 0.0,
                       sides["top"] if sides["top"] is not None else 0.0,
                       sides["right"] if sides["right"] is not None else W,
                       sides["bottom"] if sides["bottom"] is not None else H)
    res["sides"] = sides
    return res


def cell_regions(frame_rect, line_segs, W, H, scale, line_px=2, other_points=None,
                 big_frac=0.12):
    """Rasterise frame + table lines; return mask (uint8 at `scale` px/pt) of enclosed cells
    (everything enclosed except the main drawing area)."""
    Wp, Hp = int(np.ceil(W * scale)) + 2, int(np.ceil(H * scale)) + 2
    img = np.zeros((Hp, Wp), np.uint8)
    x0, y0, x1, y1 = [v * scale for v in frame_rect]
    cv2.rectangle(img, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 255, line_px)
    for s in line_segs:
        p = (s * scale).round().astype(int)
        cv2.line(img, (p[0], p[1]), (p[2], p[3]), 255, line_px)
    inside = np.zeros_like(img)
    cv2.rectangle(inside, (int(x0) + 1, int(y0) + 1), (int(x1) - 1, int(y1) - 1), 255, -1)
    bg = ((img == 0) & (inside > 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if n <= 1:
        return np.zeros_like(img)
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    frame_area = max(1.0, (x1 - x0) * (y1 - y0))
    keep = np.zeros(n, bool)
    for k in range(1, n):
        if k == main:
            continue
        if stats[k, cv2.CC_STAT_AREA] > big_frac * frame_area:
            # big enclosed region: only a table if it holds (almost) no other geometry
            if other_points is not None and len(other_points):
                pp = (other_points * scale).astype(int)
                ok = (pp[:, 0] >= 0) & (pp[:, 0] < Wp) & (pp[:, 1] >= 0) & (pp[:, 1] < Hp)
                cnt = np.sum(lab[pp[ok, 1], pp[ok, 0]] == k)
                if cnt > 20:
                    continue
        keep[k] = True
    mask = keep[lab].astype(np.uint8) * 255
    if mask.any():
        # include the table lines themselves that border kept cells
        dil = cv2.dilate(mask, np.ones((line_px * 2 + 1, line_px * 2 + 1), np.uint8))
        mask = np.maximum(mask, ((img > 0) & (dil > 0)).astype(np.uint8) * 255)
    return mask
