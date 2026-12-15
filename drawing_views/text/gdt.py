"""Rule-based classification of the geometric-characteristic symbol in the first compartment of a
GD&T feature-control frame (classical CV; no learning)."""
from __future__ import annotations
import numpy as np
import cv2

NAMES = {"⊥": "垂直度 perpendicularity", "∥": "平行度 parallelism", "◎": "同轴度 concentricity",
         "○": "圆度 roundness", "⌭": "圆柱度 cylindricity", "⌖": "位置度 position", "≡": "对称度 symmetry",
         "—": "直线度 straightness", "▱": "平面度 flatness", "∠": "倾斜度 angularity", "↗": "圆跳动 circular runout",
         "⌰": "全跳动 total runout", "⌒": "线轮廓度 profile of a line", "⌓": "面轮廓度 profile of a surface"}


def _lines(ink, min_len):
    ls = cv2.HoughLinesP(ink, 1, np.pi / 180, threshold=max(8, int(0.5 * min_len)), minLineLength=int(min_len),
                         maxLineGap=max(2, int(0.15 * min_len)))
    out = []
    if ls is None:
        return out
    for x0, y0, x1, y1 in np.asarray(ls).reshape(-1, 4):
        a = np.degrees(np.arctan2(-(y1 - y0), x1 - x0)) % 180
        out.append((a, np.hypot(x1 - x0, y1 - y0), (x0, y0, x1, y1)))
    return out


def _dedupe(lines, ang_tol=8, pos_tol=4):
    res = []
    for l in sorted(lines, key=lambda t: -t[1]):
        a, L, (x0, y0, x1, y1) = l
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        dup = False
        for b in res:
            if min(abs(a - b[0]), 180 - abs(a - b[0])) < ang_tol:
                # distance from midpoint to the other line
                bx0, by0, bx1, by1 = b[2]
                d = abs((by1 - by0) * mx - (bx1 - bx0) * my + bx1 * by0 - by1 * bx0) / max(1e-6, b[1])
                if d < pos_tol:
                    dup = True
                    break
        if not dup:
            res.append(l)
    return res


def classify_symbol(ink, ppm):
    if ink is None or ink.size == 0 or ink.sum() == 0:
        return dict(char=None, name=None, conf=0.0)
    ys, xs = np.nonzero(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H, W = ink.shape
    S = max(H, W)
    # circular holes (rings drawn as strokes leave circular background holes)
    cs, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    circles = 0
    holes = 0
    if hier is not None:
        for c, h in zip(cs, hier[0]):
            if h[3] < 0:
                continue
            holes += 1
            A = cv2.contourArea(c)
            Pm = cv2.arcLength(c, True)
            if A > 0.01 * S * S and Pm > 0 and 4 * np.pi * A / (Pm * Pm) > 0.72:
                circles += 1
    lines = _dedupe(_lines(ink, 0.45 * S), pos_tol=max(3, 0.08 * S))
    hor = [l for l in lines if l[0] < 10 or l[0] > 170]
    ver = [l for l in lines if 82 < l[0] < 98]
    sl = [l for l in lines if 10 <= l[0] <= 82 or 98 <= l[0] <= 170]
    fill = ink.mean() / 255.0
    if circles >= 2:
        return dict(char="◎", name=NAMES["◎"], conf=0.85)
    if circles == 1:
        if len(sl) >= 2:
            return dict(char="⌭", name=NAMES["⌭"], conf=0.8)
        if hor and ver:
            return dict(char="⌖", name=NAMES["⌖"], conf=0.7)
        return dict(char="○", name=NAMES["○"], conf=0.7)
    if holes >= 3 and hor and ver:
        return dict(char="⌖", name=NAMES["⌖"], conf=0.6)
    if len(hor) >= 3 and not ver and not sl:
        return dict(char="≡", name=NAMES["≡"], conf=0.8)
    if ver and hor and not sl:
        hb = max(hor, key=lambda l: (l[2][1] + l[2][3]) / 2)
        if (hb[2][1] + hb[2][3]) / 2 > 0.6 * H:
            return dict(char="⊥", name=NAMES["⊥"], conf=0.8)
    if len(sl) >= 2 and len(hor) >= 2:
        return dict(char="▱", name=NAMES["▱"], conf=0.7)
    if len(sl) >= 2 and not hor:
        return dict(char="∥", name=NAMES["∥"], conf=0.7)
    if len(sl) >= 1 and len(hor) == 1:
        return dict(char="∠", name=NAMES["∠"], conf=0.5)
    if sl:
        # arrow: a slanted stroke with a dense (filled) head
        return dict(char="↗", name=NAMES["↗"], conf=0.6 if fill > 0.12 else 0.45)
    if len(hor) == 1 and not ver:
        return dict(char="—", name=NAMES["—"], conf=0.6)
    if holes == 0 and fill < 0.15:
        return dict(char="⌒", name=NAMES["⌒"], conf=0.4)
    return dict(char=None, name=None, conf=0.0)
