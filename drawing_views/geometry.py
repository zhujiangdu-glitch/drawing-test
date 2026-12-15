"""Small geometry helpers (numpy vectorised)."""
from __future__ import annotations
import numpy as np


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, a: int) -> int:
        p = self.p
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def seg_bboxes(segs: np.ndarray) -> np.ndarray:
    return np.stack([np.minimum(segs[:, 0], segs[:, 2]), np.minimum(segs[:, 1], segs[:, 3]),
                     np.maximum(segs[:, 0], segs[:, 2]), np.maximum(segs[:, 1], segs[:, 3])], 1)


def point_seg_dist(px, py, segs):
    """distance from point(s) to segments; broadcasting px,py with segs[:,0..3]."""
    x1, y1, x2, y2 = segs[..., 0], segs[..., 1], segs[..., 2], segs[..., 3]
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = np.where(L2 > 1e-12, ((px - x1) * dx + (py - y1) * dy) / np.maximum(L2, 1e-12), 0.0)
    t = np.clip(t, 0, 1)
    cx, cy = x1 + t * dx, y1 + t * dy
    return np.hypot(px - cx, py - cy)


def _segs_intersect(a, b):
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    o1 = orient(a[:, 0], a[:, 1], a[:, 2], a[:, 3], b[:, 0], b[:, 1])
    o2 = orient(a[:, 0], a[:, 1], a[:, 2], a[:, 3], b[:, 2], b[:, 3])
    o3 = orient(b[:, 0], b[:, 1], b[:, 2], b[:, 3], a[:, 0], a[:, 1])
    o4 = orient(b[:, 0], b[:, 1], b[:, 2], b[:, 3], a[:, 2], a[:, 3])
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def seg_seg_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """pairwise (row-aligned) min distance between segments a[i] and b[i]."""
    d = np.minimum.reduce([
        point_seg_dist(a[:, 0], a[:, 1], b), point_seg_dist(a[:, 2], a[:, 3], b),
        point_seg_dist(b[:, 0], b[:, 1], a), point_seg_dist(b[:, 2], b[:, 3], a)])
    d[_segs_intersect(a, b)] = 0.0
    return d


def candidate_pairs(bboxes: np.ndarray, tol: float, cell: float = 24.0, max_per_cell: int = 4000):
    """Return (i, j) index arrays of boxes whose tol-expanded bboxes may touch (grid hashing)."""
    n = len(bboxes)
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int)
    b = bboxes + np.array([-tol, -tol, tol, tol])
    cx0 = np.floor(b[:, 0] / cell).astype(int); cy0 = np.floor(b[:, 1] / cell).astype(int)
    cx1 = np.floor(b[:, 2] / cell).astype(int); cy1 = np.floor(b[:, 3] / cell).astype(int)
    grid: dict = {}
    for i in range(n):
        for gx in range(cx0[i], cx1[i] + 1):
            for gy in range(cy0[i], cy1[i] + 1):
                grid.setdefault((gx, gy), []).append(i)
    pairs = set()
    for lst in grid.values():
        if len(lst) < 2:
            continue
        arr = np.array(lst[:max_per_cell])
        ii, jj = np.triu_indices(len(arr), 1)
        bi, bj = b[arr[ii]], b[arr[jj]]
        ok = (bi[:, 0] <= bj[:, 2]) & (bj[:, 0] <= bi[:, 2]) & (bi[:, 1] <= bj[:, 3]) & (bj[:, 1] <= bi[:, 3])
        for x, y in zip(arr[ii][ok], arr[jj][ok]):
            pairs.add((x, y))
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    p = np.array(list(pairs))
    return p[:, 0], p[:, 1]


def connected_segments(segs: np.ndarray, tol: float, extra_pairs=None) -> np.ndarray:
    """Label segments connected within distance tol."""
    n = len(segs)
    uf = UnionFind(n)
    if n:
        bb = seg_bboxes(segs)
        i, j = candidate_pairs(bb, tol)
        if len(i):
            d = seg_seg_dist(segs[i], segs[j])
            for a, c in zip(i[d <= tol], j[d <= tol]):
                uf.union(int(a), int(c))
    if extra_pairs:
        for a, c in extra_pairs:
            uf.union(a, c)
    return uf.labels()


def box_union(boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])


def box_gap(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def box_inter_area(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return float(max(0, w) * max(0, h))


def box_area(a) -> float:
    return float(max(0, a[2] - a[0]) * max(0, a[3] - a[1]))


def box_contains(outer, inner, tol=0.0) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol and
            inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def clip_seg_to_box(seg, box):
    """Liang-Barsky clip; returns clipped segment or None."""
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - box[0]), (dx, box[2] - x1), (-dy, y1 - box[1]), (dy, box[3] - y1)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return None
    return np.array([x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy])


def seg_angle(segs):
    """angle in [0, pi)"""
    return np.mod(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0]), np.pi)


def angle_diff(a, b):
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)
