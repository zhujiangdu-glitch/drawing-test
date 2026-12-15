"""Table structure recovery from ruling lines (works for raster scans and for vector line masks).

cells   = enclosed background regions of the ruling-line mask (so merged cells come out naturally)
tables  = groups of touching cells
grid    = row / column boundaries from clustered cell edges -> row, col, rowspan, colspan
"""
from __future__ import annotations
import numpy as np
import cv2


def ruling_mask(ink, px_per_mm, min_len_mm=4.0):
    k = int(round(min_len_mm * px_per_mm))
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    # close small breaks along the lines (scan noise, dashed table rules)
    c = max(3, int(round(0.6 * px_per_mm)))
    h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (c, 1)))
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, c)))
    # extend line ends a little so corners that do not quite meet still close the cell
    e = max(2, int(round(0.35 * px_per_mm)))
    he = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * e + 1, 1)))
    ve = cv2.dilate(v, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * e + 1)))
    return h, v, cv2.bitwise_or(he, ve)


def find_cells(grid, px_per_mm, exclude_boxes=(), min_mm=(2.2, 2.2), max_frac=0.25):
    """grid: uint8 ruling mask. Returns list of dict(bbox=(x0,y0,x1,y1)) in px."""
    H, W = grid.shape
    bg = (grid == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    mw, mh = min_mm[0] * px_per_mm, min_mm[1] * px_per_mm
    cells = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if w < mw or h < mh:
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        if w * h > max_frac * W * H:
            continue
        cx, cy = x + w / 2, y + h / 2
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in exclude_boxes):
            continue
        sub = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        ca = max(cv2.contourArea(c) for c in cs)
        if ca < 0.82 * w * h:
            continue
        cells.append(dict(bbox=(int(x), int(y), int(x + w), int(y + h))))
    # drop cells nested in another cell (closed shapes inside big characters, e.g. the box of '圆')
    cells.sort(key=lambda c: (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]), reverse=True)
    keep = []
    for c in cells:
        b = c["bbox"]
        if any(k["bbox"][0] <= b[0] and k["bbox"][1] <= b[1] and k["bbox"][2] >= b[2] and k["bbox"][3] >= b[3]
               for k in keep):
            continue
        keep.append(c)
    return keep


def group_tables(cells, gap):
    n = len(cells)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    B = np.array([c["bbox"] for c in cells], float).reshape(-1, 4)
    for i in range(n):
        b = B[i]
        ov = (B[:, 0] <= b[2] + gap) & (B[:, 2] >= b[0] - gap) & (B[:, 1] <= b[3] + gap) & (B[:, 3] >= b[1] - gap)
        for j in np.nonzero(ov)[0]:
            if j > i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _cluster(vals, tol):
    vals = sorted(vals)
    out = []
    for v in vals:
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(g)) for g in out]


def grid_indices(cells, tol):
    xs = _cluster([c["bbox"][0] for c in cells] + [c["bbox"][2] for c in cells], tol)
    ys = _cluster([c["bbox"][1] for c in cells] + [c["bbox"][3] for c in cells], tol)
    xs_a, ys_a = np.array(xs), np.array(ys)
    for c in cells:
        x0, y0, x1, y1 = c["bbox"]
        c0 = int(np.argmin(np.abs(xs_a - x0))); c1 = int(np.argmin(np.abs(xs_a - x1)))
        r0 = int(np.argmin(np.abs(ys_a - y0))); r1 = int(np.argmin(np.abs(ys_a - y1)))
        c["col"], c["colspan"] = c0, max(1, c1 - c0)
        c["row"], c["rowspan"] = r0, max(1, r1 - r0)
    return len(ys) - 1, len(xs) - 1


def detect_tables(ink, px_per_mm, exclude_boxes=(), grid=None, min_cells=2):
    """returns tables: list of dict(bbox, cells, n_rows, n_cols), plus the ruling masks."""
    if grid is None:
        h, v, grid = ruling_mask(ink, px_per_mm)
    else:
        h = v = None
    cells = find_cells(grid, px_per_mm, exclude_boxes)
    gap = max(3, int(round(0.8 * px_per_mm)))
    tables = []
    for g in group_tables(cells, gap):
        cs = [dict(cells[i]) for i in g]
        if len(cs) < min_cells:
            # single enclosed box: keep only if it holds something (decided later by caller)
            pass
        cs.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
        nr, nc = grid_indices(cs, tol=max(3, 0.9 * px_per_mm))
        B = np.array([c["bbox"] for c in cs])
        tables.append(dict(bbox=(int(B[:, 0].min()), int(B[:, 1].min()), int(B[:, 2].max()), int(B[:, 3].max())),
                           cells=cs, n_rows=nr, n_cols=nc))
    return tables, dict(h=h, v=v, grid=grid)
