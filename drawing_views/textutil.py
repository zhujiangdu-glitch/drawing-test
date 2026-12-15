"""Text helpers: merge spans into lines, group label blocks."""
from __future__ import annotations
import numpy as np
from .ingest.model import TextSpan


def merge_lines(spans, gap_factor=1.0):
    """merge horizontally adjacent spans on the same baseline into line-level TextSpans."""
    order = sorted(range(len(spans)), key=lambda k: ((spans[k].bbox[1] + spans[k].bbox[3]) / 2, spans[k].bbox[0]))
    items = [spans[k] for k in order]
    used = [False] * len(items)
    out = []
    for i, t in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        members = [order[i]]
        bb = list(t.bbox); txt = [t.text.strip()]
        h = max(1.0, bb[3] - bb[1])
        changed = True
        while changed:
            changed = False
            for j in range(len(items)):
                if used[j]:
                    continue
                u = items[j].bbox
                hu = max(1.0, u[3] - u[1])
                cy, cyu = (bb[1] + bb[3]) / 2, (u[1] + u[3]) / 2
                if abs(cy - cyu) > 0.35 * max(h, hu) or abs(h - hu) > 0.6 * max(h, hu):
                    continue
                gap = max(u[0] - bb[2], bb[0] - u[2])
                if gap <= gap_factor * max(h, hu):
                    used[j] = True; changed = True
                    members.append(order[j])
                    if u[0] >= bb[2] - 1:
                        txt.append(items[j].text.strip())
                    else:
                        txt.insert(0, items[j].text.strip())
                    bb = [min(bb[0], u[0]), min(bb[1], u[1]), max(bb[2], u[2]), max(bb[3], u[3])]
        ts = TextSpan(bbox=tuple(bb), text=" ".join(x for x in txt if x), size=t.size, source=t.source)
        ts.members = members
        out.append(ts)
    return out


def group_blocks(lines, idxs):
    """group label lines stacked vertically (e.g. 'SECTION A-A' over 'SCALE 2:1')."""
    groups = []
    for i in sorted(idxs, key=lambda k: lines[k].bbox[1]):
        b = lines[i].bbox
        h = b[3] - b[1]
        for g in groups:
            gb = g["bbox"]
            vgap = b[1] - gb[3]
            ox = min(b[2], gb[2]) - max(b[0], gb[0])
            if -h < vgap <= 1.2 * h and ox > -0.5 * h:
                g["ids"].append(i)
                g["bbox"] = [min(gb[0], b[0]), min(gb[1], b[1]), max(gb[2], b[2]), max(gb[3], b[3])]
                break
        else:
            groups.append(dict(ids=[i], bbox=list(b)))
    return groups


def assign_label_blocks(blocks, view_boxes, S):
    """choose page-wide convention (labels below or above views), return {view_idx: [block,...]}"""
    def gap_below(bl, vb):   # block below view
        ox = min(bl[2], vb[2]) - max(bl[0], vb[0])
        if ox <= 0 or bl[1] < vb[3] - 2:
            return None
        return bl[1] - vb[3]

    def gap_above(bl, vb):
        ox = min(bl[2], vb[2]) - max(bl[0], vb[0])
        if ox <= 0 or bl[3] > vb[1] + 2:
            return None
        return vb[1] - bl[3]

    lim = 0.12 * S
    from .geometry import box_gap
    nearest = []
    for bl in blocks:
        d = [(box_gap(bl["bbox"], vb), vi) for vi, vb in enumerate(view_boxes)]
        nearest.append(min(d) if d else (np.inf, None))
    best = None
    for fn in (gap_below, gap_above):
        tot, asg = 0.0, {}
        for bi, bl in enumerate(blocks):
            cands = [(fn(bl["bbox"], vb), vi) for vi, vb in enumerate(view_boxes)]
            cands = [(g, vi) for g, vi in cands if g is not None and g <= lim]
            if cands:
                g, vi = min(cands)
                # convention only wins if not much farther than the nearest view in any direction
                if g <= 2.0 * nearest[bi][0] + 2.0:
                    tot += g; asg[bi] = vi
                    continue
            tot += lim
        if best is None or tot < best[0]:
            best = (tot, asg)
    asg = best[1]
    for bi, bl in enumerate(blocks):
        if bi in asg:
            continue
        g, vi = nearest[bi]
        if vi is not None and g <= lim:
            asg[bi] = vi
    out = {}
    for bi, vi in asg.items():
        # one label block per view: keep the closest
        out.setdefault(vi, []).append(blocks[bi])
    return out
