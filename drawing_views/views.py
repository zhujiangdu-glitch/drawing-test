"""Post-processing shared by both pipelines: annotation attribution, extended boxes,
purity checks, orthographic relations, output records."""
from __future__ import annotations
import re
import numpy as np
import cv2
from .geometry import (connected_segments, box_union, box_gap, box_inter_area, box_area, clip_seg_to_box,
                       seg_bboxes)

LABEL_RE = re.compile(r"(\b(VIEW|SECTION|DETAIL|SCALE)\b|视图|剖|局部|放大|向视|比例|修形|修缘|示意|^\s*[A-Z]\s*向\s*$|^\s*(?P<sl>[A-Z])\s*[-–]\s*(?P=sl)\s*$)", re.I)


def is_label(text):
    t = text.strip()
    return bool(LABEL_RE.search(t)) and len(t) <= 32 and len(t.split()) <= 5


def _px(b, dpi):
    s = dpi / 72.0
    return [int(round(b[0] * s)), int(round(b[1] * s)), int(round(b[2] * s)), int(round(b[3] * s))]


def _rb(b):
    return [round(float(x), 2) for x in b]


def mask_regions(mask, scale, min_area_pt=50):
    """table / title-block regions as orthogonal polygons (list of [x,y] in pt)."""
    if mask is None or not mask.any():
        return []
    m = cv2.morphologyEx((mask > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) / (scale * scale) < min_area_pt:
            continue
        c = cv2.approxPolyDP(c, 2.0, True)
        out.append([[round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in c[:, 0]])
    return out


def orthographic_relations(views, tol_frac=0.03):
    rel = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = views[i]["geometry_bbox_pt"], views[j]["geometry_bbox_pt"]
            wa, wb = a[2] - a[0], b[2] - b[0]
            ha, hb = a[3] - a[1], b[3] - b[1]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.8 * min(wa, wb) and oy <= 0:
                rel.append(dict(a=views[i]["id"], b=views[j]["id"], type="vertical_aligned",
                                overlap=round(ox / max(1e-6, min(wa, wb)), 3)))
            elif oy > 0.8 * min(ha, hb) and ox <= 0:
                rel.append(dict(a=views[i]["id"], b=views[j]["id"], type="horizontal_aligned",
                                overlap=round(oy / max(1e-6, min(ha, hb)), 3)))
    return rel


def attach_texts(texts, free_txt, groups, view_boxes, S):
    """returns ({view: [label line idx]}, {view: [annotation text idx]})"""
    from .textutil import group_blocks, assign_label_blocks
    lab_idx = [ti for ti in free_txt if is_label(texts[ti].text)]
    blocks = group_blocks(texts, lab_idx)
    # a block also absorbs a non-matching line directly under it (e.g. "SCALE 2:1" variants)
    asg = assign_label_blocks(blocks, view_boxes, S)
    view_label = {}
    used = set()
    for vi, bls in asg.items():
        vb = view_boxes[vi]
        bl = min(bls, key=lambda b: box_gap(b["bbox"], vb))
        view_label[vi] = bl["ids"]
        used.update(bl["ids"])
    for bls in asg.values():
        for b in bls:
            used.update(b["ids"])
    view_texts = {i: [] for i in range(len(view_boxes))}
    for ti in free_txt:
        if ti in used:
            continue
        tb = np.array(texts[ti].bbox)
        th = max(2.0, tb[3] - tb[1])
        best, bd = None, np.inf
        for gr in groups:
            if gr.get("view") is None:
                continue
            d = box_gap(tb, gr["bbox"])
            if d < bd:
                best, bd = gr["view"], d
        if best is not None and bd <= 1.5 * th:
            view_texts[best].append(ti)
            continue
        for vi, vb in enumerate(view_boxes):
            if box_gap(tb, vb) <= 0.5 * th:
                view_texts[vi].append(ti)
                break
    return view_label, view_texts


def label_of(texts, ids):
    if not ids:
        return "", None
    ids = sorted(ids, key=lambda i: (texts[i].bbox[1], texts[i].bbox[0]))
    return " / ".join(texts[i].text.strip() for i in ids), box_union([texts[i].bbox for i in ids])


CONFLICT_FLAGS = {"other_view_geometry": "conflict_other_view_geometry",
                  "other_view_annotation": "conflict_other_view_annotation",
                  "other_view_label": "conflict_other_view_label",
                  "stray_annotation": "conflict_stray_annotation",
                  "stray_geometry": "conflict_stray_geometry",
                  "stray_text": "conflict_stray_text",
                  "frame_or_table": "conflict_frame_or_table"}


def conflict_confidence(conflicts, base=1.0):
    ts = {c["type"] for c in conflicts}
    conf = base
    if ts & {"other_view_geometry", "other_view_annotation", "other_view_label"}:
        conf -= 0.35
    if "frame_or_table" in ts:
        conf -= 0.3
    if ts & {"stray_annotation", "stray_geometry", "stray_text"}:
        conf -= 0.15
    return round(max(0.0, conf), 2)


def finalize_vector(vp):
    """vp: VectorPage after build_views()."""
    from .attribution import attribute_vector
    cfg = vp.cfg
    dpi = cfg.render_dpi
    views = vp.views
    view_boxes = [v["bbox"] for v in views]
    free_txt = [i for i, l in enumerate(vp.text_label) if l in ("", "text", "annobox")]
    view_label, _ = attach_texts(vp.texts, free_txt, [], view_boxes, vp.S)
    attr, eng, ownership = attribute_vector(vp, views, view_label)
    vp.ownership = ownership
    records = []
    for vi, v in enumerate(views):
        a = attr[vi]
        B = v["bbox"]
        flags = []
        for c in a["conflicts"]:
            f = CONFLICT_FLAGS[c["type"]]
            if f not in flags:
                flags.append(f)
        if a["conflicts"]:
            flags.append("main_bbox_unresolved_conflict")
        if a["excluded"]:
            flags.append("own_annotation_excluded")
        if v["kind"] == "image":
            flags.append("raster_image_view")
        gpts = np.array(a["hull"], np.float32)
        ids = np.concatenate([v["seg_ids"], v["soft_ids"]]).astype(int)
        if len(ids):
            pts = np.concatenate([vp.segs[ids, :2], vp.segs[ids, 2:]])
            pts = np.clip(pts, B[:2], B[2:]).astype(np.float32)
            ghull = [[round(float(x), 1), round(float(y), 1)] for x, y in cv2.convexHull(pts)[:, 0]]
        else:
            ghull = [[B[0], B[1]], [B[2], B[1]], [B[2], B[3]], [B[0], B[3]]]
        records.append(dict(
            bbox=a["main"], geom=B, hull=a["hull"], geom_hull=ghull, core=v["core_bbox"],
            label=a["label"], label_box=a["label_box"], label_in_bbox=a["label_in_bbox"], kind=v["kind"],
            n_core=int(len(v["seg_ids"])), n_soft=int(len(v["soft_ids"])),
            n_annotations=a["n_annotations"], texts=a["texts"][:30],
            conflicts=a["conflicts"], actions=a["actions"], excluded=a["excluded"],
            flags=flags, confidence=conflict_confidence(a["conflicts"])))
    out = make_output(vp.page, records, dpi, method="vector",
                      frame=vp.frame if vp.frame_found else None,
                      tables=mask_regions(vp.table_mask, vp.mask_scale),
                      dropped=[dict(bbox=_rb(c["bbox"]), reason=c.get("drop_reason")) for c in vp.dropped],
                      debug=vp.debug)
    return out


def _fmt_conflicts(cfs, idmap, dpi, limit=25):
    out = []
    for c in cfs[:limit]:
        d = dict(type=c["type"], desc=str(c.get("desc", ""))[:60])
        if c.get("owner") is not None:
            d["other_view"] = idmap.get(c["owner"])
        if c.get("bbox") is not None:
            d["bbox_pt"] = _rb(c["bbox"])
        out.append(d)
    return out


def make_output(page, records, dpi, method, frame, tables, dropped, debug):
    # reading order: top-to-bottom rows, then left-to-right (by geometry box)
    gk = lambda i: records[i].get("geom", records[i]["bbox"])
    order = sorted(range(len(records)), key=lambda i: (round(gk(i)[1] / 50), gk(i)[0]))
    idmap = {i: n + 1 for n, i in enumerate(order)}
    vs = []
    for n, i in enumerate(order):
        r = records[i]
        g = r.get("geom", r["bbox"])
        acts = []
        for a in r.get("actions", []):
            acts.append(dict(action=a["action"], what=a["desc"], from_view=idmap.get(a["from_view"]),
                             to_view=idmap.get(a["to_view"])))
        vs.append(dict(
            id=n + 1, view_index=i, label=r["label"], kind=r["kind"],
            bbox_pt=_rb(r["bbox"]), bbox_px=_px(r["bbox"], dpi),
            geometry_bbox_pt=_rb(g), geometry_bbox_px=_px(g, dpi),
            label_bbox_pt=_rb(r["label_box"]) if r.get("label_box") is not None else None,
            label_in_bbox=bool(r.get("label_in_bbox", False)),
            hull_pt=r.get("hull"), geometry_hull_pt=r.get("geom_hull"),
            n_core_segments=r.get("n_core", 0), n_soft_segments=r.get("n_soft", 0),
            n_annotation_groups=r.get("n_annotations", 0), texts=r.get("texts", []),
            conflicts=_fmt_conflicts(r.get("conflicts", []), idmap, dpi),
            resolution_actions=acts,
            excluded_annotations=[dict(desc=e["desc"], bbox_pt=_rb(e["bbox"])) for e in r.get("excluded", [])],
            kept_overlapping_annotations=[dict(desc=e["desc"], bbox_pt=_rb(e["bbox"])) for e in r.get("restored", [])],
            bbox_strict_pt=_rb(r["strict"]) if r.get("strict") is not None else None,
            detached_indicators=[dict(desc=e["desc"], bbox_pt=_rb(e["bbox"])) for e in r.get("detached", [])],
            flags=r["flags"], confidence=r["confidence"]))
    return dict(
        page=page.index, method=method, width_pt=round(page.width, 2), height_pt=round(page.height, 2),
        render_dpi=dpi, image_size_px=[int(round(page.width * dpi / 72)), int(round(page.height * dpi / 72))],
        frame_bbox_pt=_rb(frame) if frame is not None else None,
        table_regions_pt=tables,
        views=vs, relations=orthographic_relations(vs), dropped_candidates=dropped,
        debug={k: v for k, v in debug.items() if not k.startswith("_") and isinstance(v, (int, float, str, bool, list))},
        _debug_img=debug.get("_img"))
