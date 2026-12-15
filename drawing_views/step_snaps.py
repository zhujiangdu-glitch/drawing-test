"""Step snapshot producers (called only when a step recorder is active)."""
from __future__ import annotations
import numpy as np
import cv2
from . import step_viz as Z

DPI = 110


def _cnt(arr, val):
    return int(np.sum(np.asarray(arr, dtype=object) == val))


# ------------------------------------------------------------------ vector
def vector_frame(st, vp):
    n_seg = _cnt(vp.label, "frame")
    n_txt = sum(1 for l in vp.text_label if l == "frame")
    st.stats(frame_found=bool(vp.frame_found), frame_bbox_pt=[round(float(v), 2) for v in vp.frame],
             removed_segments=n_seg, removed_texts=n_txt, total_segments=int(len(vp.segs)))
    if not vp.frame_found:
        st.note("未检测到图框，按整页范围处理")
    img = Z.vector_labels_image(vp, DPI, highlight=["frame"])
    s = DPI / 72.0
    Z.rect(img, [v * s for v in vp.frame], (255, 0, 0), 2)
    st.image("frame_overlay", img, "蓝色框 = 检测到的内图框；红色 = 被剔除的图框线、图框外内容、分区刻度")


def vector_tables(st, vp):
    regs = []
    try:
        from .views import mask_regions
        regs = mask_regions(vp.table_mask, vp.mask_scale) if vp.table_mask is not None else []
    except Exception:
        pass
    st.stats(table_segments=_cnt(vp.label, "table"), annotation_box_segments=_cnt(vp.label, "annobox"),
             table_texts=sum(1 for l in vp.text_label if l == "table"), table_regions=len(regs),
             table_components=vp.debug.get("n_table_components"))
    img = Z.vector_labels_image(vp, DPI, highlight=["table", "annobox"])
    st.image("tables_overlay", img, "红色 = 本步骤剔除的表格/标题栏线段与浮动的形位公差框、基准框；其余按类别着色")


def vector_text(st, vp):
    st.stats(text_lines=len(vp.texts), text_stroke_segments=_cnt(vp.label, "text"),
             texts_in_tables=sum(1 for l in vp.text_label if l == "table"),
             texts_outside_frame=sum(1 for l in vp.text_label if l == "frame"))
    img = Z.vector_labels_image(vp, DPI, highlight=["text"])
    st.image("text_mask_overlay", img, "红色 = 落在文字框内、被当作文字笔画剔除的线段；橙框 = PDF 文字层文字")


def vector_annotations(st, vp):
    sub = vp.sub
    st.stats(arrows=len(getattr(vp, "arrows", []) or []), dimension_or_leader_segments=int(np.sum(sub == "dim")),
             extension_line_segments=int(np.sum(sub == "ext")), annotation_segments=_cnt(vp.label, "anno"),
             dimension_line_width=getattr(vp, "w_dim", None))
    img, s = Z._vp_canvas(vp, DPI)
    for k, g in enumerate(vp.segs):
        lab = vp.label[k]
        if lab == "anno":
            col = (230, 120, 0) if sub[k] != "ext" else (200, 180, 0)
            t = 2
        elif lab in ("frame", "table", "text", "annobox"):
            col, t = (215, 215, 215), 1
        else:
            col, t = (90, 90, 90), 1
        p = (g * s).round().astype(int)
        cv2.line(img, (p[0], p[1]), (p[2], p[3]), col, t, cv2.LINE_AA)
    for ar in getattr(vp, "arrows", []) or []:
        r = [v * s for v in ar["rect"]]
        Z.rect(img, [r[0] - 2, r[1] - 2, r[2] + 2, r[3] + 2], (0, 0, 230), 1)
    img = Z.legend(img, [((230, 120, 0), "尺寸线 / 引线 / 箭头"), ((200, 180, 0), "尺寸界线"),
                         ((0, 0, 230), "箭头框"), ((90, 90, 90), "其余线条（候选视图几何）"),
                         ((215, 215, 215), "此前已剔除")])
    st.image("annotations_overlay", img, "识别出的箭头、尺寸线、引线和尺寸界线")


def vector_widths(st, vp):
    st.stats(outline_width_pt=vp.debug.get("w_out"), width_classes_distinct=vp.debug.get("width_distinct"),
             core_segments=_cnt(vp.label, "core"), soft_segments=_cnt(vp.label, "soft"))
    if not vp.debug.get("width_distinct"):
        st.note("线宽没有明显区分，粗细分离退化")
    img = Z.vector_labels_image(vp, DPI)
    st.image("widths_overlay", img, "黑色 = 轮廓（核心）线；绿色 = 细线（隐藏线、中心线、剖面线等）")


def vector_cluster(st, vp):
    boxes = [c["bbox"] for c in vp.clusters]
    st.stats(clusters=len(boxes), dropped=len(vp.dropped),
             dropped_reasons={r: sum(1 for c in vp.dropped if c.get("drop_reason") == r)
                              for r in sorted({c.get("drop_reason") for c in vp.dropped})})
    img = Z.vector_labels_image(vp, DPI)
    s = DPI / 72.0
    cols = Z.color_labels(len(boxes))
    labs = []
    for i, b in enumerate(boxes):
        bb = [v * s for v in b]
        Z.rect(img, bb, cols[i], 3)
        labs.append((bb, f"C{i + 1}", cols[i]))
    for c in vp.dropped:
        Z.rect(img, [v * s for v in c["bbox"]], (0, 140, 255), 1)
    img = Z.label_boxes(img, labs)
    st.image("clusters_overlay", img, "彩色框 = 聚类得到的候选视图；橙色细框 = 被过滤掉的候选簇")


def vector_geometry_views(st, vp):
    boxes = [v["bbox"] for v in vp.views]
    st.stats(views=len(boxes), soft_segments_attached=int(sum(len(v["soft_ids"]) for v in vp.views)),
             geometry_bboxes_pt=[[round(float(x), 1) for x in b] for b in boxes])
    img = Z.vector_boxes_image(vp, boxes, DPI, labels=[f"G{i + 1}" for i in range(len(boxes))])
    st.image("geometry_views_overlay", img, "每个视图的几何框（轮廓 + 归属的细线）")


# ------------------------------------------------------------------ attribution / conflicts
def _owner_counts(eng, owner):
    per = {}
    for o in owner:
        k = "unassigned" if o is None else f"view_{o + 1}"
        per[k] = per.get(k, 0) + 1
    return per


def _draw_vec_cluster(vp, s, img, c, col, t):
    ids = np.asarray(c.get("seg_ids", []), int)
    if len(ids):
        Z._draw_segs(img, vp.segs[ids], s, col, t)
    for ti in c.get("text_ids", []) or []:
        b = [v * s for v in vp.texts[ti].bbox]
        Z.rect(img, b, col, 1)
        if not len(ids):
            Z.fill_rect(img, b, col, 0.25)


def _acts(eng):
    return [dict(action=a.get("action"), what=str(a.get("desc", ""))[:60],
                 from_view=None if a.get("from_view") is None else a["from_view"] + 1,
                 to_view=None if a.get("to_view") is None else a["to_view"] + 1) for a in eng.actions]


def _boxes_before(eng, own_before):
    saved = list(eng.owner)
    try:
        eng.owner = list(own_before)
        eng._hc.clear()
        return [eng.box(v) for v in range(eng.n)]
    finally:
        eng.owner = saved
        eng._hc.clear()


def attr_vector(st, vp, eng, own_before, phase):
    s = DPI / 72.0
    cols = Z.color_labels(max(eng.n, 1))
    owner = own_before if phase == "before" else list(eng.owner)
    img, _ = Z._vp_canvas(vp, DPI)
    for v in range(eng.n):
        Z.rect(img, [x * s for x in eng.G[v]], cols[v], 1, dashed=True)
    t = max(2, int(round(DPI / 80)))
    for i, c in enumerate(eng.C):
        o = owner[i]
        _draw_vec_cluster(vp, s, img, c, (160, 160, 160) if o is None else cols[o], t)
    kinds = {}
    for c in eng.C:
        kinds[c.get("kind", "?")] = kinds.get(c.get("kind", "?"), 0) + 1
    if phase == "before":
        boxes = _boxes_before(eng, own_before)
        for v, b in enumerate(boxes):
            Z.rect(img, [x * s for x in b], cols[v], 2)
        st.stats(annotation_clusters=len(eng.C), cluster_kinds=kinds,
                 ownership_before_resolution=_owner_counts(eng, own_before),
                 initial_main_bboxes_pt=[[round(float(x), 1) for x in b] for b in boxes])
        img = Z.legend(img, [(cols[v], f"视图 {v + 1}（虚线=几何框，实线=初始主框）") for v in range(min(eng.n, 10))]
                       + [((160, 160, 160), "未归属")])
        st.image("attribution_overlay", img, "标注簇按初始归属的视图着色；实线框为冲突解决前的主框")
        return
    changed = [i for i in range(len(owner)) if owner[i] != own_before[i]]
    n_conf = 0
    conflicts = []
    for v in range(eng.n):
        M = eng.box(v)
        Z.rect(img, [x * s for x in M], cols[v], 2)
        try:
            cf = eng.conflicts(v)
        except Exception:
            cf = []
        n_conf += len(cf)
        for c in cf:
            if c.get("bbox") is not None:
                Z.rect(img, [x * s for x in c["bbox"]], (0, 0, 255), 2)
            conflicts.append(dict(view=v + 1, type=c.get("type"), desc=str(c.get("desc", ""))[:60]))
    for i in changed:
        b = [x * s for x in eng.C[i]["bbox"]]
        Z.rect(img, [b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3], (255, 0, 255), 2)
    acts = _acts(eng)
    st.stats(resolution_actions=len(acts), changed_clusters=len(changed), conflicts_after_resolution=n_conf,
             ownership_after_resolution=_owner_counts(eng, owner), actions=acts, conflicts=conflicts[:40])
    img = Z.legend(img, [(cols[v], f"视图 {v + 1} 主框") for v in range(min(eng.n, 10))]
                   + [((255, 0, 255), "解决过程中改派/舍弃的标注"), ((0, 0, 255), "剩余冲突元素"), ((160, 160, 160), "未归属")])
    st.image("conflicts_overlay", img, "冲突解决后的主框；紫色 = 被改派或舍弃的标注；红色 = 仍存在的冲突")
    st.save_json("actions", acts)


def _draw_ras_cluster(img, c, col, texts, t):
    pts = c.get("pts")
    if pts is not None and len(pts):
        P = np.asarray(pts, int)
        yy = np.clip(P[:, 1], 0, img.shape[0] - 1); xx = np.clip(P[:, 0], 0, img.shape[1] - 1)
        if t > 1:
            m = np.zeros(img.shape[:2], np.uint8)
            m[yy, xx] = 1
            m = cv2.dilate(m, np.ones((t, t), np.uint8))
            img[m > 0] = col
        else:
            img[yy, xx] = col
    tids = c.get("text_ids", []) or []
    for ti in tids:
        if ti < len(texts):
            b = texts[ti].bbox
            Z.rect(img, b, col, 1)
            Z.fill_rect(img, b, col, 0.2)
    if pts is None and not tids:
        Z.rect(img, c["bbox"], col, 1)


def attr_raster(st, eng, own_before, ctx, phase):
    ink_in, texts = ctx
    cols = Z.color_labels(max(eng.n, 1))
    owner = own_before if phase == "before" else list(eng.owner)
    img = Z.mask_bg(ink_in, 0.75)
    t = max(1, int(round(img.shape[1] / 1600)))
    for v in range(eng.n):
        Z.rect(img, eng.G[v], cols[v], 1 + t, dashed=True)
    for i, c in enumerate(eng.C):
        o = owner[i]
        _draw_ras_cluster(img, c, (150, 150, 150) if o is None else cols[o], texts, t + 1)
    kinds = {}
    for c in eng.C:
        kinds[c.get("kind", "?")] = kinds.get(c.get("kind", "?"), 0) + 1
    st.note("位图流程的坐标为分析分辨率下（纠偏后）的像素")
    if phase == "before":
        boxes = _boxes_before(eng, own_before)
        for v, b in enumerate(boxes):
            Z.rect(img, b, cols[v], 2 + t)
        st.stats(annotation_clusters=len(eng.C), cluster_kinds=kinds,
                 ownership_before_resolution=_owner_counts(eng, own_before))
        img = Z.legend(img, [(cols[v], f"视图 {v + 1}（虚线=几何框，实线=初始主框）") for v in range(min(eng.n, 10))]
                       + [((150, 150, 150), "未归属")])
        st.image("attribution_overlay", img, "标注按初始归属的视图着色；实线框为冲突解决前的主框")
        return
    changed = [i for i in range(len(owner)) if owner[i] != own_before[i]]
    n_conf = 0
    conflicts = []
    for v in range(eng.n):
        M = eng.box(v)
        Z.rect(img, M, cols[v], 2 + t)
        try:
            cf = eng.conflicts(v)
        except Exception:
            cf = []
        n_conf += len(cf)
        for c in cf:
            if c.get("bbox") is not None:
                Z.rect(img, c["bbox"], (0, 0, 255), 2 + t)
            conflicts.append(dict(view=v + 1, type=c.get("type"), desc=str(c.get("desc", ""))[:60]))
    for i in changed:
        b = eng.C[i]["bbox"]
        Z.rect(img, [b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3], (255, 0, 255), 2 + t)
    acts = _acts(eng)
    st.stats(resolution_actions=len(acts), changed_clusters=len(changed), conflicts_after_resolution=n_conf,
             ownership_after_resolution=_owner_counts(eng, owner), actions=acts, conflicts=conflicts[:40])
    st.note("之后还可能放回本视图的强关联标注（见最终结果 flags）")
    img = Z.legend(img, [(cols[v], f"视图 {v + 1} 主框") for v in range(min(eng.n, 10))]
                   + [((255, 0, 255), "解决过程中改派/舍弃的标注"), ((0, 0, 255), "剩余冲突元素"), ((150, 150, 150), "未归属")])
    st.image("conflicts_overlay", img, "冲突解决后的主框；紫色 = 被改派或舍弃的标注；红色 = 仍存在的冲突")
    st.save_json("actions", acts)


# ------------------------------------------------------------------ raster (bitmap / scanned) snapshots
def _thick(img):
    return max(2, int(round(img.shape[1] / 900)))


def raster_binarize(st, rgb, gray, ink0, dpi, ang, deskewed, page):
    st.stats(analysis_dpi=round(float(dpi), 1), image_px=[int(ink0.shape[1]), int(ink0.shape[0])],
             ink_pixels=Z.count(ink0), ink_ratio=round(float((ink0 > 0).mean()), 4),
             skew_deg=round(float(ang), 3), deskew_applied=bool(deskewed))
    if page.meta.get("image_dpi"):
        st.stats(dpi_source=page.meta.get("image_dpi_source"))
    a = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    b = cv2.cvtColor(((ink0 == 0) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if a.shape[:2] != b.shape[:2]:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
    st.image("rendered_page", a, "渲染 / 读取的页面图像")
    st.image("binary_ink", b, "二值化后的墨迹" + ("（已纠偏）" if deskewed else ""))


def raster_frame(st, ink, ink_in, frame, found, band):
    removed = (ink > 0) & (ink_in == 0)
    st.stats(frame_found=bool(found), frame_px=[int(v) for v in frame], border_band_px=int(band),
             removed_ink_pixels=int(removed.sum()), kept_ink_pixels=Z.count(ink_in))
    if not found:
        st.note("未检测到图框，使用墨迹外接范围")
    img = Z.mask_bg(ink_in, 0.8)
    Z.paint(img, removed, Z.REMOVED)
    t = _thick(img)
    Z.rect(img, frame, (255, 0, 0), t)
    img = Z.legend(img, [((255, 0, 0), "检测到的图框"), (Z.REMOVED, "被剔除的图框 / 图框外 / 分区刻度"), ((50, 50, 50), "保留的墨迹")])
    st.image("frame_overlay", img, "蓝色 = 图框；红色 = 本步骤剔除的墨迹")


def raster_regions(st, ink_in, tab_mask, tab_regions, fill_mask, fills, note_mask, note_ids, texts, excl, work_after=None):
    img = Z.mask_bg(ink_in, 0.82)
    t = _thick(img)
    stats = {}
    if excl is not None:
        stats.update(table_regions=len(tab_regions), filled_blobs=len(fills), note_lines=len(note_ids),
                     excluded_ink_pixels=int(((excl > 0) & (ink_in > 0)).sum()))
        if tab_mask is not None:
            Z.paint(img, (tab_mask > 0) & (ink_in > 0), (200, 80, 160))
        if fill_mask is not None:
            Z.paint(img, (fill_mask > 0) & (ink_in > 0), (0, 140, 255))
        if note_mask is not None:
            Z.paint(img, (note_mask > 0) & (ink_in > 0), (200, 160, 0))
        for r in tab_regions:
            Z.rect(img, r, (200, 80, 160), t)
        for r in fills:
            Z.rect(img, r, (0, 140, 255), t)
        stats["note_texts"] = [texts[i].text[:40] for i in sorted(note_ids)][:20]
        img = Z.legend(img, [((200, 80, 160), "贴图框表格（标题栏 / 明细栏 / 参数表等）"), ((0, 140, 255), "涂黑块"),
                             ((200, 160, 0), "技术要求 / 注记"), ((45, 45, 45), "绘图区墨迹")])
        cap = "被排除的非绘图区域：表格、涂黑块、技术要求"
    else:
        removed = (ink_in > 0) & (work_after == 0)
        stats.update(table_ink_pixels=Z.count(tab_mask) if tab_mask is not None else 0,
                     removed_ink_pixels=int(removed.sum()))
        if tab_mask is not None:
            Z.paint(img, tab_mask > 0, (235, 215, 235))
            img[ink_in > 0] = (60, 60, 60)
        Z.paint(img, removed, Z.REMOVED)
        img = Z.legend(img, [((235, 215, 235), "检测到的表格区域"), (Z.REMOVED, "被剔除的表格 / 文字墨迹"), ((60, 60, 60), "保留墨迹")])
        cap = "扫描页：表格检测与文字剔除后的结果"
    st.stats(**stats)
    st.image("tables_overlay", img, cap)


def raster_text(st, ink_d, tbox, texts, free, debug):
    masked = (tbox > 0) & (ink_d > 0)
    st.stats(text_lines=len(texts), masked_ink_pixels=int(masked.sum()),
             free_text_lines=None if free is None else len(free))
    if debug.get("ocr_error"):
        st.note("OCR 出错: " + str(debug["ocr_error"]))
    if debug.get("indicator_glyphs"):
        st.stats(indicator_glyphs=debug["indicator_glyphs"])
    img = Z.mask_bg(ink_d, 0.82)
    Z.paint(img, masked, (0, 150, 255))
    idx = range(len(texts)) if free is None else free
    for i in idx:
        Z.rect(img, texts[i].bbox, (0, 90, 200), 1)
    img = Z.legend(img, [((0, 150, 255), "被文字掩膜剔除的墨迹"), ((0, 90, 200), "文字框"), ((45, 45, 45), "保留墨迹")])
    st.image("text_mask_overlay", img, "OCR / 文字层定位的文字及其掩膜")
    st.save_json("texts", [dict(text=t.text, bbox=[round(float(v), 1) for v in t.bbox], source=t.source) for t in texts])


def raster_annotations(st, work, er, arrows, dim, ext, sw):
    st.stats(stroke_width_px=round(float(sw), 2), arrows=len(arrows), dim_lines=len(dim), ext_lines=len(ext),
             removed_annotation_pixels=int(((er > 0) & (work > 0)).sum()))
    img = Z.mask_bg(work, 0.82)
    Z.paint(img, (er > 0) & (work > 0), (230, 120, 0))
    t = _thick(img)
    for ar in arrows:
        b = np.asarray(ar["box"], float)
        Z.rect(img, [b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2], (0, 0, 230), t)
    img = Z.legend(img, [((230, 120, 0), "尺寸线 / 尺寸界线 / 引线（从几何中分离）"), ((0, 0, 230), "箭头"),
                         ((45, 45, 45), "视图几何")])
    st.image("annotations_overlay", img, "识别出的箭头与尺寸标注笔画")


def raster_widths(st, work, core, soft, distinct, n_dims):
    st.stats(width_classes_distinct=bool(distinct), dimension_lines_removed=int(n_dims) if n_dims is not None else None,
             core_pixels=Z.count(core), soft_pixels=Z.count(soft))
    img = Z.mask_bg(work, 0.85)
    Z.paint(img, soft > 0, (0, 160, 0))
    Z.paint(img, core > 0, (0, 0, 0))
    img = Z.legend(img, [((0, 0, 0), "粗线（轮廓）"), ((0, 160, 0), "细线")])
    st.image("widths_overlay", img, "尺寸线剔除后，按粗细分离的线条")


def raster_clusters(st, geom, cl_lab, views, dropped, chains):
    img = Z.mask_bg(geom, 0.85)
    t = _thick(img)
    cols = Z.color_labels(max(len(views), 1))
    labs = []
    for i, v in enumerate(views):
        if cl_lab is not None:
            ids = v.get("labs", [v.get("lab")])
            m = np.isin(cl_lab, [x for x in ids if x is not None]) & (geom > 0)
            Z.paint(img, m, cols[i])
        Z.rect(img, v["bbox"], cols[i], t)
        labs.append((v["bbox"], f"C{i + 1}", cols[i]))
    reasons = {}
    for d in dropped:
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        if d["reason"] != "too_small":
            Z.rect(img, d["bbox"], (0, 140, 255) if d["reason"] != "gdt_frame" else (0, 160, 0), t)
    st.stats(clusters=len(views), dropped=len(dropped), dropped_reasons=reasons, dashed_chains=len(chains))
    img = Z.label_boxes(img, labs)
    img = Z.legend(img, [(cols[i], f"候选视图 C{i + 1}") for i in range(min(len(views), 10))]
                   + [((0, 140, 255), "被过滤的候选簇"), ((0, 160, 0), "形位公差框（不当作视图）")])
    st.image("clusters_overlay", img, "几何聚类得到的候选视图（按簇着色）")


def raster_geometry(st, ink_in, vgeom, views, key="bbox"):
    boxes = [v[key] for v in views]
    st.stats(views=len(boxes), geometry_bboxes_px=[[int(x) for x in b] for b in boxes])
    img = Z.mask_bg(ink_in, 0.8)
    if vgeom is not None:
        Z.paint(img, vgeom > 0, (0, 0, 0))
    t = _thick(img)
    cols = Z.color_labels(max(len(boxes), 1))
    labs = []
    for i, b in enumerate(boxes):
        Z.rect(img, b, cols[i], t)
        labs.append((b, f"G{i + 1}", cols[i]))
    img = Z.label_boxes(img, labs)
    st.image("geometry_views_overlay", img, "每个视图的几何框")
