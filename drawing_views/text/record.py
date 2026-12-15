"""Step-recorder hooks (drawing_views.step_log contract). Never raise into the pipeline."""
from __future__ import annotations
import traceback
import numpy as np
import cv2

TYPE_COLORS = {"title_block": (0, 0, 220), "revision": (0, 140, 255), "revision_table": (0, 140, 255),
               "bom": (200, 0, 200), "gear_parameters": (0, 160, 0), "registration": (160, 80, 0),
               "technical_requirements": (220, 0, 0), "tech_requirements": (220, 0, 0),
               "gear_parameters": (160, 0, 160), "parameter_table": (160, 0, 160), "registration": (0, 160, 0), "bom": (0, 100, 200), "table": (120, 120, 0), "note": (0, 120, 120)}


def snap(recorder, key, title, fn):
    try:
        if recorder is not None and hasattr(recorder, "step"):
            from drawing_views import step_log
            ctx = recorder.step(key, title=title, page=step_log.current_page())
        else:
            from drawing_views import step_log
            if not step_log.enabled():
                return
            ctx = step_log.step(key, title=title)
    except Exception:
        return
    try:
        with ctx as st:
            try:
                fn(st)
            except Exception as e:
                st.note(f"snapshot failed: {type(e).__name__}: {e}")
                st.meta["snapshot_traceback"] = traceback.format_exc()[-2000:]
    except Exception:
        pass


def _thumb(gray, max_side=2600):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    f = min(1.0, max_side / max(img.shape[:2]))
    if f < 1:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img, f


def _rect(img, b, f, col, t=2):
    p = [int(round(v * f)) for v in b]
    cv2.rectangle(img, (p[0], p[1]), (p[2], p[3]), col, t)


def snap_preprocess(st, pt):
    st.stats(source_dpi=round(pt.src_dpi, 1), analysis_dpi=round(pt.dpi, 1), upsample=round(pt.upsample, 3),
             skew_deg=round(pt.skew, 3), image_px=list(pt.gray.shape[::-1]),
             ink_fraction=round(float(pt.ink.mean() / 255), 4))
    if pt.upsample > 1.01:
        st.note(f"低分辨率输入（约 {pt.src_dpi:.0f} dpi），已三次插值上采样到 {pt.dpi:.0f} dpi 再识别")
    img, f = _thumb(255 - pt.ink)
    st.image("binarized", img, "二值化（Otsu，必要时 Sauvola）与纠偏后的页面")


def snap_tables(st, pt):
    img, f = _thumb(pt.gray)
    for tb in pt.page_tables:
        for c in tb["cells"]:
            _rect(img, c["bbox"], f, (0, 160, 255), 1)
        _rect(img, tb["bbox"], f, (0, 0, 220), 3)
    for tb in pt.gdt_frames:
        _rect(img, tb["bbox"], f, (200, 0, 200), 2)
    st.stats(page_tables=len(pt.page_tables), cells=sum(len(t["cells"]) for t in pt.page_tables),
             gdt_frames=len(pt.gdt_frames), view_internal_boxes=len(pt.view_tables))
    st.image("tables", img, "红框 = 页面表格（标题栏/明细栏/参数表等），橙框 = 单元格，紫框 = 形位公差框")
    st.save_json("tables_grid", [dict(bbox_px=t["bbox"], n_rows=t.get("n_rows"), n_cols=t.get("n_cols"),
                                      cells=[dict(bbox_px=c["bbox"], row=c["row"], col=c["col"], rowspan=c["rowspan"],
                                                  colspan=c["colspan"]) for c in t["cells"]]) for t in pt.page_tables])


def _conf_col(c):
    if c is None:
        return (120, 120, 120)
    if c >= 0.95:
        return (0, 170, 0)
    if c >= 0.8:
        return (0, 170, 230)
    return (0, 0, 230)


def snap_ocr(st, pt):
    img, f = _thumb(pt.gray)
    n = 0
    for it in pt.page_items:
        _rect(img, it["bbox"], f, _conf_col(it.get("conf")), 2); n += 1
    for tb in pt.page_tables + pt.gdt_frames:
        for c in tb["cells"]:
            for it in c.get("lines", []):
                _rect(img, it["bbox"], f, _conf_col(it.get("conf")), 2); n += 1
    st.stats(text_lines=n, det_boxes=getattr(pt, "det_n", None), rec_crops=getattr(pt, "n_crops", None),
             lexicon_corrections=len(pt.corrections), seconds=pt.timing)
    st.image("ocr_lines", img, "识别出的文字行：绿 = 置信度≥0.95，橙 = 0.8–0.95，红 = <0.8")
    if pt.corrections:
        st.save_json("lexicon_corrections", pt.corrections)


def snap_structure(st, pt, out):
    img, f = _thumb(pt.gray)
    s = pt.dpi / 72.0
    for r in out.get("regions", []):
        if not r.get("bbox_pt"):
            continue
        b = pt.pt_to_px(r["bbox_pt"])
        _rect(img, b, f, TYPE_COLORS.get(r["type"], (90, 90, 90)), 4)
        p = [int(v * f) for v in b]
        cv2.putText(img, r["type"], (p[0] + 4, p[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    TYPE_COLORS.get(r["type"], (90, 90, 90)), 2)
    st.stats(**{k: v for k, v in out.get("stats", {}).items()})
    st.image("regions", img, "区域分类：标题栏 / 变更栏 / 明细栏 / 参数表 / 技术要求 / 登记栏")
    st.save_json("text_structured", {k: v for k, v in out.items() if k != "lines"})


def save_regions_image(pt, out, path, max_side=2400):
    """overview image of the recognised regions (for the web panel / artifacts)."""
    img, f = _thumb(pt.gray, max_side)
    for tb in pt.page_tables:
        for c in tb["cells"]:
            _rect(img, c["bbox"], f, (200, 200, 200), 1)
    for it in pt.page_items:
        _rect(img, it["bbox"], f, _conf_col(it.get("conf")), 1)
    for r in out.get("regions", []):
        if not r.get("bbox_pt"):
            continue
        b = pt.pt_to_px(r["bbox_pt"])
        col = TYPE_COLORS.get(r["type"], TYPE_COLORS.get({"tech_requirements": "technical_requirements"}.get(r["type"], ""), (90, 90, 90)))
        _rect(img, b, f, col, 3)
        p = [int(v * f) for v in b]
        cv2.putText(img, r["type"], (p[0] + 4, p[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(path, img)
    return path
