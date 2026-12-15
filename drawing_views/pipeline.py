"""Top level: file -> per page view boxes.

Optional step recording: pass ``recorder=step_log.StepRecorder(job_dir)`` (or wrap the call in
``step_log.use_recorder(rec)``). Without a recorder nothing changes.

Text recognition hook: see ``register_text_stage`` and ``drawing_views.step_log.TEXT_STAGE_CONTRACT``.
"""
from __future__ import annotations
import importlib
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional
from .config import Config
from . import ingest
from . import step_log
from .viz import draw_overlay, draw_labels


# ------------------------------------------------------------------ text-recognition extension hook
@dataclass
class TextStageContext:
    input_path: str
    result: dict
    pages: List[Any]
    cfg: Config
    job_dir: Optional[str] = None
    recorder: Optional[Any] = None
    out_dir: Optional[str] = None
    options: dict = field(default_factory=dict)


_TEXT_STAGE: Optional[Callable] = None


def register_text_stage(fn: Optional[Callable]):
    """Register a text-recognition stage callable(ctx) -> dict. Overrides auto-discovery."""
    global _TEXT_STAGE
    _TEXT_STAGE = fn


def find_text_stage() -> Optional[Callable]:
    """Registered callable, else `drawing_views.text.run_text_stage` if that module exists."""
    if _TEXT_STAGE is not None:
        return _TEXT_STAGE
    try:
        mod = importlib.import_module("drawing_views.text")
    except ImportError:
        return None
    fn = getattr(mod, "run_text_stage", None)
    if fn is None:
        try:
            fn = getattr(importlib.import_module("drawing_views.text.stage"), "run_text_stage", None)
        except ImportError:
            fn = None
    return fn


def _final_stats(res):
    vs = res["views"]
    return dict(method=res["method"], views=len(vs),
                views_with_conflicts=sum(1 for v in vs if v.get("conflicts")),
                views_clean=sum(1 for v in vs if not v.get("conflicts")),
                dropped_candidates=len(res.get("dropped_candidates", [])),
                labels=[v.get("label", "") for v in vs])


def process(path, cfg: Config = None, pages=None, viz_dir=None, force_kind=None, crops_dir=None,
            crops_dpi=250, crops_margin=6.0, recorder=None, job_dir=None, text_stage=None):
    cfg = cfg or Config()
    if recorder is None:
        return _process(path, cfg, pages, viz_dir, force_kind, crops_dir, crops_dpi, crops_margin,
                        job_dir, text_stage)
    with step_log.use_recorder(recorder):
        return _process(path, cfg, pages, viz_dir, force_kind, crops_dir, crops_dpi, crops_margin,
                        job_dir or recorder.job_dir, text_stage)


def _process(path, cfg, pages, viz_dir, force_kind, crops_dir, crops_dpi, crops_margin, job_dir, text_stage):
    t0 = time.time()
    results = []
    loaded = []
    log = step_log.enabled()
    tm = step_log.StageTimer()
    page_iter = iter(ingest.load(path, pages=pages, force_kind=force_kind))
    first = True
    while True:
        try:
            page = next(page_iter)
        except StopIteration:
            break
        loaded.append(page)
        step_log.set_page(page.index)
        if log:
            step_log.snapshot("ingest", lambda st, p=page: _snap_ingest(st, path, p), stage_seconds=tm.lap(),
                              params=dict(input=os.path.basename(path)))
            step_log.snapshot("classify", lambda st, p=page: _snap_classify(st, p, force_kind, cfg),
                              stage_seconds=tm.lap(), params=dict(force_kind=force_kind))
        first = False
        tp = time.time()
        vp = None
        if page.kind == "vector":
            from .vector_pipeline import VectorPage
            vp = VectorPage(page, cfg)
            res = vp.run()
        elif page.meta.get("image_dpi") or cfg.extra.get("raster_engine") == "v2":
            from .raster_v2 import run_raster_v2
            res = run_raster_v2(page, cfg)
        else:
            from .raster_pipeline import run_raster
            res = run_raster(page, cfg)
        own = res.pop("_own", None)
        if cfg.vlm_mode != "off":
            from .vlm import verify_page
            res = verify_page(page, res, cfg)
        res["seconds"] = round(time.time() - tp, 2)
        dbg_img = res.pop("_debug_img", None)
        if viz_dir:
            os.makedirs(viz_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(path))[0]
            img = page.render(cfg.render_dpi)
            p = os.path.join(viz_dir, f"{stem}_p{page.index + 1}.png")
            draw_overlay(img, res, p)
            res["overlay"] = p
            if cfg.debug and vp is not None:
                draw_labels(vp, os.path.join(viz_dir, f"{stem}_p{page.index + 1}_labels.png"))
            if cfg.debug and dbg_img is not None:
                import cv2
                cv2.imwrite(os.path.join(viz_dir, f"{stem}_p{page.index + 1}_labels.png"), dbg_img)
        if log:
            step_log.snapshot("final_bboxes", lambda st, p=page, r=res: _snap_final(st, p, r, cfg),
                              params=dict(render_dpi=cfg.render_dpi))
        if crops_dir:
            from .crops import CropWriter, contact_sheet
            tc = step_log.StageTimer()
            cw = CropWriter(crops_dir, dpi=crops_dpi, margin_pt=crops_margin)
            info, notes = cw.write_page(path, page, res, vp if page.kind == "vector" else None, own=own)
            stem = os.path.splitext(os.path.basename(path))[0]
            sheet = os.path.join(crops_dir, f"{stem}_p{page.index + 1}_contact_sheet.png")
            contact_sheet(info, sheet, title=f"{stem}  第 {page.index + 1} 页：各视图单独裁剪")
            res["crops"] = dict(contact_sheet=sheet, notes=notes,
                                views=[dict(id=r["id"], label=r["label"], plain=r["plain"], clean=r["clean"]) for r in info])
            if log:
                step_log.snapshot("crops", lambda st, r=res, i=info, sh=sheet, n=notes: _snap_crops(st, r, i, sh, n),
                                  stage_seconds=tc.lap(), params=dict(crops_dpi=crops_dpi, margin_pt=crops_margin))
        results.append(res)
    step_log.set_page(None)
    out = dict(input=os.path.abspath(path), n_pages=len(results), seconds=round(time.time() - t0, 2),
               coordinate_system="PDF points, origin top-left, y down (PyMuPDF page space); "
                                 "px = pt * render_dpi / 72",
               pages=results)
    if text_stage is not False:
        _run_text_stage(path, out, loaded, cfg, job_dir, text_stage)
    return out


def _run_text_stage(path, out, loaded, cfg, job_dir, text_stage):
    fn = text_stage if callable(text_stage) else find_text_stage()
    if fn is None:
        return
    out_dir = None
    if job_dir:
        out_dir = os.path.join(job_dir, "text")
        os.makedirs(out_dir, exist_ok=True)
    ctx = TextStageContext(input_path=os.path.abspath(path), result=out, pages=loaded, cfg=cfg, job_dir=job_dir,
                           recorder=step_log.current(), out_dir=out_dir)
    try:
        tr = fn(ctx)
        if tr is not None:
            out["text_recognition"] = tr
            if out_dir:
                step_log.write_json(os.path.join(out_dir, "text_result.json"), tr)
    except Exception as e:
        out["text_recognition"] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])


# ------------------------------------------------------------------ snapshots
def _snap_ingest(st, path, page):
    img = page.render(110)
    st.image_rgb("page", img, f"第 {page.index + 1} 页渲染图（110 dpi）")
    st.stats(file=os.path.basename(path), file_bytes=os.path.getsize(path), page=page.index + 1,
             page_size_pt=[round(page.width, 1), round(page.height, 1)],
             rendered_px=[int(img.shape[1]), int(img.shape[0])])
    if page.vector is not None:
        st.stats(vector_segments=int(len(page.vector.segs)), vector_paths=len(page.vector.paths))
    st.stats(text_spans=len(page.texts), embedded_images=len(page.images))
    if page.meta:
        st.stats(**{k: v for k, v in page.meta.items() if isinstance(v, (int, float, str, list))})


def _snap_classify(st, page, force_kind, cfg):
    engine = "vector" if page.kind == "vector" else (
        "raster_v2" if (page.meta.get("image_dpi") or cfg.extra.get("raster_engine") == "v2") else "raster_pipeline")
    n_seg = int(len(page.vector.segs)) if page.vector is not None else 0
    area = page.width * page.height
    cov = sum(max(0, i.bbox[2] - i.bbox[0]) * max(0, i.bbox[3] - i.bbox[1]) for i in page.images) / max(area, 1)
    st.stats(kind=page.kind, engine=engine, forced=force_kind is not None, vector_segments=n_seg,
             embedded_image_coverage=round(float(cov), 3), text_layer_spans=len(page.texts))
    names = {"vector": "矢量流程（CAD 导出 PDF）", "raster_v2": "位图流程 raster_v2（图片输入）",
             "raster_pipeline": "扫描件流程 raster_pipeline"}
    st.note("判定结果：" + names[engine])
    img = page.render(80)
    st.image_rgb("page", img, names[engine])


def _snap_final(st, page, res, cfg):
    st.stats(**_final_stats(res))
    st.save_json("views", [dict(id=v["id"], label=v["label"], bbox_pt=v["bbox_pt"],
                                geometry_bbox_pt=v["geometry_bbox_pt"], confidence=v["confidence"],
                                flags=v["flags"], n_conflicts=len(v.get("conflicts", [])))
                           for v in res["views"]])
    cap = "最终叠加图：实线 = 主框（含自身标注），虚线 = 几何框，红色小框 = 冲突元素"
    if res.get("overlay") and os.path.exists(res["overlay"]):
        st.copy_file(res["overlay"], cap, "overlay.png")
    else:
        img = page.render(cfg.render_dpi)
        draw_overlay(img, res, os.path.join(st.dir, "overlay.png"))
        st.meta["images"].append(dict(file="overlay.png", path=f"{st.meta['dir']}/overlay.png", caption=cap))


def _snap_crops(st, res, info, sheet, notes):
    st.stats(crops=len(info), clean_crops=sum(1 for r in info if r.get("clean")), notes=notes)
    if sheet and os.path.exists(sheet):
        st.copy_file(sheet, "各视图裁剪汇总（左：原图裁剪，右：干净版）", "contact_sheet.png")
    for r in info:
        if r.get("plain"):
            st.copy_file(r["plain"], f"V{r['id']} {r.get('label') or ''} 原图裁剪")
        if r.get("clean"):
            st.copy_file(r["clean"], f"V{r['id']} {r.get('label') or ''} 干净版")
