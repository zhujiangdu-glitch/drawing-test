"""Optional step recorder: records every pipeline stage (timing, parameters, stats, overlay images).

Design
------
* The recorder is *optional*. It is passed through a ``contextvars.ContextVar`` so pipeline code
  only needs tiny hooks (``step_log.enabled()`` / ``step_log.snapshot(...)``) and nothing changes
  when no recorder is active (CLI default).
* Activate it with::

      from drawing_views import step_log
      rec = step_log.StepRecorder(job_dir)          # writes job_dir/steps/NN_<key>/...
      with step_log.use_recorder(rec):
          result = process(...)

* Every step gets a folder ``steps/<NN>_<key>[_p<page>]/`` containing ``step.json`` and the images
  saved inside the step. ``steps/steps.json`` is the timeline index (rewritten after every step so
  a UI can poll progress).

Hook inside pipeline code (exception-safe: a failing drawing never breaks the pipeline)::

    self.find_frame()
    step_log.snapshot("frame", lambda st: ..., params=...)

Extension hook for the text-recognition stage: see TEXT_STAGE_CONTRACT and pipeline.process.
"""
from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import json
import os
import threading
import time
import traceback

import numpy as np

TEXT_STAGE_CONTRACT = __doc__

STEP_INFO = {
    "ingest": ("输入与渲染", "读取文件，渲染页面图像，提取矢量线段 / 文字层或位图像素。"),
    "classify": ("矢量 / 位图判定", "根据矢量线段数量与嵌入图像覆盖率判断页面走矢量流程还是位图流程。"),
    "binarize": ("二值化与纠偏", "灰度化、二值化得到墨迹，估计并校正倾斜角。"),
    "frame": ("图框去除", "检测内图框，剔除图框线、图框外内容和分区刻度。"),
    "tables": ("标题栏与表格检测", "检测标题栏、明细栏、变更栏、参数表、涂黑块、技术要求等非绘图区域并剔除。"),
    "text": ("文字 / OCR 掩膜", "定位文字（PDF 文字层或 OCR），把文字笔画从待聚类的线条中剔除。"),
    "annotations": ("尺寸线 / 引线识别", "识别箭头、尺寸线、尺寸界线、引线，作为标注从视图几何中分离。"),
    "widths": ("粗细线分离", "按线宽把线条分为轮廓（核心）线与细线（隐藏线、中心线、剖面线）。"),
    "cluster": ("几何聚类", "按连通性把轮廓线聚成候选视图，合并相邻簇，过滤过小或类似文字的簇。"),
    "geometry_views": ("视图几何框", "把细线（中心线、剖面线等）并回所属视图，得到每个视图的几何框。"),
    "attribution": ("标注归属", "把尺寸、尺寸文字、引线、形位公差框、基准、序号、视图名称等归到所属视图。"),
    "conflicts": ("冲突检查与解决", "检查主框内是否含其他视图元素，尝试改派或舍弃标注，输出剩余冲突。"),
    "final_bboxes": ("最终视图框", "输出每个视图的主框（含自身标注）与几何框叠加图。"),
    "crops": ("单视图裁剪", "按主框裁出每个视图的原图裁剪与只保留本视图元素的干净版。"),
    "vlm_review": ("VLM 复核", "可选：视觉语言模型对框做是非判断。"),
    "text_recognition": ("文字识别", "非绘图区文字识别（技术要求、标题栏、明细栏、变更栏）。"),
}

_current: contextvars.ContextVar = contextvars.ContextVar("dv_step_recorder", default=None)
_page: contextvars.ContextVar = contextvars.ContextVar("dv_step_page", default=None)


try:
    from zoneinfo import ZoneInfo
    _TZ = ZoneInfo("Asia/Tokyo")
except Exception:  # no tz database
    _TZ = _dt.timezone(_dt.timedelta(hours=9))


def _now_iso():
    return _dt.datetime.now(_TZ).isoformat(timespec="milliseconds")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.floating):
        return round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float):
        return round(o, 4)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class Step:
    def __init__(self, rec, index, key, title, page, params):
        self.rec = rec
        self.index = index
        self.key = key
        self.page = page
        suffix = f"_p{page + 1}" if page is not None and rec.multipage else ""
        self.dir_name = f"{index:02d}_{key}{suffix}"
        self.dir = os.path.join(rec.steps_dir, self.dir_name)
        os.makedirs(self.dir, exist_ok=True)
        info = STEP_INFO.get(key, (key, ""))
        self.meta = dict(index=index, key=key, title=title or info[0], description=info[1],
                         page=None if page is None else page + 1,
                         dir=f"steps/{self.dir_name}", status="running", start=None, end=None, duration_s=None,
                         stage_seconds=None, params=jsonable(params or {}), stats={}, images=[], files=[],
                         notes=[], error=None)
        self._t0 = None

    def stats(self, **kw):
        self.meta["stats"].update(jsonable(kw))

    def param(self, **kw):
        self.meta["params"].update(jsonable(kw))

    def note(self, text):
        self.meta["notes"].append(str(text))

    def stage_seconds(self, s):
        if s is not None:
            self.meta["stage_seconds"] = round(float(s), 3)

    def image(self, name, img, caption="", max_side=2600):
        """Save a BGR (cv2 convention) or grayscale ndarray as PNG in the step folder."""
        try:
            import cv2
            if img is None:
                return None
            arr = np.asarray(img)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            h, w = arr.shape[:2]
            if max_side and max(h, w) > max_side:
                f = max_side / max(h, w)
                arr = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
            fn = name if name.endswith((".png", ".jpg")) else f"{name}.png"
            cv2.imwrite(os.path.join(self.dir, fn), arr)
            self.meta["images"].append(dict(file=fn, path=f"{self.meta['dir']}/{fn}", caption=caption,
                                            size=[int(arr.shape[1]), int(arr.shape[0])]))
            return fn
        except Exception as e:
            self.meta["notes"].append(f"image {name} failed: {e}")
            return None

    def image_rgb(self, name, img_rgb, caption="", max_side=2600):
        arr = np.asarray(img_rgb)
        return self.image(name, arr[:, :, ::-1] if arr.ndim == 3 else arr, caption, max_side)

    def copy_file(self, src, caption="", name=None):
        try:
            import shutil
            fn = name or os.path.basename(src)
            shutil.copyfile(src, os.path.join(self.dir, fn))
            if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                self.meta["images"].append(dict(file=fn, path=f"{self.meta['dir']}/{fn}", caption=caption))
            else:
                self.meta["files"].append(fn)
            return fn
        except Exception as e:
            self.meta["notes"].append(f"copy {src} failed: {e}")
            return None

    def save_json(self, name, obj):
        try:
            fn = name if name.endswith(".json") else name + ".json"
            write_json(os.path.join(self.dir, fn), obj)
            self.meta["files"].append(fn)
        except Exception as e:
            self.meta["notes"].append(f"json {name} failed: {e}")


class _NullStep:
    def stats(self, **kw): pass
    def param(self, **kw): pass
    def note(self, text): pass
    def stage_seconds(self, s): pass
    def image(self, *a, **k): return None
    def image_rgb(self, *a, **k): return None
    def copy_file(self, *a, **k): return None
    def save_json(self, *a, **k): pass


class StepRecorder:
    def __init__(self, job_dir, multipage=False, on_update=None):
        self.job_dir = job_dir
        self.steps_dir = os.path.join(job_dir, "steps")
        os.makedirs(self.steps_dir, exist_ok=True)
        self.multipage = multipage
        self.on_update = on_update
        self.steps: list = []
        self._lock = threading.Lock()
        self._write_index()

    def _write_index(self):
        write_json(os.path.join(self.steps_dir, "steps.json"),
                   dict(n_steps=len(self.steps), steps=[s.meta for s in self.steps]))
        if self.on_update:
            try:
                self.on_update(self)
            except Exception:
                pass

    @contextlib.contextmanager
    def step(self, key, title=None, params=None, page=None):
        with self._lock:
            st = Step(self, len(self.steps) + 1, key, title, page, params)
            self.steps.append(st)
        st.meta["start"] = _now_iso()
        st._t0 = time.perf_counter()
        self._write_index()
        try:
            yield st
        except Exception as e:
            st.meta["status"] = "failed"
            st.meta["error"] = f"{type(e).__name__}: {e}"
            raise
        else:
            if st.meta["status"] == "running":
                st.meta["status"] = "done"
        finally:
            st.meta["end"] = _now_iso()
            st.meta["duration_s"] = round(time.perf_counter() - st._t0, 3)
            try:
                write_json(os.path.join(st.dir, "step.json"), st.meta)
            except Exception:
                traceback.print_exc()
            self._write_index()

    def summary(self):
        return [dict(index=s.meta["index"], key=s.key, title=s.meta["title"], page=s.meta["page"], dir=s.meta["dir"],
                     status=s.meta["status"], duration_s=s.meta["duration_s"],
                     stage_seconds=s.meta["stage_seconds"]) for s in self.steps]


def current():
    return _current.get()


def enabled() -> bool:
    return _current.get() is not None


def set_page(page_index):
    _page.set(page_index)


def current_page():
    return _page.get()


@contextlib.contextmanager
def use_recorder(rec):
    tok = _current.set(rec)
    tokp = _page.set(None)
    try:
        yield rec
    finally:
        _current.reset(tok)
        _page.reset(tokp)


@contextlib.contextmanager
def step(key, title=None, params=None, page="auto"):
    rec = _current.get()
    if rec is None:
        yield _NullStep()
        return
    if page == "auto":
        page = _page.get()
    with rec.step(key, title=title, params=params, page=page) as st:
        yield st


def snapshot(key, fn, title=None, params=None, page="auto", stage_seconds=None):
    """Record a step from the state a stage left behind. ``fn(st)`` draws images / fills stats.
    Exceptions inside fn are swallowed (recorded as notes) so logging never changes results."""
    rec = _current.get()
    if rec is None:
        return
    with step(key, title=title, params=params, page=page) as st:
        st.stage_seconds(stage_seconds)
        try:
            fn(st)
        except Exception as e:
            st.note(f"snapshot failed: {type(e).__name__}: {e}")
            st.meta["snapshot_traceback"] = traceback.format_exc()[-2000:]


class StageTimer:
    """t = StageTimer(); ...stage...; t.lap() -> seconds since the previous lap."""
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self):
        n = time.perf_counter()
        d = n - self.t
        self.t = n
        return round(d, 3)
