"""图纸视图拆分 Web 服务。

启动：
    cd /workspace/drawing-views
    .venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8000

环境变量：
    DV_JOBS_DIR   任务目录（默认 <项目>/jobs）
    DV_WORKERS    同时解析的任务数（默认 1）
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("DV_OCR_CACHE", os.path.join(ROOT, ".ocr_cache"))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from drawing_views.config import Config
from drawing_views import step_log
from drawing_views.pipeline import process, find_text_stage

JOBS_DIR = os.environ.get("DV_JOBS_DIR", os.path.join(ROOT, "jobs"))
os.makedirs(JOBS_DIR, exist_ok=True)
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ALLOWED = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_BYTES = 200 * 1024 * 1024

app = FastAPI(title="机械工程图视图拆分")
_pool = ThreadPoolExecutor(max_workers=int(os.environ.get("DV_WORKERS", "1")))
_lock = threading.Lock()
_jobs: dict = {}


try:
    from zoneinfo import ZoneInfo
    _TZ = ZoneInfo("Asia/Tokyo")
except Exception:
    _TZ = dt.timezone(dt.timedelta(hours=9))


def _now():
    return dt.datetime.now(_TZ).isoformat(timespec="seconds")


def _job_dir(jid):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", jid):
        raise HTTPException(400, "非法任务编号")
    d = os.path.join(JOBS_DIR, jid)
    if not os.path.isdir(d):
        raise HTTPException(404, "任务不存在")
    return d


def _write_job(jid):
    j = _jobs[jid]
    step_log.write_json(os.path.join(j["dir"], "job.json"), {k: v for k, v in j.items() if k != "dir"})


def _load_jobs():
    for name in sorted(os.listdir(JOBS_DIR)):
        p = os.path.join(JOBS_DIR, name, "job.json")
        if os.path.isfile(p):
            try:
                j = json.load(open(p, encoding="utf-8"))
                j["dir"] = os.path.join(JOBS_DIR, name)
                if j.get("status") in ("queued", "running"):
                    j["status"] = "failed"
                    j["error"] = "服务重启，任务中断"
                    step_log.write_json(p, {k: v for k, v in j.items() if k != "dir"})
                _jobs[name] = j
            except Exception:
                pass


_load_jobs()


def _rel(job_dir, p):
    if not p:
        return None
    try:
        return os.path.relpath(p, job_dir)
    except Exception:
        return p


def _run_job(jid, options):
    j = _jobs[jid]
    jd = j["dir"]
    src = os.path.join(jd, j["input_file"])
    t0 = time.time()
    with _lock:
        j.update(status="running", started_at=_now(), message="正在解析")
        _write_job(jid)
    try:
        n_pages = 1
        if src.lower().endswith(".pdf"):
            import pymupdf
            n_pages = len(pymupdf.open(src))

        def on_update(rec):
            with _lock:
                j["steps"] = rec.summary()
                j["n_steps"] = len(rec.steps)
                if rec.steps:
                    last = rec.steps[-1].meta
                    j["current_step"] = dict(index=last["index"], key=last["key"], title=last["title"], page=last["page"])
                _write_job(jid)

        rec = step_log.StepRecorder(jd, multipage=n_pages > 1, on_update=on_update)
        cfg = Config(render_dpi=int(options.get("dpi", 150)))
        res = process(src, cfg, viz_dir=os.path.join(jd, "viz"), crops_dir=os.path.join(jd, "crops"),
                      recorder=rec, job_dir=jd, text_stage=None if options.get("text", True) else False)
        # store artifact paths relative to the job dir so the UI can fetch them via /api/jobs/<id>/files/...
        for p in res["pages"]:
            if p.get("overlay"):
                p["overlay"] = _rel(jd, p["overlay"])
            c = p.get("crops")
            if c:
                c["contact_sheet"] = _rel(jd, c.get("contact_sheet"))
                for v in c.get("views", []):
                    v["plain"] = _rel(jd, v.get("plain"))
                    v["clean"] = _rel(jd, v.get("clean"))
        res["input"] = j["filename"]
        step_log.write_json(os.path.join(jd, "result.json"), res)
        with _lock:
            j.update(status="done", finished_at=_now(), seconds=round(time.time() - t0, 2), message="完成",
                     steps=rec.summary(), n_steps=len(rec.steps),
                     summary=[dict(page=p["page"] + 1, method=p["method"], views=len(p["views"]),
                                   conflicts=sum(1 for v in p["views"] if v.get("conflicts"))) for p in res["pages"]],
                     has_text_recognition="text_recognition" in res)
            _write_job(jid)
    except Exception as e:
        traceback.print_exc()
        with _lock:
            j.update(status="failed", finished_at=_now(), seconds=round(time.time() - t0, 2),
                     error=f"{type(e).__name__}: {e}", message="失败")
            _write_job(jid)


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/health")
def health():
    return dict(ok=True, jobs_dir=JOBS_DIR, text_stage_available=find_text_stage() is not None)


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), dpi: int = 150, text: bool = True):
    name = os.path.basename(file.filename or "upload")
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"不支持的文件类型 {ext}，仅支持 PDF / JPG / PNG")
    data = await file.read()
    if not data:
        raise HTTPException(400, "文件为空")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "文件过大")
    jid = dt.datetime.now(_TZ).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    jd = os.path.join(JOBS_DIR, jid)
    os.makedirs(os.path.join(jd, "input"), exist_ok=True)
    safe = re.sub(r"[^w.-一-鿿]+", "_", name) or ("input" + ext)
    if not safe.lower().endswith(ext):
        safe += ext
    rel_in = os.path.join("input", safe)
    with open(os.path.join(jd, rel_in), "wb") as f:
        f.write(data)
    j = dict(job_id=jid, filename=name, input_file=rel_in, size_bytes=len(data), status="queued",
             created_at=_now(), message="排队中", steps=[], n_steps=0, options=dict(dpi=dpi, text=text), dir=jd)
    with _lock:
        _jobs[jid] = j
        _write_job(jid)
    _pool.submit(_run_job, jid, dict(dpi=dpi, text=text))
    return dict(job_id=jid, status="queued")


@app.get("/api/jobs")
def list_jobs():
    out = []
    for jid, j in _jobs.items():
        out.append({k: j.get(k) for k in ("job_id", "filename", "status", "created_at", "finished_at", "seconds",
                                          "summary", "n_steps", "error", "size_bytes")})
    out.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return out


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    _job_dir(jid)
    j = _jobs.get(jid)
    if j is None:
        j = json.load(open(os.path.join(JOBS_DIR, jid, "job.json"), encoding="utf-8"))
    d = {k: v for k, v in j.items() if k != "dir"}
    sp = os.path.join(JOBS_DIR, jid, "steps", "steps.json")
    if os.path.isfile(sp):
        try:
            d["steps_detail"] = json.load(open(sp, encoding="utf-8"))["steps"]
        except Exception:
            d["steps_detail"] = []
    return d


@app.get("/api/jobs/{jid}/steps")
def job_steps(jid: str):
    d = _job_dir(jid)
    sp = os.path.join(d, "steps", "steps.json")
    if not os.path.isfile(sp):
        return dict(n_steps=0, steps=[])
    return json.load(open(sp, encoding="utf-8"))


@app.get("/api/jobs/{jid}/result")
def job_result(jid: str):
    d = _job_dir(jid)
    p = os.path.join(d, "result.json")
    if not os.path.isfile(p):
        raise HTTPException(404, "结果尚未生成")
    return FileResponse(p, media_type="application/json", filename=f"{jid}_result.json"
                        if False else None)


@app.get("/api/jobs/{jid}/download")
def job_download(jid: str):
    d = _job_dir(jid)
    p = os.path.join(d, "result.json")
    if not os.path.isfile(p):
        raise HTTPException(404, "结果尚未生成")
    return FileResponse(p, media_type="application/json", filename=f"{jid}_result.json")


@app.get("/api/jobs/{jid}/files/{path:path}")
def job_file(jid: str, path: str):
    d = _job_dir(jid)
    full = os.path.normpath(os.path.join(d, path))
    if not full.startswith(os.path.abspath(d) + os.sep) and not full.startswith(d + os.sep):
        raise HTTPException(403, "禁止访问")
    if not os.path.isfile(full):
        raise HTTPException(404, "文件不存在")
    return FileResponse(full)


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    # only used by the UI's history list when the user confirms
    d = _job_dir(jid)
    if _jobs.get(jid, {}).get("status") in ("queued", "running"):
        raise HTTPException(409, "任务正在运行")
    shutil.rmtree(d)
    _jobs.pop(jid, None)
    return dict(ok=True)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
