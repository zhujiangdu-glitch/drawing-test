"""Public API of the text-recognition module."""
from __future__ import annotations
import time
from .config import TextConfig


def recognize_text(page, layout=None, views=None, recorder=None, cfg: TextConfig = None, artifact_path=None):
    """Recognise all text on one page.

    page     : drawing_views.ingest PageInput
    layout   : the page's view-splitting result (one entry of result["pages"]; frame/table/view boxes).
               May be None (then the whole page is treated as one area without views).
    views    : optional explicit list of view dicts (default: layout["views"])
    recorder : optional step recorder (drawing_views.step_log.StepRecorder or anything with .step());
               if None the active step_log recorder (context var) is used when there is one.
    returns  : dict (JSON serialisable) - see README "文字识别" section.
    """
    from .recognize import recognize_page
    lay = dict(layout or {})
    if views is not None:
        lay["views"] = views
    return recognize_page(page, lay, cfg or TextConfig(), recorder, artifact_path=artifact_path)


def run_text_stage(ctx):
    """drawing_views.pipeline text-stage hook: ctx has input_path, result, pages, cfg, recorder, out_dir, options."""
    from drawing_views import step_log
    opts = getattr(ctx, "options", {}) or {}
    tcfg = opts.get("text_cfg") or TextConfig()
    t0 = time.time()
    pages_out = []
    artifacts = []
    res_pages = {p["page"]: p for p in ctx.result.get("pages", [])}
    for page in ctx.pages:
        step_log.set_page(page.index)
        pr = res_pages.get(page.index, {})
        art = None
        out_dir = getattr(ctx, "out_dir", None)
        if out_dir:
            import os
            os.makedirs(out_dir, exist_ok=True)
            art = os.path.join(out_dir, f"p{page.index + 1}_text_regions.png")
        try:
            r = recognize_text(page, pr, recorder=ctx.recorder, cfg=tcfg, artifact_path=art)
            if r.get("artifact") and getattr(ctx, "job_dir", None):
                import os
                rel = os.path.relpath(r["artifact"], ctx.job_dir)
                r["artifact"] = rel
                artifacts.append(rel)
            pages_out.append(r)
        except Exception as e:
            import traceback
            pages_out.append(dict(page=page.index, error=f"{type(e).__name__}: {e}",
                                  traceback=traceback.format_exc()[-3000:]))
    step_log.set_page(None)
    return dict(version=1, seconds=round(time.time() - t0, 2), artifacts=artifacts, pages=pages_out)


def add_text_to_result(path, result, cfg: TextConfig = None, force_kind=None):
    """CLI helper: re-ingest `path` and add result["text_recognition"]."""
    from drawing_views import ingest
    pages_idx = {p["page"] for p in result.get("pages", [])}
    pages = [p for p in ingest.load(path, pages=pages_idx or None, force_kind=force_kind)]

    class Ctx:
        pass
    c = Ctx()
    c.input_path, c.result, c.pages, c.recorder, c.options = path, result, pages, None, dict(text_cfg=cfg)
    result["text_recognition"] = run_text_stage(c)
    return result
