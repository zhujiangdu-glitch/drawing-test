"""Optional VLM verification hook (Qwen3-VL-30B-A3B or any open VLM behind an OpenAI-compatible API,
e.g. `vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct`). The rule-based pipeline never depends on it.

Policy: the VLM only *judges* candidate boxes produced by the geometry pipeline (keep / drop / merge
hints); it never draws final coordinates itself, because a VLM cannot place a box with point accuracy.
"""
from __future__ import annotations
import base64
import json
import re
import urllib.request
import cv2
import numpy as np

RISKY = {"main_bbox_unresolved_conflict", "conflict_other_view_geometry", "conflict_other_view_annotation",
         "conflict_frame_or_table", "conflict_stray_geometry", "own_annotation_excluded", "raster_estimate",
         "no_line_weight_contrast"}

PROMPT = """你是机械制图专家。图中是一张二维机械工程图，彩色矩形框是程序自动检测到的候选"视图"区域，每个框左上角有编号 V1、V2…。
请逐个判断：
1. is_view：该框内是否确实是一个视图（主视图/俯视图/左视图/剖视图/局部放大图/轴测图等），而不是标题栏、明细表、技术要求文字、尺寸标注、剖切符号、表面粗糙度符号等；
2. complete：该视图的全部轮廓线是否都在框内（没有被截断）；
3. contains_other_view：框内是否混入了其他视图的线条；
4. merge_with：如果该框与另一个框其实属于同一个视图，给出另一个框的编号，否则为 null。
另外，如果图中有明显的视图没有被任何框覆盖，在 missed 中用文字描述它的大致位置（如"右下角，标题栏上方"）。
只输出 JSON，格式：
{"views":[{"id":1,"is_view":true,"complete":true,"contains_other_view":false,"merge_with":null,"reason":"..."}],"missed":["..."]}"""


def _encode(img_bgr, max_side=1600):
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode()


def call_vlm(url, model, img_bgr, prompt=PROMPT, timeout=120):
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1500,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _encode(img_bgr)}},
            {"type": "text", "text": prompt}]}],
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out["choices"][0]["message"]["content"]


def parse_reply(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in VLM reply")
    return json.loads(m.group(0))


def verify_page(page, res, cfg, caller=call_vlm):
    """Annotate (and conservatively edit) res['views'] using the VLM. Returns res."""
    need = cfg.vlm_mode == "all" or any(RISKY & set(v["flags"]) for v in res["views"])
    if not need or not cfg.vlm_url:
        res["vlm"] = {"used": False}
        return res
    from .viz import draw_overlay
    import tempfile, os
    img = page.render(cfg.render_dpi)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "o.png")
        draw_overlay(img, res, p)
        ov = cv2.imread(p)
    try:
        reply = parse_reply(caller(cfg.vlm_url, cfg.vlm_model, ov))
    except Exception as e:  # network / parse problems never break the pipeline
        res["vlm"] = {"used": True, "error": str(e)}
        return res
    by_id = {int(v.get("id", -1)): v for v in reply.get("views", []) if isinstance(v, dict)}
    kept = []
    for v in res["views"]:
        j = by_id.get(v["id"])
        if j is None:
            kept.append(v); continue
        v["vlm"] = {k: j.get(k) for k in ("is_view", "complete", "contains_other_view", "merge_with", "reason")}
        if j.get("is_view") is False and v["confidence"] < 0.8:
            res.setdefault("dropped_candidates", []).append(dict(bbox=v["bbox_pt"], reason="vlm_not_a_view"))
            continue
        if j.get("complete") is False:
            v["flags"].append("vlm_incomplete")
        if j.get("contains_other_view"):
            v["flags"].append("vlm_contains_other_view")
        kept.append(v)
    # merge hints: union boxes the VLM says belong together (only if the union does not swallow a third view)
    ids = {v["id"]: v for v in kept}
    for v in list(kept):
        mw = (v.get("vlm") or {}).get("merge_with")
        try:
            mw = int(str(mw).lstrip("Vv")) if mw not in (None, "", "null") else None
        except ValueError:
            mw = None
        if mw and mw in ids and mw != v["id"] and v in kept and ids[mw] in kept:
            o = ids[mw]
            u = [min(v["bbox_pt"][0], o["bbox_pt"][0]), min(v["bbox_pt"][1], o["bbox_pt"][1]),
                 max(v["bbox_pt"][2], o["bbox_pt"][2]), max(v["bbox_pt"][3], o["bbox_pt"][3])]
            third = [w for w in kept if w is not v and w is not o and
                     not (w["bbox_pt"][2] < u[0] or w["bbox_pt"][0] > u[2] or w["bbox_pt"][3] < u[1] or w["bbox_pt"][1] > u[3])]
            if not third:
                s = res["render_dpi"] / 72.0
                v["bbox_pt"] = [round(x, 2) for x in u]
                v["bbox_px"] = [int(round(x * s)) for x in u]
                g, go = v["geometry_bbox_pt"], o["geometry_bbox_pt"]
                gu = [min(g[0], go[0]), min(g[1], go[1]), max(g[2], go[2]), max(g[3], go[3])]
                v["geometry_bbox_pt"] = [round(x, 2) for x in gu]
                v["geometry_bbox_px"] = [int(round(x * s)) for x in gu]
                v["flags"].append(f"vlm_merged_with_V{mw}")
                kept.remove(o)
    res["views"] = kept
    res["vlm"] = {"used": True, "missed": reply.get("missed", [])}
    return res
