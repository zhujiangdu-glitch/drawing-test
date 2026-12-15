#!/usr/bin/env python3
"""CLI: python extract_views.py <input.pdf> --out result.json --viz overlay_dir/"""
import argparse
import json
import sys
from drawing_views.config import Config
from drawing_views.pipeline import process


def main(argv=None):
    ap = argparse.ArgumentParser(description="提取二维机械工程图中每个视图的 BBox")
    ap.add_argument("input", help="输入 PDF / JPG / PNG / TIFF")
    ap.add_argument("--out", default=None, help="输出 JSON 路径（默认打印到 stdout）")
    ap.add_argument("--viz", default=None, help="可视化叠加图输出目录")
    ap.add_argument("--pages", default=None, help="页码，如 1,3-5（从 1 开始）")
    ap.add_argument("--dpi", type=int, default=150, help="像素坐标/可视化所用渲染 DPI")
    ap.add_argument("--raster-dpi", type=int, default=200, help="扫描页分析 DPI")
    ap.add_argument("--force", choices=["vector", "raster"], default=None, help="强制使用某条流水线")
    ap.add_argument("--no-ocr", action="store_true", help="扫描页不使用 OCR 文字检测")
    ap.add_argument("--vlm-url", default="", help="OpenAI 兼容的 VLM 服务地址，如 http://localhost:8000/v1")
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    ap.add_argument("--vlm-mode", choices=["off", "ambiguous", "all"], default="off")
    ap.add_argument("--debug", action="store_true", help="额外输出分类调试图")
    ap.add_argument("--crops", default=None, help="每个视图单独裁剪图的输出目录（原图裁剪 + 干净版 + 每页一张汇总图）")
    ap.add_argument("--crops-dpi", type=int, default=250, help="裁剪图渲染 DPI")
    ap.add_argument("--crops-margin", type=float, default=6.0, help="裁剪图四周白边（PDF 点）")
    ap.add_argument("--text", action="store_true",
                    help="同时识别文字：标题栏/明细栏/变更栏/参数表/技术要求/视图标注，结果写入 JSON 的 text_recognition")
    ap.add_argument("--text-no-lexicon", action="store_true", help="文字识别不使用领域词典纠错")
    ap.add_argument("--text-fast", action="store_true", help="文字识别只用单个 OCR 模型（更快，准确率略低）")
    a = ap.parse_args(argv)
    pages = None
    if a.pages:
        pages = set()
        for part in a.pages.split(","):
            if "-" in part:
                x, y = part.split("-"); pages.update(range(int(x) - 1, int(y)))
            else:
                pages.add(int(part) - 1)
    cfg = Config(render_dpi=a.dpi, raster_dpi=a.raster_dpi, use_ocr=not a.no_ocr, vlm_url=a.vlm_url,
                 vlm_model=a.vlm_model, vlm_mode=a.vlm_mode if a.vlm_url else "off", debug=a.debug)
    text_stage = False
    if a.text:
        from drawing_views.text import run_text_stage, TextConfig
        tc = TextConfig()
        tc.lexicon = not a.text_no_lexicon
        if a.text_fast:
            tc.ensemble = [("PP-OCRv5", "mobile", "gray")]
            tc.escalate = None

        def text_stage(ctx, _tc=tc):
            ctx.options = dict(ctx.options or {}, text_cfg=_tc)
            return run_text_stage(ctx)
    res = process(a.input, cfg, pages=pages, viz_dir=a.viz, force_kind=a.force, crops_dir=a.crops,
                  crops_dpi=a.crops_dpi, crops_margin=a.crops_margin, text_stage=text_stage)
    s = json.dumps(res, ensure_ascii=False, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(s)
    else:
        print(s)
    for p in res["pages"]:
        print(f"page {p['page'] + 1}: method={p['method']} views={len(p['views'])} "
              f"({p['seconds']}s)", file=sys.stderr)
        for v in p["views"]:
            print(f"   V{v['id']} {v['bbox_pt']} label={v['label']!r} flags={v['flags']}", file=sys.stderr)
    for tp in (res.get("text_recognition") or {}).get("pages", []):
        if tp.get("error"):
            print(f"text p{tp.get('page', 0) + 1}: ERROR {tp['error']}", file=sys.stderr)
            continue
        tb = (tp.get("title_block") or {}).get("fields", {})
        trq = tp.get("technical_requirements") or {}
        print(f"text p{tp['page'] + 1}: {tp['method']} lines={tp['stats']['n_lines']} tables={tp['stats']['n_tables']} "
              f"技术要求={len(trq.get('items', []))}条 低置信度行={tp['stats']['low_confidence_lines']} ({tp['seconds']}s)",
              file=sys.stderr)
        for k, v in tb.items():
            print(f"   标题栏 {k}: {v.get('value')!r}", file=sys.stderr)


if __name__ == "__main__":
    main()
