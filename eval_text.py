#!/usr/bin/env python3
"""文字识别评测。

  python eval_text.py gear   [--dpis 300,200,150,100,62] [--no-lexicon] [--single-model]
  python eval_text.py vector samples/l-bracket-drawing.pdf ... [--dpis 150,200,300]

gear  : samples/real/gear_shaft.jpg 对照人工转录真值 text_gt/gear_shaft.json；低 dpi 是从 300 dpi 原图降采样 + JPEG 压缩模拟的扫描件。
vector: 矢量 PDF 的文字层作为真值，把页面渲染成位图（模拟扫描件）后走 OCR，逐区域算字符准确率。
结果写到 text_eval_runs/。
"""
import argparse
import json
import os
import sys
import time

import cv2

from drawing_views import ingest
from drawing_views.config import Config
from drawing_views.pipeline import process
from drawing_views.text import recognize_text, TextConfig
from drawing_views.text import evaluate as E

OUT = "text_eval_runs"


def tcfg(a):
    c = TextConfig()
    if a.no_lexicon:
        c.lexicon = False
    if a.single_model:
        c.ensemble = [("PP-OCRv5", "mobile", "gray")]
        c.escalate = None
    if a.no_escalate:
        c.escalate = None
    return c


def layout_for(path, cache):
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    res = process(path, Config(), text_stage=False)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(res, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return res


def fmt(r):
    return "-" if r is None else f"{100 * r:.2f}%"


def run_gear(a):
    gt = json.load(open("text_gt/gear_shaft.json", encoding="utf-8"))
    lay = layout_for(gt["image"], os.path.join(OUT, "layout_gear_shaft.json"))["pages"][0]
    page0 = ingest.load(gt["image"])[0]
    src_dpi = page0.meta["image_dpi"]
    rgb = page0.render(src_dpi)
    rows = []
    for d in [float(x) for x in a.dpis.split(",")]:
        img = rgb if abs(d - src_dpi) < 1 else E.degrade(rgb, src_dpi, d, jpeg=85)
        page = E.raster_page_from(img, d, source=gt["image"], width_pt=page0.width, height_pt=page0.height)
        t = time.time()
        out = recognize_text(page, lay, cfg=tcfg(a))
        sec = time.time() - t
        res, errs = E.eval_against_gt(out, gt)
        tag = f"gear_{int(d)}dpi{a.tag}"
        json.dump(dict(dpi=d, px=list(img.shape[1::-1]), seconds=sec, result=res, errors=errs, output=out),
                  open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        rows.append((d, img.shape[1], sec, res))
        print(f"== {int(d)} dpi ({img.shape[1]}x{img.shape[0]} px) {sec:.1f}s", file=sys.stderr)
        for k, v in res.items():
            print(f"   {k:10s} 字符准确率 {fmt(v['char_acc'])}  整字段正确 {v['n_exact']}/{v['n_fields']}", file=sys.stderr)
        for e in errs[:40]:
            print(f"      x {e['tag']}: GT={e['gt']!r} OCR={e['pred']!r}", file=sys.stderr)
    return rows


def run_vector(a):
    allrows = []
    for pdf in a.pdfs:
        stem = os.path.splitext(os.path.basename(pdf))[0]
        lay = layout_for(pdf, os.path.join(OUT, f"layout_{stem}.json"))
        pages = ingest.load(pdf)
        lp = {p["page"]: p for p in lay["pages"]}
        for page in pages:
            if page.kind != "vector" or not page.texts:
                continue
            if a.max_pages and page.index >= a.max_pages:
                break
            gcfg = TextConfig(); gcfg.vector_ocr_fallback = False
            gt_out = recognize_text(page, lp.get(page.index, {}), cfg=gcfg)
            gt_lines = [l for l in gt_out["lines"] if l["source"] == "pdf_text" and l["text"].strip()]
            for d in [float(x) for x in a.dpis.split(",")]:
                img = E.degrade(page.render(d), d, d, jpeg=90)
                rp = E.raster_page_from(img, d, index=page.index, source=pdf, width_pt=page.width, height_pt=page.height)
                t = time.time()
                pr = recognize_text(rp, lp.get(page.index, {}), cfg=tcfg(a))
                by, spur = E.match_lines(gt_lines, pr["lines"])
                tot = E.Acc()
                for v in by.values():
                    tot.merge(v)
                res = {k: v.res() for k, v in by.items()}
                res["合计"] = tot.res()
                res["spurious_chars"] = spur
                tag = f"vec_{stem}_p{page.index + 1}_{int(d)}dpi{a.tag}"
                json.dump(dict(pdf=pdf, page=page.index, dpi=d, result=res,
                               errors={k: v.errs[:60] for k, v in by.items()}, gt=gt_out, pred=pr),
                          open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                allrows.append((stem, page.index, d, res))
                print(f"== {stem} p{page.index + 1} {int(d)}dpi {time.time() - t:.1f}s  " +
                      "  ".join(f"{k}:{fmt(v['char_acc'])}({v['chars']})" for k, v in res.items() if isinstance(v, dict)) +
                      f"  spurious:{spur}", file=sys.stderr)
    return allrows


def run_shx(a):
    """outlined-text PDF (no text layer, like exploded SHX fonts) read directly as a vector page;
    ground truth = text layer of the same drawing exported normally (--gt-pdf)."""
    outl, gtpdf = a.pdfs
    stem = os.path.splitext(os.path.basename(outl))[0]
    lay = layout_for(gtpdf, os.path.join(OUT, f"layout_{os.path.splitext(os.path.basename(gtpdf))[0]}.json"))
    lp = {p["page"]: p for p in lay["pages"]}
    gpages = ingest.load(gtpdf)
    for page, gpage in zip(ingest.load(outl), gpages):
        if a.max_pages and page.index >= a.max_pages:
            break
        gcfg = TextConfig(); gcfg.vector_ocr_fallback = False
        gt_out = recognize_text(gpage, lp.get(page.index, {}), cfg=gcfg)
        gt_lines = [l for l in gt_out["lines"] if l["source"] == "pdf_text" and l["text"].strip()]
        t = time.time()
        pr = recognize_text(page, lp.get(page.index, {}), cfg=tcfg(a))
        by, spur = E.match_lines(gt_lines, pr["lines"])
        tot = E.Acc()
        for v in by.values():
            tot.merge(v)
        res = {k: v.res() for k, v in by.items()}
        res["合计"] = tot.res()
        res["spurious_chars"] = spur
        tag = f"shx_{stem}_p{page.index + 1}{a.tag}"
        json.dump(dict(pdf=outl, page=page.index, kind=page.kind, result=res, errors={k: v.errs[:60] for k, v in by.items()},
                       pred=pr), open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"== SHX {stem} p{page.index + 1} kind={page.kind} method={pr['method']} {time.time() - t:.1f}s  " +
              "  ".join(f"{k}:{fmt(v['char_acc'])}({v['chars']})" for k, v in res.items() if isinstance(v, dict)) +
              f"  spurious:{spur}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gear", "vector", "shx"])
    ap.add_argument("pdfs", nargs="*")
    ap.add_argument("--dpis", default=None)
    ap.add_argument("--no-lexicon", action="store_true")
    ap.add_argument("--single-model", action="store_true")
    ap.add_argument("--no-escalate", action="store_true")
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.mode == "gear":
        a.dpis = a.dpis or "300,200,150,100,62"
        run_gear(a)
    elif a.mode == "shx":
        run_shx(a)
    else:
        a.dpis = a.dpis or "150,200,300"
        run_vector(a)


if __name__ == "__main__":
    main()
