"""Accuracy evaluation: character accuracy (1 - CER) and exact match per region.

* gear-shaft style hand-transcribed ground truth (text_gt/*.json)
* vector PDFs: the PDF text layer is the ground truth for a render-and-OCR test (simulated scans)
"""
from __future__ import annotations
import itertools
import re
import numpy as np
import cv2
from .normalize import canon
from .lexicon import edit_distance
from drawing_views.ingest.model import PageInput


# ------------------------------------------------------------------ string scoring
def expand_alts(gt):
    parts = re.split(r"(\[[^\]]*\|[^\]]*\])", gt)
    opts = []
    for p in parts:
        if p.startswith("[") and "|" in p:
            opts.append(p[1:-1].split("|"))
        else:
            opts.append([p])
    out = ["".join(c) for c in itertools.product(*opts)]
    return out[:64]


def score(gt, pred):
    """(edits, gt_len, exact) with alternatives, on canonical strings."""
    p = canon(pred or "")
    best = None
    for g in expand_alts(gt):
        g = canon(g)
        d = edit_distance(g, p)
        if best is None or d < best[0]:
            best = (d, len(g))
    d, n = best
    return d, n, d == 0


class Acc:
    def __init__(self):
        self.e = 0; self.n = 0; self.ok = 0; self.k = 0; self.errs = []

    def add(self, gt, pred, tag=""):
        d, n, ex = score(gt, pred)
        self.e += min(d, n) if n else d
        self.n += n; self.ok += ex; self.k += 1
        if not ex:
            self.errs.append(dict(tag=tag, gt=gt, pred=pred, dist=d))

    def merge(self, o):
        self.e += o.e; self.n += o.n; self.ok += o.ok; self.k += o.k; self.errs += o.errs

    def res(self):
        return dict(char_acc=round(1 - self.e / self.n, 4) if self.n else None, chars=self.n, char_errors=self.e,
                    exact=round(self.ok / self.k, 4) if self.k else None, n_fields=self.k, n_exact=self.ok)


# ------------------------------------------------------------------ hand ground truth (gear shaft style)
def eval_against_gt(out, gt):
    regions = {}
    # technical requirements
    a = Acc()
    tr = out.get("technical_requirements") or {}
    by_no = {it["no"]: it["text"] for it in tr.get("items", [])}
    for s in gt["technical_requirements"]["items"]:
        no = int(re.match(r"\d+", s).group(0))
        a.add(s, by_no.get(no, ""), f"TR{no}")
    if gt["technical_requirements"].get("title"):
        a.add(gt["technical_requirements"]["title"], tr.get("title") or "", "TR-title")
    regions["技术要求"] = a
    # gear table
    if gt.get("gear_table"):
        g = gt["gear_table"]
        pts = [t for t in out.get("tables", []) if t["type"] == "gear_parameters"]
        cols = {c: Acc() for c in g["columns"]}
        hdr = Acc()
        if pts:
            t = pts[0]
            grid_rows = {}
            for c in t["cells"]:
                grid_rows.setdefault(c["row"], {})[c["col"]] = c
            # locate rows by the number in column 0
            rowmap = {}
            for r, cs in grid_rows.items():
                c0 = cs.get(0)
                if c0 and re.fullmatch(r"\d{1,3}", canon(c0["text"])):
                    rowmap[canon(c0["text"])] = cs
            hdr_row = grid_rows.get(min(grid_rows)) if grid_rows else {}
            for k, h in enumerate(g["header"]):
                ptxt = hdr_row.get(k, {}).get("text", "") if hdr_row else ""
                hdr.add(h, ptxt.split("\n")[0], f"hdr{k}")
            if g.get("header_extra") and hdr_row and 1 in hdr_row:
                l2 = hdr_row[1]["text"].split("\n")[1:] or [""]
                l2 = re.sub(r"^[\u4e00-\u9fff\s]+", "", l2[0])     # tiny uncertain prefix excluded
                hdr.add(g["header_extra"], l2, "hdr-std")
            for row in g["rows"]:
                cs = rowmap.get(row[0], {})
                for k, name in enumerate(g["columns"]):
                    c = cs.get(k)
                    if c is None and k == 3 and cs.get(2) is not None and cs[2].get("colspan", 1) > 1:
                        c = dict(text="")
                    cols[name].add(row[k], c["text"] if c else ("" if row[k] == "" and cs else "<missing>"),
                                   f"row{row[0]}:{name}")
        else:
            for row in g["rows"]:
                for k, name in enumerate(g["columns"]):
                    cols[name].add(row[k], "", f"row{row[0]}:{name}")
        for name, acc in cols.items():
            regions[f"参数表-{name}"] = acc
        regions["参数表-表头"] = hdr
    # title block
    if gt.get("title_block"):
        tb = (out.get("title_block") or {}).get("fields", {})
        a = Acc()
        for k, v in gt["title_block"]["fields"].items():
            a.add(v, (tb.get(k) or {}).get("value", ""), f"field:{k}")
        regions["标题栏-字段"] = a
        lab = Acc()
        tbl = [t for t in out.get("tables", []) if t["type"] == "title_block"]
        texts = [canon(c["text"]) for t in tbl for c in t["cells"]]
        for l in gt["title_block"].get("label_cells", []):
            best = min(texts, key=lambda x: edit_distance(canon(l), x)) if texts else ""
            lab.add(l, best, f"label:{l}")
        regions["标题栏-栏目名"] = lab
    if gt.get("registration"):
        a = Acc()
        tbl = [t for t in out.get("tables", []) if t["type"] == "registration"]
        texts = [canon(c["text"]) for t in tbl for c in t["cells"] if c["text"]]
        for l in gt["registration"]["labels"]:
            best = min(texts, key=lambda x: edit_distance(canon(l), x)) if texts else ""
            a.add(l, best, f"reg:{l}")
        regions["登记栏"] = a
    total = Acc()
    for k, v in regions.items():
        total.merge(v)
    res = {k: v.res() for k, v in regions.items()}
    res["合计"] = total.res()
    errs = [e for v in regions.values() for e in v.errs]
    return res, errs


# ------------------------------------------------------------------ simulated scans
def degrade(rgb, src_dpi, dpi, jpeg=85, noise=0.0, blur=0.0, seed=0):
    f = dpi / src_dpi
    img = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if abs(f - 1) > 1e-3 else rgb.copy()
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return img


def raster_page_from(rgb, dpi, index=0, source="", width_pt=None, height_pt=None):
    h, w = rgb.shape[:2]

    def render(rdpi, _img=rgb, _dpi=dpi):
        f = rdpi / _dpi
        if abs(f - 1) < 1e-3:
            return _img.copy()
        return cv2.resize(_img, (int(round(_img.shape[1] * f)), int(round(_img.shape[0] * f))),
                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return PageInput(index=index, width=width_pt or w * 72.0 / dpi, height=height_pt or h * 72.0 / dpi,
                     kind="raster", vector=None, texts=[], images=[], render=render, source=source,
                     meta=dict(image_dpi=float(dpi), image_dpi_source="eval", image_px=[w, h]))


# ------------------------------------------------------------------ vector text layer as ground truth
def region_group(r):
    if r.startswith("table:"):
        t = r.split(":", 1)[1]
        return {"title_block": "标题栏", "revision": "变更栏", "bom": "明细栏", "gear_parameters": "参数表",
                "registration": "登记栏"}.get(t, "其他表格")
    if r == "technical_requirements":
        return "技术要求"
    if r.startswith("view:") or r.startswith("gdt:"):
        return "视图标注"
    return "其他注释"


def _ov(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def reading_order(ls):
    """rows by vertical overlap, then left to right."""
    rows = []
    for l in sorted(ls, key=lambda l: (l["bbox_pt"][1] + l["bbox_pt"][3]) / 2):
        b = l["bbox_pt"]
        for r in rows:
            rb = r[0]
            ov = min(b[3], rb[3]) - max(b[1], rb[1])
            if ov > 0.5 * min(b[3] - b[1], rb[3] - rb[1]):
                r[1].append(l); r[0] = [min(rb[0], b[0]), min(rb[1], b[1]), max(rb[2], b[2]), max(rb[3], b[3])]
                break
        else:
            rows.append([list(b), [l]])
    out = []
    for r in rows:
        out += sorted(r[1], key=lambda l: l["bbox_pt"][0])
    return out


def match_lines(gt_lines, pred_lines):
    """components of the GT/pred overlap graph -> per GT region: edits / chars. Pred lines that
    overlap no GT line are counted as spurious characters."""
    G, Pp = gt_lines, pred_lines
    n, m = len(G), len(Pp)
    parent = list(range(n + m))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, g in enumerate(G):
        gb = g["bbox_pt"]
        ga = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
        for j, p in enumerate(Pp):
            pb = p["bbox_pt"]
            pa = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            o = _ov(gb, pb)
            if o > 0.3 * min(ga, pa):
                ri, rj = find(i), find(n + j)
                if ri != rj:
                    parent[rj] = ri
    comps = {}
    for k in range(n + m):
        comps.setdefault(find(k), []).append(k)
    by_region = {}
    spurious = 0
    errs = []
    for ks in comps.values():
        gs = [G[k] for k in ks if k < n]
        ps = [Pp[k - n] for k in ks if k >= n]
        if not gs:
            spurious += sum(len(canon(p["text"])) for p in ps)
            continue
        gt_txt = "".join(canon(g["text"]) for g in reading_order(gs))
        pr_txt = "".join(canon(p["text"]) for p in reading_order(ps))
        reg = region_group(gs[0]["region"])
        if "\ufffd" in gt_txt:   # undecodable glyph in the PDF text layer: accept any symbol there
            d = min(edit_distance(gt_txt.replace("\ufffd", c), pr_txt) for c in "Ø°±×")
        else:
            d = edit_distance(gt_txt, pr_txt)
        a = by_region.setdefault(reg, Acc())
        a.e += min(d, len(gt_txt)); a.n += len(gt_txt); a.k += 1; a.ok += (d == 0)
        if d:
            a.errs.append(dict(gt=gt_txt, pred=pr_txt, dist=d))
    return by_region, spurious
