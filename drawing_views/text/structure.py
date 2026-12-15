"""Region classification and structured output (title block KV, BOM, revision table, parameter tables,
technical requirements, per-view annotations, notes)."""
from __future__ import annotations
import re
import numpy as np
from .normalize import canon, tidy, fix_dimension, numeric_fix, NUM_RE
from . import lexicon as LX

# ------------------------------------------------------------------ vocabularies
TITLE_KEYS = ["设计", "制图", "绘图", "描图", "校对", "校核", "审核", "审定", "工艺", "标准化", "批准", "会签", "比例", "重量",
              "质量", "材料", "图号", "图样标记", "阶段标记", "共", "第", "张", "页", "日期", "签名", "签字",
              "DRAWN", "CHECKED", "APPROVED", "SCALE", "SHEET", "TITLE", "DWGNO", "DWG.NO", "SIZE", "WEIGHT",
              "MATERIAL", "ENGR", "DESIGNEDBY", "CHECKEDBY", "APPROVEDBY", "DRAWNBY", "DATE", "MFG", "QA",
              "PARTNO", "DRAWINGNO", "FINISH", "Designedby", "Checkedby", "Approvedby", "Material", "Scale", "Edition",
              "Sheet", "Date", "Title"]
BOM_KEYS = ["序号", "代号", "名称", "数量", "材料", "单件", "总计", "备注", "重量", "件号", "规格", "ITEM", "ITEMNO", "QTY",
            "PARTNUMBER", "PARTNO", "DESCRIPTION", "MATERIAL", "QTY.", "NO.", "Item", "Qty", "Partnumber", "Description"]
REV_KEYS = ["标记", "处数", "分区", "更改文件号", "签名", "签字", "年月日", "日期", "REV", "REVISIONS", "ECO", "ZONE", "DESCRIPTION",
            "DATE", "APPROVED", "BY", "更改内容", "版本"]
GEAR_KEYS = set(LX.GEAR.split())
REG_KEYS = ["借通用件登记", "借用件登记", "通用件登记", "旧底图总号", "底图总号", "描图", "校描", "描校", "签字", "日期", "装订号"]
TR_HEADINGS = {"技术要求", "技术条件", "技术要求:", "TECHNICALREQUIREMENTS", "NOTES", "NOTES:", "注", "注:", "说明", "说明:",
               "GENERALNOTES", "GENERALNOTES:", "NOTE:", "NOTE"}

FIELD_SYNONYMS = {
    "设计": ["设计", "设计者", "DESIGNED", "DESIGNEDBY", "Designedby", "ENGR"],
    "制图": ["制图", "绘图", "DRAWN", "DRAWNBY", "Drawnby"],
    "描图": ["描图"],
    "校对": ["校对", "校核", "CHECKED", "CHECKEDBY", "Checkedby", "CHK"],
    "审核": ["审核", "审定", "审查"],
    "工艺": ["工艺", "MFG", "MFGENGR"],
    "标准化": ["标准化"],
    "批准": ["批准", "APPROVED", "APPROVEDBY", "Approvedby", "APPR"],
    "会签": ["会签"],
    "材料": ["材料", "材料标记", "MATERIAL", "Material", "MATL"],
    "比例": ["比例", "SCALE", "Scale"],
    "重量": ["重量", "质量", "WEIGHT", "Weight", "MASS"],
    "图号": ["图号", "代号", "DWGNO", "DWG.NO.", "DWGNO.", "DRAWINGNO", "DRAWINGNUMBER", "PARTNO", "PARTNUMBER", "Partnumber"],
    "图名": ["图名", "名称", "TITLE", "Title"],
    "图样标记": ["图样标记", "阶段标记"],
    "尺寸": ["SIZE", "Size"],
    "版本": ["REV", "Rev", "Edition", "版本", "版次"],
    "日期": ["日期", "DATE", "Date"],
    "表面处理": ["FINISH", "Finish", "表面处理"],
    "单位": ["单位", "COMPANY"],
}
_LABEL_INDEX = {}
for f, syns in FIELD_SYNONYMS.items():
    for s in syns:
        _LABEL_INDEX[canon(s).upper()] = f


def label_of(text):
    c = canon(text).rstrip(":").upper()
    c2 = c.replace(" ", "")
    return _LABEL_INDEX.get(c2)


NUMBERED = re.compile(r"^\s*(\d{1,2})\s*(?:[、，,)）]|[.．:：](?![\d/]))\s*(?=[^\d\s])")


# ------------------------------------------------------------------ helpers
def set_cell_text(c, new):
    """change a cell's text (and its single text line, so flat line lists stay consistent)."""
    if new == c.get("text"):
        return
    c.setdefault("text_before_correction", c.get("text"))
    c["text"] = new
    ls = c.get("lines") or []
    if len(ls) == 1:
        ls[0].setdefault("text_before_correction", ls[0]["text"])
        ls[0]["text"] = new.replace("\n", " ")

def _ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def join_items(items):
    """items of one region/cell -> text, reading order: rows by y-overlap, then x."""
    if not items:
        return "", None
    its = sorted(items, key=lambda it: ((it["bbox"][1] + it["bbox"][3]) / 2, it["bbox"][0]))
    rows = []
    for it in its:
        b = it["bbox"]
        h = b[3] - b[1]
        for r in rows:
            rb = r["bbox"]
            if _ov(b[1], b[3], rb[1], rb[3]) > 0.5 * min(h, rb[3] - rb[1]):
                r["items"].append(it)
                r["bbox"] = [min(rb[0], b[0]), min(rb[1], b[1]), max(rb[2], b[2]), max(rb[3], b[3])]
                break
        else:
            rows.append(dict(items=[it], bbox=list(b)))
    out = []
    for r in sorted(rows, key=lambda r: r["bbox"][1]):
        ri = sorted(r["items"], key=lambda it: it["bbox"][0])
        s = ri[0]["text"]
        for a, b in zip(ri[:-1], ri[1:]):
            gap = b["bbox"][0] - a["bbox"][2]
            h = min(a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1])
            s += (" " if gap > 0.6 * h else "") + b["text"]
        out.append(s)
    confs = [it.get("conf", 1.0) for it in items]
    return "\n".join(out), float(min(confs))


def merge_row_items(items, max_gap_h=2.5):
    """merge detections lying on the same text line (det sometimes splits a long line)."""
    its = sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    used = [False] * len(its)
    out = []
    for i, a in enumerate(its):
        if used[i]:
            continue
        used[i] = True
        grp = [a]
        b = list(a["bbox"])
        changed = True
        while changed:
            changed = False
            for j, c in enumerate(its):
                if used[j]:
                    continue
                cb = c["bbox"]
                h = min(b[3] - b[1], cb[3] - cb[1])
                H = max(b[3] - b[1], cb[3] - cb[1])
                if h < 0.6 * H:
                    continue
                if _ov(b[1], b[3], cb[1], cb[3]) < 0.6 * h:
                    continue
                gap = max(cb[0] - b[2], b[0] - cb[2])
                if gap <= max_gap_h * h:
                    used[j] = True
                    grp.append(c)
                    b = [min(b[0], cb[0]), min(b[1], cb[1]), max(b[2], cb[2]), max(b[3], cb[3])]
                    changed = True
        if len(grp) == 1:
            out.append(a)
        else:
            t, cf = join_items(grp)
            m = dict(grp[0])
            m.update(text=t.replace("\n", " "), conf=cf, bbox=tuple(b), parts=len(grp))
            out.append(m)
    return out


# ------------------------------------------------------------------ tables
def _cell_text(c):
    if c.get("slash"):
        return ""
    t, cf = join_items(c.get("lines", []))
    return t


def classify_table(cells_text):
    cs = [canon(t).upper() for t in cells_text if t]
    first = [canon(t.split("\n")[0]).upper() for t in cells_text if t]
    def hits(keys):
        ks = set(canon(k).upper() for k in keys)
        return sum(1 for c in first if c in ks or c.rstrip(":") in ks)
    sc = dict(title_block=hits(TITLE_KEYS) + 2 * sum(1 for c in cs if re.search(r"共\d*[张页]|第\d*[张页]|SHEET\d", c)),
              bom=hits(BOM_KEYS), revision=hits(REV_KEYS),
              gear_parameters=sum(1 for c in cs if any(k in c for k in GEAR_KEYS if len(k) >= 2)),
              registration=hits(REG_KEYS) + 2 * sum(1 for c in cs if c in ("借通用件登记", "旧底图总号")))
    return sc


def header_subtable(cells, vocab, min_hits=3):
    """header-anchored sub-table: a row with >= min_hits vocabulary cells; data rows above/below whose
    cells align with the header columns."""
    V = set(canon(k).upper() for k in vocab)
    rows = {}
    for c in cells:
        rows.setdefault(c["row"], []).append(c)
    best = None
    for r, cs in rows.items():
        hs = [c for c in cs if canon(c["text"].split("\n")[0]).upper().rstrip(":") in V]
        if len(hs) >= min_hits and (best is None or len(hs) > len(best[1])):
            best = (r, hs)
    if best is None:
        return None
    r, hs = best
    x0 = min(c["bbox"][0] for c in hs); x1 = max(c["bbox"][2] for c in hs)
    head = sorted([c for c in rows[r] if c["bbox"][0] >= x0 - 3 and c["bbox"][2] <= x1 + 3], key=lambda c: c["bbox"][0])
    cols = [(c["bbox"][0], c["bbox"][2]) for c in head]

    def aligned(row_cells):
        inr = [c for c in row_cells if c["bbox"][0] >= x0 - 5 and c["bbox"][2] <= x1 + 5]
        if not inr:
            return None
        out = [None] * len(cols)
        ok = 0
        for c in inr:
            for k, (a, b) in enumerate(cols):
                if _ov(a, b, c["bbox"][0], c["bbox"][2]) > 0.6 * min(b - a, c["bbox"][2] - c["bbox"][0]):
                    out[k] = c
                    ok += 1
                    break
        return out if ok >= max(1, 0.5 * len(inr)) and ok >= 0.5 * len(cols) else None
    ordered = sorted(rows)
    i = ordered.index(r)
    data = []
    for direction in (-1, 1):
        j = i + direction
        while 0 <= j < len(ordered):
            al = aligned(rows[ordered[j]])
            if al is None:
                break
            data.append((ordered[j], al))
            j += direction
    data.sort(key=lambda t: t[0])
    used = set(id(c) for c in head)
    for _, al in data:
        used.update(id(c) for c in al if c is not None)
    return dict(header_row=r, header=[c["text"].split("\n")[0] for c in head], header_cells=head,
                rows=[[(c["text"] if c is not None else "") for c in al] for _, al in data],
                row_cells=[al for _, al in data], used=used)


HEADER_VOCAB = ["序号", "代号", "数值", "名称", "项目", "参数", "备注", "符号", "单位", "公差", "数量", "材料"]


def full_grid(cells):
    """whole table: first row = header, other rows mapped onto the header columns."""
    rows = {}
    for c in cells:
        rows.setdefault(c["row"], []).append(c)
    if not rows:
        return None
    r0 = min(rows)
    head = sorted(rows[r0], key=lambda c: c["bbox"][0])
    for c in head:
        if c["text"] and (c.get("conf") or 0) < 0.99:
            first = c["text"].split("\n")[0]
            cand = [v for v in HEADER_VOCAB if LX.edit_distance(canon(first), v, 1) <= 1 and len(canon(first)) >= 2]
            if len(cand) == 1 and cand[0] != canon(first):
                set_cell_text(c, "\n".join([cand[0]] + c["text"].split("\n")[1:]))
    cols = [(c["bbox"][0], c["bbox"][2]) for c in head]
    row_cells = []
    for r in sorted(rows):
        if r == r0:
            continue
        al = [None] * len(cols)
        for c in rows[r]:
            ovs = [_ov(a, b, c["bbox"][0], c["bbox"][2]) for a, b in cols]
            k = int(np.argmax(ovs))
            if ovs[k] > 0 and al[k] is None:
                al[k] = c
        row_cells.append(al)
    return dict(header=[c["text"] for c in head], header_cells=head, row_cells=row_cells,
                rows=[[(c["text"] if c else "") for c in al] for al in row_cells], used=set(id(c) for c in cells))


def _neighbors(c, cells):
    b = c["bbox"]
    right = [d for d in cells if d is not c and abs(d["bbox"][0] - b[2]) < 0.015 * max(1, b[2]) + 8
             and _ov(b[1], b[3], d["bbox"][1], d["bbox"][3]) > 0.5 * min(b[3] - b[1], d["bbox"][3] - d["bbox"][1])]
    below = [d for d in cells if d is not c and abs(d["bbox"][1] - b[3]) < 8 + 0.01 * b[3]
             and _ov(b[0], b[2], d["bbox"][0], d["bbox"][2]) > 0.5 * min(b[2] - b[0], d["bbox"][2] - d["bbox"][0])]
    right.sort(key=lambda d: d["bbox"][1]); below.sort(key=lambda d: d["bbox"][0])
    return right, below


SHEETS_RE = re.compile(r"共\s*(\d+)\s*[张页]")
SHEET_RE = re.compile(r"第\s*(\d+)\s*[张页]")
DATE_RE = re.compile(r"^\d{2,4}[-./年]\d{1,2}([-./月]\d{1,2}日?)?$")
DWGNO_RE = re.compile(r"^(?=.*\d)[A-Za-z0-9]+(?:[-._/][A-Za-z0-9]+){1,}$")
COMPANY_RE = re.compile(r"公司|厂|集团|研究所|研究院|大学|学院|CO\.|LTD|INC|GMBH", re.I)


def title_block_kv(cells, pt):
    """label-value pairing + unlabeled GB fields (material, name, drawing number)."""
    fields = {}
    used_as_value = set()
    for c in cells:
        t = c["text"]
        if not t:
            continue
        lines = t.split("\n")
        # inline 'label: value' or label on the first line of a multi-line cell (ANSI style)
        f = label_of(lines[0])
        if f is None:
            m = re.match(r"^\s*([^\s:：]{1,12})\s*[:：]\s*(.+)$", lines[0])
            if m and label_of(m.group(1)):
                fields.setdefault(label_of(m.group(1)), dict(value=m.group(2).strip(), bbox_pt=pt(c["bbox"]),
                                                             conf=c.get("conf"), how="inline"))
                continue
        if f is None:
            continue
        c["is_label"] = True
        if len(lines) > 1:
            fields.setdefault(f, dict(value=" ".join(lines[1:]).strip(), bbox_pt=pt(c["bbox"]), conf=c.get("conf"),
                                      how="same_cell"))
            continue
        right, below = _neighbors(c, cells)
        cand = None
        tolx = 0.012 * max(1, c["bbox"][2])
        for d in below:
            if abs(d["bbox"][0] - c["bbox"][0]) < tolx and abs(d["bbox"][2] - c["bbox"][2]) < tolx \
                    and d["text"] and not label_of(d["text"].split("\n")[0]):
                cand = (d, "below"); break
        for d in ([] if cand else right):
            if d["text"] and not label_of(d["text"].split("\n")[0]):
                cand = (d, "right"); break
        if cand is None:
            for d in below:
                if not label_of(d["text"].split("\n")[0]) and d["text"]:
                    cand = (d, "below"); break
        if cand is None:
            # label with an empty value cell next to / below it
            emp = [d for d in right if not d["text"]] or [d for d in below if not d["text"]]
            fields.setdefault(f, dict(value="", bbox_pt=pt(emp[0]["bbox"]) if emp else None, conf=None, how="empty"))
            continue
        d, how = cand
        used_as_value.add(id(d))
        entry = dict(value=d["text"].replace("\n", " "), bbox_pt=pt(d["bbox"]), conf=d.get("conf"), how=how)
        if f in fields and fields[f].get("value"):
            fields.setdefault(f + "_2", entry)
        else:
            fields[f] = entry
        # signature rows: name then date
        if how == "right":
            r2, _ = _neighbors(d, cells)
            for e in r2:
                if e["text"] and DATE_RE.match(canon(e["text"])):
                    fields[f + "_日期"] = dict(value=e["text"], bbox_pt=pt(e["bbox"]), conf=e.get("conf"), how="right2")
                    used_as_value.add(id(e))
                break
    # sheets
    for c in cells:
        ct = canon(c["text"])
        m1, m2 = SHEETS_RE.search(ct), SHEET_RE.search(ct)
        if m1:
            fields["共张数"] = dict(value=m1.group(1), bbox_pt=pt(c["bbox"]), conf=c.get("conf"), how="pattern")
            c["is_label"] = True
        if m2:
            fields["第张"] = dict(value=m2.group(1), bbox_pt=pt(c["bbox"]), conf=c.get("conf"), how="pattern")
            c["is_label"] = True
    # unlabeled cells (GB 10609.1: material / drawing name / drawing number / company have no label)
    free = [c for c in cells if c["text"] and not c.get("is_label") and id(c) not in used_as_value]
    lex = LX.terms()

    def text_h(c):
        hs = [it["bbox"][3] - it["bbox"][1] for it in c.get("lines", []) if (it.get("conf") or 0) >= 0.8]
        return max(hs) if hs else 0
    if "材料" not in fields or not fields["材料"].get("value"):
        mats = [c for c in free if LX.MATERIAL_RE.match(canon(c["text"])) or lex.get(canon(c["text"])) == "material"]
        mats = [c for c in mats if not re.fullmatch(r"\d{1,2}", canon(c["text"]))] or mats
        if mats:
            c = max(mats, key=text_h)
            fields["材料"] = dict(value=c["text"], bbox_pt=pt(c["bbox"]), conf=c.get("conf"), how="pattern_material")
            free.remove(c)
    comp = [c for c in free if COMPANY_RE.search(c["text"])]
    if comp and "单位" not in fields:
        c = comp[0]
        fields["单位"] = dict(value=c["text"].replace("\n", " "), bbox_pt=pt(c["bbox"]), conf=c.get("conf"), how="pattern_company")
        free.remove(c)
    if "图号" not in fields:
        dn = [c for c in free if DWGNO_RE.match(canon(c["text"])) and not DATE_RE.match(canon(c["text"]))]
        if dn:
            c = max(dn, key=text_h)
            fields["图号"] = dict(value=c["text"], bbox_pt=pt(c["bbox"]), conf=c.get("conf"), how="pattern_dwgno")
            free.remove(c)
    if "图名" not in fields:
        nm = [c for c in free if re.search(r"[\u4e00-\u9fff]{2,}", c["text"]) and not COMPANY_RE.search(c["text"])
              and (c.get("conf") or 0) >= 0.8 and not c.get("redacted")]
        if not nm:
            nm = [c for c in free if re.search(r"[A-Za-z]{3,}", c["text"])]
        if nm:
            c = max(nm, key=text_h)
            fields["图名"] = dict(value=c["text"].replace("\n", " "), bbox_pt=pt(c["bbox"]), conf=c.get("conf"),
                                how="largest_text")
            free.remove(c)
    others = [dict(text=c["text"], bbox_pt=pt(c["bbox"])) for c in free]
    return fields, others


def _table_out(tb, pt, ttype):
    cells = []
    for c in tb["cells"]:
        cells.append(dict(row=c["row"], col=c["col"], rowspan=c["rowspan"], colspan=c["colspan"],
                          bbox_pt=pt(c["bbox"]), text=c["text"], conf=c.get("conf"),
                          source=(c["lines"][0]["source"] if c.get("lines") else None),
                          **({"slash": True} if c.get("slash") else {})))
    nr = max([c["row"] + c["rowspan"] for c in tb["cells"]] + [0])
    nc = max([c["col"] + c["colspan"] for c in tb["cells"]] + [0])
    grid = [["" for _ in range(nc)] for _ in range(nr)]
    for c in tb["cells"]:
        grid[c["row"]][c["col"]] = c["text"]
    return dict(type=ttype, bbox_pt=pt(tb["bbox"]), n_rows=nr, n_cols=nc, cells=cells, grid=grid)


def numeric_columns(sub):
    """fix letter/digit confusions in columns that are mostly numeric."""
    if not sub or not sub["row_cells"]:
        return
    ncol = len(sub["header"])
    for k in range(ncol):
        vals = [al[k] for al in sub["row_cells"] if al[k] is not None and al[k]["text"]]
        if not vals:
            continue
        num = [c for c in vals if re.fullmatch(r"[+\-±]?\d+(?:\.\d+)?°?", canon(c["text"]))]
        if len(num) >= 0.6 * len(vals):
            for c in vals:
                if c is not None and c.get("conf", 1) < 0.95:
                    nt = numeric_fix(c["text"])
                    if nt != c["text"]:
                        set_cell_text(c, nt)


# ------------------------------------------------------------------ annotations
RA_SERIES = {"0.012", "0.025", "0.05", "0.1", "0.2", "0.4", "0.8", "1.6", "3.2", "6.3", "12.5", "25", "50", "100"}


def classify_annotation(t):
    c = canon(t)
    if re.fullmatch(r"([A-Z])-\1|[A-Z]向|[IVX]+|[IVX]+放大|局部放大|.*向局部|SECTION[A-Z]-[A-Z]|DETAIL[A-Z]|VIEW[A-Z]-?[A-Z]?|[A-Z]", c):
        return "label" if len(c) > 1 else "letter"
    if re.match(r"^\d*-?M\d", c):
        return "thread"
    if re.search(r"\d+(\.\d+)?X45°|^C\d", c):
        return "chamfer"
    if re.search(r"(GB|JB)/?T?\d", c):
        return "standard_ref"
    if c in RA_SERIES:
        return "number_ra_series"
    if re.match(r"^(Ø|R|SR|SØ|□)?\(?\d+(\.\d+)?", c):
        if re.search(r"\d[a-zA-Z]{1,2}\d{1,2}", c):
            return "dimension_fit"
        if "±" in c or re.search(r"[+\-]\d", c[1:]):
            return "dimension_tol"
        return "dimension"
    if re.fullmatch(r"[+\-±]?\d*\.?\d+", c):
        return "number"
    if re.search(r"[\u4e00-\u9fff]", c):
        return "note"
    return "other"


def merge_stacked_tolerances(items):
    """'Ø260p6' + upper '+0.088' + lower '+0.056' -> one annotation with tolerance fields."""
    tol = [it for it in items if re.fullmatch(r"\(?[+\-±]?\s*\d*\.?\d+\)?|\(?0\)?", canon(it["text"]))]
    used = set()
    for a in tol:
        if id(a) in used:
            continue
        ab = a["bbox"]
        ha = ab[3] - ab[1]
        for b in tol:
            if b is a or id(b) in used:
                continue
            bb = b["bbox"]
            hb = bb[3] - bb[1]
            if not (0 <= bb[1] - ab[3] < 0.8 * max(ha, hb) and abs(bb[0] - ab[0]) < 1.2 * max(ha, hb)):
                continue
            # main text left of the pair (or the pair sits in a vertical dimension: skip)
            ymid = (ab[1] + bb[3]) / 2
            mains = [m for m in items if m is not a and m is not b and id(m) not in used
                     and m["bbox"][1] <= ymid <= m["bbox"][3] and 0 <= min(ab[0], bb[0]) - m["bbox"][2] < 2.0 * max(ha, hb)
                     and (m["bbox"][3] - m["bbox"][1]) >= 0.9 * max(ha, hb)]
            up, lo = canon(a["text"]).strip("()"), canon(b["text"]).strip("()")
            entry = dict(upper=up, lower=lo)
            if mains:
                m = min(mains, key=lambda m: min(ab[0], bb[0]) - m["bbox"][2])
                m["tolerance"] = entry
                m["text"] = m["text"].rstrip("( ") + "(" + up + "/" + lo + ")"
                m["bbox"] = (min(m["bbox"][0], ab[0], bb[0]), min(m["bbox"][1], ab[1]), max(m["bbox"][2], ab[2], bb[2]),
                             max(m["bbox"][3], bb[3]))
                m["conf"] = min(m["conf"], a["conf"], b["conf"])
                used.update((id(a), id(b)))
            else:
                a["tolerance"] = entry
                a["text"] = "(" + up + "/" + lo + ")"
                a["bbox"] = (min(ab[0], bb[0]), ab[1], max(ab[2], bb[2]), bb[3])
                a["conf"] = min(a["conf"], b["conf"])
                used.add(id(b))
            break
    return [it for it in items if id(it) not in used]


# ------------------------------------------------------------------ main
def build(pt):
    to_pt = pt.to_pt
    out = dict(page=pt.page.index, analysis_dpi=round(pt.dpi, 1), source_dpi=round(pt.src_dpi, 1),
               upsample=round(pt.upsample, 3), skew_deg=round(pt.skew, 3), regions=[], title_block=None,
               revision_table=None, bom=None, registration=None, parameter_tables=[], other_tables=[],
               technical_requirements=None, views=[], notes=[], lexicon_corrections=pt.corrections)
    # ---------------- tables
    tables_out = []
    for i, tb in enumerate(pt.page_tables):
        for c in tb["cells"]:
            c["text"] = _cell_text(c)
            confs = [it.get("conf", 1.0) for it in c.get("lines", [])]
            c["conf"] = round(min(confs), 4) if confs else None
        sc = classify_table([c["text"] for c in tb["cells"]])
        ttype = max(sc, key=sc.get)
        if sc[ttype] < 2:
            ttype = "table"
        tb["type"] = ttype
        tb["scores"] = sc
        out["regions"].append(dict(type=ttype, bbox_pt=to_pt(tb["bbox"]), table_id=i))
        cells = tb["cells"]
        used = set()
        rev = header_subtable(cells, REV_KEYS, min_hits=3)
        if rev:
            numeric_columns(rev)
            out["revision_table"] = dict(header=rev["header"], rows=[[c["text"] if c else "" for c in al] for al in rev["row_cells"]],
                                         bbox_pt=to_pt(_bbox_of([c for c in rev["header_cells"]] + [c for al in rev["row_cells"] for c in al if c])),
                                         table_id=i)
            out["regions"].append(dict(type="revision_table", bbox_pt=out["revision_table"]["bbox_pt"], table_id=i))
            used |= rev["used"]
        bom = header_subtable([c for c in cells if id(c) not in used], BOM_KEYS, min_hits=3)
        if bom and not (ttype == "gear_parameters"):
            numeric_columns(bom)
            out["bom"] = dict(header=bom["header"], rows=[[c["text"] if c else "" for c in al] for al in bom["row_cells"]],
                              bbox_pt=to_pt(_bbox_of(bom["header_cells"] + [c for al in bom["row_cells"] for c in al if c])),
                              table_id=i)
            out["regions"].append(dict(type="bom", bbox_pt=out["bom"]["bbox_pt"], table_id=i))
            used |= bom["used"]
        if ttype == "gear_parameters" or (ttype == "table" and sc["gear_parameters"] >= 1):
            sub = full_grid(cells)
            rows = []
            if sub:
                numeric_columns(sub)
                hdr = [h.split("\n")[0] for h in sub["header"]]
                # standard gear symbols (GB/T 3374) for the code column, look-alike repairs only
                ki = [k for k, h in enumerate(hdr) if canon(h) in ("代号", "符号", "SYMBOL")]
                ni = [k for k, h in enumerate(hdr) if k not in ki and k > 0][:1]
                if ki and ni:
                    for al in sub["row_cells"]:
                        cc, nc = al[ki[0]], al[ni[0]]
                        if cc is not None and nc is not None and cc["text"]:
                            ns = LX.gear_symbol(nc["text"], cc["text"])
                            if ns != cc["text"]:
                                set_cell_text(cc, ns)
                for al in sub["row_cells"]:
                    rows.append({hdr[k] if hdr[k] else f"col{k}": (c["text"] if c else "") for k, c in enumerate(al)})
            out["parameter_tables"].append(dict(kind=ttype, table_id=i, header=sub["header"] if sub else None,
                                                rows=rows, bbox_pt=to_pt(tb["bbox"])))
        elif ttype == "title_block" or (sc["title_block"] >= 2 and ttype in ("revision", "bom")):
            rest = [c for c in cells if id(c) not in used]
            kv, others = title_block_kv(rest, to_pt)
            out["title_block"] = dict(fields=kv, other_text=others, table_id=i, bbox_pt=to_pt(tb["bbox"]))
        elif ttype == "registration":
            kv = []
            cs = sorted(cells, key=lambda c: (c["bbox"][1], c["bbox"][0]))
            for c in cs:
                if c["text"]:
                    right, below = _neighbors(c, cells)
                    val = below[0]["text"] if below and not any(canon(below[0]["text"]) == canon(k) for k in REG_KEYS) else ""
                    if any(canon(c["text"]) == canon(k) for k in REG_KEYS):
                        kv.append(dict(label=c["text"], value=val, bbox_pt=to_pt(c["bbox"])))
            out["registration"] = dict(fields=kv, table_id=i, bbox_pt=to_pt(tb["bbox"]))
        elif ttype in ("table",) and not rev and not bom:
            out["other_tables"].append(dict(table_id=i, bbox_pt=to_pt(tb["bbox"])))
        to = _table_out(tb, to_pt, ttype)
        to["id"] = i
        to["type_scores"] = sc
        tables_out.append(to)
    out["tables"] = tables_out
    # ---------------- page-level text: technical requirements / views / notes
    geo, main = pt.view_boxes()
    tr, rest = technical_requirements(pt.page_items, pt)
    if tr:
        out["technical_requirements"] = tr
        out["regions"].append(dict(type="technical_requirements", bbox_pt=tr["bbox_pt"]))
    per_view = {v["id"]: [] for v, _ in main}
    notes = []
    for it in rest:
        b = it["bbox"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hit = [(v, vb) for v, vb in main if vb[0] <= cx <= vb[2] and vb[1] <= cy <= vb[3]]
        if hit:
            v, vb = min(hit, key=lambda t: (t[1][2] - t[1][0]) * (t[1][3] - t[1][1]))
            per_view[v["id"]].append(it)
        else:
            notes.append(it)
    gdt_by_view = {}
    for fr in pt.gdt_frames:
        gdt_by_view.setdefault(fr.get("view"), []).append(fr)
    for v, vb in main:
        raw = per_view.get(v["id"], [])
        for it in raw:
            pt._post_fix(it, "view")
        its = merge_stacked_tolerances([dict(it) for it in raw])
        anns = []
        for it in sorted(its, key=lambda it: (it["bbox"][1], it["bbox"][0])):
            a = dict(text=it["text"], type=classify_annotation(it["text"]), conf=it.get("conf"),
                     bbox_pt=to_pt(it["bbox"]), source=it.get("source"), orientation=it.get("orientation", "h"))
            if it.get("tolerance"):
                a["tolerance"] = it["tolerance"]
            if it.get("text_before_correction"):
                a["text_before_correction"] = it["text_before_correction"]
            if it.get("kind") == "balloon":
                a["type"] = "balloon_or_datum"
            if a["type"] == "number_ra_series" and _is_roughness(pt, it):
                a["type"] = "roughness"
                a["Ra"] = canon(it["text"])
            anns.append(a)
        frames = []
        for fr in gdt_by_view.get(v["id"], []):
            parts = [(_cell_text(c) if i else None) for i, c in enumerate(fr["cells"])]
            sym = fr.get("symbol") or {}
            if not sym.get("char") and not any(parts[1:]):
                continue
            tol_txt = parts[1] if len(parts) > 1 else ""
            if tol_txt and re.match(r"^[0O@$]\s*0[.,]\d", tol_txt):
                tol_txt = "Ø" + re.sub(r"^[0O@$]\s*", "", tol_txt)
            parts = parts[:1] + [tol_txt] + parts[2:]
            frames.append(dict(symbol=sym.get("char"), characteristic=sym.get("name"), symbol_conf=sym.get("conf"),
                               tolerance=parts[1] if len(parts) > 1 else "", datums=[p for p in parts[2:] if p],
                               text=" | ".join([sym.get("char") or "?"] + [p for p in parts[1:] if p]),
                               bbox_pt=to_pt(fr["bbox"])))
        out["views"].append(dict(view_id=v["id"], label=v.get("label", ""), annotations=anns, gdt_frames=frames))
    for fr in gdt_by_view.get(None, []):
        pass
    for it in notes:
        pt._post_fix(it, "note")
    notes = merge_row_items(notes, max_gap_h=1.2)
    for blk in _blocks(notes):
        t, cf = join_items(blk)
        out["notes"].append(dict(text=t, conf=cf, bbox_pt=to_pt(_bbox_of(blk)), n_lines=len(blk)))
    # ---------------- flat line list (for evaluation / UI)
    lines = []
    for tb in pt.page_tables:
        for c in tb["cells"]:
            for it in c.get("lines", []):
                lines.append(_line(it, to_pt, "table:" + tb.get("type", "table")))
    if tr:
        for it in tr["_items"]:
            lines.append(_line(it, to_pt, "technical_requirements"))
    for v, vb in main:
        for it in per_view.get(v["id"], []):
            lines.append(_line(it, to_pt, f"view:{v['id']}"))
    for fr in pt.gdt_frames:
        for c in fr["cells"]:
            for it in c.get("lines", []):
                lines.append(_line(it, to_pt, f"gdt:{fr.get('view')}"))
    for it in notes:
        lines.append(_line(it, to_pt, "note"))
    if tr:
        tr.pop("_items", None)
    out["lines"] = lines
    out["regions"] = ui_regions(out)
    confs = [l["conf"] for l in lines if l["conf"] is not None]
    out["stats"] = dict(n_lines=len(lines), n_tables=len(tables_out), n_gdt_frames=len(pt.gdt_frames),
                        low_confidence_lines=sum(1 for c in confs if c < 0.8),
                        mean_conf=round(float(np.mean(confs)), 4) if confs else None,
                        n_lexicon_corrections=len(pt.corrections), n_rec_crops=getattr(pt, "n_crops", 0))
    return out


def ui_regions(out):
    """region list in the web-UI contract: type, bbox_pt and fields / rows / text (line details stay in out["lines"])."""
    R = []
    tb = out.get("title_block")
    if tb:
        R.append(dict(type="title_block", bbox_pt=tb["bbox_pt"], fields={k: v.get("value") for k, v in tb["fields"].items()}))
    rv = out.get("revision_table")
    if rv:
        R.append(dict(type="revision", bbox_pt=rv["bbox_pt"], rows=[rv["header"]] + rv["rows"]))
    bm = out.get("bom")
    if bm:
        R.append(dict(type="bom", bbox_pt=bm["bbox_pt"], rows=[bm["header"]] + bm["rows"]))
    for pt_ in out.get("parameter_tables", []):
        t = [x for x in out.get("tables", []) if x["id"] == pt_["table_id"]]
        rows = [[c.replace("\n", " ") for c in r] for r in (t[0]["grid"] if t else [])]
        R.append(dict(type="gear_parameters" if pt_["kind"] == "gear_parameters" else "parameter_table",
                      bbox_pt=pt_["bbox_pt"], rows=rows))
    rg = out.get("registration")
    if rg:
        R.append(dict(type="registration", bbox_pt=rg["bbox_pt"], fields={x["label"]: x["value"] for x in rg["fields"]}))
    trq = out.get("technical_requirements")
    if trq:
        R.append(dict(type="tech_requirements", bbox_pt=trq["bbox_pt"],
                      text="\n".join([trq.get("title") or ""] + [i["text"] for i in trq["items"]]).strip()))
    for t in out.get("tables", []):
        if t["type"] == "table":
            R.append(dict(type="table", bbox_pt=t["bbox_pt"], rows=[[c.replace("\n", " ") for c in r] for r in t["grid"]]))
    for v in out.get("views", []):
        if v["annotations"] or v["gdt_frames"]:
            parts = [f"[{a['type']}] {a['text']}" for a in v["annotations"]] + [f"[形位公差] {g['text']}" for g in v["gdt_frames"]]
            R.append(dict(type="view_annotations", view_id=v["view_id"], label=v.get("label"), text="\n".join(parts)))
    if out.get("notes"):
        R.append(dict(type="notes", text="\n".join(n["text"] for n in out["notes"])))
    return R


def _line(it, to_pt, region):
    return dict(text=it["text"], conf=it.get("conf"), bbox_pt=to_pt(it["bbox"]), region=region,
                source=it.get("source"), orientation=it.get("orientation", "h"),
                **({"candidates": [[t, round(float(c), 3), src] for t, c, src in it["cands"]]} if it.get("cands") else {}),
                **({"text_before_correction": it["text_before_correction"]} if it.get("text_before_correction") else {}))


def _bbox_of(objs):
    bs = [o["bbox"] for o in objs]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def _blocks(items):
    its = sorted(items, key=lambda it: it["bbox"][1])
    blocks = []
    for it in its:
        b = it["bbox"]
        h = b[3] - b[1]
        for blk in blocks:
            bb = _bbox_of(blk)
            if 0 <= b[1] - bb[3] < 1.0 * h and _ov(b[0], b[2], bb[0], bb[2]) > 0 and abs(b[0] - bb[0]) < 4 * h:
                blk.append(it)
                break
        else:
            blocks.append([it])
    return blocks


def technical_requirements(items, pt):
    """heading '技术要求' (or NOTES) + the numbered lines under it; without heading: >=2 consecutive
    numbered lines outside the views."""
    HS = sorted({h.rstrip(":") for h in TR_HEADINGS}, key=len, reverse=True)
    heads = [it for it in items if canon(it["text"]).upper().rstrip(":：") in HS
             or any(canon(it["text"]).startswith(h) and len(h) >= 4 for h in HS)]
    numbered = [it for it in items if NUMBERED.match(it["text"])]
    if not heads and len(numbered) < 2:
        return None, items
    if heads:
        hd = max(heads, key=lambda it: (canon(it["text"]).startswith(("技术要求", "技术条件")), it["bbox"][3] - it["bbox"][1]))
        hb = hd["bbox"]
        hh = hb[3] - hb[1]
        # first item: numbered line just below the heading, horizontally overlapping it
        firsts = [it for it in numbered if it is not hd and hb[1] + 0.5 * hh <= it["bbox"][1] <= hb[3] + 3.5 * hh
                  and it["bbox"][0] < hb[2] and it["bbox"][2] > hb[0]]
    else:
        hd = None
        firsts = sorted(numbered, key=lambda it: (int(NUMBERED.match(it["text"]).group(1)) != 1, it["bbox"][1]))[:1]
    if not firsts:
        return None, items
    first = min(firsts, key=lambda it: it["bbox"][1])
    fb = first["bbox"]
    lh = fb[3] - fb[1]
    left = fb[0]
    cand = sorted([it for it in items if it is not hd and it is not first and it["bbox"][1] > fb[1] - 0.3 * lh
                   and left - 1.0 * lh <= it["bbox"][0] <= left + 3.0 * lh], key=lambda it: it["bbox"][1])
    body = [first]
    last = fb
    for it in cand:
        b = it["bbox"]
        h = b[3] - b[1]
        if h > 2.2 * lh or h < 0.45 * lh:
            continue
        gap = b[1] - last[3]
        if gap > 1.6 * lh:
            break
        body.append(it)
        last = b if b[3] > last[3] else last
    # pieces of the same rows further right (det split a long line)
    rows_y = [(it["bbox"][1], it["bbox"][3]) for it in body]
    xmax = max(it["bbox"][2] for it in body)
    for it in items:
        if it in body or it is hd:
            continue
        b = it["bbox"]
        if b[0] < left or b[0] > xmax + 3 * lh:
            continue
        if any(_ov(b[1], b[3], y0, y1) > 0.6 * min(b[3] - b[1], y1 - y0) for y0, y1 in rows_y) \
                and abs((b[3] - b[1]) - lh) < 0.5 * lh:
            body.append(it)
    if not body:
        return None, items
    used = set(id(x) for x in body) | ({id(hd)} if hd else set())
    rest = [it for it in items if id(it) not in used]
    body = merge_row_items(body, max_gap_h=3.0)
    for it in body:
        pt._post_fix(it, "tech")
    if hd:
        pt._post_fix(hd, "tech")
    res_items = []
    cur = None
    for it in sorted(body, key=lambda it: (it["bbox"][1], it["bbox"][0])):
        m = NUMBERED.match(it["text"])
        if m:
            cur = dict(no=int(m.group(1)), text=it["text"], conf=it.get("conf"), lines=[it])
            res_items.append(cur)
        elif cur is not None:
            sep = "" if re.search(r"[\u4e00-\u9fff，、。,]$", cur["text"]) or re.match(r"[\u4e00-\u9fff]", it["text"]) else " "
            cur["text"] += sep + it["text"]
            cur["conf"] = min(cur["conf"] or 1, it.get("conf") or 1)
            cur["lines"].append(it)
    allb = [it["bbox"] for it in body] + ([hd["bbox"]] if hd else [])
    bb = (min(b[0] for b in allb), min(b[1] for b in allb), max(b[2] for b in allb), max(b[3] for b in allb))
    items_out = []
    for r in res_items:
        body_txt = NUMBERED.sub("", r["text"], count=1).strip()
        items_out.append(dict(no=r["no"], text=r["text"], content=body_txt, conf=r["conf"],
                              bbox_pt=pt.to_pt(_bbox_of(r["lines"]))))
    return dict(title=hd["text"] if hd else None, items=items_out, bbox_pt=pt.to_pt(bb),
                _items=body + ([hd] if hd else [])), rest


def _is_roughness(pt, it):
    """a roughness value sits above/next to a check-mark symbol: look for two slanted strokes below."""
    try:
        import cv2
        b = [int(v) for v in it["bbox"]]
        h = b[3] - b[1]
        w = b[2] - b[0]
        x0, x1 = max(0, b[0] - int(1.5 * h)), min(pt.ink.shape[1], b[2] + int(1.5 * h))
        y0, y1 = b[1], min(pt.ink.shape[0], b[3] + int(2.0 * h))
        sub = pt.ink[y0:y1, x0:x1]
        ls = cv2.HoughLinesP(sub, 1, np.pi / 180, threshold=max(10, int(0.6 * h)), minLineLength=int(0.9 * h), maxLineGap=3)
        if ls is None:
            return False
        angs = []
        for x_0, y_0, x_1, y_1 in np.asarray(ls).reshape(-1, 4):
            a = np.degrees(np.arctan2(y_1 - y_0, x_1 - x_0)) % 180
            angs.append(a)
        pos = any(40 <= a <= 80 for a in angs)
        neg = any(100 <= a <= 140 for a in angs)
        return pos and neg
    except Exception:
        return False
