#!/usr/bin/env python3
"""生成中文 GB 风格的矢量 PDF 测试图纸（随机内容），用于文字识别评测。

* 每页：A3 横向图框、GB/T 10609.1 风格标题栏（含变更栏、签字区）、明细栏、技术要求、齿轮参数表（部分页）、
  几个简单视图和尺寸（含上下偏差、形位公差框、粗糙度值）。
* 文字全部写进 PDF 文字层（真值）。--outline 另外生成一份把文字转成填充轮廓路径、没有文字层的版本，
  模拟 AutoCAD SHX 字体被“炸开”成线条的情况。
* 内容随机组合（材料、尺寸、人名、日期、数值都是随机的），避免只对某张图有效。

  python tools/make_cn_vector_samples.py --n 3 --seed 7 --out samples/synthetic_cn
"""
import argparse
import os
import random

import numpy as np
import pymupdf as fitz

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MM = 72 / 25.4

SURN = "王李张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文"
GIVEN = "伟芳娜敏静丽强磊军洋勇艳杰涛明超秀霞平刚桂英华建国志红玉兰春梅海波鹏宇浩然嘉怡晨阳俊峰雪松立新振华学文德胜光辉"
PARTS = ["齿轮轴", "输出轴", "端盖", "轴承座", "法兰盘", "连接套", "支架", "箱体", "皮带轮", "联轴器", "蜗杆", "花键轴",
         "导向套", "活塞杆", "缸盖", "底座", "压板", "隔套", "调整垫", "定位销"]
PREF = ["长", "短", "主", "副", "左", "右", "上", "下", "中间", "一级", "二级", "高速", "低速", "输入", ""]
MATS = ["45", "40Cr", "42CrMo", "20CrMnTi", "17CrNiMo6", "Q235B", "HT250", "QT600-3", "ZG270-500", "38CrMoAl",
        "1Cr18Ni9Ti", "6061-T6", "H62", "GCr15", "65Mn", "35CrMo", "20CrNi2Mo", "Q345B", "ZCuSn10P1", "HT200"]
STD_PARTS = [("GB/T 5783-2016", "六角头螺栓 M{a}×{b}"), ("GB/T 70.1-2008", "内六角圆柱头螺钉 M{a}×{b}"),
             ("GB/T 6170-2015", "1型六角螺母 M{a}"), ("GB/T 97.1-2002", "平垫圈 {a}"), ("GB/T 93-1987", "弹簧垫圈 {a}"),
             ("GB/T 276-2013", "深沟球轴承 62{c}"), ("GB/T 1096-2003", "普通平键 {a}×{b}"), ("GB/T 119.1-2000", "圆柱销 {a}×{b}"),
             ("GB/T 894-2017", "轴用弹性挡圈 {b}"), ("GB/T 3452.1-2005", "O形密封圈 {b}×3.55")]
TR_TPL = [
    "调质处理{a}～{b}HBW。", "未注倒角{c}×45°。", "未注圆角R{d}。", "锐边倒钝，去除毛刺。",
    "未注线性尺寸公差按GB/T 1804-{e}。", "未注形位公差按GB/T 1184-{f}级。",
    "表面淬火，硬度HRC{g}～{h}，淬硬层深度{i}～{j}mm。", "渗碳淬火，有效硬化层深度{i}～{j}mm，表面硬度{g}～{h}HRC。",
    "铸件不得有气孔、砂眼、缩孔、裂纹等缺陷。", "零件加工后应清洗干净，不得有铁屑、油污。",
    "装配前所有零件应去毛刺并清洗。", "齿面粗糙度Ra{k}μm，齿面不允许有裂纹。", "未注铸造圆角R{d}～R{l}。",
    "磁粉探伤检查，不允许有裂纹，按JB/T 5000.15规定的{m}级要求。", "超声波探伤按GB/T 6402规定的{m}级执行。",
    "动平衡等级G{n}，平衡转速{o}r/min。", "表面发黑处理。", "外表面涂防锈漆，颜色按用户要求。",
    "保证键槽对称度{p}。", "两端中心孔按GB/T 145-{q}型制作。", "材料须有质量证明书，力学性能不低于{r}MPa。",
]


def name():
    return random.choice(SURN) + "".join(random.choice(GIVEN) for _ in range(random.choice([1, 2])))


def date():
    return f"{random.randint(2019, 2026)}.{random.randint(1, 12):02d}.{random.randint(1, 28):02d}"


class Writer:
    """draws text either into the text layer or as outlined filled paths (no text layer)."""

    def __init__(self, page, outline):
        self.page = page
        self.outline = outline
        self.shape = page.new_shape()
        self.font = fitz.Font(fontfile=FONT)

    def text(self, x, y, s, size, rotate=0, align="left", w=None):
        """(x, y) = left baseline (pt). align='center' with width w centers in [x, x+w]."""
        tl = self.font.text_length(s, fontsize=size)
        if align == "center" and w is not None:
            x = x + (w - tl) / 2
        if not self.outline:
            self.page.insert_text((x, y), s, fontsize=size, fontfile=FONT, fontname="cjk", rotate=rotate)
            return
        self._outline(x, y, s, size, rotate)

    def _outline(self, x, y, s, size, rotate):
        import cv2
        from PIL import Image, ImageDraw, ImageFont
        sc = 12.0
        f = ImageFont.truetype(FONT, int(size * sc))
        asc, desc = f.getmetrics()
        W = int(self.font.text_length(s, fontsize=size) * sc) + 20
        H = asc + desc + 20
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).text((10, 10), s, font=f, fill=255)
        a = np.array(im)
        cs, hier = cv2.findContours((a > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if len(c) < 3:
                continue
            pts = []
            for px, py in c[:, 0]:
                ux, uy = (px - 10) / sc, (py - 10 - asc) / sc     # relative to baseline
                if rotate == 90:
                    ux, uy = uy, -ux
                pts.append(fitz.Point(x + ux, y + uy))
            pts.append(pts[0])
            self.shape.draw_polyline(pts)
        self.shape.finish(fill=(0, 0, 0), color=None, even_odd=True, closePath=True)

    def commit(self):
        self.shape.commit()


def line(page, a, b, w=0.35):
    page.draw_line(fitz.Point(*a), fitz.Point(*b), color=(0, 0, 0), width=w)


def grid(page, x0, y0, colw, rowh, w=0.35, outer=0.7):
    X = [x0] + list(np.cumsum(colw) + x0)
    Y = [y0] + list(np.cumsum(rowh) + y0)
    for y in Y:
        line(page, (X[0], y), (X[-1], y), outer if y in (Y[0], Y[-1]) else w)
    for x in X:
        line(page, (x, Y[0]), (x, Y[-1]), outer if x in (X[0], X[-1]) else w)
    return X, Y


def make_page(doc, rnd, outline, gear):
    W, H = 420 * MM, 297 * MM
    page = doc.new_page(width=W, height=H)
    T = Writer(page, outline)
    # frame (A3, binding margin 25 mm, others 5 mm)
    fx0, fy0, fx1, fy1 = 25 * MM, 5 * MM, W - 5 * MM, H - 5 * MM
    page.draw_rect(fitz.Rect(0.5, 0.5, W - 0.5, H - 0.5), color=(0, 0, 0), width=0.35)
    page.draw_rect(fitz.Rect(fx0, fy0, fx1, fy1), color=(0, 0, 0), width=1.0)
    gt = dict(title_block={}, revision=[], bom=[], tech=[], gear=[])
    # ---------------- title block (180 x 56 mm) bottom right
    tx0, ty0 = fx1 - 180 * MM, fy1 - 56 * MM
    s35, s5, s7 = 3.5 * MM * 0.9, 5 * MM * 0.9, 7 * MM * 0.9
    # left part: revision zone (4 rows) + signature zone (4 rows), columns 10,10,16,16,12,16
    colw = [10 * MM, 10 * MM, 16 * MM, 16 * MM, 12 * MM, 16 * MM]
    rowh = [7 * MM] * 8
    X, Y = grid(page, tx0, ty0, colw, rowh)
    revh = ["标记", "处数", "分区", "更改文件号", "签名", "年月日"]
    nrev = rnd.randint(0, 3)
    for r in range(3):
        if r < nrev:
            vals = [random.choice("ABCDE"), str(rnd.randint(1, 6)), random.choice("ABCDEF") + str(rnd.randint(1, 8)),
                    f"ECN-{rnd.randint(2019, 2026)}-{rnd.randint(1, 999):03d}", name(), date()]
            gt["revision"].append(vals)
            for k, v in enumerate(vals):
                T.text(X[k], Y[3 - r] - 2 * MM, v, s35 * (0.6 if len(v) > 9 else (0.8 if len(v) > 7 else 1)), align="center", w=colw[k])
    for k, v in enumerate(revh):
        T.text(X[k], Y[4] - 2 * MM, v, s35 * (0.85 if len(v) > 3 else 1), align="center", w=colw[k])
    roles = ["设计", "审核", "工艺", "批准"]
    people = {}
    for r, role in enumerate(roles):
        T.text(X[0], Y[5 + r] - 2 * MM, role, s35 * 0.85, align="center", w=colw[0])
        nm, dt = name(), date()
        people[role] = nm
        T.text(X[2], Y[5 + r] - 2 * MM, nm, s35, align="center", w=colw[2])
        T.text(X[3], Y[5 + r] - 2 * MM, dt, s35 * 0.85, align="center", w=colw[3])
        gt["title_block"][role] = nm
        gt["title_block"][role + "_日期"] = dt
    # remove inner vertical lines of the merged role column: (draw role cells merged by white-out not possible)
    T.text(X[4], Y[5] - 2 * MM, "标准化", s35 * 0.85, align="center", w=colw[4])
    std_nm = name()
    T.text(X[5], Y[5] - 2 * MM, std_nm, s35, align="center", w=colw[5])
    gt["title_block"]["标准化"] = std_nm
    # middle: material (big cell) + 图样标记/重量/比例 + 共 张 第 张
    mx0 = X[-1]
    mw = 50 * MM
    mat = random.choice(MATS)
    page.draw_rect(fitz.Rect(mx0, ty0, mx0 + mw, ty0 + 28 * MM), color=(0, 0, 0), width=0.35)
    T.text(mx0, ty0 + 17 * MM, mat, s7, align="center", w=mw)
    gt["title_block"]["材料"] = mat
    sub = [16.67 * MM, 16.67 * MM, 16.66 * MM]
    X2, Y2 = grid(page, mx0, ty0 + 28 * MM, sub, [7 * MM, 9 * MM])
    Y2 = list(Y2) + [Y2[-1] + 12 * MM]
    page.draw_rect(fitz.Rect(X2[0], Y2[2], X2[3], Y2[3]), color=(0, 0, 0), width=0.35)
    for k, v in enumerate(["图样标记", "重量", "比例"]):
        T.text(X2[k], Y2[1] - 2 * MM, v, s35 * 0.9, align="center", w=sub[k])
    wt = f"{rnd.uniform(0.2, 1500):.{rnd.choice([0, 1, 2])}f}"
    sc = random.choice(["1:1", "1:2", "1:5", "2:1", "1:10", "1:8", "1:4"])
    T.text(X2[1], Y2[2] - 3 * MM, wt, s35, align="center", w=sub[1])
    T.text(X2[2], Y2[2] - 3 * MM, sc, s35, align="center", w=sub[2])
    gt["title_block"]["重量"] = wt
    gt["title_block"]["比例"] = sc
    tot = rnd.randint(1, 12)
    no = rnd.randint(1, tot)
    T.text(X2[0], Y2[3] - 4 * MM, f"共 {tot} 张", s35, align="center", w=sub[0])
    T.text(X2[1], Y2[3] - 4 * MM, f"第 {no} 张", s35, align="center", w=sub[1] + sub[2])
    line(page, (X2[1], Y2[2]), (X2[1], Y2[3]))
    gt["title_block"]["共张数"] = str(tot)
    gt["title_block"]["第张"] = str(no)
    # right: company / title / drawing number
    rx0 = mx0 + mw
    rw = fx1 - rx0
    X3, Y3 = grid(page, rx0, ty0, [rw], [18 * MM, 20 * MM, 18 * MM])
    comp = random.choice(["华东重型机械有限公司", "北方传动设备厂", "精工减速机股份有限公司", "某某机械研究所", "江南齿轮制造有限公司"])
    title = random.choice(PREF) + random.choice(PARTS)
    dwg = f"{random.choice(['JS', 'GZ', 'HX', 'TD', 'ZL'])}{rnd.randint(10, 99)}-{rnd.randint(1, 20):02d}.{rnd.randint(1, 99):02d}-{rnd.randint(1, 999):03d}"
    T.text(rx0, Y3[1] - 6 * MM, comp, s5, align="center", w=rw)
    T.text(rx0, Y3[2] - 6 * MM, title, s7, align="center", w=rw)
    T.text(rx0, Y3[3] - 6 * MM, dwg, s5, align="center", w=rw)
    gt["title_block"].update({"单位": comp, "图名": title, "图号": dwg})
    # ---------------- BOM directly above the title block
    bcol = [8 * MM, 40 * MM, 44 * MM, 8 * MM, 38 * MM, 10 * MM, 12 * MM, 20 * MM]
    bh = ["序号", "代号", "名称", "数量", "材料", "单件", "总计", "备注"]
    nb = rnd.randint(3, 6)
    by0 = ty0 - (nb + 1) * 7 * MM
    Xb, Yb = grid(page, fx1 - sum(bcol), by0, bcol, [7 * MM] * (nb + 1))
    for i in range(nb):
        r = nb - 1 - i
        if rnd.random() < 0.6:
            code, nm = random.choice(STD_PARTS)
            nm = nm.format(a=random.choice([6, 8, 10, 12, 16, 20]), b=random.choice([20, 25, 30, 40, 50, 60]),
                           c=random.choice(["05", "06", "08", "10", "12"]))
            matv = random.choice(["35", "45", "65Mn", "GCr15", "8.8级", "丁腈橡胶", ""])
        else:
            code = f"{dwg[:-4]}-{rnd.randint(1, 99):02d}"
            nm = random.choice(PARTS)
            matv = random.choice(MATS)
        q = str(rnd.randint(1, 12))
        w1 = f"{rnd.uniform(0.01, 30):.2f}"
        w2 = f"{float(w1) * int(q):.2f}"
        rem = random.choice(["", "", "外购", "标准件", "配作"])
        vals = [str(i + 1), code, nm, q, matv, w1, w2, rem]
        gt["bom"].append(vals)
        for k, v in enumerate(vals):
            if v:
                T.text(Xb[k], Yb[r + 1] - 2 * MM, v, s35 * (0.85 if len(v) > 12 else 1), align="center", w=bcol[k])
    for k, v in enumerate(bh):
        T.text(Xb[k], Yb[nb + 1] - 2 * MM, v, s35, align="center", w=bcol[k])
    # ---------------- technical requirements (left bottom area)
    trx, tr_y = fx0 + 15 * MM, H - 95 * MM
    T.text(trx + 40 * MM, tr_y, "技术要求", s5)
    items = rnd.sample(TR_TPL, rnd.randint(4, 8))
    vals = dict(a=rnd.choice([220, 241, 260, 280]), b=rnd.choice([280, 300, 320]), c=rnd.choice([0.5, 1, 1.5, 2]),
                d=rnd.choice([1, 2, 3, 5]), e=rnd.choice(["m", "f", "c"]), f=rnd.choice(["H", "K", "L"]),
                g=rnd.choice([45, 50, 56, 58]), h=rnd.choice([52, 58, 62]), i=rnd.choice([0.8, 1.2, 1.5, 2.2]),
                j=rnd.choice([1.5, 2.0, 2.8]), k=rnd.choice([0.8, 1.6, 3.2]), l=rnd.choice([5, 8, 10]),
                m=rnd.choice([1, 2, 3]), n=rnd.choice([2.5, 6.3]), o=rnd.choice([1000, 1500, 3000]),
                p=rnd.choice([0.02, 0.03, 0.05]), q=rnd.choice(["A", "B"]), r=rnd.choice([600, 785, 930]))
    y = tr_y + 8 * MM
    for n, tpl in enumerate(items):
        s = f"{n + 1}. " + tpl.format(**vals)
        T.text(trx, y, s, s35)
        gt["tech"].append(s)
        y += 6.5 * MM
    # ---------------- gear parameter table (top right) on some pages
    if gear:
        gcol = [10 * MM, 40 * MM, 15 * MM, 25 * MM]
        params = [("法向模数", "mn", str(rnd.choice([2, 3, 4, 5, 6, 8, 10, 12, 16]))),
                  ("齿数", "z", str(rnd.randint(17, 99))), ("法向压力角", "αn", "20°"),
                  ("螺旋角", "β", f"{rnd.uniform(0, 20):.1f}°"), ("螺旋方向", "", random.choice(["左旋", "右旋"])),
                  ("变位系数", "x", f"{rnd.uniform(-0.5, 0.5):+.3f}"), ("精度等级", "", f"{rnd.choice([5, 6, 7, 8])}级"),
                  ("中心距", "a", f"{rnd.randint(80, 900)}±{rnd.choice([0.02, 0.03, 0.05])}"),
                  ("公法线长度", "W", f"{rnd.uniform(20, 200):.3f}"), ("跨测齿数", "k", str(rnd.randint(2, 9)))]
        gx0 = fx1 - sum(gcol)
        Xg, Yg = grid(page, gx0, fy0, gcol, [8 * MM] * (len(params) + 1))
        for k, v in enumerate(["序号", "名称", "代号", "数值"]):
            T.text(Xg[k], Yg[1] - 2.5 * MM, v, s35, align="center", w=gcol[k])
        for r, (nm, sym, val) in enumerate(params):
            for k, v in enumerate([str(r + 1), nm, sym, val]):
                if v:
                    T.text(Xg[k], Yg[r + 2] - 2.5 * MM, v, s35, align="center", w=gcol[k])
            gt["gear"].append([str(r + 1), nm, sym, val])
    # ---------------- simple views with dimensions
    cx, cy = fx0 + 60 * MM, fy0 + 70 * MM
    L, D1, D2 = rnd.randint(120, 200) * MM, rnd.randint(30, 60) * MM, rnd.randint(18, 28) * MM
    page.draw_rect(fitz.Rect(cx, cy - D1 / 2, cx + L * 0.6, cy + D1 / 2), color=(0, 0, 0), width=0.7)
    page.draw_rect(fitz.Rect(cx + L * 0.6, cy - D2 / 2, cx + L, cy + D2 / 2), color=(0, 0, 0), width=0.7)
    page.draw_line(fitz.Point(cx - 5 * MM, cy), fitz.Point(cx + L + 5 * MM, cy), color=(0, 0, 0), width=0.25, dashes="[6 2 1 2] 0")
    dy = cy + D1 / 2 + 12 * MM
    line(page, (cx, dy), (cx + L, dy), 0.25)
    line(page, (cx, cy + D1 / 2 + 2), (cx, dy + 3), 0.25)
    line(page, (cx + L, cy + D2 / 2 + 2), (cx + L, dy + 3), 0.25)
    lv = f"{L / MM:.0f}"
    T.text(cx, dy - 1.5 * MM, lv, s35, align="center", w=L)
    d1 = f"Ø{D1 / MM:.0f}{random.choice(['h7', 'g6', 'k6', 'f7', 'js6'])}"
    T.text(cx + 12 * MM, cy - 2 * MM, d1, s35)
    T.text(cx + L * 0.6 + 8 * MM, cy - 2 * MM, f"Ø{D2 / MM:.0f}", s35)
    T.text(cx + L * 0.6 + 8 * MM + 18 * MM, cy - 4 * MM, f"+0.0{rnd.randint(10, 60)}", s35 * 0.6)
    T.text(cx + L * 0.6 + 8 * MM + 18 * MM, cy + 0.5 * MM, f"+0.0{rnd.randint(1, 9)}", s35 * 0.6)
    T.text(cx + L * 0.3, cy - D1 / 2 - 8 * MM, random.choice(["Ra 1.6", "Ra 3.2", "Ra 0.8"]), s35 * 0.8)
    T.text(cx + 5 * MM, cy - D1 / 2 - 18 * MM, random.choice(["A-A", "主视图", "B向"]), s5)
    T.commit()
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="samples/synthetic_cn")
    ap.add_argument("--outline", action="store_true", help="also write the outlined-text (SHX-like) variant")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import json
    for variant in ([False, True] if a.outline else [False]):
        random.seed(a.seed)
        rnd = random.Random(a.seed)
        doc = fitz.open()
        gts = []
        for i in range(a.n):
            gts.append(make_page(doc, rnd, variant, gear=(i % 2 == 0)))
        fn = os.path.join(a.out, "cn_gb_drawings" + ("_outlined" if variant else "") + ".pdf")
        doc.save(fn)
        json.dump(gts, open(fn[:-4] + "_gt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", fn)


if __name__ == "__main__":
    main()
