"""GB / mechanical-drawing domain lexicon and constrained correction.

Correction is *constrained*: it only runs on low-confidence recognitions, only replaces a window
of the recognised string by a lexicon entry when the edit distance is small relative to the entry
length, and never invents text where nothing was recognised. Every change is logged so the caller
can report it.  Extend the lists (or put one term per line in lexicon_user.txt next to this file).
"""
from __future__ import annotations
import os
import re
from functools import lru_cache

TITLE_FIELDS = """
标记 处数 分区 更改文件号 签名 签字 年月日 日期 设计 制图 绘图 描图 校对 校核 校描 审核 审定 审查 工艺 标准化 批准 会签
主管设计 设计者 日期 阶段标记 图样标记 重量 比例 共 张 第 张 页 共1张 第1张 材料 材料标记 图号 图名 名称 代号 数量 单位
单件 总计 备注 序号 质量 件数 借通用件登记 旧底图总号 底图总号 签字 描校 校描 装订号 标准件 外购件 产品型号 零件图号
零件名称 部件名称 文件号 版次 页次 替代 被替代 图幅 比例尺
"""
BOM = """
序号 代号 名称 数量 材料 单件 总计 重量 备注 规格 型号 标准号 零件号 件号 图号 单重 总重 来源 外购 自制 标准件
"""
REVISION = """
标记 处数 分区 更改文件号 签名 年月日 更改单号 更改内容 修改 版本 修订 变更 变更内容 变更单号 更改标记 更改人 日期
"""
GEAR = """
圆柱外齿轮特性 圆柱齿轮特性 齿轮参数 齿轮特性 法向模数 模数 端面模数 齿数 法向齿形角 齿形角 压力角 法向压力角 齿顶高系数 法向齿顶高系数
顶隙系数 法向顶隙系数 分度圆螺旋角 螺旋角 螺旋方向 旋向 左旋 右旋 变位系数 径向变位系数 精度等级 精度制 齿距累积总偏差 齿廓总偏差
单个齿距偏差 螺旋线总偏差 径向跳动 中心距 中心距及其极限偏差 相配齿轮图号 相配齿轮齿数 配对齿轮 有效渐开线起始圆直径 公法线名义值
公法线长度 公法线上偏差 公法线下偏差 跨测齿数 跨齿数 齿厚 分度圆直径 齿顶圆直径 齿根圆直径 量柱直径 跨棒距 齿宽 检验项目 公差值
齿向修形 齿顶修缘 齿形 齿向 鼓形量 齿廓 渐开线 花键 渐开线花键
"""
TECH = """
技术要求 技术条件 未注倒角 未注圆角 未注公差 未注形位公差 未注尺寸公差 线性尺寸 未注公差按 形状和位置 形状和位置的未注公差 锐边倒钝
棱边倒钝 去除毛刺 去毛刺 锐角倒钝 调质处理 调质硬度 淬火 回火 正火 退火 渗碳 渗碳淬火 渗氮 氮化 高频淬火 表面淬火 感应淬火 喷丸
喷丸处理 发黑 发蓝 镀锌 镀铬 磷化 钝化 涂漆 防锈 防锈处理 时效处理 去应力退火 有效硬化层深度 硬化层深度 齿面硬度 齿芯硬度 心部硬度
表面硬度 硬度 机械性能 力学性能 抗拉强度 屈服强度 伸长率 断面收缩率 冲击功 冲击吸收功 超声波探伤 磁粉探伤 渗透探伤 射线探伤 探伤
探伤质量等级 内部不允许有 白点 裂纹 粗晶 疏松 过热 夹渣 气孔 缩孔 砂眼 影响强度 超标缺陷 不允许有裂纹存在 锻件 锻件须符合
锻件供货技术条件 铸件 铸造圆角 拔模斜度 焊接 焊缝 未注焊缝 热处理 精加工 粗加工 半精加工 磨削 研磨 滚齿 磨齿 剃齿 插齿 齿面
齿部 齿轮端面 齿形棱边 齿顶 沿齿长 倒圆 倒角 圆角 粗糙度 表面粗糙度 其余 其余均为 全部 标准规定 应符合 要求 图示 对齿 键槽
输出 输入 中心孔 螺纹 退刀槽 砂轮越程槽 配作 配钻 装配 动平衡 静平衡 平衡等级 清洗 去油 包装 标记 打标 刻字 不得 允许 不允许
平面度 直线度 圆度 圆柱度 平行度 垂直度 同轴度 对称度 位置度 圆跳动 全跳动 倾斜度 线轮廓度 面轮廓度 基准 尺寸公差 形位公差
几何公差 极限偏差 公差等级 配合 过盈 间隙 质量等级 级要求 级精度 处理 进行 后进行 须 按 及 和 其他 有效 硬化
"""
VIEW_LABELS = """
主视图 俯视图 左视图 右视图 仰视图 后视图 局部视图 局部放大 放大 向视图 剖视图 断面图 旋转剖 阶梯剖 半剖 全剖 局部剖 斜视图
展开 剖面 截面 比例 局部 视图 向 SECTION VIEW DETAIL SCALE FRONT TOP SIDE LEFT RIGHT BOTTOM ISOMETRIC AUXILIARY
"""
MATERIALS = """
Q195 Q215 Q235 Q235A Q235B Q235C Q275 Q345 Q345B Q355 Q355B Q390 Q420 08F 10 15 20 25 30 35 40 45 50 55 60 65Mn
15Cr 20Cr 40Cr 45Cr 20CrMo 35CrMo 42CrMo 42CrMo4 20CrMnTi 20CrMnMo 20CrNiMo 20CrNi2Mo 17CrNiMo6 18CrNiMo7-6
20Cr2Ni4 12Cr2Ni4 20MnCr5 16MnCr5 38CrMoAl 38CrMoAlA 40CrNi 40CrNiMo 40CrNiMoA 34CrNiMo6 30CrMnSi 30CrMnSiA
GCr15 GCr15SiMn 60Si2Mn 50CrVA 65Mn 9SiCr CrWMn Cr12 Cr12MoV Cr12Mo1V1 W18Cr4V W6Mo5Cr4V2 H13 4Cr5MoSiV1
3Cr2W8V 5CrNiMo 5CrMnMo 1Cr13 2Cr13 3Cr13 4Cr13 1Cr17 1Cr18Ni9 1Cr18Ni9Ti 0Cr18Ni9 06Cr19Ni10 022Cr19Ni10
06Cr17Ni12Mo2 022Cr17Ni12Mo2 304 304L 316 316L 321 410 420 430 HT100 HT150 HT200 HT250 HT300 HT350 QT400-15
QT400-18 QT450-10 QT500-7 QT600-3 QT700-2 QT800-2 ZG200-400 ZG230-450 ZG270-500 ZG310-570 ZG340-640
ZG35CrMo ZG42CrMo ZL101 ZL102 ZL104 2A12 2A14 5A06 6061 6061-T6 6063 7075 7075-T6 H62 H68 HPb59-1 QSn6.5-0.1
ZCuSn10P1 ZCuSn5Pb5Zn5 ZCuAl10Fe3 QAl9-4 T2 T3 PA6 PA66 POM PTFE ABS 尼龙 聚四氟乙烯 橡胶 毛毡 石棉 铸铁 球墨铸铁
灰铸铁 铸钢 碳钢 合金钢 不锈钢 铝合金 黄铜 青铜 紫铜
"""
STANDARDS = """
GB GB/T JB JB/T HG/T YB/T QC/T SH/T NB/T ISO DIN ANSI ASME JIS
GB/T1804 GB/T1184 GB/T1800 GB/T1801 GB/T131 GB/T4459 GB/T4459.5 GB/T10095 GB/T10095.1 GB/T10095.2 GB/T3478
GB/T145 GB/T196 GB/T197 GB/T3 GB/T5796 GB/T1095 GB/T1096 GB/T1144 GB/T699 GB/T3077 GB/T1220 GB/T9439 GB/T1348
GB/T11352 GB/T5216 GB/T6402 GB/T3480 GB/T6414 GB/T19804 GB/T12361 GB/T5000 JB/T5000 JB/T5000.15 JB/T5000.8
JB/T5000.12 JB/T5000.13 JB/T6395 JB/T4730 GB/T4162 GB/T7233 GB/T15822 GB/T17879 GB/T8539 GB/T5677
"""
ENGLISH = """
TOLERANCES UNLESS OTHERWISE SPECIFIED DIMENSIONS ARE IN MILLIMETERS INCHES MATERIAL FINISH DRAWN CHECKED APPROVED
DATE SCALE SHEET SIZE REV REVISION REVISIONS DESCRIPTION TITLE DWG NO PART NUMBER QTY ITEM WEIGHT ANGLES BREAK
ALL SHARP EDGES REMOVE BURRS DEBURR NOTES THK TYP CHAMFER FILLET RADIUS DIAMETER THRU DEEP HOLE THREAD
"""


def _load_user():
    p = os.path.join(os.path.dirname(__file__), "lexicon_user.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return []


@lru_cache(maxsize=1)
def terms():
    cats = dict(title=TITLE_FIELDS, bom=BOM, revision=REVISION, gear=GEAR, tech=TECH, view=VIEW_LABELS,
                material=MATERIALS, standard=STANDARDS, english=ENGLISH)
    out = {}
    for c, block in cats.items():
        for t in block.split():
            out.setdefault(t, c)
    for t in _load_user():
        out.setdefault(t, "user")
    return out


MATERIAL_RE = re.compile(r"^(?:Q\d{3}[A-E]?|\d{1,2}(?:Cr|Mn|Ni|Mo|Si|V|Ti|Al|W|B)[A-Za-z0-9\-]*|[1-9]\d?(?:Cr|Mn)\w*|HT\d{3}|QT\d{3}-\d+|"
                         r"ZG\w+|GCr\w+|[0-9]{2}|[0-9]{1,3}Cr\d+\w*|\d{3}L?|ZL\d{3}|[2-7]A\d{2}|\d{4}(?:-T\d)?|H\d{2}|T[23])$")
STD_RE = re.compile(r"(GB|JB|HG|YB|QC|SH|NB)\s*[/／]?\s*T?\s*(\d{2,6}(?:\.\d{1,3})?)")


def edit_distance(a, b, cap=None):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if cap is not None and abs(la - lb) > cap:
        return cap + 1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        mn = cur[0]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
            mn = min(mn, cur[j])
        if cap is not None and mn > cap:
            return cap + 1
        prev = cur
    return prev[lb]


def _is_cjk(ch):
    return "\u4e00" <= ch <= "\u9fff"


def correct(text, conf, threshold=0.93, categories=None, whole_only=False):
    """return (new_text, changes). Only CJK terms of >=3 chars (or whole-string matches for 2-char
    field labels / any-length material grades) are used, with edit distance <= len//4 (min 1)."""
    if not text or conf >= threshold:
        return text, []
    lex = terms()
    changes = []
    t = text
    s = t.replace(" ", "")
    # 1) whole-string match (cell labels, materials, view labels)
    best = None
    for term, cat in lex.items():
        if categories and cat not in categories:
            continue
        L = len(term)
        if abs(L - len(s)) > max(1, L // 4) or L < 2:
            continue
        if not any(ch in s for ch in term):
            continue
        cap = max(1, L // 4) if L >= 4 else (1 if any(_is_cjk(c) for c in term) and L >= 2 else 0)
        if cap == 0:
            continue
        d = edit_distance(s, term, cap)
        if d == 0:
            return text, []
        if 0 < d <= cap:
            if best is None or d < best[0]:
                best = (d, term, cat, 1)
            elif d == best[0] and term != best[1]:
                best = (d, best[1], best[2], best[3] + 1)
    if best is not None and best[3] > 1:
        changes.append(dict(kind="lexicon_ambiguous", before=text, after=None, dist=best[0]))
        best = None
    if best is not None:
        changes.append(dict(kind="lexicon_whole", before=text, after=best[1], category=best[2], dist=best[0]))
        return best[1], changes
    if whole_only:
        return text, changes
    # 2) window match for CJK phrases >= 4 chars inside longer lines
    cs = list(t)
    for term, cat in sorted(lex.items(), key=lambda kv: -len(kv[0])):
        if categories and cat not in categories:
            continue
        L = len(term)
        if L < 4 or not all(_is_cjk(c) for c in term):
            continue
        cur = "".join(cs)
        if term in cur:
            continue
        hits = sum(1 for ch in set(term) if ch in cur)
        if hits < L - max(1, L // 4):
            continue
        cap = max(1, L // 4)
        bestw = None
        for i in range(0, max(1, len(cur) - L + 2)):
            for LL in (L, L - 1, L + 1):
                w = cur[i:i + LL]
                if len(w) < L - 1:
                    continue
                if not all(_is_cjk(c) for c in w):
                    continue
                if w in lex or any(t2 in cur[max(0, i - 3):i + LL + 3] for t2 in _near_terms(w, lex)):
                    continue
                d = edit_distance(w, term, cap)
                if 0 < d <= cap and (bestw is None or d < bestw[0]):
                    bestw = (d, i, LL)
        if bestw:
            d, i, LL = bestw
            before = cur[i:i + LL]
            cs = list(cur[:i] + term + cur[i + LL:])
            changes.append(dict(kind="lexicon_window", before=before, after=term, category=cat, dist=d))
    return "".join(cs), changes


def _near_terms(w, lex):
    """lexicon terms that overlap the window (a window that is part of a valid term is left alone)."""
    return [t for t in lex if len(t) >= 2 and (w in t or t in w)]


def prefer_candidate(cands, threshold=0.93):
    """if one of the ensemble candidates is (or contains) a lexicon term and the winner is not,
    return that candidate text."""
    lex = terms()
    best = None
    for t, c, src in cands:
        tt = t.replace(" ", "")
        if tt in lex and (best is None or c > best[1]):
            best = (t, c)
    return best


GEAR_SYMBOLS = {
    "法向模数": "mn", "端面模数": "mt", "模数": "m", "齿数": "z", "法向齿形角": "αn", "法向压力角": "αn", "齿形角": "α",
    "压力角": "α", "法向齿顶高系数": "h*an", "齿顶高系数": "h*a", "法向顶隙系数": "c*n", "顶隙系数": "c*",
    "分度圆螺旋角": "β", "螺旋角": "β", "变位系数": "x", "径向变位系数": "x", "法向变位系数": "xn",
    "齿距累积总偏差": "Fp", "齿廓总偏差": "Fα", "单个齿距偏差": "±fpt", "螺旋线总偏差": "Fβ", "径向跳动": "Fr",
    "中心距": "a", "公法线名义值": "W", "公法线长度": "W", "公法线上偏差": "Ebns", "公法线下偏差": "Ebni",
    "跨测齿数": "k", "跨齿数": "k", "齿宽": "b", "分度圆直径": "d", "齿顶圆直径": "da", "齿根圆直径": "df",
}
_GREEK_LIKE = str.maketrans({"α": "a", "β": "b", "ß": "b", "γ": "y", "*": "", "x": "x", "×": "x", " ": ""})


def gear_symbol(name, code):
    """parameter-name -> standard symbol, applied only when the OCR'd symbol is the same up to case /
    Greek-Latin look-alikes / a dropped superscript asterisk (never invents a symbol)."""
    from .normalize import canon
    sym = GEAR_SYMBOLS.get(canon(name))
    if not sym or not code:
        return code
    a = canon(code).lower().translate(_GREEK_LIKE)
    b = sym.lower().translate(_GREEK_LIKE)
    if a == b or a.replace("x", "") == b.replace("x", ""):
        return sym
    return code


def repair_standard_prefix(s):
    """'B/T5000.15' -> 'JB/T5000.15' when exactly one lexicon standard fits."""
    lex = terms()

    def rep(m):
        num = m.group(1)
        opts = [p for p in ("GB/T", "JB/T", "HG/T", "YB/T", "QC/T") if (p + num) in lex or (p + num.split(".")[0]) in lex]
        return (opts[0] + num) if len(opts) == 1 else m.group(0)
    return re.sub(r"(?<![A-Z])B\s*/\s*T\s*(\d{2,6}(?:\.\d{1,3})?)", rep, s)


def normalize_standard(s):
    """'GB／T 1804-m' / 'GBT1804' -> 'GB/T1804' spelling (spacing kept minimal)."""
    def rep(m):
        full = m.group(0)
        has_t = "T" in full[2:]
        return m.group(1) + ("/T" if has_t else "") + m.group(2)
    s = repair_standard_prefix(STD_RE.sub(rep, s))
    # tolerance classes: GB/T 1804 uses lower-case f/m/c/v, GB/T 1184 upper-case H/K/L
    s = re.sub(r"(GB/T\s*1804\s*-\s*)([FMCV])\b", lambda m: m.group(1) + m.group(2).lower(), s)
    s = re.sub(r"(GB/T\s*1184\s*-\s*)([hkl])\b", lambda m: m.group(1) + m.group(2).upper(), s)
    s = re.sub(r"\b(SHEET\s*\d+\s*)[0O]F(\s*\d+)", r"\1OF\2", s)
    return s
