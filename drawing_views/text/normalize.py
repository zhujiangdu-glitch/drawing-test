"""Text normalisation shared by recognition, structuring and evaluation."""
from __future__ import annotations
import re
import unicodedata

_PUNCT = str.maketrans({
    "，": ",", "。": ".", "．": ".", "：": ":", "；": ";", "（": "(", "）": ")", "【": "[", "】": "]",
    "～": "~", "〜": "~", "－": "-", "—": "-", "–": "-", "‐": "-", "−": "-", "﹣": "-",
    "×": "X", "✕": "X", "╳": "X",
    "ø": "Ø", "⌀": "Ø", "Φ": "Ø", "φ": "Ø", "ϕ": "Ø", "ф": "Ø", "Ф": "Ø",
    "⩾": "≥", "≧": "≥", "⩽": "≤", "≦": "≤",
    "µ": "μ", "º": "°", "˚": "°", "″": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "′": "'",
    "／": "/", "＋": "+", "＝": "=", "　": " ", "Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V",
    "Ⅵ": "VI", "Ⅶ": "VII", "Ⅷ": "VIII", "Ⅸ": "IX", "Ⅹ": "X",
})


def canon(s: str) -> str:
    """canonical form used for voting and for evaluation: width/punctuation/symbol variants unified,
    whitespace removed. (Case and CJK characters are kept: 'mn' != 'Mn', '粗' != '租'.)"""
    if not s:
        return ""
    s = s.translate(_PUNCT)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_PUNCT)
    return re.sub(r"\s+", "", s)


_FW = {chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)}
_FW.update({"　": " "})
_FWT = str.maketrans(_FW)


def tidy(s: str) -> str:
    """light output normalisation (keeps Chinese punctuation, normalises full-width ASCII and symbol
    variants that OCR produces for the same glyph)."""
    if not s:
        return ""
    s = s.translate(_FWT)
    s = s.replace("≧", "≥").replace("≦", "≤").replace("⩾", "≥").replace("⩽", "≤").replace("µ", "μ")
    s = s.replace("º", "°").replace("˚", "°")
    s = re.sub(r"\s{2,}", " ", s).strip()
    # letter o/O used for a zero in front of a decimal point ('RPo.2' -> 'RP0.2'; 'No.2' is kept)
    s = re.sub(r"(?<![Nn])(?<=[A-Za-z0-9])[oO](?=[.]\d)", "0", s)
    s = re.sub(r"(?<![A-Za-z])[oO](?=[.]\d)", "0", s)
    # a digit 0 between two capital letters is the letter O ('ALL0Y' -> 'ALLOY')
    s = re.sub(r"(?<=[A-Z]{2})0(?=[A-Z])|(?<=[A-Z])0(?=[A-Z]{2})", "O", s)
    # hole call-outs: 'nX' + diameter read as zero: '2X0.201 THRU' / '4X06.6 HOLES' -> '2XØ.201' / '4XØ6.6'
    s = re.sub(r"(\b\d+\s*[Xx×]\s*)0(\.?\d+(?:\.\d+)?)(?=\s*(?:THRU|HOLES?|DEEP|通孔|深|↧))", r"\1Ø\2", s)
    return s


DIA_CHARS = "Ø⌀øΦφϕфФ"
# characters OCR typically produces for a diameter sign in front of a dimension
_DIA_LIKE = r"[@$Ø⌀øΦφϕфФ¢©0OoQ]"
_FIT = r"[A-HJ-NP-Za-hj-np-z]{1,2}\d{1,2}"


def fix_dimension(s: str) -> str:
    """dimension-context repairs (only applied to annotation text inside views):
    '@240p6' / '$300s6' -> 'Ø240p6'; stray brackets of stacked tolerances; 'R 5' -> 'R5'."""
    t = tidy(s)
    m = re.match(r"^\s*([@$¢©]|[Ø⌀øΦφϕфФ])\s*(\d+(?:\.\d+)?)(.*)$", t)
    if m:
        t = "Ø" + m.group(2) + m.group(3)
    # a dimension never starts with '0' followed by more digits: '032g6' / '0195' -> 'Ø32g6' / 'Ø195'
    m = re.match(r"^0(\d{2,}(?:\.\d+)?)((?:[A-Za-z]{1,2}\d{1,2})?(?:\(.*)?)$", t)
    if m:
        t = "Ø" + m.group(1) + m.group(2)
    t = re.sub(r"^([RrMm])\s+(\d)", r"\1\2", t)
    t = t.replace("+-", "±")
    return t


NUM_RE = re.compile(r"^[+\-±]?\d+(?:\.\d+)?$")
TOL_RE = re.compile(r"^[+\-±]?\s*\d*\.?\d+$|^0$")


def numeric_fix(s: str) -> str:
    """for cells/columns known to be numeric: common letter/digit confusions."""
    t = tidy(s).replace(" ", "")
    if not t:
        return t
    tr = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1", "i": "1", "Z": "2",
                        "S": "5", "s": "5", "B": "8", "g": "9", "q": "9", ",": ".", "，": ".", "。": "."})
    cand = t.translate(tr)
    if re.fullmatch(r"[+\-±]?\d+(?:\.\d+)?°?", cand):
        return cand
    return t
