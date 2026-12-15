"""Map PDF content-stream objects (painted paths, glyphs) to page elements, so that a subset of
elements can be re-rendered exactly (used for 'clean' view crops).

- painted-path operators (S, f, B, ...) are 1:1 and in order with page.get_drawings() -> path_id of segments
- glyphs: character codes of text-showing operators, decoded through ToUnicode, are 1:1 and in order with
  page.get_texttrace() characters; each trace character is matched to a pipeline text span (dict spans) by bbox.
All mappings are validated; if a validation fails the page is reported as unsupported and callers fall back.
"""
from __future__ import annotations
import re
import numpy as np
import pymupdf

WS = b"\x00\t\n\x0c\r "
DELIM = b"()<>[]{}/%"


def tokenize(data):
    toks = []
    i, n = 0, len(data)
    while i < n:
        c = data[i]
        if c in WS:
            i += 1; continue
        if c == 0x25:
            j = i
            while j < n and data[j] not in b"\r\n":
                j += 1
            i = j; continue
        if c == 0x28:
            depth, j = 1, i + 1
            while j < n and depth:
                if data[j] == 0x5C:
                    j += 2; continue
                if data[j] == 0x28:
                    depth += 1
                elif data[j] == 0x29:
                    depth -= 1
                j += 1
            toks.append(("str", i, j)); i = j; continue
        if c == 0x3C and i + 1 < n and data[i + 1] == 0x3C:
            toks.append(("delim", i, i + 2)); i += 2; continue
        if c == 0x3E and i + 1 < n and data[i + 1] == 0x3E:
            toks.append(("delim", i, i + 2)); i += 2; continue
        if c == 0x3C:
            j = data.find(b">", i)
            j = n if j < 0 else j + 1
            toks.append(("hex", i, j)); i = j; continue
        if c in b"[]{}":
            toks.append(("delim", i, i + 1)); i += 1; continue
        if c == 0x2F:
            j = i + 1
            while j < n and data[j] not in WS and data[j] not in DELIM:
                j += 1
            toks.append(("name", i, j)); i = j; continue
        j = i
        while j < n and data[j] not in WS and data[j] not in DELIM:
            j += 1
        t = data[i:j]
        kind = "num" if re.fullmatch(rb"[+-]?(\d+\.?\d*|\.\d+)", t) else "op"
        toks.append((kind, i, j))
        i = j
    return toks


def _string_bytes(data, t):
    raw = data[t[1]:t[2]]
    if t[0] == "hex":
        h = bytes(c for c in raw[1:-1] if chr(c) in "0123456789abcdefABCDEF")
        if len(h) % 2:
            h += b"0"
        return bytes.fromhex(h.decode())
    s = raw[1:-1]; out = bytearray(); i = 0
    while i < len(s):
        c = s[i]
        if c == 0x5C:
            i += 1
            if i >= len(s):
                break
            e = s[i]
            mp = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
            if e in mp:
                out.append(mp[e]); i += 1
            elif 0x30 <= e <= 0x37:
                o = 0; k = 0
                while k < 3 and i < len(s) and 0x30 <= s[i] <= 0x37:
                    o = o * 8 + s[i] - 0x30; i += 1; k += 1
                out.append(o & 255)
            elif e in (10, 13):
                i += 1
                if e == 13 and i < len(s) and s[i] == 10:
                    i += 1
            else:
                out.append(e); i += 1
        else:
            out.append(c); i += 1
    return bytes(out)


def _parse_cmap(b):
    m = {}
    s = b.decode("latin1")
    for sec in re.findall(r"beginbfchar(.*?)endbfchar", s, re.S):
        for a, c in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", sec):
            m[int(a, 16)] = bytes.fromhex(c).decode("utf-16-be", "replace")
    for sec in re.findall(r"beginbfrange(.*?)endbfrange", s, re.S):
        for a, b2, c in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", sec):
            a, b2, c = int(a, 16), int(b2, 16), int(c, 16)
            for k in range(a, b2 + 1):
                m[k] = chr(c + k - a)
        for a, b2, arr in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]", sec, re.S):
            a = int(a, 16)
            for j, c in enumerate(re.findall(r"<([0-9A-Fa-f]+)>", arr)):
                m[a + j] = bytes.fromhex(c).decode("utf-16-be", "replace")
    return m


PAINT = (b"S", b"s", b"f", b"f*", b"F", b"B", b"B*", b"b", b"b*")
SHOW = (b"Tj", b"TJ", b"'", b'"')


class PageObjects:
    """Content-stream objects of one page."""

    def __init__(self, path, page_index):
        self.path, self.page_index = path, page_index
        doc = pymupdf.open(path)
        page = doc[page_index]
        self.rotation = page.rotation
        self.data = page.read_contents()
        self.xrefs = page.get_contents()
        fonts = {}
        for fo in page.get_fonts(full=True):
            xref, typ, name = fo[0], fo[2], fo[4]
            cm = None
            tu = doc.xref_get_key(xref, "ToUnicode")
            if tu[0] == "xref":
                cm = _parse_cmap(doc.xref_stream(int(tu[1].split()[0])))
            fonts[name] = dict(type=typ, cmap=cm)
        self.fonts = fonts
        self.toks = tokenize(self.data)
        data = self.data
        S = lambda t: data[t[1]:t[2]]
        self.draws = []          # token index of each painting operator (order = get_drawings order)
        self.glyphs = []         # dict(tok, code, font) per character code in order
        operands = []
        curfont = None
        clip = False
        for i, t in enumerate(self.toks):
            if t[0] != "op":
                operands.append(t); continue
            o = S(t)
            if o in (b"W", b"W*"):
                clip = True
            elif o in PAINT or o == b"n":
                if not (o == b"n" and clip):
                    self.draws.append(i)
                clip = False
            elif o == b"Tf":
                for op in operands:
                    if op[0] == "name":
                        curfont = S(op)[1:].decode()
            elif o in SHOW:
                typ = fonts.get(curfont, {}).get("type")
                for op in operands:
                    if op[0] in ("str", "hex"):
                        b = _string_bytes(data, op)
                        codes = ([int.from_bytes(b[k:k + 2], "big") for k in range(0, len(b) - 1, 2)]
                                 if typ == "Type0" else list(b))
                        for c in codes:
                            self.glyphs.append(dict(tok=i, code=c, font=curfont))
            operands = []
        self.n_drawings = len(page.get_drawings())
        tt = page.get_texttrace()
        self.trace_chars = [c for t in tt for c in t["chars"]]
        self.ok = (len(self.draws) == self.n_drawings) and (len(self.glyphs) == len(self.trace_chars)) and not self.rotation
        self.problems = []
        if len(self.draws) != self.n_drawings:
            self.problems.append(f"paint ops {len(self.draws)} != drawings {self.n_drawings}")
        if len(self.glyphs) != len(self.trace_chars):
            self.problems.append(f"glyphs {len(self.glyphs)} != texttrace chars {len(self.trace_chars)}")
        if self.rotation:
            self.problems.append("rotated page")
        self.glyph_unicode_ok = 0
        for g, c in zip(self.glyphs, self.trace_chars):
            u = self._unicode(g)
            if u is not None and len(u) >= 1 and ord(u[0]) == c[0]:
                self.glyph_unicode_ok += 1
        if self.glyphs and self.glyph_unicode_ok < 0.98 * len(self.glyphs):
            self.ok = False
            self.problems.append(f"glyph unicode mismatch {self.glyph_unicode_ok}/{len(self.glyphs)}")
        # rawdict spans (dict order) with characters
        self.spans = []
        rd = page.get_text("rawdict")
        for b in rd.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b["lines"]:
                for sp in ln["spans"]:
                    if sp.get("chars") and "".join(ch["c"] for ch in sp["chars"]).strip():
                        self.spans.append(sp)
        doc.close()

    def _unicode(self, g):
        f = self.fonts.get(g["font"], {})
        cm = f.get("cmap")
        u = cm.get(g["code"]) if cm else None
        if u is None and f.get("type") != "Type0":
            try:
                u = bytes([g["code"]]).decode("cp1252")
            except Exception:
                u = None
        return u

    # ------------------------------------------------------------------ rendering a subset
    def render_subset(self, keep_draws, keep_glyphs, dpi):
        """Render the page keeping only painted paths with index in keep_draws (set of drawing indices) and
        glyphs with index in keep_glyphs (set of glyph indices). Other painted paths become 'n' (path discarded,
        so clipping paths are unaffected); other glyphs are shown in invisible text rendering mode."""
        data = self.data
        edits = []   # (start, end, replacement)
        for k, ti in enumerate(self.draws):
            if k not in keep_draws:
                t = self.toks[ti]
                edits.append((t[1], t[2], b"n"))
        hidden = [g for gi, g in enumerate(self.glyphs) if gi not in keep_glyphs]
        shown = [g for gi, g in enumerate(self.glyphs) if gi in keep_glyphs]
        shown_toks = {g["tok"] for g in shown}
        done = set()
        for g in hidden:
            ti = g["tok"]
            if ti in shown_toks:
                # a show operator mixing kept and hidden glyphs: keep it visible (rare; reported)
                self.problems.append("mixed show operator kept visible")
                continue
            if ti in done:
                continue
            done.add(ti)
            t = self.toks[ti]
            edits.append((t[1], t[1], b"3 Tr "))
            edits.append((t[2], t[2], b" 0 Tr"))
        edits.sort(key=lambda e: (e[0], e[1]))
        out = []
        last = 0
        for a, b, r in edits:
            out.append(data[last:a]); out.append(r); last = b
        out.append(data[last:])
        new = b"".join(out)
        doc = pymupdf.open(self.path)
        page = doc[self.page_index]
        xs = page.get_contents()
        doc.update_stream(xs[0], new)
        for x in xs[1:]:
            doc.update_stream(x, b" ")
        pix = page.get_pixmap(dpi=int(round(dpi)), alpha=False, colorspace=pymupdf.csRGB)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
        doc.close()
        return img


def map_trace_chars_to_spans(po: PageObjects):
    """glyph index -> span index (index into po.spans, which follows dict order == pipeline page.texts order).
    returns array of span index per glyph (-1 if unmatched)."""
    spans = po.spans
    sb = [np.array(sp["bbox"], float) for sp in spans]
    out = np.full(len(po.trace_chars), -1, int)
    span_chars = [[np.array(ch["bbox"], float) for ch in sp["chars"]] for sp in spans]
    allc = [(si, b) for si, bs in enumerate(span_chars) for b in bs]
    for gi, c in enumerate(po.trace_chars):
        cb = np.array(c[3], float)
        cx, cy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
        best, bd = -1, np.inf
        for si, b in enumerate(sb):
            if b[0] - 0.5 <= cx <= b[2] + 0.5 and b[1] - 0.5 <= cy <= b[3] + 0.5:
                d = abs((b[1] + b[3]) / 2 - cy)
                if d < bd:
                    best, bd = si, d
        if best < 0 and allc:
            # whitespace / odd glyph boxes: nearest character box (same baseline)
            dd = []
            for si, b in allc:
                dx = max(0.0, max(b[0], cb[0]) - min(b[2], cb[2]))
                dy = abs((b[1] + b[3]) / 2 - cy)
                dd.append((dx + 3 * dy, si))
            d0, si = min(dd)
            if d0 <= 6.0:
                best = si
        out[gi] = best
    return out
