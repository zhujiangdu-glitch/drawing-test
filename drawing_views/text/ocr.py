"""OCR engine: PP-OCR (v4/v5/v6) ONNX models through RapidOCR, all small/mobile models (no LLM/VLM).

* detection: PP-OCRv5 mobile detector (DBNet) on page regions
* recognition ensemble: several recognisers x image variants, candidate voting with confidence;
  low-confidence lines are escalated to the PP-OCRv5 server recogniser (still a ~80 MB CRNN-style
  model, not a large model).
"""
from __future__ import annotations
import os
import re
import threading
import numpy as np
import cv2
from . import preprocess as P
from .normalize import canon

_LOCK = threading.Lock()
CHAR_FUSION = False   # per-position voting of equal-length candidates (off: produced hybrids)
_ENGINES = {}


def _make(det_or_rec, version, model_type):
    from rapidocr import RapidOCR, ModelType, OCRVersion
    ver = {"PP-OCRv4": OCRVersion.PPOCRV4, "PP-OCRv5": OCRVersion.PPOCRV5, "PP-OCRv6": OCRVersion.PPOCRV6}[version]
    mt = {"mobile": ModelType.MOBILE, "server": ModelType.SERVER, "tiny": ModelType.TINY,
          "small": ModelType.SMALL, "medium": ModelType.MEDIUM}[model_type]
    nthreads = int(os.environ.get("DV_OCR_THREADS", "0") or 0)
    params = {"Global.log_level": "error", "Global.max_side_len": 8000, "Global.min_side_len": 8,
              "Global.use_cls": False,
              "Det.ocr_version": ver if det_or_rec == "det" else OCRVersion.PPOCRV5,
              "Det.model_type": mt if det_or_rec == "det" else ModelType.MOBILE,
              "Rec.ocr_version": ver if det_or_rec == "rec" else OCRVersion.PPOCRV5,
              "Rec.model_type": mt if det_or_rec == "rec" else ModelType.MOBILE,
              "Det.box_thresh": 0.45, "Det.unclip_ratio": 1.7, "Det.limit_type": "max",
              "Det.limit_side_len": 8000}
    if nthreads > 0:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = nthreads
    return RapidOCR(params=params)


def engine(kind, version, model_type):
    key = (kind, version, model_type)
    with _LOCK:
        if key not in _ENGINES:
            _ENGINES[key] = _make(kind, version, model_type)
        return _ENGINES[key]


class Rec:
    """text, confidence and the candidates that produced it"""
    __slots__ = ("text", "conf", "cands", "variant")

    def __init__(self, text="", conf=0.0, cands=None, variant=""):
        self.text, self.conf, self.cands, self.variant = text, float(conf), cands or [], variant

    def to_dict(self):
        return dict(text=self.text, conf=round(self.conf, 4), variant=self.variant,
                    candidates=[dict(text=t, conf=round(float(c), 4), src=s) for t, c, s in self.cands])


class OcrEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_rec_calls = 0

    # ------------------------------------------------------------------ detection
    def detect(self, img, min_score=0.5):
        """text-line quads (N,4,2) in img pixel coords + scores."""
        eng = engine("det", self.cfg.det_version, self.cfg.det_model)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        r = eng(img, use_det=True, use_cls=False, use_rec=False)
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0)
        boxes = np.asarray(r.boxes, np.float32)
        sc = np.asarray(r.scores if r.scores is not None else np.ones(len(boxes)), float)
        if sc.shape[0] != boxes.shape[0]:
            sc = np.ones(len(boxes))
        k = sc >= min_score
        return boxes[k], sc[k]

    # ------------------------------------------------------------------ recognition
    def _rec_batch(self, imgs, version, model_type):
        from rapidocr.ch_ppocr_rec.typings import TextRecInput
        eng = engine("rec", version, model_type)
        eng._load_rec_model() if hasattr(eng, "_load_rec_model") and eng.text_rec is None else None
        rec = eng.text_rec
        im3 = [cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) if i.ndim == 2 else i for i in imgs]
        out = rec(TextRecInput(img=im3))
        self.n_rec_calls += len(imgs)
        return list(zip(out.txts, out.scores))

    def variants(self, gray):
        """image variants for the ensemble."""
        base = P.prep_line_crop(gray)
        out = {"gray": base}
        if "bin" in self.cfg.variants:
            out["bin"] = P.binarize_crop(base)
        if "up" in self.cfg.variants:
            h = gray.shape[0]
            f = 64.0 / max(h, 1)
            if f > 1.15 or f < 0.85:
                g2 = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
                out["up"] = P.prep_line_crop(g2, target_h=40)
        return out

    def recognize(self, crops, escalate=True):
        """crops: list of grayscale line images. Returns list[Rec]. Ensemble over models x variants."""
        if not crops:
            return []
        var = [self.variants(c) for c in crops]
        cands = [[] for _ in crops]
        for (ver, mt, vname) in self.cfg.ensemble:
            idx = [i for i, v in enumerate(var) if vname in v]
            if not idx:
                continue
            res = self._rec_batch([var[i][vname] for i in idx], ver, mt)
            for i, (t, s) in zip(idx, res):
                cands[i].append((t, float(s), f"{ver}-{mt}-{vname}"))
        out = [vote(c) for c in cands]
        if escalate and self.cfg.escalate:
            ver, mt, vname = self.cfg.escalate
            def unsure(i, r):
                ks = set(canon(t) for t, _, _ in cands[i])
                return r.conf < self.cfg.escalate_below or len(ks) > 1
            low = [i for i, r in enumerate(out) if unsure(i, r) and crops[i].size > 0
                   and crops[i].shape[1] <= 60 * crops[i].shape[0]]
            low = sorted(low, key=lambda i: out[i].conf)[: self.cfg.escalate_max]
            if low:
                res = self._rec_batch([var[i]["gray"] for i in low], ver, mt)
                for i, (t, s) in zip(low, res):
                    cands[i].append((t, float(s) * self.cfg.escalate_weight, f"{ver}-{mt}-{vname}"))
                    out[i] = vote(cands[i])
        return out


def vote(cands):
    """candidate voting: identical canonical strings pool their confidence; ties -> best single.
    Character-level fusion for equal-length disagreements (ROVER-like) when no string has a majority."""
    cands = [(t.strip(), s * (0.3 if re.search(r"\\[a-z]+|\$|[{}]", t) else 1.0), src) for t, s, src in cands if t is not None]
    if not cands:
        return Rec()
    groups = {}
    for t, s, src in cands:
        k = canon(t)
        g = groups.setdefault(k, dict(score=0.0, best=(t, s, src), n=0))
        g["score"] += s
        g["n"] += 1
        if s > g["best"][1]:
            g["best"] = (t, s, src)
    ranked = sorted(groups.values(), key=lambda g: (g["score"], g["best"][1]), reverse=True)
    top = ranked[0]
    n = len(cands)
    t, s, src = top["best"]
    if top["n"] >= 2:
        # agreement raises confidence (bounded)
        conf = 1 - np.prod([1 - min(0.999, c) for tt, c, _ in cands if canon(tt) == canon(t)]) ** (1.0 / 1.5)
        conf = max(s, min(0.999, float(conf)))
    else:
        conf = s * (0.85 if n >= 2 else 1.0)
        fused = _char_fuse(cands) if CHAR_FUSION else None
        if fused is not None and fused[0] != t:
            ft, fc = fused
            if fc > conf:
                return Rec(ft, fc, cands, "char_fusion")
    return Rec(t, conf, cands, src)


def _char_fuse(cands):
    """same-length candidates: per position weighted vote."""
    L = {}
    for t, s, src in cands:
        L.setdefault(len(t), []).append((t, s))
    best = max(L.values(), key=lambda v: (len(v), sum(s for _, s in v)))
    if len(best) < 2 or len(best[0][0]) == 0:
        return None
    out, confs = [], []
    for i in range(len(best[0][0])):
        w = {}
        for t, s in best:
            w[t[i]] = w.get(t[i], 0) + s
        ch, sc = max(w.items(), key=lambda kv: kv[1])
        out.append(ch)
        confs.append(sc / sum(w.values()))
    tot = sum(s for _, s in best) / len(best)
    return "".join(out), float(tot * min(confs) ** 0.5)
