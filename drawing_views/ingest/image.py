"""Raster image input (JPG/PNG/TIFF/BMP) -> raster PageInput.

Page size in points is derived from the image DPI: the file's own DPI tag if
plausible, otherwise the DPI that makes the image match an ISO A0-A4 sheet,
otherwise 300 dpi. render(dpi) resamples the original pixels.
"""
from __future__ import annotations
import numpy as np
import cv2
from .model import PageInput

_ISO_MM = {"A0": (1189, 841), "A1": (841, 594), "A2": (594, 420), "A3": (420, 297), "A4": (297, 210)}


def _guess_dpi(w, h, tag_dpi=None):
    if tag_dpi and 100 <= tag_dpi <= 1200:
        return float(tag_dpi), "file_tag"
    L, Sh = max(w, h), min(w, h)
    # ISO sheets all share the same aspect ratio, so several (sheet, dpi) pairs fit; prefer the
    # most common scan resolutions.
    for std in (300, 200, 400, 600, 150, 240):
        for name, (a, b) in _ISO_MM.items():
            d1, d2 = L / (a / 25.4), Sh / (b / 25.4)
            if abs(d1 - std) / std < 0.03 and abs(d2 - std) / std < 0.03:
                return float(std), f"iso_{name}"
    return 300.0, "default"


def load_image(path, pages=None, force_kind=None):
    data = np.fromfile(path, np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot decode image {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    tag = None
    try:
        from PIL import Image
        with Image.open(path) as im:
            d = im.info.get("dpi")
            if d:
                tag = float(d[0])
    except Exception:
        pass
    dpi, how = _guess_dpi(w, h, tag)
    s = 72.0 / dpi

    def render(rdpi, _img=rgb, _dpi=dpi):
        f = rdpi / _dpi
        if abs(f - 1) < 1e-3:
            return _img.copy()
        interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
        return cv2.resize(_img, (int(round(_img.shape[1] * f)), int(round(_img.shape[0] * f))), interpolation=interp)

    return [PageInput(index=0, width=w * s, height=h * s, kind="raster", vector=None, texts=[], images=[],
                      render=render, source=path, meta=dict(image_dpi=dpi, image_dpi_source=how,
                                                            image_px=[w, h]))]
