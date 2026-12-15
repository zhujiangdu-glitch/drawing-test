"""Ingestion layer: turns an input file into format-independent PageInput objects.

PDF and raster images (JPG/PNG/TIFF/BMP) are implemented. To add DXF/DWG/PNG later, implement a loader that
returns the same PageInput structure and register it in LOADERS.
"""
from __future__ import annotations
import os
from .model import PageInput, VectorContent, TextSpan, ImageItem  # noqa: F401
from . import pdf, image

LOADERS = {
    ".pdf": pdf.load_pdf,
    # ".dxf": dxf.load_dxf,   # TODO (later)
    # ".dwg": dwg.load_dwg,   # TODO (later, via ODA/libredwg -> DXF)
    ".png": image.load_image, ".jpg": image.load_image, ".jpeg": image.load_image,
    ".tif": image.load_image, ".tiff": image.load_image, ".bmp": image.load_image,
}


def load(path: str, pages=None, **kw):
    ext = os.path.splitext(path)[1].lower()
    if ext not in LOADERS:
        raise ValueError(f"unsupported input format {ext!r}; supported: {sorted(LOADERS)}")
    return LOADERS[ext](path, pages=pages, **kw)
