"""Format independent page model."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np


@dataclass
class TextSpan:
    bbox: Tuple[float, float, float, float]   # page points, y-down
    text: str
    size: float = 0.0
    source: str = "pdf"                       # pdf | ocr


@dataclass
class ImageItem:
    bbox: Tuple[float, float, float, float]
    xref: int = 0


@dataclass
class VectorContent:
    """Exploded vector primitives. All coordinates in page points (y-down)."""
    segs: np.ndarray            # (N,4) x1,y1,x2,y2
    width: np.ndarray           # (N,) stroke width (pt)
    color: np.ndarray           # (N,3) stroke color rgb 0..1
    dash: np.ndarray            # (N,) int: 0 solid, 1 dashed(hidden), 2 dash-dot(center/phantom)
    path_id: np.ndarray         # (N,) index into paths
    curve: np.ndarray           # (N,) bool: segment comes from a flattened curve
    paths: list                 # list of dict(rect, fill, stroke, n_items, closed, pts)


@dataclass
class PageInput:
    index: int
    width: float                # points
    height: float
    kind: str                   # "vector" | "raster"
    vector: Optional[VectorContent]
    texts: List[TextSpan]
    images: List[ImageItem]
    render: Callable[[float], np.ndarray]   # dpi -> HxWx3 uint8 RGB
    source: str = ""
    meta: dict = field(default_factory=dict)
