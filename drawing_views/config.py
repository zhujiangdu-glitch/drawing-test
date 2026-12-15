"""Tunable parameters. Lengths given as fractions are relative to the page short side S."""
from dataclasses import dataclass, field


@dataclass
class Config:
    render_dpi: int = 150            # dpi of output pixel coords / overlay
    raster_dpi: int = 200            # analysis dpi for scanned pages
    connect_tol_frac: float = 0.0015  # core segment connectivity tolerance
    connect_tol_min: float = 0.8      # pt
    gap_merge_frac: float = 0.010     # merge clusters closer than this (same view broken outline)
    min_view_frac: float = 0.03       # drop clusters smaller than this (symbols, arrows, ...)
    arrow_max_frac: float = 0.035     # max arrowhead size
    soft_overhang_frac: float = 0.05  # centre lines may stick out by this * view size ...
    soft_overhang_min: float = 4.0    # ... clamped to [min, max] pt
    soft_overhang_max: float = 12.0
    soft_inside_ratio: float = 0.5    # soft segment needs >= this fraction of its length inside view
    use_ocr: bool = True              # raster: RapidOCR text detection
    vlm_url: str = ""                 # e.g. http://localhost:8000/v1  (OpenAI compatible, vLLM)
    vlm_model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"
    vlm_mode: str = "off"             # off | ambiguous | all
    debug: bool = False
    extra: dict = field(default_factory=dict)
