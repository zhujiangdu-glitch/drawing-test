"""Text-recognition settings."""
from dataclasses import dataclass, field


@dataclass
class TextConfig:
    analysis_dpi: float = 300.0          # raster pages are resampled to this (low-res sources are upsampled)
    max_analysis_px: int = 42_000_000    # cap (A0 at 300 dpi would be 125 MP)
    deskew: bool = True
    det_version: str = "PP-OCRv5"
    det_model: str = "mobile"
    # recognition ensemble: (version, model type, image variant)
    ensemble: list = field(default_factory=lambda: [
        ("PP-OCRv5", "mobile", "gray"),
        ("PP-OCRv5", "mobile", "bin"),
        ("PP-OCRv6", "small", "gray"),
    ])
    variants: tuple = ("gray", "bin")
    # second opinion for lines below escalate_below: PP-OCRv6 medium (best on this domain in our tests;
    # the PP-OCRv5/v4 *server* recognisers were both slower and worse on CAD fonts)
    escalate: tuple = ("PP-OCRv6", "medium", "gray")   # runs when the ensemble disagrees or is unsure
    escalate_below: float = 0.985
    escalate_weight: float = 1.0
    escalate_max: int = 400                # cap on server-model calls per page (it is ~50x slower on CPU)
    lexicon: bool = True
    lexicon_conf: float = 0.93            # only results below this confidence may be corrected
    vector_ocr_fallback: bool = True      # vector PDFs: OCR text drawn as paths (SHX / outlined text)
    min_line_conf: float = 0.45           # drop page-level detections below this (junk on geometry)
    record_crops: bool = False
    extra: dict = field(default_factory=dict)
