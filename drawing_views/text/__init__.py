"""Text recognition for 2D engineering drawings (no large models).

    from drawing_views.text import recognize_text
    txt = recognize_text(page, page_result)      # page: ingest PageInput, page_result: one entry of result["pages"]

Pipeline hook: drawing_views.pipeline discovers `run_text_stage` here (see step_log.TEXT_STAGE_CONTRACT).
"""
from .api import recognize_text, run_text_stage, add_text_to_result, TextConfig  # noqa: F401
