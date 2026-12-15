# gear_shaft (real GB raster drawing) progress notes
- input copied: samples/real/gear_shaft.jpg (4961x3508, A3@300dpi)
- ingest/image.py: image loader (JPG/PNG/TIF/BMP), DPI guess (tag / ISO sheet / 300)
- raster_pipeline: image inputs analysed at native dpi (cap 5200px)
- raster_v2.py: new raster engine pieces done: ocr_two_pass, frame_attached_tables, filled_blobs,
  stroke_width, axis_segments(split by thickness), thin_thick_threshold, find_arrowheads(+orientation),
  dimension_strokes (dim lines + ext lines cut at first junction, free-end check)
- clustering with gap 0.006*Spx gives good separation (see dbg_v2c.py)
- NEXT: run_raster_v2 (GD&T cluster classification, notes, labels, attribute_raster, pixel ownership
  for clean crops), wire into pipeline for image inputs, crops for raster, regression on samples.
- Observation: 56N9 + its ≡0.04 A-B frame belong to K向 view (extension lines come from K keyway), not tooth sketch.
- [round 2] run_raster_v2 wired (pipeline uses it for image inputs or cfg.extra raster_engine=v2); 8 views found
  (main, II, I, tooth sketch, K, A-A, 齿向修形, 齿顶修缘). Fixes: NUMBERED regex, label regex (X向, 修形/修缘,
  A-A same-letter only), attribute_raster: real-pixel text attachment, vertical-text height, geometry-near
  text not attached, many_text_is_table off for v2; dashed centre-line chains excluded from clustering;
  GD&T detection on pre-text-removal ink. Dev OCR cache: DV_OCR_CACHE=.ocr_cache

## Round 3 (2026-12-08)
- attribution: glyph fragments (brackets/stacked deviations OCR left out) merge into the text's component; attach targets resolved to merged roots (fixed lost "3.2").
- attribution: `never_truncate` (v2): own strong annotations excluded by the resolver are put back; output `kept_overlapping_annotations`, flag `own_annotation_kept_overlap_use_mask`, `bbox_strict_pt` = resolver box.
- attribution: stacked label parts (roman numeral + bar above 放大) absorbed into the label cluster; `_roman_guess` gives "I"/"II".
- attribution: view-direction indicators (arrow + single letter) get larger reach; if they would add conflicts to the view box they are reported as `detached_indicators` instead.
- raster_v2: OCR boxes tightened to ink; clipped-glyph removal allows wider pieces (≤1.6 th, thin along reading dir).
- raster_v2: lone glyph next to an arrow → placeholder text "?"; letter read by template match against leading letters of view labels (K matched K向 at 0.84).
- raster_v2: ownership map: tiny specks (decimal points) go to nearest owned ink (fixed "0 112" → "0.112").
- viz: CJK labels via PIL/NotoSansCJK, aux tag.
- Result: 8 views; K owns its 56N9 dim + ≡0.04 frame; A-A owns its frame (both flagged overlap, clean crop exact).
