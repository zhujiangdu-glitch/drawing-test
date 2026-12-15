"""Drawing helpers for step snapshots (only used when a step recorder is active)."""
from __future__ import annotations
import os
import numpy as np
import cv2

PALETTE = [(0, 150, 0), (255, 110, 0), (200, 0, 200), (0, 160, 220), (220, 120, 0), (120, 60, 200),
           (120, 120, 0), (60, 0, 180), (0, 90, 160), (160, 0, 90)]
REMOVED = (0, 0, 230)        # red: removed by this step
KEPT = (120, 120, 120)
_FONT = None


def _font(px):
    global _FONT
    from PIL import ImageFont
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                continue
    return ImageFont.load_default()


def put_text(img, items):
    """items: list of (text, (x, y), bgr_color, px). Supports Chinese via PIL."""
    if not items:
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    cache = {}
    for text, (x, y), col, px in items:
        f = cache.get(px) or cache.setdefault(px, _font(px))
        d.text((x, y), text, font=f, fill=(int(col[2]), int(col[1]), int(col[0])),
               stroke_width=max(1, px // 6), stroke_fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def legend(img, items):
    """items: list of (bgr_color, text). Draws a legend box at the top-left."""
    if not items:
        return img
    px = max(14, int(img.shape[1] / 90))
    pad = px // 2
    h = len(items) * (px + pad) + pad
    w = int(max(len(t) for _, t in items) * px * 1.05) + 3 * px
    x0, y0 = pad, pad
    roi = img[y0:y0 + h, x0:x0 + w]
    if roi.size:
        img[y0:y0 + h, x0:x0 + w] = (roi * 0.25 + 255 * 0.75).astype(np.uint8)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
    texts = []
    for i, (col, t) in enumerate(items):
        yy = y0 + pad + i * (px + pad)
        cv2.rectangle(img, (x0 + pad, yy), (x0 + pad + px, yy + px), tuple(int(c) for c in col), -1)
        texts.append((t, (x0 + 2 * pad + px, yy - px // 6), (20, 20, 20), px))
    return put_text(img, texts)


def fade(img_rgb, amount=0.45):
    """RGB page image -> faded BGR background."""
    bgr = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2BGR) if img_rgb.ndim == 3 else cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2BGR)
    return (bgr.astype(np.float32) * (1 - amount) + 255 * amount).astype(np.uint8)


def mask_bg(mask, amount=0.7):
    m = (np.asarray(mask) > 0)
    g = np.where(m, int(255 * (1 - amount)), 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def paint(img, mask, color):
    img[np.asarray(mask) > 0] = color
    return img


def rect(img, b, color, t=2, dashed=False):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    if not dashed:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, t)
        return
    dash = max(6, 4 * t)
    for (a, b_) in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1))):
        for x in range(a[0], b_[0], 2 * dash):
            cv2.line(img, (x, a[1]), (min(x + dash, b_[0]), a[1]), color, t)
    for (a, b_) in (((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
        for y in range(a[1], b_[1], 2 * dash):
            cv2.line(img, (a[0], y), (a[0], min(y + dash, b_[1])), color, t)


def fill_rect(img, b, color, alpha=0.25):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def label_boxes(img, boxes_labels_colors):
    px = max(14, int(img.shape[1] / 80))
    items = []
    for b, text, col in boxes_labels_colors:
        items.append((text, (int(b[0]) + 2, max(0, int(b[1]) - px - 4)), col, px))
    return put_text(img, items)


def color_labels(n):
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


def count(mask):
    return int((np.asarray(mask) > 0).sum())


# ============================================================================ vector page snapshots
VEC_LABEL_COLORS = {  # BGR
    "frame": (170, 170, 170), "table": (200, 80, 160), "text": (0, 170, 255), "anno": (230, 120, 0),
    "core": (0, 0, 0), "soft": (0, 160, 0), "noise": (0, 0, 200), "annobox": (180, 0, 180), "": (150, 150, 150),
}
VEC_LABEL_NAMES = {"frame": "图框/分区", "table": "表格/标题栏", "text": "文字笔画", "anno": "尺寸线/引线/箭头",
                   "core": "轮廓(核心)线", "soft": "细线", "noise": "噪声簇", "annobox": "形位公差框/基准框", "": "未分类"}


def _vp_canvas(vp, dpi):
    s = dpi / 72.0
    try:
        img = fade(vp.page.render(dpi), 0.6)
        if img.shape[1] != int(vp.W * s) + 0:
            pass
    except Exception:
        img = np.full((int(vp.H * s) + 1, int(vp.W * s) + 1, 3), 255, np.uint8)
    return img, s


def _draw_segs(img, segs, s, color, t=1):
    for g in segs:
        p = (np.asarray(g) * s).round().astype(int)
        cv2.line(img, (p[0], p[1]), (p[2], p[3]), color, t, cv2.LINE_AA)


def vector_labels_image(vp, dpi=110, highlight=None, hl_color=REMOVED):
    """All segments coloured by class; segments whose label is in `highlight` are drawn in hl_color."""
    img, s = _vp_canvas(vp, dpi)
    t = max(1, int(round(dpi / 110)))
    highlight = set(highlight or [])
    used = set()
    for k, g in enumerate(vp.segs):
        lab = vp.label[k]
        col = hl_color if lab in highlight else VEC_LABEL_COLORS.get(lab, (150, 150, 150))
        p = (g * s).round().astype(int)
        cv2.line(img, (p[0], p[1]), (p[2], p[3]), col, t + (1 if lab in highlight else 0), cv2.LINE_AA)
        used.add(lab)
    for i, tx in enumerate(vp.texts):
        tl = vp.text_label[i]
        b = [v * s for v in tx.bbox]
        rect(img, b, hl_color if tl in highlight else ((0, 170, 255) if not tl else (170, 170, 170)), 1)
    items = []
    if highlight:
        items.append((hl_color, "本步骤剔除: " + "、".join(VEC_LABEL_NAMES.get(h, h) for h in highlight)))
    for lab in ["core", "soft", "anno", "annobox", "text", "table", "frame", "noise", ""]:
        if lab in used and lab not in highlight:
            items.append((VEC_LABEL_COLORS[lab], VEC_LABEL_NAMES[lab]))
    return legend(img, items)


def vector_boxes_image(vp, boxes, dpi=110, colors=None, labels=None, geom=None, dashed_geom=True):
    img, s = _vp_canvas(vp, dpi)
    t = max(2, int(round(dpi / 60)))
    colors = colors or color_labels(len(boxes))
    labs = []
    if geom is not None:
        for i, g in enumerate(geom):
            rect(img, [v * s for v in g], colors[i % len(colors)], max(1, t // 2), dashed=dashed_geom)
    for i, b in enumerate(boxes):
        bb = [v * s for v in b]
        rect(img, bb, colors[i % len(colors)], t)
        if labels:
            labs.append((bb, labels[i], colors[i % len(colors)]))
    return label_boxes(img, labs)


def attribution_images(eng, draw_cluster, draw_geom, canvas_fn, owner, scale_px=1.0):
    """Generic attribution overlay. draw_cluster(img, cluster, color), draw_geom(img, v, color).
    owner: list of owners (None = unassigned)."""
    img = canvas_fn()
    cols = color_labels(eng.n)
    for v in range(eng.n):
        draw_geom(img, v, cols[v])
    unassigned = 0
    for i, c in enumerate(eng.C):
        o = owner[i]
        if o is None:
            unassigned += 1
            draw_cluster(img, c, (170, 170, 170))
        else:
            draw_cluster(img, c, cols[o])
    img = legend(img, [(cols[v], f"归属视图 {v + 1} 的标注") for v in range(min(eng.n, 10))] +
                 ([( (170, 170, 170), "未归属的标注/零散元素")] if unassigned else []))
    return img, unassigned
