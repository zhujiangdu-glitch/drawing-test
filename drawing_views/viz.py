"""Overlay rendering."""
from __future__ import annotations
import numpy as np
import cv2

COLORS = [(0, 170, 0), (0, 110, 255), (200, 0, 200), (0, 160, 200), (220, 120, 0), (120, 60, 200),
          (0, 120, 120), (180, 0, 60)]


def draw_overlay(img_rgb, result, path):
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    s = result["render_dpi"] / 72.0
    over = img.copy()
    for t in result.get("table_regions_pt", []):
        poly = (np.array(t) * s).round().astype(np.int32)
        if len(poly) == 2:   # bbox form
            poly = np.array([[poly[0][0], poly[0][1]], [poly[1][0], poly[0][1]], [poly[1][0], poly[1][1]], [poly[0][0], poly[1][1]]])
        cv2.fillPoly(over, [poly], (60, 60, 255))
    img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
    if result.get("frame_bbox_pt"):
        p = [int(round(v * s)) for v in result["frame_bbox_pt"]]
        cv2.rectangle(img, (p[0], p[1]), (p[2], p[3]), (160, 160, 160), 2)
    for d in result.get("dropped_candidates", []):
        p = [int(round(v * s)) for v in d["bbox"]]
        cv2.rectangle(img, (p[0], p[1]), (p[2], p[3]), (0, 165, 255), 1)
    th = max(2, int(round(img.shape[1] / 700)))
    labels = []
    for v in result["views"]:
        c = COLORS[(v["id"] - 1) % len(COLORS)]
        e = v.get("geometry_bbox_px") or v["bbox_px"]
        _dashed_rect(img, e, c, max(1, th // 2))
        b = v["bbox_px"]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), c, th)
        for cf in v.get("conflicts", []):
            if cf.get("bbox_pt") and cf["type"] not in ("other_view_geometry", "frame_or_table"):
                q = [int(round(t * s)) for t in cf["bbox_pt"]]
                cv2.rectangle(img, (q[0], q[1]), (q[2], q[3]), (0, 0, 255), 1)
        txt = f"V{v['id']}" + (f" {v['label'][:28]}" if v["label"] else "")
        if v.get("kind") == "auxiliary_sketch":
            txt += " [aux]"
        if "main_bbox_unresolved_conflict" in v["flags"]:
            txt += " !"
        labels.append((txt, b, c))
    img = _put_labels(img, labels)
    cv2.imwrite(path, img)


_FONT_CANDIDATES = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(px):
    from PIL import ImageFont
    import os
    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, px)
            except Exception:
                pass
    return ImageFont.load_default()


def _put_labels(img, labels):
    """view labels with a CJK-capable font (cv2.putText only knows ASCII)."""
    from PIL import Image, ImageDraw
    if not labels:
        return img
    px = max(14, int(img.shape[1] / 110))
    font = _font(px)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for txt, b, c in labels:
        l, t, r, btm = d.textbbox((0, 0), txt, font=font)
        tw, tht = r - l, btm - t
        y = max(2, b[1] - tht - 8)
        d.rectangle([b[0], y, b[0] + tw + 8, y + tht + 6], fill=(255, 255, 255))
        d.text((b[0] + 4 - l, y + 3 - t), txt, font=font, fill=(c[2], c[1], c[0]))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _dashed_rect(img, b, c, t, dash=10):
    x0, y0, x1, y1 = b
    for (xa, ya, xb, yb) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = int(max(abs(xb - xa), abs(yb - ya)))
        for k in range(0, L, 2 * dash):
            t0, t1 = k / max(L, 1), min(1.0, (k + dash) / max(L, 1))
            p0 = (int(xa + (xb - xa) * t0), int(ya + (yb - ya) * t0))
            p1 = (int(xa + (xb - xa) * t1), int(ya + (yb - ya) * t1))
            cv2.line(img, p0, p1, c, t)


LABEL_COLORS = {"frame": (180, 180, 180), "table": (60, 60, 255), "text": (0, 200, 255), "anno": (255, 0, 0),
                "annobox": (255, 100, 0), "core": (0, 0, 0), "soft": (0, 160, 0), "noise": (0, 140, 255),
                "": (200, 0, 200)}


def draw_labels(vp, path, dpi=100):
    """debug: every vector segment coloured by its assigned class."""
    s = dpi / 72.0
    img = np.full((int(vp.H * s) + 1, int(vp.W * s) + 1, 3), 255, np.uint8)
    for k, seg in enumerate(vp.segs):
        p = (seg * s).round().astype(int)
        cv2.line(img, (p[0], p[1]), (p[2], p[3]), LABEL_COLORS.get(vp.label[k], (200, 0, 200)), 1, cv2.LINE_AA)
    for t in vp.texts:
        p = [int(v * s) for v in t.bbox]
        cv2.rectangle(img, (p[0], p[1]), (p[2], p[3]), (0, 200, 255), 1)
    cv2.imwrite(path, img)
