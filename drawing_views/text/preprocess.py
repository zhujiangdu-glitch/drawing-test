"""Classical image preprocessing for OCR: grayscale, binarisation, deskew, table-line removal,
upsampling of low-resolution sources, text-line segmentation by projection."""
from __future__ import annotations
import math
import numpy as np
import cv2


def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def ink_otsu(gray):
    """ink = 255 (foreground), background = 0."""
    g = cv2.GaussianBlur(gray, (3, 3), 0) if min(gray.shape) > 20 else gray
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # guard: a page that is (almost) blank gives a silly Otsu threshold
    if b.mean() > 0.5 * 255:
        _, b = cv2.threshold(g, 160, 255, cv2.THRESH_BINARY_INV)
    return b


def sauvola(gray, win=25, k=0.2, R=128.0):
    """Sauvola local threshold; robust to uneven scan illumination. Returns ink mask (255 = ink)."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    sq = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    th = mean * (1 + k * (std / R - 1))
    return ((g < th) & (g < 200)).astype(np.uint8) * 255


def page_ink(gray):
    """Global Otsu works for clean CAD exports and good scans; for uneven scans fall back to Sauvola."""
    b = ink_otsu(gray)
    # uneven illumination: large dark blotches -> Otsu marks big background areas as ink
    frac = b.mean() / 255.0
    if frac > 0.25:
        b = sauvola(gray)
    return b


def estimate_skew(ink, max_deg=5.0):
    """Skew angle (degrees, positive = counter-clockwise content) from long straight lines
    (frame / table lines are the most reliable cue on engineering drawings)."""
    H, W = ink.shape
    k = max(40, W // 25)
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    lines = cv2.HoughLinesP(hl, 1, np.pi / 3600, threshold=200, minLineLength=W // 6, maxLineGap=10)
    if lines is None:
        # fall back: lines that survive a slightly tilted structuring element are missed above;
        # try plain Hough on the full ink
        lines = cv2.HoughLinesP(ink, 1, np.pi / 3600, threshold=300, minLineLength=W // 5, maxLineGap=8)
    if lines is None:
        return 0.0
    angs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        L = math.hypot(x2 - x1, y2 - y1)
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if a > 90:
            a -= 180
        if a < -90:
            a += 180
        if abs(a) <= max_deg:
            angs.append(a); wts.append(L)
    if not angs:
        return 0.0
    angs, wts = np.array(angs), np.array(wts)
    o = np.argsort(angs)
    c = np.cumsum(wts[o])
    med = float(angs[o][np.searchsorted(c, c[-1] / 2)])
    return -med


def rotate(img, angle_deg, border=255):
    """rotate around the centre; returns (rotated, 2x3 forward matrix)."""
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, 1.0)
    bv = (border,) * 3 if img.ndim == 3 else border
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=bv)
    return out, M


def line_masks(ink, min_len, thick_max=None):
    """horizontal / vertical line masks via morphological opening."""
    min_len = int(max(8, min_len))
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len)))
    return h, v


def remove_lines(gray, hmask, vmask, grow=1):
    """paint table lines white (on a grayscale crop). grow dilates the masks a little so the
    anti-aliased line borders go too."""
    m = cv2.bitwise_or(hmask, vmask)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    out = gray.copy()
    out[m > 0] = 255
    return out


def ink_bbox(ink, min_px=1):
    ys, xs = np.nonzero(ink)
    if len(xs) < min_px:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def clean_specks(ink, min_area=3):
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return ink
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[lab] * 255).astype(np.uint8)


def split_text_lines(ink, min_gap=1, min_h=4):
    """split a cell's ink into text lines by horizontal projection. Returns list of (y0, y1)."""
    prof = (ink > 0).sum(axis=1)
    rows = prof > 0
    out, y = [], 0
    H = len(rows)
    while y < H:
        if rows[y]:
            y0 = y
            while y < H and rows[y]:
                y += 1
            out.append([y0, y])
        else:
            y += 1
    # merge runs separated by tiny gaps (dots, accents, subscripts) - relative to run height
    merged = []
    for r in out:
        if merged:
            prev = merged[-1]
            gap = r[0] - prev[1]
            hp, hr = prev[1] - prev[0], r[1] - r[0]
            small = min(hp, hr) < 0.45 * max(hp, hr)
            if gap <= max(min_gap, 0.12 * max(hp, hr)) or (small and gap <= 0.35 * max(hp, hr)):
                prev[1] = r[1]
                continue
        merged.append(list(r))
    return [tuple(r) for r in merged if r[1] - r[0] >= min_h]


def split_segments(ink_line, max_gap):
    """split one text line horizontally where the blank gap is wider than max_gap px."""
    prof = (ink_line > 0).sum(axis=0) > 0
    xs = np.nonzero(prof)[0]
    if len(xs) == 0:
        return []
    segs = [[xs[0], xs[0] + 1]]
    for x in xs[1:]:
        if x - segs[-1][1] > max_gap:
            segs.append([x, x + 1])
        else:
            segs[-1][1] = x + 1
    return [tuple(s) for s in segs]


def prep_line_crop(gray, target_h=48, pad_frac=0.18, max_up=4.0):
    """prepare a text-line crop for the recogniser: white padding and (for small text) a cubic
    upsample + mild unsharp mask, so thin strokes of low-dpi scans survive the 48-px resize."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return gray
    pad = max(4, int(round(pad_frac * h)))
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    if h < 0.75 * target_h:
        f = min(max_up, target_h / max(h, 1))
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        bl = cv2.GaussianBlur(g, (0, 0), 1.0)
        g = cv2.addWeighted(g, 1.5, bl, -0.5, 0)
    return g


def binarize_crop(gray):
    b = ink_otsu(gray)
    return 255 - b


def rotate90(img, k):
    return np.ascontiguousarray(np.rot90(img, k))


def stack_vertical_chars(gray, ink):
    """vertical text written as upright stacked characters: cut by row gaps and lay the
    characters out horizontally so a horizontal-line recogniser can read them."""
    prof = (ink > 0).sum(axis=1) > 0
    runs, y = [], 0
    H = len(prof)
    while y < H:
        if prof[y]:
            y0 = y
            while y < H and prof[y]:
                y += 1
            runs.append((y0, y))
        else:
            y += 1
    if len(runs) < 2:
        return None
    w = gray.shape[1]
    hmax = max(b - a for a, b in runs)
    # merge fragments of one character (e.g. a character with a gap inside) by expected size ~ width
    chars = []
    for a, b in runs:
        if chars and (b - chars[-1][0]) <= 1.15 * w:
            chars[-1] = (chars[-1][0], b)
        else:
            chars.append((a, b))
    side = max(w, max(b - a for a, b in chars))
    tiles = []
    for a, b in chars:
        t = np.full((side, side), 255, np.uint8)
        piece = gray[a:b]
        oy = (side - piece.shape[0]) // 2
        t[oy:oy + piece.shape[0], :w] = piece[:, :side]
        tiles.append(t)
        tiles.append(np.full((side, max(2, side // 6)), 255, np.uint8))
    return np.hstack(tiles)
