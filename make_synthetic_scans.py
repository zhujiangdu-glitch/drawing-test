"""Create 'scanned' versions of vector samples (render -> noise/blur/skew -> image-only PDF)."""
import sys, numpy as np, cv2, pymupdf as fitz
rng = np.random.default_rng(0)
def scan(src, page, dst, dpi=200, angle=0.4):
    d = fitz.open(src); p = d[page]
    pix = p.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.float32)
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    g = cv2.warpAffine(g, M, (w, h), borderValue=255)
    g = cv2.GaussianBlur(g, (3, 3), 0.8)
    g = g * 0.9 + 15 + rng.normal(0, 12, g.shape)          # grey paper + noise
    sp = rng.random(g.shape) < 0.0005; g[sp] = 40             # speckles
    g = np.clip(g, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 70])
    out = fitz.open(); np_ = out.new_page(width=p.rect.width, height=p.rect.height)
    np_.insert_image(np_.rect, stream=buf.tobytes()); out.save(dst)
for src, page, name in [("samples/l-bracket-drawing.pdf", 0, "scan_l-bracket"),
                        ("samples/speccapture_bracket.pdf", 0, "scan_speccapture"),
                        ("samples/berkeley_problem1.pdf", 0, "scan_berkeley"),
                        ("samples/task-drawing-elbow-engine.pdf", 5, "scan_elbow_p6")]:
    scan(src, page, f"samples/synthetic_scans/{name}.pdf")
print("ok")
