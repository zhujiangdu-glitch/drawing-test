import sys, cv2, numpy as np
files = sys.argv[2:]; out = sys.argv[1]
ims = []
for f in files:
    im = cv2.imread(f)
    s = 1000 / im.shape[1]
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ims.append(im)
cols = 2
rows = []
for i in range(0, len(ims), cols):
    row = ims[i:i + cols]
    h = max(r.shape[0] for r in row)
    row = [cv2.copyMakeBorder(r, 0, h - r.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in row]
    while len(row) < cols:
        row.append(np.full_like(row[0], 255))
    rows.append(np.hstack(row))
w = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 10, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
cv2.imwrite(out, np.vstack(rows))
