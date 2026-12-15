import sys, cv2
img = cv2.imread(sys.argv[1]); x0,y0,x1,y1 = [float(v) for v in sys.argv[3:7]]
s = float(sys.argv[7]) if len(sys.argv) > 7 else 150/72
c = img[int(y0*s):int(y1*s), int(x0*s):int(x1*s)]
cv2.imwrite(sys.argv[2], c)
