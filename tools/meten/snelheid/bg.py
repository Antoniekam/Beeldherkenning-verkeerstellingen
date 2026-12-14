import sys, cv2, numpy as np
f, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(f); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fr = []
for k in range(40):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + .5) * n / 40)); ok, im = cap.read()
    if ok: fr.append(im)
cv2.imwrite(out, np.median(np.array(fr), 0).astype(np.uint8))
