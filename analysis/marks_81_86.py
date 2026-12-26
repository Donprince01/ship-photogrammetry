"""Recover the pixels marked for 81-86 in the suggestion pictures: match each annotated picture to its source photo (SIFT +
similarity), find the yellow rings, map their centres into the source photo. Writes marks_81_86.csv + check crops."""
import cv2, numpy as np, csv
D = "work-rs-data2/points_tool/suggested_points_20261218"
S = "C:/Projects/Turva-Photogrammetry/scratch"
jobs = [(f"{D}/points_81_83_85_PORT.jpg", "work-rs-data2/by_angle/port/ep_vartiolaiva-turva.jpg", {"85": (640, 193), "81": (1084, 193), "83": (1683, 153)}),
        (f"{D}/points_82_84_86_STBD.jpg", "work-rs-data2/by_angle/stbd/commons_Turva_Lippujuhlan_päivän_2017_laivastoesittely_11.jpg", {"84": (254, 277), "82": (690, 314), "86": (1012, 315)})]
def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
out, tiles = [], []
for ann, src, guess in jobs:
    A, B = imread(ann), imread(src)
    print(ann.split("/")[-1], A.shape, "->", src.split("/")[-1], B.shape)
    sift = cv2.SIFT_create(8000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), None); kb, db = sift.detectAndCompute(cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), None)
    m = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.7 * q.distance]
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    res = np.linalg.norm((pa[inl[:, 0] > 0] @ M[:, :2].T + M[:, 2]) - pb[inl[:, 0] > 0], axis=1)
    print(f"   {inl.sum()} of {len(m)} matches agree, scale {np.hypot(M[0, 0], M[1, 0]):.4f}, residual median {np.median(res):.2f} px")
    yel = ((A[:, :, 2] > 170) & (A[:, :, 1] > 170) & (A[:, :, 0] < 110)).astype(np.uint8) * 255
    for lab, (gx, gy) in guess.items():
        x0, y0 = gx - 30, gy - 30; win = yel[y0:y0 + 60, x0:x0 + 60]
        cs = cv2.HoughCircles(cv2.GaussianBlur(win, (3, 3), 0), cv2.HOUGH_GRADIENT, dp=1, minDist=5, param1=60, param2=8, minRadius=5, maxRadius=16)
        if cs is None: print("   no ring for", lab); continue
        c = min(cs[0], key=lambda c: np.hypot(c[0] - 30, c[1] - 30))
        ca = np.array([x0 + c[0], y0 + c[1]]); cb = M[:, :2] @ ca + M[:, 2]
        print(f"   point {lab}: ring at ({ca[0]:.1f}, {ca[1]:.1f}) r {c[2]:.1f} in the picture -> ({cb[0]:.1f}, {cb[1]:.1f}) in the photo")
        out.append((f"point {lab}", src, cb[0], cb[1]))
        h = 40; pad = cv2.copyMakeBorder(B, h, h, h, h, cv2.BORDER_REFLECT)
        cr = cv2.resize(pad[int(cb[1]):int(cb[1]) + 2 * h, int(cb[0]):int(cb[0]) + 2 * h], (320, 320), interpolation=cv2.INTER_CUBIC)
        q = (int((cb[0] - int(cb[0]) + h) * 4), int((cb[1] - int(cb[1]) + h) * 4))
        cv2.circle(cr, q, 6, (0, 0, 255), 1); cv2.putText(cr, f"{lab}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(cr)
with open(f"{S}/marks_81_86.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["point", "photo", "u", "v"]); [w.writerow([a, b, f"{c:.2f}", f"{d:.2f}"]) for a, b, c, d in out]
cv2.imwrite(f"{S}/marks_81_86.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
