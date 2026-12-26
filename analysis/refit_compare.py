"""Refit with the clip's own lens distortion (k, principal point from BA12), focal + pose free; then crops:
green ring = click, red cross = BA12 camera, cyan cross = refit camera."""
import csv, ntpath, sys, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry"); sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
import tools_ba_cams as B, points_tool as T
X, pose = B.load("work-rs-data2/control-mesh-ba12")
photos, _ = T.catalog()
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
out_name, ref_lens, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
R_, t_, lens = pose[ref_lens]                                   # a BA12 frame of the clip whose lens is the clip's
w, h, _, cx, cy, k1 = lens; cx -= .5; cy -= .5; D = np.array([k1, 0, 0, 0.])
tiles = []
for key in keys:
    lab, Xs, uv = [], [], []
    for r in rows:
        if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key and r[1].strip() in X:
            lab.append(r[1].strip()); Xs.append(X[r[1].strip()]); uv.append([float(r[2]), float(r[3])])
    Xs, uv = np.array(Xs), np.array(uv)
    R0, t0, _ = pose[key]; best = None
    for f in (w / 2) / np.tan(np.radians(np.geomspace(8, 70, 160)) / 2):
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
        inits = [(cv2.Rodrigues(R0)[0], t0.reshape(3, 1))]
        ok, rv, tv, _ = cv2.solvePnPRansac(Xs, uv, K, D, reprojectionError=12.0, iterationsCount=150, flags=cv2.SOLVEPNP_SQPNP)
        if ok: inits.append((rv, tv))
        for rv, tv in inits:
            for _ in range(6):
                e = np.linalg.norm(cv2.projectPoints(Xs, rv, tv, K, D)[0].reshape(-1, 2) - uv, axis=1)
                inl = e < max(8.0, 2.5 * np.median(e))
                ok, rv, tv = cv2.solvePnP(Xs[inl], uv[inl], K, D, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
            e = np.linalg.norm(cv2.projectPoints(Xs, rv, tv, K, D)[0].reshape(-1, 2) - uv, axis=1)
            s = np.sum(np.minimum(e, 25) ** 2)
            if best is None or s < best[0]: best = (s, f, rv, tv, e)
    s, f, rv, tv, e = best; K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    C = (-cv2.Rodrigues(rv)[0].T @ tv).ravel()
    eb = np.array([np.linalg.norm(B.project(pose[key], x) - u) for x, u in zip(Xs, uv)])
    print(f"{key}: clip lens k {k1:+.3f}; BA12 median {np.median(eb):.1f} | refit median {np.median(e):.1f} px, hfov {np.degrees(2*np.arctan(w/2/f)):.1f}, cam {np.round(C)}")
    print("   per point (BA12 -> refit):", "  ".join(f"{l[6:]}:{a:.0f}->{b:.0f}" for l, a, b in sorted(zip(lab, eb, e), key=lambda x: -x[1])[:8]))
    # crop around the aft deck: points 69, 71, 7, 8, 24, 35
    im = cv2.imdecode(np.fromfile(photos[key].path, np.uint8), cv2.IMREAD_COLOR)
    show = ["point 7", "point 8", "point 24", "point 69", "point 71", "point 35", "point 68", "point 32"]
    pr_ref = {l: cv2.projectPoints(X[l][None], rv, tv, K, D)[0].ravel() for l in show if l in X}
    pr_ba = {l: B.project(pose[key], X[l]) for l in show if l in X}
    ck = {l: u for l, u in zip(lab, uv) if l in show}
    pts = np.array(list(ck.values()) + [pr_ref[l] for l in ck])
    c0 = pts.min(0) - [60, 70]; c1 = pts.max(0) + [60, 50]
    x0, y0 = np.maximum(c0, 0).astype(int); x1, y1 = np.minimum(c1, [im.shape[1], im.shape[0]]).astype(int)
    sc = 900 / (x1 - x0); crop = cv2.resize(im[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    P = lambda p: tuple(int(v) for v in (np.asarray(p) - [x0, y0]) * sc)
    for l in pr_ref:
        if l in ck or l in ("point 69", "point 71", "point 7", "point 8"):
            cv2.drawMarker(crop, P(pr_ba[l]), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.drawMarker(crop, P(pr_ref[l]), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(crop, l[6:], (P(pr_ref[l])[0] + 6, P(pr_ref[l])[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    for l, u in ck.items():
        cv2.circle(crop, P(u), 8, (0, 255, 0), 2)
        cv2.putText(crop, l[6:], (P(u)[0] + 8, P(u)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.rectangle(crop, (0, 0), (900, 22), (0, 0, 0), -1)
    cv2.putText(crop, f"{key} x{sc:.1f}  green click / red BA12 / cyan refit", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(crop)
W = max(t.shape[1] for t in tiles)
cv2.imwrite(f"{sys.argv[0].rsplit('/', 1)[0]}/{out_name}", np.vstack([cv2.copyMakeBorder(t, 0, 4, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 90])
