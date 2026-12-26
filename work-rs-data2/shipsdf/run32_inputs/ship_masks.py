"""New ship masks for photos whose mask outlines something else (2026-12-25; kzPVXWsR3RA_s000_0080-0095: a harbour crane).
The run's mesh, projected with the solved camera, tells SAM 2.1 where the ship is: a box, points on the ship, points off it. The old mask is
the thing in front of the ship there, so it is cut out; the result stays within a few pixels of the projected ship.
usage (PYTHONPATH=.): python ship_masks.py <mesh.obj> <sheet.jpg> <photo> [...]     writes <ba13>/fusion-masks-orig/<photo>.png (a real folder)"""
import sys
from pathlib import Path
import cv2, numpy as np
import config
import tools_mesh_metrics as MM
from tools_sil_eval import read_cameras, read_obj
from ultralytics import SAM

BA = Path("work-rs-data2/control-mesh-ba13"); OLD = Path("work-rs-data2/control-mesh-ba12/fusion-masks-orig"); NEW = BA / "fusion-masks-orig"
cams = {c["name"]: c for c in read_cameras(BA)}; V, F = read_obj(sys.argv[1]); P, _ = MM.samples(V, F, 5000000); P = np.asarray(P.cpu() if hasattr(P, "cpu") else P, np.float64)
sam = SAM(config.SAM_MODEL); rng = np.random.default_rng(0); tiles = []


def spread(m, k):                                        # k points well inside m, far from each other
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); ys, xs = np.nonzero(d > min(8, 0.6 * d.max())); q = np.stack([xs, ys], 1).astype(float)
    if len(q) == 0:
        return np.zeros((0, 2))
    q = q[rng.choice(len(q), min(4000, len(q)), replace=False)]; got = [q[np.argmax(d[q[:, 1].astype(int), q[:, 0].astype(int)])]]
    while len(got) < k:
        got.append(q[np.argmax(np.min(np.linalg.norm(q[:, None] - np.array(got)[None], axis=2), 1))])
    return np.array(got)


for n in sys.argv[3:]:
    c = cams[n]; W, H = c["w"], c["h"]; im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), cv2.IMREAD_COLOR); old = cv2.imread(str(OLD / (n + ".png")), 0) >= 128
    Y = P @ c["R"].T + c["t"]; k = Y[:, 2] > 0.3; u = np.round(c["fx"] * Y[k, 0] / Y[k, 2] + c["cx"]).astype(int); v = np.round(c["fy"] * Y[k, 1] / Y[k, 2] + c["cy"]).astype(int); g = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    s = np.zeros((H, W), np.uint8); s[v[g], u[g]] = 1; s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); front = cv2.dilate(old.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; vis = (s > 0) & ~front
    pos = spread(vis, 9); near = cv2.dilate(s, np.ones((121, 121), np.uint8)) > 0; far = near & ~(cv2.dilate(s, np.ones((41, 41), np.uint8)) > 0); neg = np.vstack([spread(far & ~old, 5), spread(old & near, 4)])
    ys, xs = np.nonzero(vis); bx = [max(0, xs.min() - 6), max(0, ys.min() - 6), min(W, xs.max() + 6), min(H, ys.max() + 6)]
    r = sam(im, bboxes=[bx], points=[[list(map(float, p)) for p in np.vstack([pos, neg])]], labels=[[1] * len(pos) + [0] * len(neg)], conf=0.01, verbose=False)[0]
    m = r.masks.data[0].cpu().numpy() > 0.5; m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0; m &= cv2.dilate(s, np.ones((25, 25), np.uint8)) > 0; m &= ~old
    nl, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); keep = [i for i in range(1, nl) if st[i, 4] > 0.01 * m.sum()]; m = np.isin(lab, keep); fill = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0; m = fill & ~old
    cv2.imwrite(str(NEW / (n + ".png")), m.astype(np.uint8) * 255); iou = (m & vis).sum() / (m | vis).sum(); print(f"{n}: overlap with the visible part of the projected ship {iou:.3f}, {m.sum() / vis.sum():.2f} of its area", flush=True)
    t = im.copy(); cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (0, 0, 255), 2); [cv2.circle(t, (int(p[0]), int(p[1])), 6, (0, 255, 0), -1) for p in pos]; [cv2.circle(t, (int(p[0]), int(p[1])), 6, (255, 0, 255), -1) for p in neg]
    x0, x1, y0, y1 = max(0, bx[0] - 60), min(W, bx[2] + 60), max(0, bx[1] - 60), min(H, bx[3] + 60); t = t[y0:y1, x0:x1]; f = min(640 / t.shape[1], 330 / t.shape[0]); t = cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); a = np.zeros((350, 640, 3), np.uint8); a[20:20 + t.shape[0], :t.shape[1]] = t; cv2.putText(a, f"{n} {iou:.2f}", (4, 14), 0, 0.45, (0, 255, 255), 1); tiles.append(a)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
