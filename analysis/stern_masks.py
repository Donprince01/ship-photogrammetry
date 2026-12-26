"""Stern bumper check: crops of the photos that have clicks on 3/7, with the training mask outline (yellow), the original
mask outline (blue), a run's silhouette outline (red) and points 3/7/4/8 projected with the BA12 camera (green).
usage: stern_masks.py out.jpg run [n]"""
import sys, csv, ntpath, numpy as np, torch, cv2
from pathlib import Path
import tools_sil_eval as E
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.15)
BA = "work-rs-data2/control-mesh-ba12"
out, run = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
growth = {}
for l in open("work-rs-data2/shipsdf/mask_growth_ba12.tsv", encoding="utf-8"):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 2: growth[f[0]] = float(np.clip(-float(f[1]), 0, 6))
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
pts = {k: P[f"point {k}"] for k in (3, 7, 4, 8)}
clicked = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4 and r[1].strip() in ("point 3", "point 7"):
        clicked.setdefault(ntpath.basename(r[0]).casefold(), set()).add(r[1].strip().split()[-1])
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
cams = [c for c in E.read_cameras(BA) if (c["name"] in only if only else c["name"].casefold() in clicked) and trust.get(c["name"], 0) <= 0.6
        and not any(k in c["name"] for k in ("_doubles", "unplaced", "DO NOT USE"))]
mid = (pts[3] + pts[7]) / 2
cand = []
for c in cams:
    C = -c["R"].T @ c["t"]; d = np.linalg.norm(C - mid)
    cand.append((d, c, (C - mid) / d))
cand.sort(key=lambda s: s[0])
pick = []
for d, c, v in cand:
    if all(np.dot(v, w) < np.cos(np.radians(12)) for _, w in pick):
        pick.append((c, v))
    if len(pick) >= n: break
V, F = E.read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
S = E.surface_samples(V, F, 20_000_000, dev)
box = np.array([[x, y, z] for x in (-1, 16) for y in (-11, 11) for z in (4.6, 12.0)])
tiles = []
for c, v in pick:
    s = min(1.0, 2000 / max(c["w"], c["h"])); W, H = round(c["w"] * s), round(c["h"] * s)
    dep = E.render_depth(S, c, s, dev)
    sil = torch.isfinite(dep)
    for _ in range(2): sil = E.close3(sil)
    sil = sil.cpu().numpy()
    im = cv2.imread(str(Path(BA) / "realityscan/input" / c["name"]))
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    m0 = cv2.imread(str(Path(BA) / "fusion-masks-orig" / (c["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
    g = growth.get(c["name"], 3.5)
    m1 = np.where(cv2.distanceTransform((m0 >= 128).astype(np.uint8), cv2.DIST_L2, 5) > g, 255, 0).astype(np.uint8)
    for m, col in ((m0, (255, 160, 0)), (m1, (0, 230, 255))):
        mb = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127
        im[E.outline(mb)] = col
    im[E.outline(sil)] = (0, 0, 255)
    q = (box @ c["R"].T + c["t"]); q = q[q[:, 2] > 0.5]
    u = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"]) * s; w_ = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]) * s
    x0, x1 = int(np.clip(u.min() - 20, 0, W - 1)), int(np.clip(u.max() + 20, 1, W)); y0, y1 = int(np.clip(w_.min() - 20, 0, H - 1)), int(np.clip(w_.max() + 20, 1, H))
    for k, X in pts.items():
        qq = c["R"] @ X + c["t"]
        if qq[2] > 0.5:
            p = (int((c["fx"] * qq[0] / qq[2] + c["cx"]) * s), int((c["fy"] * qq[1] / qq[2] + c["cy"]) * s))
            cv2.drawMarker(im, p, (0, 255, 0), cv2.MARKER_CROSS, 14, 2); cv2.putText(im, str(k), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cr = im[y0:y1, x0:x1]
    if cr.size == 0: continue
    sc = 460 / cr.shape[0]; cr = cv2.resize(cr, (max(1, int(cr.shape[1] * sc)), 460), interpolation=cv2.INTER_AREA)
    if cr.shape[1] > 900: cr = cv2.resize(cr, (900, int(460 * 900 / cr.shape[1])))
    cr = cv2.copyMakeBorder(cr, 26, 4, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    tr = trust.get(c["name"], 0)
    cv2.putText(cr, f"{Path(c['name']).stem[:40]}  trust {tr:.2f}{' mask' if tr <= 0.1 else ' NO mask'}  growth {g:.1f}px", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(cr)
    print(f"{c['name']:50s} dist {np.linalg.norm(-c['R'].T @ c['t'] - mid):5.1f} m  dir {np.round(v, 2)}  trust {tr:.2f}  clicks {sorted(clicked.get(c["name"].casefold(), []))}")
Wm = max(t.shape[1] for t in tiles); Hm = max(t.shape[0] for t in tiles); rows = []
for i in range(0, len(tiles), 2):
    pair = [cv2.copyMakeBorder(t, 0, Hm - t.shape[0], 0, Wm - t.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles[i:i + 2]]
    if len(pair) == 1: pair.append(np.full_like(pair[0], 30))
    rows.append(np.hstack(pair))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", out, len(tiles), "photos")
