"""Are the ship masks too big? Along the mask outline, find the strongest image edge within +-R px across the outline.
offset > 0: the image edge lies outside the mask (mask too small); < 0: inside (mask too big). Full-resolution pixels."""
import sys, random, numpy as np, cv2
from pathlib import Path
ba = Path("work-rs-data2/control-mesh-ba12"); R = 8
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
names = sorted(n for n, r in trust.items() if r < 0.1 and (ba / "fusion-masks-orig" / (n + ".png")).exists())
random.seed(1); names = random.sample(names, min(int(sys.argv[1]) if len(sys.argv) > 1 else 60, len(names)))
allo, rows = [], []
for n in names:
    im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / n), np.uint8), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(ba / "fusion-masks-orig" / (n + ".png")), cv2.IMREAD_GRAYSCALE)
    if im is None or m is None or im.shape != m.shape: continue
    g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mb = cv2.GaussianBlur((m >= 128).astype(np.float32), (0, 0), 2.0)
    nx, ny = cv2.Sobel(mb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mb, cv2.CV_32F, 0, 1, ksize=3)
    edge = ((m >= 128).astype(np.uint8) - cv2.erode((m >= 128).astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
    ys, xs = np.nonzero(edge)
    if len(xs) < 200: continue
    k = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False); xs, ys = xs[k], ys[k]
    nn = np.stack([-nx[ys, xs], -ny[ys, xs]], 1); nl = np.linalg.norm(nn, axis=1); ok = nl > 1e-3
    xs, ys, nn = xs[ok], ys[ok], nn[ok] / nl[ok, None]                 # outward normal (mask 1 inside)
    ts = np.arange(-R, R + 0.01, 0.5)
    px = (xs[:, None] + nn[:, 0:1] * ts).astype(np.float32); py = (ys[:, None] + nn[:, 1:2] * ts).astype(np.float32)
    gxs = cv2.remap(gx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gys = cv2.remap(gy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gn = np.abs(gxs * nn[:, 0:1] + gys * nn[:, 1:2])                   # gradient across the outline
    j = gn.argmax(1); peak = gn[np.arange(len(j)), j]
    inner = (j > 0) & (j < len(ts) - 1)
    strong = peak > max(30.0, np.percentile(peak, 50))
    sel = inner & strong
    if sel.sum() < 100: continue
    o = ts[j[sel]]; allo.append(o)
    rows.append((n, im.shape[1], int(sel.sum()), float(np.median(o)), float(np.mean(np.abs(o) <= 1))))
for n, w, c, med, f1 in sorted(rows, key=lambda r: r[3]):
    print(f"{n[:44]:44s} w {w:5d}  edges {c:5d}  median offset {med:+.1f} px  within 1 px {f1 * 100:3.0f} %")
a = np.concatenate(allo)
print(f"ALL: {len(rows)} photos, {len(a)} outline samples: median offset {np.median(a):+.2f} px, mean {a.mean():+.2f}, "
      f"p25 {np.percentile(a, 25):+.1f}, p75 {np.percentile(a, 75):+.1f}; per-photo medians: median {np.median([r[3] for r in rows]):+.2f}")
