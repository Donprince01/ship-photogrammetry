"""Per-photo mask growth: median offset (full-res px) from the mask outline to the strongest image edge across it.
usage: mask_edge2.py out.tsv [erode_px_for_test] [max_photos]  -> name<TAB>offset<TAB>samples (offset < 0: mask too big)"""
import sys, numpy as np, cv2
from pathlib import Path
ba = Path("work-rs-data2/control-mesh-ba12"); R = 8
out = sys.argv[1]; ero = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0; nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
names = sorted(p.name[:-4] for p in (ba / "fusion-masks-orig").glob("*.png"))[:nmax]
res = []
for n in names:
    im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / n), np.uint8), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(ba / "fusion-masks-orig" / (n + ".png")), cv2.IMREAD_GRAYSCALE)
    if im is None or m is None or im.shape != m.shape: continue
    mb = (m >= 128).astype(np.uint8)
    if ero > 0:
        mb = (cv2.distanceTransform(mb, cv2.DIST_L2, 5) > ero).astype(np.uint8)
    if mb.sum() < 500: continue
    g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    sm = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 2.0)
    nx, ny = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    edge = (mb - cv2.erode(mb, np.ones((3, 3), np.uint8))) > 0
    edge[:2] = edge[-2:] = False; edge[:, :2] = edge[:, -2:] = False           # not the photo border
    ys, xs = np.nonzero(edge)
    if len(xs) < 200: continue
    k = np.random.default_rng(0).choice(len(xs), min(6000, len(xs)), replace=False); xs, ys = xs[k], ys[k]
    nn = np.stack([-nx[ys, xs], -ny[ys, xs]], 1); nl = np.linalg.norm(nn, axis=1); ok = nl > 1e-3
    xs, ys, nn = xs[ok], ys[ok], nn[ok] / nl[ok, None]
    ts = np.arange(-R, R + 0.01, 0.5)
    px = (xs[:, None] + nn[:, 0:1] * ts).astype(np.float32); py = (ys[:, None] + nn[:, 1:2] * ts).astype(np.float32)
    gn = np.abs(cv2.remap(gx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * nn[:, 0:1]
                + cv2.remap(gy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * nn[:, 1:2])
    j = gn.argmax(1); peak = gn[np.arange(len(j)), j]
    sel = (j > 0) & (j < len(ts) - 1) & (peak > max(30.0, np.percentile(peak, 50)))
    if sel.sum() < 100: continue
    o = ts[j[sel]] + 0.5                       # +0.5: the outline pixel is the last one inside
    res.append((n, float(np.median(o)), int(sel.sum()), im.shape[1], trust.get(n, 0.0)))
with open(out, "w", encoding="utf-8") as f:
    for r in res: f.write(f"{r[0]}\t{r[1]:.2f}\t{r[2]}\t{r[3]}\t{r[4]:.3f}\n")
a = np.array([r[1] for r in res])
print(f"erode {ero}: {len(res)} photos, per-photo median offset {np.median(a):+.2f} px (p10 {np.percentile(a, 10):+.1f}, p90 {np.percentile(a, 90):+.1f}); "
      f"<= -2 px: {int((a <= -2).sum())}, >= 0: {int((a >= 0).sum())}")
