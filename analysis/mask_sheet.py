"""contact sheet of an object's masks that pass the measured checks, a few per scene (25 Dec 2026)
usage: python analysis/mask_sheet.py catch_port out.jpg [--per 3] [--w 480] [--cover .6] [--around .06] [--leak .06]"""
import argparse, csv, glob, re, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "."); import tools_ship_points as SP
a = argparse.ArgumentParser(); a.add_argument("object"); a.add_argument("out"); a.add_argument("--per", type=int, default=3); a.add_argument("--w", type=int, default=480); a.add_argument("--cover", type=float, default=.6); a.add_argument("--around", type=float, default=.06); a.add_argument("--leak", type=float, default=.06); a.add_argument("--rows", type=int, default=7); a.add_argument("--masks", default="masks_auto"); o = a.parse_args()
D = Path("work-rs-data2/objects") / o.object / o.masks; f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else 0.
R = [r for r in csv.DictReader(open(glob.glob(str(D / "score_*.csv"))[0])) if f(r, "kept_back_covered") >= o.cover and f(r, "around_covered") <= o.around and f(r, "leak") <= o.leak]
S = {}
for r in R: m = re.match(r"(.+_s\d+)_\d+\.", r["photo"]); S.setdefault(m.group(1) if m else r["photo"], []).append(r)
L = []
for k, v in sorted(S.items(), key=lambda t: -max(f(r, "px_per_m") for r in t[1])): v.sort(key=lambda r: r["photo"]); L += [v[i] for i in sorted({round(j) for j in np.linspace(0, len(v) - 1, min(o.per, len(v)))})]
T = []
for r in L:
    p = r["photo"]; I = cv2.imread(str(SP.BA / "dense/images" / p)); M = cv2.imread(str(D / (p + ".png")), 0)
    if M is None: M = cv2.imread(str(D / (Path(p).stem + ".png")), 0)
    if I is None or M is None: continue
    if M.shape != I.shape[:2]: M = cv2.resize(M, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_NEAREST)
    y, x = np.nonzero(M >= 200)
    if not len(y): continue
    x0, x1, y0, y1 = np.percentile(x, .5), np.percentile(x, 99.5), np.percentile(y, .5), np.percentile(y, 99.5); g = .08 * max(x1 - x0, y1 - y0); x0, x1, y0, y1 = int(max(0, x0 - g)), int(min(I.shape[1], x1 + g)), int(max(0, y0 - g)), int(min(I.shape[0], y1 + g)); C, m = I[y0:y1, x0:x1], M[y0:y1, x0:x1]; s = min(o.w / C.shape[1], .62 * o.w / C.shape[0]); C = cv2.resize(C, (min(o.w, max(2, int(C.shape[1] * s))), min(int(.62 * o.w), max(2, int(C.shape[0] * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); m = cv2.resize(m, (C.shape[1], C.shape[0]), interpolation=cv2.INTER_NEAREST)
    G = C.copy(); G[m >= 200] = (.65 * G[m >= 200] + .35 * np.array([80, 80, 255])).astype(np.uint8); u = (m > 0) & (m < 200); G[u] = (.75 * G[u] + .25 * np.array([0, 255, 255])).astype(np.uint8); c, _ = cv2.findContours((m >= 200).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); cv2.drawContours(G, c, -1, (0, 255, 0), 1)
    t = np.zeros((int(.62 * o.w) + 18, o.w, 3), np.uint8); t[18:18 + G.shape[0], :G.shape[1]] = G; cv2.putText(t, f"{len(T) + 1}  {p[:44]}  {f(r, 'px_per_m'):.0f}px/m fill {f(r, 'fill'):.2f}", (3, 13), 0, .4, (255, 255, 255), 1, cv2.LINE_AA); T.append(t); print(len(T), p, r["kept_back_covered"], r["around_covered"], r["leak"], r["fill"])
while len(T) % 4: T.append(np.zeros_like(T[0]))
cv2.imwrite(o.out, np.vstack([np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)]), [1, 88]); print(len(R), "pass,", len(T), "drawn")
