"""Overlay of two sets of sections (tools_shipsdf_sections.py sections.txt): A in dark grey, B in colour.
usage: python um_compare_fig.py <A sections.txt> <B sections.txt> <out.jpg> [labelA] [labelB]"""
import sys, numpy as np, cv2
def read(path):
    out = []
    for line in open(path, encoding="utf-8"):
        fam, name, closed, pts = line.rstrip("\n").split(";")
        out.append((fam, name, closed == "1", np.array(pts.split(","), float).reshape(-1, 3)))
    return out
A, B = read(sys.argv[1]), read(sys.argv[2])
la = sys.argv[4] if len(sys.argv) > 4 else "your Rhino model"
lb = sys.argv[5] if len(sys.argv) > 5 else "photo model (ShipSDF run 9)"
CA = (60, 60, 60); CB = {"Stations": (40, 40, 210), "Waterlines": (210, 90, 40), "Buttocks": (60, 150, 30),
                          "Hull stations": (30, 30, 200), "Hull waterlines": (200, 80, 0), "Hull outline": (0, 120, 220)}   # bgr
def canvas(x0, x1, y0, y1, s, pad=30):
    W = int((x1 - x0) * s) + 2 * pad; H = int((y1 - y0) * s) + 2 * pad
    im = np.full((H, W, 3), 255, np.uint8)
    f = lambda u, v: np.c_[(u - x0) * s + pad, (y1 - v) * s + pad].astype(np.int32)
    return im, f
def draw(im, f, P, closed, col, th=1, axes=(0, 2)):
    cv2.polylines(im, [f(P[:, axes[0]], P[:, axes[1]])], closed, col, th, cv2.LINE_AA)
def grid(im, f, xs, zs, lab=True):
    for x in xs:
        a = f(np.array([x, x]), np.array([zs[0], zs[-1]]))
        cv2.line(im, tuple(a[0]), tuple(a[1]), (225, 225, 225), 1)
        if lab: cv2.putText(im, f"{x / 1000:.0f}", (int(a[1][0]) + 2, int(a[1][1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    for z in zs:
        a = f(np.array([xs[0], xs[-1]]), np.array([z, z]))
        cv2.line(im, tuple(a[0]), tuple(a[1]), (225, 225, 225), 1)
        if lab: cv2.putText(im, f"{z / 1000:.0f}", (int(a[0][0]) - 24, int(a[0][1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
def title(im, t):
    cv2.putText(im, t, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
S = 14.0 / 1000                                                            # px per mm
panels = []
# 1 profile: centreline buttock + sheer lines
im, f = canvas(0, 102000, -3500, 24500, S)
grid(im, f, np.arange(0, 102001, 10000), np.arange(-2000, 24001, 2000))
for sets, col in ((A, None), (B, None)):
    for fam, name, closed, P in sets:
        if (fam == "Buttocks" and name == "Buttock Y 0") or name.startswith("Sheer line") or name in ("Stem profile", "Stern profile"):
            draw(im, f, P, closed, CA if sets is A else CB["Hull outline" if fam == "Hull outline" else "Buttocks"], 1 if sets is A else 2)
title(im, f"profile: centreline cut (Buttock Y 0) and sheer lines   -- grey/black: {la}   -- colour: {lb}   (grid 10 m x 2 m)")
panels.append(im)
# 2 plan: hull waterlines every 2 m
im, f = canvas(0, 102000, -10000, 10000, S)
grid(im, f, np.arange(0, 102001, 10000), np.arange(-10000, 10001, 2000))
for sets in (A, B):
    for fam, name, closed, P in sets:
        if fam == "Hull waterlines" and int(name.split()[3]) % 2000 == 0:
            draw(im, f, P, closed, CA if sets is A else CB[fam], 1 if sets is A else 2, (0, 1))
title(im, "plan: hull waterlines Z 6, 8, 10, 12, 14, 16 m")
panels.append(im)
W = max(p.shape[1] for p in panels)
# 3 body plan: hull stations every 4 m, aft half left (starboard), fore half right (port)
S2 = 28.0 / 1000
im, f = canvas(-10500, 10500, 4000, 18500, S2)
grid(im, f, np.arange(-10000, 10001, 2000), np.arange(4000, 18001, 2000))
for sets in (A, B):
    for fam, name, closed, P in sets:
        if fam == "Hull stations":
            x = float(name.split()[3])
            if x % 4000 != 0: continue
            side = P[:, 1] <= 0 if x < 50000 else P[:, 1] >= 0
            Q = P[side]
            if len(Q) > 1:
                draw(im, f, Q, False, CA if sets is A else CB[fam], 1 if sets is A else 2, (1, 2))
title(im, "body plan: hull stations every 4 m (aft half left, fore half right)")
body = im
# 4 full station cuts through the superstructure
stations = (24000, 32000, 40000, 44000, 50000, 56000, 62000, 66000, 70000, 74000, 80000, 90000)
S3 = 11.0 / 1000
tiles = []
for x in stations:
    im, f = canvas(-10500, 10500, 4000, 25000, S3, pad=18)
    grid(im, f, np.arange(-10000, 10001, 5000), np.arange(5000, 25001, 5000), lab=False)
    for sets in (A, B):
        for fam, name, closed, P in sets:
            if fam == "Stations" and name == f"Station X {x}":
                draw(im, f, P, closed, CA if sets is A else CB[fam], 1, (1, 2))
    cv2.putText(im, f"X {x / 1000:.0f} m", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(im)
row1 = np.hstack(tiles[:6]); row2 = np.hstack(tiles[6:])
sta = np.vstack([row1, row2])
cv2.putText(sta, "station cuts (everything), grid 5 m", (8, sta.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
Hh = max(body.shape[0], sta.shape[0])
padh = lambda im: cv2.copyMakeBorder(im, 0, Hh - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
lower = np.hstack([padh(body), padh(sta)])
W = max(W, lower.shape[1])
padw = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, W - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
out = np.vstack([padw(p) for p in panels] + [padw(lower)])
cv2.imwrite(sys.argv[3], out, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("wrote", sys.argv[3], out.shape)
