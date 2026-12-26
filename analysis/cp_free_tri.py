"""Triangulate every user control point from its clicks alone (BA12 final cameras, SIMPLE_RADIAL), no mirror or
prior: is the BA's forced symmetry about y = 0 where the photos put the ship's mirror plane?"""
import csv, numpy as np, collections
from step4_anchored_ba import ascii_name
from step4_control_mesh import read_observations
D = "work-rs-data2/control-mesh-ba12/seed"
cams = {}
for l in open(f"{D}/cameras.txt", encoding="utf-8"):
    if l.startswith("#") or not l.strip(): continue
    q = l.split(); cams[int(q[0])] = [float(v) for v in q[4:]]
def q2R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
imgs = {}
for l in open(f"{D}/images.txt", encoding="utf-8"):
    if l.startswith("#") or not l.strip(): continue
    q = l.split(maxsplit=9)
    if len(q) < 10: continue
    R = q2R(np.array(q[1:5], float)); t = np.array(q[5:8], float)
    imgs[q[9].strip().casefold()] = (R, t, cams[int(q[8])])
bp = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
clk = read_observations(__import__("pathlib").Path("work-rs-data2/clicks_v12.csv"), set(), bp)
obs = collections.defaultdict(list)
for key, d in clk.items():
    k = ascii_name(key).casefold()
    if k not in imgs: continue
    R, t, (f, cx, cy, kk) = imgs[k]
    for lab, (u, v) in d.items():
        ad, bd = (u - cx) / f, (v - cy) / f; a, b = ad, bd
        for _ in range(20):
            r2 = a * a + b * b; a, b = ad / (1 + kk * r2), bd / (1 + kk * r2)
        dc = np.array([a, b, 1.0]); dw = R.T @ dc; dw /= np.linalg.norm(dw)
        obs[lab].append((-R.T @ t, dw, R, t, f, cx, cy, kk, u, v))
def proj(X, R, t, f, cx, cy, kk):
    P = R @ X + t; a, b = P[0] / P[2], P[1] / P[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * d * a + cx, f * d * b + cy]), P[2]
res = {}
for lab, O in obs.items():
    if len(O) < 3 or lab not in bp: continue
    w = np.ones(len(O))
    for it in range(15):
        A = np.zeros((3, 3)); b = np.zeros(3)
        X = bp[lab] if it == 0 else X
        for (C, dw, *_), wi in zip(O, w):
            dep = max(np.dot(X - C, dw), 1.0)
            M = (np.eye(3) - np.outer(dw, dw)) * wi / dep ** 2; A += M; b += M @ C
        X = np.linalg.solve(A, b)
        e = np.array([np.linalg.norm(proj(X, R, t, f, cx, cy, kk)[0] - [u, v]) * 1920 / max(2 * cx, 1) for (_, _, R, t, f, cx, cy, kk, u, v) in O])
        s = max(1.4826 * np.median(e), 1.0); w = 1 / np.maximum(1, e / (2 * s))
    eb = np.array([np.linalg.norm(proj(bp[lab], R, t, f, cx, cy, kk)[0] - [u, v]) for (_, _, R, t, f, cx, cy, kk, u, v) in O])
    ef = np.array([np.linalg.norm(proj(X, R, t, f, cx, cy, kk)[0] - [u, v]) for (_, _, R, t, f, cx, cy, kk, u, v) in O])
    res[lab.split()[-1]] = (X, bp[lab], len(O), np.median(eb), np.median(ef))
print("point   clicks   free - BA (cm) x y z      click err px BA / free")
for k in sorted(res, key=int):
    X, B, n, eb, ef = res[k]
    print(f"{k:>5} {n:6d}   {(X-B)[0]*100:+6.1f} {(X-B)[1]*100:+6.1f} {(X-B)[2]*100:+6.1f}      {eb:5.1f} / {ef:5.1f}")
pairs = [(0,5),(1,6),(3,7),(4,8),(13,14),(12,11),(9,10),(19,22),(21,20),(39,40),(16,15),(44,46),(36,37),(38,41),(17,18),(48,47),(24,32),(53,54),(55,56),(58,61),(59,60),(68,69),(77,78),(79,80),(62,63),(65,66)]
print("mirror pairs, freely triangulated: centre y (cm), and half-width difference")
cs = []
for a, b in pairs:
    if str(a) in res and str(b) in res:
        ya, yb = res[str(a)][0][1], res[str(b)][0][1]; c = (ya + yb) / 2 * 100; cs.append(c)
        print(f"   {a}/{b}: centre {c:+6.1f} cm   (x {res[str(a)][0][0]:.1f}, z {res[str(a)][0][2]:.1f})")
print(f"median centre {np.median(cs):+.1f} cm, mean {np.mean(cs):+.1f}")
for k in ("29", "45", "2", "23", "52", "49", "50", "64"):
    if k in res: print(f"centreline point {k}: free y {res[k][0][1]*100:+.1f} cm (BA {res[k][1][1]*100:+.1f})")
