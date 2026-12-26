"""How well do the run's cameras agree over the whole ship? (2026-12-24, after they turned out ~20 cm off at the DREGGEN)

For pairs of photos of different shots: SIFT details on the ship are matched; each true match should lie on the epipolar line of the
other photo. The signed miss (cm at the ship) of the matches that follow one smooth field (a + b x + c z; the rest are wrong
matches) is the disagreement of the two cameras, in one direction only (x 1.4 for the full miss).

usage (PYTHONPATH=.): python analysis/ship_photo_agreement.py [pairs, default 260] [seed] [--cams <tools_ship_ba.py solve>.npz]"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402
import tools_object_track as K  # noqa: E402
from tools_object_tracks import rays  # noqa: E402

NEW = np.load(sys.argv.pop(sys.argv.index("--cams") + 1)) if "--cams" in sys.argv else None; sys.argv = [v for v in sys.argv if v != "--cams"]
t0 = time.time(); cv2.setNumThreads(2); N = int(sys.argv[1]) if len(sys.argv) > 1 else 260; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
BOX = np.array([0.0, 96, -8.7, 8.7, 0.5, 24]); C0 = np.array([48.0, 0, 11]); corners = M.box_corners(BOX)
cams = {c["name"]: c for c in M.cameras(K.RUN)[0]}; info = {}
for n, c in cams.items():
    v = c["C"] - C0; info[n] = (np.degrees(np.arctan2(v[0], -v[1])), c["fx"] / np.linalg.norm(v), np.linalg.norm(v), np.degrees(np.arcsin(v[2] / np.linalg.norm(v))))
names = [n for n in cams if info[n][1] > 9 and info[n][2] > 70]; pairs = []
for i, a in enumerate(names):
    for b in names[i + 1:]:
        da = abs((info[a][0] - info[b][0] + 180) % 360 - 180)
        if M.scene_of(a) != M.scene_of(b) and 2.5 < da < 20 and max(info[a][1], info[b][1]) / min(info[a][1], info[b][1]) < 2.0 and abs(info[a][3] - info[b][3]) < 12:
            pairs.append((a, b))
# spread over the viewing directions and over the shots
seen = {}; sel = []
for i in rng.permutation(len(pairs)):
    a, b = pairs[i]; k = (int(((info[a][0] + info[b][0]) / 2 + 180) // 30), *sorted((M.scene_of(a), M.scene_of(b))))
    if seen.get(k, 0) < 3 and len(sel) < N:
        seen[k] = seen.get(k, 0) + 1; sel.append((a, b))
if NEW is not None:                                                                    # pairs chosen above with the run's own cameras: both sets are judged on the same pairs
    for i, n in enumerate(NEW["names"]):
        if str(n) in cams:
            cams[str(n)].update(R=NEW["R"][i], C=NEW["C"][i], t=-NEW["R"][i] @ NEW["C"][i], fx=float(NEW["f"][i][0]), fy=float(NEW["f"][i][1]), rot=np.zeros(3))
used = sorted({n for p in sel for n in p}); print(f"{len(names)} photos, {len(pairs)} pairs of different shots, {len(sel)} taken ({len(used)} photos)", flush=True)


def load(n):
    f = K.Frame(cams[n], corners, 0.5, up=1.2)
    if not f.ok:
        return n, None
    m = cv2.imread(str(M.BA / "fusion-masks-orig" / (n + ".png")), 0)
    if m is not None:
        k = m[np.clip(f.uv[:, 1].astype(int), 0, m.shape[0] - 1), np.clip(f.uv[:, 0].astype(int), 0, m.shape[1] - 1)] >= 128; f.uv, f.d = f.uv[k], f.d[k]
    return n, f


with ThreadPoolExecutor(8) as ex:
    fr = dict(ex.map(load, used))
print(f"features read, median {int(np.median([len(f.uv) for f in fr.values() if f]))} per photo ({time.time() - t0:.0f} s)", flush=True)


def pair(p):
    a, b = fr[p[0]], fr[p[1]]
    if a is None or b is None or min(len(a.uv), len(b.uv)) < 60:
        return None
    S = a.d @ b.d.T; r1, r2 = rays(a.c, a.uv), rays(b.c, b.uv); w = b.c["C"] - a.c["C"]; o = np.argpartition(-S, 4, 1)[:, :5]; s = np.take_along_axis(S, o, 1); q = np.argsort(-s, 1); o, s = np.take_along_axis(o, q, 1), np.take_along_axis(s, q, 1)
    dd = np.sqrt(np.maximum(2 - 2 * s, 0)); near = np.hypot(*(b.uv[o[:, 1:]] - b.uv[o[:, :1]]).transpose(2, 0, 1)) < 3; riv = np.where(near, 9.0, dd[:, 1:]).min(1); bk = np.argmax(S, 0); back = np.hypot(*(a.uv[bk[o[:, 0]]] - a.uv).T) < 3
    k = np.flatnonzero(back & (dd[:, 0] < 0.8 * riv) & (dd[:, 0] < 0.75)); j = o[k, 0]
    if len(k) < 15:
        return None
    n = np.cross(r1[k], r2[j]); e = (w * n).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-12); c_ = (r1[k] * r2[j]).sum(1); t = ((r1[k] @ w) - c_ * (r2[j] @ w)) / np.maximum(1 - c_ ** 2, 1e-12); X = a.c["C"] + t[:, None] * r1[k]
    y = -8.0 if abs(info[p[0]][0]) < 90 else 8.0; side = a.c["C"] + ((y - a.c["C"][1]) / r1[k][:, 1])[:, None] * r1[k]                                                     # place on the ship's side
    g = (np.abs(e) < 1.5) & (X[:, 0] > -8) & (X[:, 0] < 104) & (np.abs(X[:, 1]) < 25); e, P = e[g], side[g]
    if len(e) < 15:
        return None
    A = np.c_[np.ones(len(e)), (P[:, 0] - 48) / 40, (P[:, 2] - 11) / 10]; best = None; r = np.random.default_rng(0)
    for _ in range(400):
        i = r.choice(len(e), 3, replace=False)
        try:
            x = np.linalg.solve(A[i], e[i])
        except np.linalg.LinAlgError:
            continue
        if np.abs(x).max() > 1.6:
            continue
        ok = np.abs(A @ x - e) < 0.05
        if best is None or ok.sum() > best.sum():
            best = ok
    chance = len(e) * 0.10 / 3.0                                                                                       # wrong matches that fall in a 10 cm band by accident
    if best is None or best.sum() < max(14, 3.0 * chance + 6):
        return (p, None, len(e), 0)
    x = np.linalg.lstsq(A[best], e[best], rcond=None)[0]; return p, np.c_[P[best], e[best], (e - A @ x)[best]], len(e), int(best.sum())


with ThreadPoolExecutor(8) as ex:
    R = [r for r in ex.map(pair, sel) if r]
G = [r for r in R if r[1] is not None]; print(f"{len(G)} of {len(sel)} pairs tie together ({time.time() - t0:.0f} s); matches per pair median {int(np.median([r[3] for r in G]))}")
pm = np.array([np.median(np.abs(r[1][:, 3])) for r in G]) * 100; print(f"miss per pair of photos (cm, one direction): median {np.median(pm):.1f}, 25% {np.quantile(pm, .25):.1f}, 75% {np.quantile(pm, .75):.1f}, 90% {np.quantile(pm, .9):.1f}; after taking out a smooth shift {100 * np.median([np.median(np.abs(r[1][:, 4])) for r in G]):.1f}")
print(f"\n{'place':>28s}   pairs  matches  miss median  75%   90%")
for lab, ax, bins in (("x", 0, np.arange(0, 97, 12)), ("z", 2, np.array([0, 5, 8, 11, 14, 18, 24]))):
    for lo, hi in zip(bins[:-1], bins[1:]):
        v = [np.median(np.abs(q[:, 3])) * 100 for r in G for q in [r[1][(r[1][:, ax] >= lo) & (r[1][:, ax] < hi)]] if len(q) >= 4]; m = sum(((r[1][:, ax] >= lo) & (r[1][:, ax] < hi)).sum() for r in G)
        if len(v) >= 5:
            print(f"{lab + f' {lo:.0f}-{hi:.0f} m':>28s}   {len(v):5d}  {m:7d}  {np.median(v):8.1f} {np.quantile(v, .75):7.1f} {np.quantile(v, .9):5.1f}")
sc = {}
for r in G:
    for n in r[0]:
        sc.setdefault(M.scene_of(n), []).append(np.median(np.abs(r[1][:, 3])) * 100)
print("\nshots, worst first: " + ", ".join(f"{k} {np.median(v):.0f} cm ({len(v)})" for k, v in sorted(sc.items(), key=lambda t: -np.median(t[1])) if len(v) >= 3)[:1500]); print(f"{time.time() - t0:.0f} s")
