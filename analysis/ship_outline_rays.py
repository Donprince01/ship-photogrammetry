"""How far does the model's outline lie from the ship's outline in the photos, in metres? (26 Dec 2026)
For every photo: the pixels on the edge of the ship's mask (towards sky, sea or shore) near a given place, and per pixel the smallest distance between its sight line and the
model. On the true outline a sight line just touches the ship (0); above 0 the model is too small there, below 0 it sticks out too far.
usage (PYTHONPATH=.:analysis, CUDA_VISIBLE_DEVICES=-1): python analysis/ship_outline_rays.py run36 run37 --box=94,99,-.5,.5,7.6,11.6 [--n 40] [--bins z,8]"""
import argparse, sys, time

import cv2, numpy as np, torch

sys.path[:0] = [".", "analysis"]
import tools_shipsdf as T; T.DEV = "cpu"
import tools_ship_points as SP
from ship_views import Net

p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--box", required=True); p.add_argument("--n", type=int, default=60, help="photos, the sharpest ones"); p.add_argument("--per", type=int, default=150, help="edge pixels per photo"); p.add_argument("--bins", default="z,8"); p.add_argument("--reach", type=float, default=.45); p.add_argument("--least", type=float, default=15, help="pixels per metre"); p.add_argument("--touch", default="", help="x0,x1,y0,y1,z0,z1: only sight lines that touch the ship in here (the box itself must be wide enough to hold the whole sight line)"); p.add_argument("--steps", type=int, default=64); p.add_argument("--erode-file", default="", help="how much each mask is too wide (name<TAB>offset in pixels, minus = too wide), taken off again"); p.add_argument("--erode", type=float, default=3.5, help="for photos not in that file"); o = p.parse_args(); t0 = time.time()
b = np.array([float(v) for v in o.box.split(",")]); lo, hi = b[0::2], b[1::2]; mid = (lo + hi) / 2; M = SP.BA / "fusion-masks-orig"; cams = SP.cameras(); cams = list(cams.values()) if isinstance(cams, dict) else list(cams)
grow = {}
if o.erode_file:
    for l in open(o.erode_file, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2 and not l.startswith("#"): grow[f[0]] = float(np.clip(-float(f[1]), 0, 8))
nets = {r.split("=")[0]: Net("work-rs-data2/shipsdf/" + r.split("=")[-1], "cpu", .2) for r in o.runs}; first = next(iter(nets.values()))
def scale(c): z = float((c["R"] @ mid + np.asarray(c["t"]).reshape(3))[2]); return c["fx"] / z if z > 1 else 0
cams = [c for c in sorted(cams, key=lambda c: -scale(c)) if scale(c) >= o.least]; rng = np.random.default_rng(0); O, D, S0, S1, who = [], [], [], [], []; used = 0
for c in cams:
    if used >= o.n: break
    R, t = np.asarray(c["R"], float), np.asarray(c["t"], float).reshape(3); C = -R.T @ t; m = cv2.imread(str(M / (c["name"] + ".png")), 0)
    if m is None: continue
    h, w = m.shape; sx, sy = w / c["w"], h / c["h"]; g = np.stack(np.meshgrid(*[np.linspace(a, e, 9) for a, e in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3) @ R.T + t
    if (g[:, 2] < 1).any(): continue
    u = (g[:, 0] / g[:, 2] * c["fx"] + c["cx"]) * sx; v = (g[:, 1] / g[:, 2] * c["fy"] + c["cy"]) * sy; x0, x1, y0, y1 = int(max(u.min(), 6)), int(min(u.max(), w - 7)), int(max(v.min(), 6)), int(min(v.max(), h - 7))
    if x1 - x0 < 8 or y1 - y0 < 8: continue
    q = (m[y0 - 3:y1 + 4, x0 - 3:x1 + 4] > 127).astype(np.uint8); e = (q > 0) & (cv2.erode(q, np.ones((3, 3), np.uint8)) == 0); ys, xs = np.nonzero(e[3:-3, 3:-3])
    if len(xs) < 12: continue
    k = rng.choice(len(xs), min(o.per * 6, len(xs)), False); px, py = (xs[k] + x0 + .5) / sx, (ys[k] + y0 + .5) / sy; d = np.stack([(px - c["cx"]) / c["fx"], (py - c["cy"]) / c["fy"], np.ones(len(k))], 1) @ R; d /= np.linalg.norm(d, axis=1, keepdims=True)
    # part of each sight line inside the box
    with np.errstate(divide="ignore", invalid="ignore"): a, e2 = (lo - C) / d, (hi - C) / d
    n0, n1 = np.minimum(a, e2).max(1), np.maximum(a, e2).min(1); ok = n1 > n0 + .02
    if ok.sum() < 8: continue
    j = np.nonzero(ok)[0][:o.per]; used += 1; O.append(np.repeat(C[None], len(j), 0)); D.append(d[j]); S0.append(n0[j]); S1.append(n1[j]); who += [c["name"]] * len(j)
O, D, S0, S1 = (np.concatenate(v) for v in (O, D, S0, S1)); who = np.array(who); s = np.linspace(0, 1, o.steps); P = O[:, None] + D[:, None] * (S0[:, None] + (S1 - S0)[:, None] * s[None])[..., None]; print(f"{used} photos, {len(O)} edge pixels ({time.time() - t0:.0f} s)")
sz = {c['name']: scale(c) for c in cams}; wide = np.array([(grow.get(w, o.erode) if o.erode_file else 0) / sz[w] for w in who], np.float32); print(f'masks taken as {1 * np.median([grow.get(w, o.erode) if o.erode_file else 0 for w in who]):.1f} pixels too wide (median)'); E, at = {}, None
for n, m in nets.items():
    f = np.concatenate([m.sdf(torch.as_tensor(P[i:i + 2000].reshape(-1, 3), dtype=torch.float32)).detach().numpy().reshape(-1, o.steps) for i in range(0, len(P), 2000)]); i = f.argmin(1); E[n] = f[np.arange(len(f)), i] - wide; at = P[np.arange(len(f)), i] if at is None else at
near = np.all([abs(v) < o.reach for v in E.values()], 0)
if o.touch: tb = np.array([float(v) for v in o.touch.split(',')]); near &= ((at > tb[0::2]) & (at < tb[1::2])).all(1)
if 1: print(f"{int(near.sum())} of them within {o.reach} m of every model")
ax, nb = o.bins.split(","); ax = "xyz".index(ax); ed = np.linspace(lo[ax], hi[ax], int(nb) + 1); print("part".ljust(14) + "pixels photos " + "".join(f"{n + ' median / size / 90%':>34s}" for n in E))
def line(name, k): print(name.ljust(14) + f"{int(k.sum()):6d} {len(set(who[k])):6d} " + "".join(f"{100 * np.median(v[k]):+12.1f} /{100 * np.median(abs(v[k])):6.1f} /{100 * np.quantile(abs(v[k]), .9):6.1f} cm " for v in E.values()))
line("all", near)
for a, e in zip(ed[:-1], ed[1:]):
    k = near & (at[:, ax] >= a) & (at[:, ax] < e)
    if k.sum() > 10: line(f"{'xyz'[ax]} {a:.1f}-{e:.1f}", k)
sc = {c["name"]: scale(c) for c in cams}; px = np.array([sc[w] for w in who])
for n, v in E.items():                                          # masks a pixel too wide, or the model too small?  error = a metres + b pixels
    u = [w for w in dict.fromkeys(who[near])]; y = np.array([np.median(v[near & (who == w)]) for w in u]); x = np.array([1 / sc[w] for w in u]); A = np.stack([np.ones(len(x)), x], 1); W = np.ones(len(x))
    for _ in range(20): q = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]; W = 1 / np.sqrt(1 + ((A @ q - y) / .02) ** 2)
    print(f"{n}: over {len(u)} photos ({1 / x.max():.0f}-{1 / x.min():.0f} pixels per metre) the difference is {100 * q[0]:+.1f} cm plus {q[1]:+.2f} pixels")
print(f"({time.time() - t0:.0f} s)")
