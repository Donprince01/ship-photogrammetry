"""Does each photo's camera put the model's outline on the ship's outline in the photo?  (26 Dec 2026)
Per photo: the model's outline against the edge of the tight mask, on the hull only (upper works are too rough in the model); then the small move, turn, zoom and lens bend of the
picture that would bring them together. A photo that needs a clear move has a camera (or lens) error of that size.
usage: python analysis/ship_outline_fit.py <mesh.npz> <out.tsv> [--part 0/5] [--names a,b] [--masks control-mesh-ba13/masks-tight]"""
import argparse, sys, time
from pathlib import Path

import cv2, numpy as np, torch

sys.path[:0] = [".", "analysis"]
import tools_ship_points as SP

p = argparse.ArgumentParser(); p.add_argument("mesh"); p.add_argument("out"); p.add_argument("--part", default="0/1"); p.add_argument("--names", default=""); p.add_argument("--masks", default="masks-tight"); p.add_argument("--side", type=int, default=1600); p.add_argument("--reach", type=float, default=30, help="pixels of the photo"); o = p.parse_args(); t0 = time.time(); torch.set_num_threads(1); cv2.setNumThreads(1)
z = np.load(o.mesh); V, F = torch.tensor(np.asarray(z["V"], np.float32)), torch.tensor(np.asarray(z["F"], np.int64)); cams = SP.cameras(); a, n = map(int, o.part.split("/")); cams = [c for c in cams if any(c["name"].startswith(k) for k in o.names.split(","))] if o.names else cams[a::n]; rows = []


def cover(c, s, W, H):
    q = V @ torch.tensor(np.asarray(c["R"], np.float32)).T + torch.tensor(np.asarray(c["t"], np.float32)).reshape(3); zc = q[:, 2].clamp(min=1e-3); u, v = (c["fx"] * q[:, 0] / zc + c["cx"]) * s, (c["fy"] * q[:, 1] / zc + c["cy"]) * s; x, y = u[F], v[F]; ok = (q[:, 2][F] > .5).all(1) & (x.amax(1) > 0) & (x.amin(1) < W) & (y.amax(1) > 0) & (y.amin(1) < H); f = F[ok]; x, y = x[ok], y[ok]
    ar = .5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])).abs(); k = (ar * 2.5).ceil().long().clamp(max=4000) + 1; j = torch.repeat_interleave(torch.arange(len(f)), k); r = torch.rand(len(j), 2, generator=torch.Generator().manual_seed(0)); g = r.sum(1) > 1; r[g] = 1 - r[g]; w = torch.cat([1 - r.sum(1, keepdim=True), r], 1); px, py, pz = (x[j] * w).sum(1).long(), (y[j] * w).sum(1).long(), (q[:, 2][f[j]] * w).sum(1); k = (px >= 0) & (px < W) & (py >= 0) & (py < H); D = torch.full((W * H,), float("inf")).scatter_reduce_(0, (py * W + px)[k], pz[k], "amin").view(H, W).numpy(); return D


for c in cams:
    mp = SP.BA / o.masks / (c["name"] + ".png"); m = cv2.imread(str(mp), 0)
    if m is None: continue
    R, t = np.asarray(c["R"], float), np.asarray(c["t"], float).reshape(3); C = -R.T @ t
    if -5 < C[0] < 105 and abs(C[1]) < 12 and C[2] < 45: continue                                    # taken on board
    s = min(1.0, o.side / max(c["w"], c["h"])); W, H = round(c["w"] * s), round(c["h"] * s); m = (cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8); D = cover(c, s, W, H); cov = cv2.morphologyEx(np.isfinite(D).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if cov.sum() < 400 or m.sum() < 400: continue
    e = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0); b = 6; e[:b] = e[-b:] = False; e[:, :b] = e[:, -b:] = False; ys, xs = np.nonzero(e)
    if len(xs) < 80: continue
    din = cv2.distanceTransform(cov, cv2.DIST_L2, 5); dout, lab = cv2.distanceTransformWithLabels(1 - cov, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); sd = np.where(cov > 0, -(din - .5), dout - .5); gs = cv2.GaussianBlur(sd.astype(np.float32), (0, 0), 1.5); gx, gy = cv2.Sobel(gs, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gs, cv2.CV_32F, 0, 1) / 8; r = sd[ys, xs] / s; nx, ny = gx[ys, xs], gy[ys, xs]; l = np.hypot(nx, ny) + 1e-6; nx, ny = nx / l, ny / l
    # which place of the ship: the nearest model pixel with a depth, on the outline
    has = np.isfinite(D); _, lb = cv2.distanceTransformWithLabels((~(has & (cv2.erode(cov, np.ones((3, 3), np.uint8)) == 0))).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); src = np.zeros(int(lb.max()) + 1, np.int64); q = has & (cv2.erode(cov, np.ones((3, 3), np.uint8)) == 0); src[lb[q]] = np.flatnonzero(q); at = src[lb[ys, xs]]; ay, ax = np.divmod(at, W); dz = D[ay, ax]; X = (np.stack([(ax + .5) / s - c["cx"], (ay + .5) / s - c["cy"], np.zeros(len(ax))], 1) / np.array([c["fx"], c["fy"], 1]) + np.array([0, 0, 1.])) * dz[:, None]; X = (X - t) @ R
    hull = ((X[:, 0] > 62) & (X[:, 2] < 17.2)) | ((X[:, 0] < 62) & (X[:, 2] < 10.5)) | ((X[:, 0] > 36) & (X[:, 0] < 66) & (X[:, 2] < 21) & (X[:, 2] > 18.0)); k = hull & (X[:, 2] > 5.6) & (abs(r) < o.reach)
    if k.sum() < 60: continue
    u, v = (xs + .5) / s, (ys + .5) / s; f = c["fx"]; ux, uy = (u - c["cx"]) / f, (v - c["cy"]) / f; mu = np.array([np.mean(ux[k]), np.mean(uy[k])]); A = np.stack([nx, ny, (-(uy - mu[1]) * nx + (ux - mu[0]) * ny) * f / 1000, ((ux - mu[0]) * nx + (uy - mu[1]) * ny) * f / 1000], 1)[k]; y = r[k]; w = np.ones(len(y)); q = np.zeros(4)
    for _ in range(25): q = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([1e-3, 1e-3, 1e-2, 1e-2]) * len(y) * .1, A.T @ (y * w)); w = 1 / (1 + ((y - A @ q) / 2.0) ** 2)
    dd = float(np.median(dz[k])); rows.append([c["name"], int(k.sum()), np.median(y), np.median(abs(y)), np.median(abs(y - A @ q)), *q, f / dd, np.hypot(q[0], q[1]), np.ptp(X[k][:, 0])])
Path(o.out).parent.mkdir(parents=True, exist_ok=True); open(o.out + (f".{a}" if n > 1 else ""), "w", encoding="utf-8").write("".join("\t".join([r[0]] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in map(lambda q: float(q) if not isinstance(q, int) else q, r[1:])]) + "\n" for r in rows)); print(f"{len(rows)} photos ({time.time() - t0:.0f} s)")
