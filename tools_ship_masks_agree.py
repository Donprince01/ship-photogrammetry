"""Ship masks that agree with each other  (26 Dec 2026)

A real place on the ship lies inside the ship's outline in every photo. So every place of the model's surface, and every 20 cm cell around the ship, collects votes: in which
share of the photos does it fall outside the mask? (Each video counts by the square root of its frames.)  Then per photo, starting from the tightened masks:
  * the model is there, the mask says no ship: most other photos agree with the model -> the mask missed a piece (or something stands in front): unknown (160);
    most say no ship -> a false lump of the model: stays "no ship"
  * the mask says ship, the model has nothing: no cell on the line of sight is ship in most photos -> railings, wires, people, a too generous mask: unknown (160)
The training draws no rays from pixels between 128 and 199.

usage: python tools_ship_masks_agree.py votes <work> <mesh.npz> [--part 0/5];  ... merge <work> --parts 5;  ... write <work> <mesh.npz> <out folder> [--part 0/5] [--sheet a,b]"""
import argparse, sys, time
from pathlib import Path

import cv2, numpy as np, torch

import tools_ship_points as SP

LO, STEP, DIM = np.array([-4.0, -12.0, 4.6]), .2, (540, 120, 170)
SRC = SP.BA / "masks-tight"


def source(n): return n.rsplit("_s", 1)[0] + "_s" + n.rsplit("_s", 1)[1][:3] if "_s0" in n or "_s1" in n or "_s4" in n or "_s2" in n or "_s3" in n else "still"


def cams(): return [c for c in SP.cameras() if (SRC / (c["name"] + ".png")).exists()]


def aboard(c): C = -np.asarray(c["R"], float).T @ np.asarray(c["t"], float).reshape(3); return -5 < C[0] < 105 and abs(C[1]) < 13 and C[2] < 45


def small(c, side=1600):
    m = cv2.imread(str(SRC / (c["name"] + ".png")), 0); s = min(1.0, side / max(c["w"], c["h"])); W, H = round(c["w"] * s), round(c["h"] * s); return (cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8), s, W, H


def project(P, c, s):
    R, t = torch.tensor(np.asarray(c["R"], np.float32)), torch.tensor(np.asarray(c["t"], np.float32)).reshape(3); q = P @ R.T + t; z = q[:, 2]; zc = z.clamp(min=.1); return ((c["fx"] * q[:, 0] / zc + c["cx"]) * s), ((c["fy"] * q[:, 1] / zc + c["cy"]) * s), z


def cells():
    g = [torch.arange(d, dtype=torch.float32) * STEP + float(l) + STEP / 2 for d, l in zip(DIM, LO)]; return torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def votes(o):
    t0 = time.time(); V = torch.tensor(np.load(o.mesh)["V"].astype(np.float32)); G = cells(); C = [c for c in cams() if not aboard(c)]; a, n = map(int, o.part.split("/")); names = [source(c["name"]) for c in C]; cnt = {k: names.count(k) for k in set(names)}; acc = {}
    for i, c in enumerate(C):
        if i % n != a: continue
        m, s, W, H = small(c); d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5).astype(np.float32); d = torch.tensor(d).reshape(-1); w = 1 / np.sqrt(cnt[names[i]]); pm = c["fx"] * s
        for k, P, tol in (("v", V, .05), ("g", G, .13)):
            u, v, z = project(P, c, s); ok = (z > 1) & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2); j = torch.nonzero(ok)[:, 0]; e = d[v[j].long() * W + u[j].long()] > 1.5 + tol * pm / z[j]; q = acc.setdefault(k, [torch.zeros(len(P)), torch.zeros(len(P))]); q[0][j] += w; q[1][j[e]] += w
    np.savez(Path(o.work) / f"votes_{a}.npz", **{k + x: q[y].numpy().astype(np.float32) for k, q in acc.items() for y, x in enumerate(("n", "o"))}); print(f"part {a}: {len(C[a::n])} photos ({time.time() - t0:.0f} s)")


def merge(o):
    S = {}
    for a in range(o.parts):
        z = np.load(Path(o.work) / f"votes_{a}.npz")
        for k in z.files: S[k] = S.get(k, 0) + z[k]
    f = {k: S[k + "o"] / np.maximum(S[k + "n"], 1e-6) for k in "vg"}; f["g"][S["gn"] < 2] = 1; np.savez(Path(o.work) / "votes.npz", v=f["v"].astype(np.float32), g=f["g"].astype(np.float32)); q = f["v"]; print("share of the photos that put a place of the model outside the ship: " + ", ".join(f"{p} % {np.quantile(q, p / 100):.2f}" for p in (10, 50, 75, 90, 95, 99)))


def write(o):
    t0 = time.time(); V = torch.tensor(np.load(o.mesh)["V"].astype(np.float32)); z = np.load(Path(o.work) / "votes.npz"); fv, fg = z["v"], torch.tensor(z["g"]).reshape(DIM); C = cams(); a, n = map(int, o.part.split("/")); C = [c for c in C if any(c["name"].startswith(k) for k in o.sheet.split(","))] if o.sheet else C[a::n]; out = Path(o.out); out.mkdir(parents=True, exist_ok=True); rows, lo = [], torch.tensor(LO, dtype=torch.float32); hi = lo + torch.tensor(DIM) * STEP
    for c in C:
        full = cv2.imread(str(SRC / (c["name"] + ".png")), 0)
        if aboard(c): cv2.imwrite(str(out / (c["name"] + ".png")), full); continue
        m, s, W, H = small(c, 1100); u, v, zz = project(V, c, s); ok = (zz > 1) & (u >= 0) & (u < W) & (v >= 0) & (v < H); j = torch.nonzero(ok)[:, 0]; ix = v[j].long() * W + u[j].long(); D = torch.full((W * H,), 1e9).scatter_reduce_(0, ix, zz[j], "amin"); fr = zz[j] <= D[ix] + .02; val = torch.full((W * H,), 9.0); val[ix[fr]] = torch.tensor(fv)[j[fr]]; hit = (D < 1e8).view(H, W).numpy().astype(np.uint8); pm = float(c["fx"] * s / zz[j].median()) if len(j) else 1; k = int(np.ceil(.075 * pm)) * 2 + 1; ker = np.ones((max(k, 3),) * 2, np.uint8); cov = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, ker)
        _, lab = cv2.distanceTransformWithLabels(1 - hit, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); t = np.zeros(int(lab.max()) + 1, np.float32); t[lab[hit > 0]] = val.view(H, W).numpy()[hit > 0]; near = t[lab]; r = max(1, int(round(.10 * pm))); el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); thick = lambda b: cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, el) > 0
        A = thick((cov > 0) & (m == 0)) & (near < o.real); B = thick((m > 0) & (cov == 0)); bad = np.zeros_like(B)
        ys, xs = np.nonzero(B)
        if len(xs):
            R, tt = np.asarray(c["R"], float), np.asarray(c["t"], float).reshape(3); Cc = torch.tensor(-R.T @ tt, dtype=torch.float32); d = torch.tensor(np.stack([((xs + .5) / s - c["cx"]) / c["fx"], ((ys + .5) / s - c["cy"]) / c["fy"], np.ones(len(xs))], 1) @ R, dtype=torch.float32); d = d / d.norm(dim=1, keepdim=True); dd = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d); q0, q1 = (lo - Cc) / dd, (hi - Cc) / dd; t0_, t1_ = torch.minimum(q0, q1).amax(1).clamp(min=0), torch.maximum(q0, q1).amin(1); best = torch.ones(len(xs)); S_ = 260
            for i in range(S_):
                P = Cc + d * (t0_ + (t1_ - t0_).clamp(min=0) * (i + .5) / S_)[:, None]; g = ((P - lo) / STEP).long(); g = torch.minimum(torch.maximum(g, torch.zeros_like(g)), torch.tensor(DIM) - 1); best = torch.minimum(best, fg[g[:, 0], g[:, 1], g[:, 2]])
            bad[ys, xs] = best.numpy() > o.none
            bad = thick(bad)
        unk = (A | bad).astype(np.uint8); U = cv2.resize(cv2.dilate(unk, np.ones((3, 3), np.uint8)), (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; new = full.copy(); new[U] = 160; cv2.imwrite(str(out / (c["name"] + ".png")), new); tot = max(int(m.sum()), 1); rows.append((c["name"], A.sum() / tot, bad.sum() / tot))
        if o.sheet:
            im = cv2.imdecode(np.fromfile(str(SP.BA / "dense/images" / c["name"]), np.uint8), 1); im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); f = im.astype(np.float32); f[A] = f[A] * .45 + np.array([40, 160, 255]) * .55; f[bad] = f[bad] * .45 + np.array([255, 60, 200]) * .55; im = f.astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (60, 255, 60), 1); cs, _ = cv2.findContours(cov, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 120, 0), 1); cv2.putText(im, c["name"][:40], (8, 20), 0, .55, (0, 255, 255), 1, cv2.LINE_AA); cv2.imwrite(str(Path(o.work) / f"see_{c['name'][:30]}.jpg"), im)
    if not o.sheet: (Path(o.work) / f"agree_{a}.tsv").write_text("".join(f"{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\n" for r in rows), encoding="utf-8")
    Q = np.array([r[1:] for r in rows]) if rows else np.zeros((1, 2)); print(f"part {a}: {len(rows)} masks; missed by the mask {100 * np.median(Q[:, 0]):.1f} % of the ship (90 %: {100 * np.quantile(Q[:, 0], .9):.1f}), without support {100 * np.median(Q[:, 1]):.1f} % (90 %: {100 * np.quantile(Q[:, 1], .9):.1f}) ({time.time() - t0:.0f} s)")


p = argparse.ArgumentParser(); q = p.add_subparsers(dest="do", required=True); w = q.add_parser("votes"); w.add_argument("work"); w.add_argument("mesh"); w.add_argument("--part", default="0/1"); w = q.add_parser("merge"); w.add_argument("work"); w.add_argument("--parts", type=int, default=5); w = q.add_parser("write"); w.add_argument("work"); w.add_argument("mesh"); w.add_argument("out"); w.add_argument("--part", default="0/1"); w.add_argument("--sheet", default=""); w.add_argument("--real", type=float, default=.35, help="outside in fewer photos than this = really ship"); w.add_argument("--none", type=float, default=.3, help="no cell on the line of sight outside in fewer photos than this = not ship")
if __name__ == "__main__":
    o = p.parse_args(); torch.set_num_threads(1); cv2.setNumThreads(1); Path(o.work).mkdir(parents=True, exist_ok=True); torch.set_grad_enabled(False); dict(votes=votes, merge=merge, write=write)[o.do](o)
