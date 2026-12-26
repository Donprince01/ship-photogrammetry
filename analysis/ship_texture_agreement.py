"""Do different photos land on the same place of the model? (shape and cameras together, in centimetres on the ship)

Random spots on the model's surface; for each one two or three photos of different shots that see it. A 0.6 m patch of the first
photo, projected onto the model, is searched for in the other photo (projected the same way). The shift at the best match is how
far the two photos disagree on the model there: a wrong camera or a wrong depth both show up. Same spots for every run.

usage (PYTHONPATH=.): python analysis/ship_texture_agreement.py <label>=<run>:<mesh name>:<ba folder>:<trust file> [...] [--n 5000] [--seed 0] [--zmin 5] [--csv out.csv] [--dev cpu]
e.g. run31=run31:sdf_final:work-rs-data2/control-mesh-ba12:work-rs-data2/shipsdf/photo_trust_ba12_v4.txt"""
import argparse, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tools_object_masks as M  # noqa: E402
from ship_frame_shift import fold  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402

HALF, REACH, RES = 0.30, 0.40, 0.015


def samples(V, F, step=0.07, seed=0):
    T = V[F]; c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = .5 * np.linalg.norm(c, axis=1); rng = np.random.default_rng(seed); n = rng.poisson(A / step ** 2 * 1.6); i = np.repeat(np.arange(len(F)), n); a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    return (T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0])).astype(np.float32), (c[i] / np.maximum(2 * A[i], 1e-12)[:, None]).astype(np.float32)


def run_one(label, run, mesh, ba, trust, spots, o):
    t0 = time.time(); ba = Path(ba); V, F = read_obj(f"work-rs-data2/shipsdf/{run}/{mesh}.obj"); P, N = samples(V, F); k = P[:, 2] > o.zmin - .5; P, N = P[k], N[k]
    vox = np.floor(P / .35).astype(np.int64); key = (vox[:, 0] + 100) * 4000 * 4000 + (vox[:, 1] + 1000) * 4000 + vox[:, 2] + 100; u, inv = np.unique(key, return_inverse=True); nv = np.stack([np.bincount(inv, N[:, a]) for a in range(3)], 1); nl = np.linalg.norm(nv, axis=1) / np.bincount(inv); nv /= np.maximum(np.linalg.norm(nv, axis=1), 1e-9)[:, None]
    cams = [fold(c) for c in M.cameras(Path("work-rs-data2/shipsdf") / run, ba=ba, trust=trust)[0]]; dev = o.dev; Pt = torch.tensor(P, device=dev)
    # the spots: nearest sample of this model to the shared random directions/places
    rng = np.random.default_rng(o.seed + 1); i = rng.choice(len(P), min(len(P), o.n), replace=False); S, SN, flat = P[i], nv[inv[i]], nl[inv[i]]; k = (S[:, 2] > o.zmin) & (flat > .9); S, SN = S[k], SN[k]
    vis = np.zeros((len(cams), len(S)), np.float32)

    def see(j):
        c = cams[j]; R, t = np.asarray(c["R"], np.float32), np.asarray(c["t"], np.float32); C = -R.T @ t; w = S - C; d = np.linalg.norm(w, axis=1); cs = -(w * SN).sum(1) / d; q = S @ R.T + t; z = q[:, 2]; uu, vv = c["fx"] * q[:, 0] / np.maximum(z, .1) + c["cx"], c["fy"] * q[:, 1] / np.maximum(z, .1) + c["cy"]; m = 1.2 * HALF * c["fx"] / np.maximum(z, .1)
        g = (z > 1) & (cs > .5) & (uu > m) & (uu < c["w"] - m) & (vv > m) & (vv < c["h"] - m) & (c["fx"] / d > o.min_px)
        if not g.any(): return
        sc = min(1.0, 700 / max(c["w"], c["h"])); q = Pt @ torch.tensor(R, device=dev).T + torch.tensor(t, device=dev); zz = q[:, 2]; W, H = int(c["w"] * sc), int(c["h"] * sc); a, b = (c["fx"] * q[:, 0] / zz + c["cx"]) * sc, (c["fy"] * q[:, 1] / zz + c["cy"]) * sc; kk = (zz > .5) & (a >= 0) & (a < W) & (b >= 0) & (b < H)
        D = torch.full((W * H,), 1e9, device=dev); D.scatter_reduce_(0, b[kk].long() * W + a[kk].long(), zz[kk], "amin"); D = -torch.nn.functional.max_pool2d(-D.view(1, 1, H, W), 3, 1, 1)[0, 0]; D = D.cpu().numpy(); g[g] = z[g] < D[(vv[g] * sc).astype(int), (uu[g] * sc).astype(int)] + .25
        mk = cv2.imread(str(ba / "fusion-masks-orig" / (c["name"] + ".png")), 0)
        if mk is not None:
            y, x = (vv[g] * mk.shape[0] / c["h"]).astype(int).clip(0, mk.shape[0] - 1), (uu[g] * mk.shape[1] / c["w"]).astype(int).clip(0, mk.shape[1] - 1); g[g] = mk[y, x] > 127
        vis[j, g] = (c["fx"] / d * cs)[g]
    if dev == "cpu": 
        torch.set_num_threads(2)
        with ThreadPoolExecutor(4) as ex: list(ex.map(see, range(len(cams))))
    else: [see(j) for j in range(len(cams))]
    def load(j):
        n = cams[j]["name"]; a = cv2.imread(str(ba / "dense/images" / n), 0); return cv2.imread(str(ba / "realityscan/input" / n), 0) if a is None else a
    best = np.argmax(vis, 0); score = np.zeros(len(S)); sees = (vis > 0).sum(0) > 1; im = {}
    def corners(j):                                                                        # texture of every candidate spot in its best photo
        k = np.flatnonzero((best == j) & sees)
        if not len(k): return
        g = load(j); im[j] = g; c = cams[j]; q = S[k] @ c["R"].T + c["t"]; u, v = c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]; b = max(3, int(np.median(.2 * vis[j, k]))); e = cv2.cornerMinEigenVal(cv2.GaussianBlur(g, (0, 0), 1), b, 3); score[k] = e[v.astype(int), u.astype(int)]
    with ThreadPoolExecutor(6) as ex: list(ex.map(corners, np.unique(best[sees])))
    keep = np.argsort(-score)[:o.keep]; keep = keep[score[keep] > 0]; S, SN, vis = S[keep], SN[keep], vis[:, keep]
    scene = np.array([M.scene_of(c["name"]) for c in cams]); Cs = np.stack([-np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in cams]); jobs = []; rng = np.random.default_rng(o.seed + 2)
    for s in range(len(S)):
        j = np.flatnonzero(vis[:, s] > 0); 
        if len(j) < 2: continue
        j = j[np.argsort(-vis[j, s] * rng.uniform(.6, 1, len(j)))]; got = [j[0]]
        for b in j[1:]:
            if scene[b] in scene[got]: continue
            w = Cs[[got[0], b]] - S[s]; w /= np.linalg.norm(w, axis=1)[:, None]
            if np.degrees(np.arccos(np.clip(w[0] @ w[1], -1, 1))) < 6: continue
            got.append(b)
            if len(got) == 3: break
        jobs += [(s, got[0], b) for b in got[1:]]
    need = sorted({j for q in jobs for j in q[1:]})
    miss = [j for j in need if j not in im]
    with ThreadPoolExecutor(6) as ex: im.update(zip(miss, ex.map(load, miss)))
    def patch(j, X, half):
        c = cams[j]; q = X @ np.asarray(c["R"]).T + np.asarray(c["t"]); u, v = (c["fx"] * q[..., 0] / q[..., 2] + c["cx"]).astype(np.float32), (c["fy"] * q[..., 1] / q[..., 2] + c["cy"]).astype(np.float32); return cv2.remap(im[j], u, v, cv2.INTER_LINEAR).astype(np.float32)
    def match(q):
        s, a, b = q; n = SN[s]; e1 = np.cross([0, 0, 1.0], n) if abs(n[2]) < .8 else np.cross([0, 1.0, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); r = min(vis[a, s], vis[b, s]); sig = max(.6, .5 / (r * RES))
        g = np.arange(-HALF, HALF + 1e-6, RES); G = np.arange(-HALF - REACH, HALF + REACH + 1e-6, RES); A = patch(a, S[s] + g[None, :, None] * e1 + g[:, None, None] * e2, HALF); B = patch(b, S[s] + G[None, :, None] * e1 + G[:, None, None] * e2, HALF + REACH)
        A, B = cv2.GaussianBlur(A, (0, 0), sig), cv2.GaussianBlur(B, (0, 0), sig)
        if A.std() < 4: return None
        R = cv2.matchTemplate(B, A, cv2.TM_CCOEFF_NORMED); y, x = np.unravel_index(np.argmax(R), R.shape); m = R[y, x]; R2 = R.copy(); R2[max(0, y - 7):y + 8, max(0, x - 7):x + 8] = -1
        if m < .75 or R2.max() > m - .08 or min(y, x) == 0 or max(y - R.shape[0], x - R.shape[1]) == -1: return (s, a, b, np.nan, np.nan, m)
        c0 = (R.shape[0] - 1) / 2; return (s, a, b, (x - c0) * RES, (y - c0) * RES, m)
    with ThreadPoolExecutor(6) as ex: res = [r for r in ex.map(match, jobs) if r]
    res = np.array(res, float); ok = np.isfinite(res[:, 3]); d = 100 * np.hypot(res[ok, 3], res[ok, 4]); print(f"{label}: {len(S)} spots, {len(jobs)} photo pairs, {len(res)} with texture, {ok.sum()} matched ({100 * ok.mean():.0f} %): apart 50/75/90 % {np.quantile(d, .5):.1f} / {np.quantile(d, .75):.1f} / {np.quantile(d, .9):.1f} cm; within 5 cm {100 * np.mean(d < 5):.0f} %, over 15 cm {100 * np.mean(d > 15):.0f} % ({time.time() - t0:.0f} s)")
    X = S[res[ok, 0].astype(int)]; n = SN[res[ok, 0].astype(int)]
    for nm, k in (("hull sides below z 9.5", (X[:, 2] < 9.5) & (np.abs(n[:, 1]) > .6)), ("sides above z 9.5", (X[:, 2] >= 9.5) & (np.abs(n[:, 1]) > .6)), ("faces fore and aft", np.abs(n[:, 0]) > .7), ("decks", n[:, 2] > .8), ("aft third x < 32", X[:, 0] < 32), ("middle", (X[:, 0] >= 32) & (X[:, 0] < 64)), ("bow third x > 64", X[:, 0] >= 64)):
        if k.sum() > 15: print(f"    {nm:24s} {k.sum():5d} pairs  {np.quantile(d[k], .5):5.1f} / {np.quantile(d[k], .75):5.1f} / {np.quantile(d[k], .9):5.1f} cm")
    if o.csv: np.savetxt(o.csv.replace(".csv", f"_{label}.csv"), np.c_[X, n, d], delimiter=",", fmt="%.3f", header="x,y,z,nx,ny,nz,cm", comments="")
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--n", type=int, default=24000, help="candidate spots"); ap.add_argument("--keep", type=int, default=4000, help="the candidates with the most texture"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--zmin", type=float, default=5.0); ap.add_argument("--min-px", type=float, default=16); ap.add_argument("--csv"); ap.add_argument("--dev", default="cpu"); o = ap.parse_args()
    for r in o.runs: label, s = r.split("=", 1); run_one(label, *s.split(":"), None, o)


if __name__ == "__main__": main()
