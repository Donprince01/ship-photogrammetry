"""Does a model leave the places open where the photos look straight through the ship?  (25 Dec 2026)

Takes the pixels that surely show the background inside the ship's outline (tools_ship_through.py) and follows their lines of sight through the model:
a line that meets the surface is a place the model closes and the photos show open.

usage (PYTHONPATH=.): python analysis/ship_through_check.py <label>=<mesh.obj|.npz> [...] [--through work-rs-data2/shipsdf/run36_inputs/through.npz] [--most 150] [--cell .06]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_ship_points as SP  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402
from ship_points_check import samples  # noqa: E402

LO, HI = np.array([-3.0, -10.5, -1.0]), np.array([101.0, 10.5, 41.0])
AREA = {"port walkway": (58, 76, 5, 9.5, 15.8, 19), "stbd walkway": (58, 76, -9.5, -5, 15.8, 19), "lifeboat bay": (36, 46.5, 4.5, 9.5, 9.8, 15.6), "stbd boat bay": (24, 47, -9.5, -4, 7, 15.6), "aft deck and cranes": (-2, 27, -9.5, 9.5, 7.3, 18), "house aft side": (26, 45, -9.5, 9.5, 14, 21), "forecastle, davits": (58, 100, -9.5, 9.5, 15.8, 23), "mast, compass deck": (40, 66, -9.5, 9.5, 21, 41)}


def rays(path, most):
    z = np.load(path); names, sh, st, n, ix = [str(v) for v in z["names"]], z["shape"], z["open_start"], z["open_n"], z["open_idx"]; cams = {c["name"]: c for c in SP.cameras()}; r = np.random.default_rng(0); O, D, P = [], [], []
    for i, nm in enumerate(names):
        if n[i] == 0: continue
        k = ix[st[i]:st[i] + n[i]]; k = k[r.permutation(len(k))[:most]]; c = cams[nm]; s = sh[i][1] / c["w"]; u, v = (k % sh[i][1] + .5) / s, (k // sh[i][1] + .5) / s; R, t = np.asarray(c["R"]), np.asarray(c["t"]); d = np.stack([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], np.ones(len(u))], 1) @ R; D.append(d / np.linalg.norm(d, axis=1, keepdims=True)); O.append(np.repeat((-R.T @ t)[None], len(k), 0)); P.append(np.full(len(k), i))
    return np.concatenate(O), np.concatenate(D), np.concatenate(P), names


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--through", default="work-rs-data2/shipsdf/run36_inputs/through.npz"); ap.add_argument("--most", type=int, default=150); ap.add_argument("--cell", type=float, default=.06); o = ap.parse_args(); torch.set_num_threads(3); t0 = time.time()
    O, D, P, names = rays(o.through, o.most); a, b = (LO - O) / D, (HI - O) / D; near, far = np.maximum(np.minimum(a, b).max(1), .5), np.maximum(a, b).min(1); k = far > near + .1; O, D, P, near, far = O[k], D[k], P[k], near[k], far[k]; print(f"{len(O)} lines of sight through the ship from {len(np.unique(P))} photos")
    through = {}                                                                                      # which areas does a line pass
    for nm, bx in AREA.items():
        bx = np.array(bx, float).reshape(3, 2); a, b = (bx[:, 0] - O) / D, (bx[:, 1] - O) / D; q0, q1 = np.minimum(a, b).max(1), np.maximum(a, b).min(1); through[nm] = q1 > np.maximum(q0, near) + .3
    dims = np.ceil((HI - LO) / o.cell).astype(int); rows = {}
    for spec in o.models:
        lab, f = spec.split("=", 1); z = np.load(f) if f.endswith(".npz") else None; V, F = (z["V"], z["F"]) if z is not None else read_obj(f)[:2]; S = samples(np.asarray(V, np.float64), np.asarray(F), o.cell * .7); S = np.concatenate([S, np.asarray(V, np.float32)]); q = np.floor((S - LO) / o.cell).astype(np.int64); q = q[((q >= 0) & (q < dims)).all(1)]
        G = torch.zeros(int(np.prod(dims)), dtype=torch.bool); G[torch.from_numpy(q[:, 0] * dims[1] * dims[2] + q[:, 1] * dims[2] + q[:, 2])] = True; hit = np.full(len(O), np.inf); st = o.cell * .8
        for c in range(0, len(O), 2000):
            s = slice(c, c + 2000); n = int(np.ceil((far[s] - near[s]).max() / st)); t = torch.from_numpy(near[s])[:, None] + torch.arange(n)[None] * st; X = torch.from_numpy(O[s])[:, None] + torch.from_numpy(D[s])[:, None] * t[..., None]; g = torch.floor((X - torch.from_numpy(LO)) / o.cell).long(); ok = ((g >= 0) & (g < torch.from_numpy(dims))).all(-1) & (t < torch.from_numpy(far[s])[:, None]); g = g.clamp(min=0); i = (g[..., 0] * int(dims[1] * dims[2]) + g[..., 1] * int(dims[2]) + g[..., 2]).clamp(max=len(G) - 1); h = G[i] & ok; any_ = h.any(1); hit[s] = np.where(any_.numpy(), (torch.from_numpy(near[s]) + h.float().argmax(1) * st).numpy(), np.inf)
        rows[lab] = np.isfinite(hit); w = 1 / np.bincount(P, minlength=len(names))[P]; print(f"{lab:14s} closed {100 * rows[lab].mean():5.1f} % of the lines ({100 * (rows[lab] * w).sum() / w.sum():.1f} % when every photo counts alike)   " + "  ".join(f"{nm} {100 * rows[lab][q].mean():.0f}" for nm, q in through.items() if q.sum() > 30), flush=True)
    print("lines per area: " + ", ".join(f"{nm} {int(q.sum())}" for nm, q in through.items()) + f"   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
