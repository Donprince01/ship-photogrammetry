"""Do measured points agree with a model of the ship?  (25 Dec 2026)

For points that no training used (every 10th of tools_ship_points.py): how far is the model's surface from them, and does the model
stand in the way between them and the photos that see them? A closed recess blocks the view to the points at its back.

usage (PYTHONPATH=.): python analysis/ship_points_check.py <label>=<mesh.obj>[@run31] [...] --points work-rs-data2/ship-points/p3 [--every 10] [--photos 0] [--dev cpu] [--csv out.csv]
@run31 = the mesh stands in run31's camera frame: the points are moved there first with the measured shift."""
import argparse, csv, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_ship_points as SP  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402

BLOCK = .3


def samples(V, F, step=.05, seed=0):
    T = V[F]; c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = .5 * np.linalg.norm(c, axis=1); rng = np.random.default_rng(seed); n = np.maximum(rng.poisson(A / step ** 2 * 1.8), 1); i = np.repeat(np.arange(len(F)), n); a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    return (T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0])).astype(np.float32)


def nearest(P, X, cell=.25, most=1.0):
    """distance of each X to the nearest sample P (at most `most`)"""
    key = lambda q: (q[:, 0] + 4000) * 10 ** 10 + (q[:, 1] + 4000) * 10 ** 5 + q[:, 2] + 4000; d = np.full(len(X), most)
    for c, r in ((cell, 1), (most, 1)):
        k = np.floor(P / c).astype(np.int64); kk = key(k); o = np.argsort(kk, kind="stable"); ks = kk[o]
        if c == most and len(o): thin = np.random.default_rng(0).random(len(o)) < .03; o, ks = o[thin], ks[thin]
        todo = np.flatnonzero(d >= (cell if c == most else most)); q = np.floor(X[todo] / c).astype(np.int64)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    h = key(q + (dx, dy, dz)); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); n = b - a
                    for s in np.array_split(np.arange(len(todo)), max(1, int(n.sum() // 5000000) + 1)):
                        m = n[s]; i = np.repeat(s, m); j = o[np.repeat(a[s] - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]
                        if len(i): np.minimum.at(d, todo[i], np.linalg.norm(P[j] - X[todo[i]], axis=1))
    return np.minimum(d, most)


def plating(P, X, n, r=.3):
    """flat plating: how far the model's surface lies from held-back points on flat patches (along the patch's normal), and how rough it is within r of them"""
    key = lambda q: (q[:, 0] + 4000) * 10 ** 10 + (q[:, 1] + 4000) * 10 ** 5 + q[:, 2] + 4000; kk = key(np.floor(P / r).astype(np.int64)); o = np.argsort(kk, kind="stable"); ks = kk[o]; q = np.floor(X / r).astype(np.int64); I, J = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = key(q + (dx, dy, dz)); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = b - a; i = np.repeat(np.arange(len(X)), m); j = o[np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; d = P[j] - X[i]; k = np.einsum("ij,ij->i", d, d) < r * r; I.append(i[k]); J.append(j[k])
    i, j = np.concatenate(I), np.concatenate(J); e = np.einsum("ij,ij->i", P[j] - X[i], n[i]); k = np.abs(e) < .2; i, e = i[k], e[k]; c = np.bincount(i, minlength=len(X)); ok = c > 40; m = np.bincount(i, e, len(X)) / np.maximum(c, 1)
    t = np.cross(n, np.where(np.abs(n[:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True); b2 = np.cross(n, t); d = P[j[k]] - X[i]; A = np.stack([np.ones(len(i)), np.einsum("ij,ij->i", d, t[i]) / r, np.einsum("ij,ij->i", d, b2[i]) / r], 1); H, g = np.zeros((len(X), 3, 3)), np.zeros((len(X), 3)); np.add.at(H, i, A[:, :, None] * A[:, None]); np.add.at(g, i, A * e[:, None]); sol = np.linalg.solve(H + 1e-3 * np.eye(3), g[..., None])[..., 0]; res = e - (A * sol[i]).sum(1); rough = np.sqrt(np.bincount(i, res ** 2, len(X)) / np.maximum(c, 1)); return np.abs(m[ok]), rough[ok], ok.mean()


def to_run31(X):
    z = np.load("work-rs-data2/shipsdf/run32_inputs/shift_run31_ba13.npz"); g = z["good"] & (np.linalg.norm(z["move"], axis=1) < .8); A, m = (z["X_old"] + z["move"])[g], z["move"][g]; out = X.copy()
    At, mt = torch.tensor(A), torch.tensor(m)
    for c in range(0, len(X), 500): v, i = torch.cdist(torch.tensor(X[c:c + 500], dtype=torch.float64), At).topk(24, 1, largest=False); w = (torch.exp(-(v / .6) ** 2) + 1e-6) * (v < 3); out[c:c + 500] -= ((mt[i] * w[..., None]).sum(1) / w.sum(1).clamp(min=1e-9)[:, None]).numpy()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--points", default="work-rs-data2/ship-points/p3"); ap.add_argument("--every", type=int, default=10); ap.add_argument("--photos", type=int, default=0); ap.add_argument("--dev", default="cuda"); ap.add_argument("--csv"); ap.add_argument("--plating", default="work-rs-data2/shipsdf/run33_inputs/ties_run33.npz"); ap.add_argument("--side", type=int, default=1100); o = ap.parse_args(); t0 = time.time()
    z = np.load(Path(o.points) / "points.npz"); X, sd, op, oc = z["X"], z["sd"].max(1), z["op"], z["oc"]; test = (np.arange(len(X)) % o.every == 0) & (sd < .08) & (z["n_sc"] >= 2) & (z["n_ph"] >= 5); ids = np.flatnonzero(test); X = X[ids].astype(np.float64); new = np.full(len(test), -1); new[ids] = np.arange(len(ids)); k = test[op]; op, oc = new[op[k]], oc[k]; cams = SP.cameras(); assert [c["name"] for c in cams] == [str(n) for n in z["names"]]
    use = np.unique(oc); use = use if not o.photos else np.sort(np.random.default_rng(0).choice(use, min(o.photos, len(use)), replace=False)); print(f"{len(X)} test points, {np.isin(oc, use).sum()} lines of sight from {len(use)} photos"); R = {}
    if o.dev == "cpu": torch.set_num_threads(3)
    for a in o.models:
        lab, f = a.split("=", 1); old = f.endswith("@run31"); f = f.replace("@run31", ""); V, F = read_obj(f); P = samples(V, F); Y = to_run31(X) if old else X; dist = nearest(P, Y.astype(np.float32)); Pt = torch.tensor(P, device=o.dev); bad, all_ = np.zeros(len(X), int), np.zeros(len(X), int); C = {}
        if old:
            import tools_object_masks as M; from analysis.ship_frame_shift import fold
            C = {c["name"]: fold(c) for c in M.cameras(Path("work-rs-data2/shipsdf/run31"), ba=Path("work-rs-data2/control-mesh-ba12"), trust="work-rs-data2/shipsdf/photo_trust_ba12_v4.txt")[0]}
        for j in use:
            c = C.get(cams[j]["name"]) if old else cams[j]
            if c is None: continue
            s = min(1.0, o.side / max(c["w"], c["h"])); W, H = int(c["w"] * s), int(c["h"] * s); r, t = torch.tensor(np.asarray(c["R"], np.float32), device=o.dev), torch.tensor(np.asarray(c["t"], np.float32), device=o.dev); q = Pt @ r.T + t; zz = q[:, 2]; u, v = (c["fx"] * q[:, 0] / zz + c["cx"]) * s, (c["fy"] * q[:, 1] / zz + c["cy"]) * s; ok = (zz > .3) & (u >= 0) & (u < W) & (v >= 0) & (v < H); D = torch.full((W * H,), 1e9, device=o.dev); D.scatter_reduce_(0, v[ok].long() * W + u[ok].long(), zz[ok], "amin")
            D = -torch.nn.functional.max_pool2d(-D.view(1, 1, H, W), 3, 1, 1); D = torch.nn.functional.max_pool2d(D, 3, 1, 1)[0, 0]; k = op[oc == j]; y = Y[k] @ np.asarray(c["R"]).T + np.asarray(c["t"]); a_, b_ = ((c["fx"] * y[:, 0] / y[:, 2] + c["cx"]) * s).astype(int), ((c["fy"] * y[:, 1] / y[:, 2] + c["cy"]) * s).astype(int); g = (y[:, 2] > .3) & (a_ >= 0) & (a_ < W) & (b_ >= 0) & (b_ < H); k, y, a_, b_ = k[g], y[g], a_[g], b_[g]
            d = D[torch.tensor(b_, device=o.dev), torch.tensor(a_, device=o.dev)].cpu().numpy(); np.add.at(bad, k, d < y[:, 2] - BLOCK); np.add.at(all_, k, 1)
        R[lab] = (dist, bad, all_)
        if o.plating:
            h = np.load(o.plating); g = (np.abs(h["hold_n"]).sum(1) > 0) & (h["hold_eff"] < .08); Hx, Hn = h["hold_X"][g].astype(np.float64), h["hold_n"][g].astype(np.float64); Hx, Hn = Hx[:6000], Hn[:6000]; a1, a2, a3 = plating(P.astype(np.float64), to_run31(Hx) if old else Hx, Hn); print(f"{lab}: flat plating, {len(Hx)} held-back points: surface off by {100 * np.median(a1):.1f} / {100 * np.percentile(a1, 90):.1f} cm (50/90 %), roughness within 30 cm {100 * np.median(a2):.1f} / {100 * np.percentile(a2, 90):.1f} cm, surface there at {100 * a3:.0f}% of the points")
        print(f"{lab}: {len(F)} faces, done ({time.time() - t0:.0f} s)", flush=True)
    rows = []; print("\nper area: median and 90 % distance of the points to the surface (cm), points farther than 25 cm (%), lines of sight blocked (%)"); print(f"{'':14s}{'points':>7s}  " + "".join(f"{l:>30s}" for l in R))
    areas = [("everything", None)] + [(n, b) for n, b in list(SP.RECESS.items()) + [(n, b) for n, b in SP.AREAS.items() if n not in SP.RECESS]]
    for n, b in areas:
        i = np.ones(len(X), bool) if b is None else ((X >= np.array(b)[::2]) & (X <= np.array(b)[1::2])).all(1)
        if i.sum() < 15: continue
        l = f"{n:14s}{i.sum():7d}  "
        for m, (d, bad, al) in R.items(): e = [100 * np.median(d[i]), 100 * np.percentile(d[i], 90), 100 * (d[i] > .25).mean(), 100 * bad[i].sum() / max(al[i].sum(), 1)]; l += f"{e[0]:9.1f}{e[1]:7.1f}{e[2]:6.0f}%{e[3]:6.0f}%"; rows.append([n, int(i.sum()), m] + [round(float(q), 2) for q in e])
        print(l)
    if o.csv: w = csv.writer(open(o.csv, "w", newline="")); w.writerow(["area", "points", "model", "median_cm", "p90_cm", "over25cm_pct", "blocked_pct"]); w.writerows(rows)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
