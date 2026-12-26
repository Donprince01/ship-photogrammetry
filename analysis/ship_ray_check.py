"""Lines of sight to held-back points: where does each run's surface stop them?  (25 Dec 2026)

For up to 3 photos of every held-back point (every 10th of ship-points/p3, known to 5 cm): follow the line of sight through the run's own distance field
until it meets the surface, and compare with the point's true distance. A skin in front of a recess stops the line too early, a recess that is too deep too late.

usage (PYTHONPATH=.): python analysis/ship_ray_check.py <label>=<run folder>[:model file] ... [--dev cpu] [--n 6000] [--csv out.csv] [--points folder --least 6]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_shipsdf as T, tools_ship_points as SP  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--dev", default="cpu"); ap.add_argument("--n", type=int, default=6000); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--csv"); ap.add_argument("--points", help="another point set (tools_ship_dense.py): its points agreed on by --least photos, none held back"); ap.add_argument("--least", type=int, default=6); ap.add_argument("--tol", type=float, default=0.0, help="a line that passes this close to the surface (m) counts as meeting it: lines are only good to 2-4 cm sideways (meshes are checked in 4 cm cells, so with about that anyway)"); o = ap.parse_args(); T.DEV = o.dev; torch.set_num_threads(o.threads)
z = np.load(Path(o.points or "work-rs-data2/ship-points/p3") / "points.npz"); z = {k: z[k] for k in ("X", "sd", "op", "oc", "names", "n_ph", "n_sc")}; sd = z["sd"].max(1); test = (np.arange(len(sd)) % 10 == 0) & (sd < .05) & (z["n_sc"] >= 2) & (z["n_ph"] >= 5) if not o.points else (z["n_ph"] >= o.least); cams = {c["name"]: c for c in SP.cameras()}; cen = np.array([-np.asarray(cams[str(n)]["R"]).T @ np.asarray(cams[str(n)]["t"]) if str(n) in cams else [np.nan] * 3 for n in z["names"]])
r = np.random.default_rng(1); k = np.flatnonzero(test[z["op"]] & np.isfinite(cen[z["oc"], 0])); k = r.permutation(k); k = k[np.argsort(z["op"][k], kind="stable")]; st = np.flatnonzero(np.r_[True, z["op"][k][1:] != z["op"][k][:-1]]); rank = np.arange(len(k)) - np.repeat(st, np.diff(np.r_[st, len(k)])); k = k[rank < 3]; k = r.permutation(k)[:o.n] if o.n else k
X, C = z["X"][z["op"][k]], cen[z["oc"][k]]; L = np.linalg.norm(X - C, axis=1); d = (X - C) / L[:, None]; Z = {**SP.RECESS, **SP.AREAS}; Xt, dt, Lt = (torch.tensor(v, dtype=torch.float32, device=o.dev) for v in (X, d, L)); res = {}


@torch.no_grad()
def stops(run):
    f, _, m = run.partition(":"); ck = torch.load(Path(f) / (m or "model.pt"), map_location=o.dev, weights_only=False); ck["model"].setdefault("bend", torch.zeros(3, device=o.dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=o.dev)); net = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); net.load_state_dict(ck["model"]); net = net.to(o.dev).eval(); net.asym_on = True
    sdf = lambda P: torch.cat([net.sdf((a - T.CENTER.to(o.dev)) / T.SCALE) * T.SCALE for a in P.split(60000)]); lo, hi = torch.tensor(ck["box_lo"], device=o.dev).float(), torch.tensor(ck["box_hi"], device=o.dev).float(); Co = Xt - dt * Lt[:, None]; near, _, _ = T.ray_box(Co, dt, lo, hi)
    s = torch.maximum(near + .02, Lt - 8) - Lt; end = torch.full_like(s, 1.5); hit = torch.full_like(s, 1.5); run_ = torch.ones_like(s, dtype=torch.bool); prev_s, prev_v = s.clone(), torch.full_like(s, 1.0)
    for i in range(160):
        a = torch.nonzero(run_).squeeze(1)
        if not len(a): break
        v = sdf(Xt[a] + dt[a] * s[a, None]) - o.tol; inside = v < 0; w = (prev_v[a] / (prev_v[a] - v).clamp(min=1e-6)).clamp(0, 1); hit[a[inside]] = (prev_s[a] + (s[a] - prev_s[a]) * w)[inside]; run_[a[inside]] = False; b = a[~inside]; vb = v[~inside]; prev_s[b], prev_v[b] = s[b], vb; s[b] = s[b] + (vb * .8).clamp(min=.02); run_[b[s[b] > end[b]]] = False
    return hit.cpu().numpy()


def mesh_stops(path, cell=.04):
    """the same for a finished mesh: first 4 cm cell with surface in it along the line"""
    if path.endswith(".npz"): q = np.load(path); V, F = q["V"], q["F"]
    else:
        from tools_sil_eval import read_obj
        V, F = read_obj(path)[:2]
    V = np.asarray(V, np.float32); F = np.asarray(F); keys = []; g = np.random.default_rng(0); key = lambda q: ((q[:, 0] + 4000) * 10 ** 10 + (q[:, 1] + 4000) * 10 ** 5 + q[:, 2] + 4000)
    for c in range(0, len(F), 400000):
        A = V[F[c:c + 400000]]; ar = .5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1); m = np.maximum(g.poisson(ar / .02 ** 2 * 1.5), 1); i = np.repeat(np.arange(len(A)), m); a, b = g.random(len(i)).astype(np.float32), g.random(len(i)).astype(np.float32); w = a + b > 1; a[w], b[w] = 1 - a[w], 1 - b[w]
        keys.append(np.unique(key(np.floor((A[i, 0] + a[:, None] * (A[i, 1] - A[i, 0]) + b[:, None] * (A[i, 2] - A[i, 0])) / cell).astype(np.int64))))
    ks = np.unique(np.concatenate(keys)); s = np.arange(-8, 1.5, cell * .5); out = np.full(len(X), 1.5)
    for c in range(0, len(X), 1000):
        P = X[c:c + 1000, None] + d[c:c + 1000, None] * s[None, :, None]; k = key(np.floor(P.reshape(-1, 3) / cell).astype(np.int64)); j = np.searchsorted(ks, k).clip(max=len(ks) - 1); f = (ks[j] == k).reshape(P.shape[:2]) & (s[None] + L[c:c + 1000, None] > .5); i = f.argmax(1); out[c:c + 1000] = np.where(f.any(1), s[i] + cell / 2, 1.5)
    return out


for a in o.runs: l, _, f = a.partition("="); t = time.time(); res[l] = mesh_stops(f) if f.endswith((".obj", ".npz")) else stops(f); print(f"{l}: {time.time() - t:.0f} s", flush=True)
print(f"{len(X)} lines of sight to {len(np.unique(z['op'][k]))} held-back points; share that stops within 10 / 20 / 40 cm of the point | too early by more than 25 cm | goes on more than 25 cm past it"); print(" " * 22 + "".join(f"{l:^34s}" for l in res)); rows = []
for nam, bx in [("everything", None)] + list(Z.items()):
    q = np.ones(len(X), bool) if bx is None else ((X > np.array(bx).reshape(3, 2)[:, 0]) & (X < np.array(bx).reshape(3, 2)[:, 1])).all(1)
    if q.sum() < 25: continue
    out = [];
    for l, h in res.items(): e = h[q]; v = [100 * (np.abs(e) <= t + 1e-9).mean() for t in (.1, .2, .4)] + [100 * (e < -.25).mean(), 100 * (e > .25).mean()]; out.append("  %3.0f %3.0f %3.0f %% | %3.0f %% | %3.0f %%  " % tuple(v)); rows.append([nam, int(q.sum()), l] + [round(float(a), 1) for a in v])
    print(f"{nam:15s} {q.sum():5d} " + " ".join(f"{a:^33s}" for a in out))
if o.csv: open(o.csv, "w").write("\n".join(",".join(map(str, r_)) for r_ in rows))
