"""Depth layers for RealityScan from the matched points (25 Dec 2026).

RealityScan only uses matched points to choose neighbour photos; it does not pull its surface to them. What it does take as geometry are depth
pictures next to a photo (<photo>.jpg.depth.exr, the form that phones with a depth sensor deliver; option "Enable depths for meshing").
So the measured points are handed over in that form: per photo the points that were matched in it, joined to small triangles where neighbours
lie within --edge metres of each other, and the straight distance to that surface per pixel. Nothing is modelled by hand: where no points are
close together, the depth picture stays empty.

  python tools_ship_rs_depth.py make --input rs1 --out d1 [--edge .35] [--box x0 x1 y0 y1 z0 z1]     -> ship-rs/<out>/depth/*.exr and depth.rscmd
Value: straight distance (z of the camera) in metres; pixel = floor(u); empty = largest float, as RealityScan writes it itself (checked on its own export)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

import tools_exr as E, tools_ship_points as SP

OUT = Path("work-rs-data2/ship-rs"); EMPTY = np.float32(3.4028235e38)


def depth_of(c, X, edge, slant=.12, dot=0):
    """depth picture of one camera from the points X it sees; returns the picture and the number of triangles used"""
    R, t = np.asarray(c["R"]), np.asarray(c["t"]); q = X @ R.T + t; k = q[:, 2] > .3; X, q = X[k], q[k]; u = np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]; w, h = c["w"], c["h"]; k = (u >= 0).all(1) & (u[:, 0] < w - 1) & (u[:, 1] < h - 1); X, q, u = X[k], q[k], u[k]
    D = np.full((h, w), EMPTY, np.float32)
    if len(X) < 3: return D, 0
    r = np.round(u, 2).astype(np.float32); o = np.argsort(q[:, 2]); _, i = np.unique(r[o], axis=0, return_index=True); i = o[i]; X, q, u, r = X[i], q[i], u[i], r[i]                     # one point per place, the nearest one
    S = cv2.Subdiv2D((0, 0, w, h)); S.insert([(float(a), float(b)) for a, b in r]); T = np.asarray(S.getTriangleList()).reshape(-1, 3, 2); ix = {(float(a), float(b)): j for j, (a, b) in enumerate(r)}; F = np.array([[ix.get((float(a), float(b)), -1) for a, b in t_] for t_ in T], int).reshape(-1, 3); F = F[(F >= 0).all(1)]
    if not len(F): return D, 0
    e = np.stack([np.linalg.norm(X[F[:, (j + 1) % 3]] - X[F[:, j]], axis=1) for j in range(3)], 1).max(1); n = np.cross(q[F[:, 1]] - q[F[:, 0]], q[F[:, 2]] - q[F[:, 0]]); m = q[F].mean(1); cs = np.abs((n * m).sum(1)) / np.maximum(np.linalg.norm(n, axis=1) * np.linalg.norm(m, axis=1), 1e-12); F = F[(e < edge) & (cs > slant)]
    I = np.full((h, w), -1, np.int32); P = np.floor(u).astype(np.int32)
    for j, f in enumerate(F): cv2.fillConvexPoly(I, P[f], int(j))
    vv, uu = np.nonzero(I >= 0); j = I[vv, uu]; A = np.concatenate([u[F], np.ones((len(F), 3, 1))], 2); ok = np.abs(np.linalg.det(A)) > 1e-3; co = np.zeros((len(F), 3)); co[ok] = np.linalg.solve(A[ok], (1 / q[F[ok], 2])[..., None])[..., 0]; s = (co[j] * np.c_[uu + .5, vv + .5, np.ones(len(uu))]).sum(1); lo, hi = q[F, 2].min(1)[j], q[F, 2].max(1)[j]; g = ok[j]; D[vv[g], uu[g]] = np.clip(1 / np.maximum(s[g], 1e-9), lo[g], hi[g])
    if dot:                                                                                                       # and the points themselves, also those without near neighbours
        for (a, b), z in zip(P, q[:, 2]): y0, x0 = max(b - dot, 0), max(a - dot, 0); v = D[y0:b + dot + 1, x0:a + dot + 1]; v[v == EMPTY] = z
    return D, len(F)


def one(a):
    c, X, edge, dot, out = a; D, n = depth_of(c, X, edge, dot=dot); s = int((D < EMPTY).sum())
    if s: E.write(out / (c["name"] + ".depth.exr"), D)
    return c["name"], len(X), n, s, c["w"] * c["h"]


def surface_samples(mesh, per_m2=500, seed=0):
    """points spread over a mesh: its vertices and random ones on its bigger triangles"""
    z = np.load(mesh); V, F = z["V"].astype(np.float32), z["F"].astype(np.int64); a = .5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1); r = np.random.default_rng(seed); n = r.poisson(np.where(a > .0015, a * per_m2, 0)); j = np.repeat(np.arange(len(F)), n); q = r.random((len(j), 2), np.float32); s = q.sum(1) > 1; q[s] = 1 - q[s]
    return np.concatenate([V, V[F[j, 0]] * (1 - q.sum(1))[:, None] + V[F[j, 1]] * q[:, :1] + V[F[j, 2]] * q[:, 1:]]).astype(np.float32)


def seen(cams, X, op, oc, mesh, tol=.15, cell_m=.12, threads=4):
    """which points each photo sees: the ones matched in it or in a photo taken from almost the same place, and the ones that no surface of the mesh hides.
    Returns a list of index arrays, one per photo."""
    import torch
    torch.set_num_threads(threads); S = torch.from_numpy(surface_samples(mesh)); P = torch.from_numpy(X.astype(np.float32)); C = np.array([-np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in cams]); own = [np.zeros(len(X), bool) for _ in cams]; out, n0, n1 = [], [], []
    for i in np.unique(oc): own[i][op[oc == i]] = True
    for i, c in enumerate(cams):
        R, t = torch.tensor(np.asarray(c["R"]), dtype=torch.float32), torch.tensor(np.asarray(c["t"]), dtype=torch.float32); w, h = c["w"], c["h"]; mk = cv2.imread(str(OUT / "rs1/input" / (c["name"] + ".mask.png")), 0)
        def proj(Y): q = Y @ R.T + t; z = q[:, 2].clamp(min=1e-3); return c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"], q[:, 2]
        u, v, z = proj(P); inn = (z > .3) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1); su, sv, sz = proj(S); k = (sz > .3) & (su >= 0) & (sv >= 0) & (su < w) & (sv < h); su, sv, sz = su[k], sv[k], sz[k]
        if not len(sz) or not bool(inn.any()): out.append(np.zeros(0, int)); n0.append(0); n1.append(0); continue
        cell = max(3, int(np.ceil(cell_m * c["fx"] / float(z[inn].median())))); gw, gh = w // cell + 1, h // cell + 1; Z = torch.full((gw * gh,), 1e9).scatter_reduce_(0, (sv // cell).long() * gw + (su // cell).long(), sz, "amin").reshape(gh, gw)
        j = torch.nonzero(inn)[:, 0]; zb = Z[(v[j] // cell).long(), (u[j] // cell).long()]; vis = np.zeros(len(X), bool); vis[j[z[j] < zb + tol].numpy()] = True
        d = np.linalg.norm(C - C[i], axis=1) < .015 * float(z[inn].median()); o = np.any([own[q] for q in np.flatnonzero(d)], axis=0) & inn.numpy(); m = np.zeros(len(X), bool); jj = j.numpy(); m[jj] = mk[v[j].long().numpy(), u[j].long().numpy()] >= 128; vis = (vis | o) & m; out.append(np.flatnonzero(vis)); n0.append(int(own[i].sum())); n1.append(len(out[-1]))
    print(f"points per photo: matched {np.median(n0):.0f}, seen {np.median(n1):.0f} (medians)", flush=True); return out


def check(o):
    """held-back points (every 10th of p3) against the depth pictures: the distance the picture gives at their pixel against their own"""
    cams = SP.cameras(); z = np.load("work-rs-data2/ship-points/p3/points.npz"); X, op, oc = z["X"].astype(float), z["op"], z["oc"]; k = (z["sd"].max(1) < .07) & (z["n_sc"] >= 2) & (np.arange(len(X)) % 10 == 0); s = k[op]; op, oc = op[s], oc[s]; Q, A, B = [], [], []
    for i in np.unique(oc)[::o.every]:
        f = OUT / o.out / "depth" / (cams[i]["name"] + ".depth.exr")
        if not f.is_file(): continue
        D = E.read(f)[1]["Y"]; c = cams[i]; j = op[oc == i]; q = X[j] @ np.asarray(c["R"]).T + np.asarray(c["t"]); u, v = np.floor(c["fx"] * q[:, 0] / q[:, 2] + c["cx"]).astype(int), np.floor(c["fy"] * q[:, 1] / q[:, 2] + c["cy"]).astype(int); g = (u >= 0) & (v >= 0) & (u < c["w"]) & (v < c["h"]) & (q[:, 2] > 0); d = np.where(g, D[np.clip(v, 0, c["h"] - 1), np.clip(u, 0, c["w"] - 1)], EMPTY); v2, u2 = np.clip(v, 1, c["h"] - 2), np.clip(u, 1, c["w"] - 2); gu, gv = (D[v2, u2 + 1].astype(float) - D[v2, u2 - 1]) / 2, (D[v2 + 1, u2].astype(float) - D[v2 - 1, u2]) / 2; zz = np.where(d < 1e30, d, 1.); a = (u - c["cx"]) / c["fx"]; b = (v - c["cy"]) / c["fy"]; zx, zy = gu * c["fx"] / zz, gv * c["fy"] / zz; nn = np.sqrt(zx ** 2 + zy ** 2 + (1 + a * zx + b * zy) ** 2); f2 = np.where(np.isfinite(nn) & (np.abs(gu) < 1e3) & (np.abs(gv) < 1e3), 1 / np.maximum(nn, 1), 1)   # part of the difference that is square to the surface
        A.append(np.where(d < 1e30, d - q[:, 2], np.nan)); B.append(np.where(d < 1e30, np.abs(d - q[:, 2]) * f2, np.nan)); Q.append(j)
    Q, A, B = np.concatenate(Q), np.concatenate(A), np.concatenate(B); Y = X[Q]
    for n, b in [("everything", None)] + list({**SP.RECESS, **SP.AREAS}.items()):
        k = np.ones(len(Q), bool) if b is None else ((Y >= np.array(b, float).reshape(3, 2)[:, 0]) & (Y <= np.array(b, float).reshape(3, 2)[:, 1])).all(1); a = A[k]; b_ = B[k][np.isfinite(a)]; a = a[np.isfinite(a)]
        if len(a) > 20: print(f"{n:14s} looks {k.sum():6d}, picture filled at {100 * len(a) / k.sum():3.0f}% | off by cm 50/75/90 %: {100 * np.percentile(np.abs(a), 50):5.1f} {100 * np.percentile(np.abs(a), 75):5.1f} {100 * np.percentile(np.abs(a), 90):5.1f} | lean {100 * np.median(a):5.1f} | square to the surface {100 * np.percentile(b_, 50):5.1f} {100 * np.percentile(b_, 75):5.1f} {100 * np.percentile(b_, 90):5.1f}")


def pairs(T, P, r):
    """index pairs (i of T, j of P) closer than r"""
    key = lambda c: (c[:, 0] + 4000) * 10 ** 10 + (c[:, 1] + 4000) * 10 ** 5 + c[:, 2] + 4000; k = key(np.floor(P / r).astype(np.int64)); o = np.argsort(k, kind="stable"); ks = k[o]; c = np.floor(T / r).astype(np.int64); I, J = [], []
    for d in np.ndindex(3, 3, 3):
        h = key(c + np.array(d) - 1); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = b - a; ii = np.repeat(np.arange(len(T)), m); jj = o[np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; w = ((P[jj] - T[ii]) ** 2).sum(1) < r * r; I.append(ii[w]); J.append(jj[w])
    return np.concatenate(I), np.concatenate(J)


def calm(X, r=.3, sig=.04, most=.08):
    """takes the measuring noise out of the points: each one moves along the normal of the flat patch that most of its neighbours within r form (at most `most`),
    points on edges or without such a patch stay where they are"""
    I, J = pairs(X, X, r); n = len(X); d = X[J] - X[I]; w0 = np.exp(-(d ** 2).sum(1) / (.6 * r) ** 2); w = w0.copy(); acc = lambda v: np.bincount(I, v, n)
    for it in range(8):
        W = np.maximum(acc(w), 1e-12); m = np.stack([acc(w * d[:, a]) for a in range(3)], 1) / W[:, None]; q = d - m[I]; C = np.zeros((n, 3, 3))
        for a in range(3):
            for b in range(a, 3): C[:, a, b] = C[:, b, a] = acc(w * q[:, a] * q[:, b]) / W
        N = np.linalg.eigh(C)[1][:, :, 0]; e = (q * N[I]).sum(1); w = w0 / (1 + (e / sig) ** 2) ** 2
    good = np.abs(e) < 1.5 * sig; cnt = np.bincount(I, minlength=n); ok = (np.bincount(I, good, n) >= 6) & (np.bincount(I, good, n) >= .6 * cnt); h = (m * N).sum(1); ok &= np.abs(h) < most; Y = X.copy(); Y[ok] += h[ok, None] * N[ok]
    print(f"calmer points: {ok.sum()} of {n} moved, by {100 * np.median(np.abs(h[ok])):.1f} cm (median), {100 * np.percentile(np.abs(h[ok]), 90):.1f} cm (90 %)", flush=True); return Y


def points(sets, skip_p3=10, max_sd=.07, shots=2):
    """X, op, oc of the matched points used, without every 10th point of p3 (they test the finished models)"""
    XX, OP, OC, base = [], [], [], 0
    for f in sets:
        z = np.load(f"work-rs-data2/ship-points/{f}/points.npz"); X, op, oc = z["X"].astype(np.float64), z["op"], z["oc"]; k = (z["sd"].max(1) < max_sd) & (z["n_sc"] >= shots)
        if f == "p3" and skip_p3: k &= np.arange(len(k)) % skip_p3 != 0
        o = k[op]; XX.append(X); OP.append(op[o] + base); OC.append(oc[o]); base += len(X)
    return np.concatenate(XX), np.concatenate(OP), np.concatenate(OC)


def make(o):
    out = OUT / o.out; (out / "depth").mkdir(parents=True, exist_ok=True); cams = SP.cameras(); X, op, oc = points(o.sets, max_sd=o.sd, shots=o.shots); t0 = time.time()
    if o.box: b = np.array(o.box, float).reshape(3, 2); k = ((X >= b[:, 0]) & (X <= b[:, 1])).all(1)[op]; op, oc = op[k], oc[k]
    if o.visible: used = np.unique(op); X, op = X[used], np.searchsorted(used, op); X = calm(X) if o.calm else X; I = seen(cams, X, op, oc, o.visible, o.tol); print(f"visible points found ({time.time() - t0:.0f} s)", flush=True)
    else: s = np.argsort(oc, kind="stable"); op, oc = op[s], oc[s]; st = np.searchsorted(oc, np.arange(len(cams) + 1)); I = [op[st[i]:st[i + 1]] for i in range(len(cams))]
    J = [(c, X[I[i]], o.edge, o.dot, out / "depth") for i, c in enumerate(cams) if len(I[i]) >= o.least]
    with Pool(o.jobs) as p: res = p.map(one, J, chunksize=4)
    ix = {c["name"]: i for i, c in enumerate(cams)}; res = [r for r in res if r[3]]; names = [l.split()[9] for l in open(OUT / o.input / "input/images.txt", encoding="utf-8") if not l.startswith("#") and len(l.split()) == 10 and l.split()[9].lower().endswith((".jpg", ".png", ".jpeg"))]; pos = {n: i for i, n in enumerate(names)}
    (out / "depth.rscmd").write_text("".join(f'-setImageLayer {pos[r[0]]} "{(out / "depth" / (r[0] + ".depth.exr")).resolve()}" depth\n' for r in res if r[0] in pos), encoding="utf-8")
    a = np.array([r[1:] for r in res], float); (out / "depth.json").write_text(json.dumps(dict(input=o.input, sets=o.sets, edge=o.edge, dot=o.dot, box=o.box, photos=len(res), names=len(names))), encoding="utf-8")
    print(f"{len(res)} depth pictures ({time.time() - t0:.0f} s): points per photo median {np.median(a[:, 0]):.0f}, triangles {np.median(a[:, 1]):.0f}, share of the photo with a depth median {100 * np.median(a[:, 2] / a[:, 3]):.1f}% (90 % of the photos under {100 * np.percentile(a[:, 2] / a[:, 3], 90):.1f}%)")


def by_project(project, depth, f):
    """the depth pictures' script for a project made by tools_ship_rs_metric.py: its photos in their own order"""
    d = (OUT / depth / "depth").resolve(); n = json.loads((OUT / project / "photos.json").read_text(encoding="utf-8")); L = [f'-setImageLayer {i} "{d / (a + ".depth.exr")}" depth' for i, a in enumerate(n) if (d / (a + ".depth.exr")).is_file()]; f.write_text("\n".join(L) + "\n", encoding="utf-8"); return len(L)


def run(o):
    """RealityScan's model with (or without: --plain) the depth pictures of <out>, of the whole ship or of a --box, into ship-rs/<tag>; the user's settings are put back afterwards.
    --project <folder>: the camera set that RealityScan made metric (tools_ship_rs_metric.py); it refuses depth pictures in a set loaded from COLMAP files"""
    import subprocess, tools_ship_rs as RS
    out = (OUT / o.tag).resolve(); src = (OUT / o.input).resolve(); exp = out / "export"; exp.mkdir(parents=True, exist_ok=True); model, proj = exp / "ship-rs.obj", out / "ship-rs.rsproj"
    if model.exists(): raise SystemExit(f"{model} exists already")
    reg = ["-setReconstructionRegionAuto"]
    if o.box: RS.rcbox(out / "region.rcbox", o.box, bool(o.project)); reg = ["-setReconstructionRegion", str(out / "region.rcbox")]
    if o.project:
        load = ["-load", str((OUT / o.project / (o.project + ".rsproj")).resolve())]
        if not o.plain: print(by_project(o.project, o.out, out / "depth.rscmd"), "depth pictures handed over"); load += ["-execRSCMD", str(out / "depth.rscmd")]
    else: load = ["-loadColmap", str(src / "input/images.txt"), "-execRSCMD", str(src / "masks.rscmd")] + ([] if o.plain else ["-execRSCMD", str((OUT / o.out / "depth.rscmd").resolve())])
    cmd = [str(RS.RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-writeProgress", str(out / "progress.txt"), "10", "-set", "appQuitOnError=true"] + [a for s in (o.set or []) for a in ("-set", s)] + load + ["-selectMaximalComponent"] + reg + ["-save", str(proj), "-calculateHighModel", "-save", str(proj), "-exportSelectedModel", str(model), str(src / "export.xml"), "-quit"]
    (out / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8"); t0 = time.time(); keep = out / "user_settings.rsconfig"; RS.settings("export", keep, out)
    try:
        with open(out / "rs_console.log", "w", encoding="utf-8") as f: p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))      # RealityScan obeys OMP_NUM_THREADS: with my 1 it ran on one core
    finally: RS.settings("import", keep, out)
    RS.log(f"{o.tag}: exit code {p.returncode} after {(time.time() - t0) / 60:.1f} min; model {'written' if model.is_file() else 'MISSING'}")
    if p.returncode or not model.is_file(): raise SystemExit(f"see {out / 'rs_console.log'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("make", "check", "run")); p.add_argument("--tag"); p.add_argument("--plain", action="store_true"); p.add_argument("--set", action="append"); p.add_argument("--visible", help="mesh npz (V, F): also use the points it does not hide, not only the ones matched in the photo"); p.add_argument("--tol", type=float, default=.15); p.add_argument("--sd", type=float, default=.07); p.add_argument("--shots", type=int, default=2); p.add_argument("--calm", action="store_true", help="take the measuring noise out of the points first"); p.add_argument("--every", type=int, default=4, help="check: every n-th photo"); p.add_argument("--input", default="rs1"); p.add_argument("--project", help="run: a metric project of tools_ship_rs_metric.py instead of --input"); p.add_argument("--out"); p.add_argument("--sets", nargs="+", default=["p3", "p4x"]); p.add_argument("--edge", type=float, default=.35); p.add_argument("--dot", type=int, default=0); p.add_argument("--least", type=int, default=30); p.add_argument("--box", type=float, nargs=6); p.add_argument("--jobs", type=int, default=4); o = p.parse_args(); dict(make=make, check=check, run=run)[o.step](o)
