"""Open space proven by the points (25 Dec 2026).

User: the recesses must not be cut or modelled by hand.
A checked point that photos see at the back of a recess proves that the space between it and each of those photos is empty.
This counts, per 10 cm cell, how many photos and how many of these lines of sight pass through it, and how many points lie in or
next to it. A cell is open when lines from 3 photos or more to 3 different points or more pass through it and (nearly) no point lies there.

The open cells go into the "air" grid of the solid core that tools_shipsdf.py reads (--prior): there the surface must stay away,
and the mesh step never fills them. The core itself is made empty there too (it comes from the user's own 12CL model).

--through (tools_ship_through.py): places where a photo shows the sky straight through the ship. Such a line of sight is empty all the way: cells crossed by
such lines from 2 photos or more are open too.

usage (PYTHONPATH=.):
  python tools_ship_air.py --points work-rs-data2/ship-points/p1 [--points ...] --prior work-rs-data2/usermodel/prior_run13.npz
                           --out work-rs-data2/shipsdf/run33_inputs/prior_run33.npz [--workers 3]"""
import argparse, ctypes, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools_ship_points as SP

G = {}


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def load_points(folders, max_sd, skip=0):
    """all checked points with the photos that see them: X, sd, op, oc (index into the trusted photos), set number (0 = the solve's own details, 1 = control points, 2.. = extra points)"""
    cams = SP.cameras(); names = [c["name"] for c in cams]; ix = {n: i for i, n in enumerate(names)}; XX, SD, OP, OC, W, base = [], [], [], [], [], 0
    z = np.load("work-rs-data2/ship-ba/r3/sol3_points.npz"); m = np.array([ix.get(str(n), -1) for n in z["names"]]); X, sd = z["X"], z["sd"].max(1); ok = np.isfinite(X).all(1) & (sd < max_sd); op, oc = z["op"], m[z["oc"]]; k = ok[op] & (oc >= 0); sets = [(X, sd, op[k], oc[k])]
    s = np.load("work-rs-data2/ship-ba/r3/sol3.npz", allow_pickle=True); nt = int(s["ntracks"]); m = np.array([ix.get(str(n), -1) for n in s["names"]]); oc, pt = m[s["ph"]], s["pt"].astype(int); k = (s["kind"] == 1) & (oc >= 0) & (pt >= nt); sets.append((s["X"][nt:], np.full(len(s["X"]) - nt, .03), pt[k] - nt, oc[k]))
    for f in folders: z = np.load(Path(f) / "points.npz"); m = np.array([ix.get(str(n), -1) for n in z["names"]]); oc = m[z["oc"]]; k = (oc >= 0) & ((z["op"] % skip != 0) if skip else True); sets.append((z["X"], z["sd"].max(1), z["op"][k], oc[k]))
    for j, (X, sd, op, oc) in enumerate(sets): used, inv = np.unique(op, return_inverse=True); XX.append(X[used]); SD.append(sd[used]); OP.append(inv + base); OC.append(oc); W.append(np.full(len(used), j)); base += len(used)
    return cams, np.concatenate(XX).astype(np.float64), np.concatenate(SD), np.concatenate(OP), np.concatenate(OC), np.concatenate(W)


def init(org, st, shape, margin, reach):
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000); G.update(org=np.asarray(org, float), st=st, shape=np.array(shape), margin=margin, reach=reach)


def one_photo(a):
    """cells on the lines from this photo to its points (from `reach` m before the point, or from where the line enters the grid, up to margin before the point), with the number of lines through each"""
    C, X, sd = a; org, st, sh = G["org"], G["st"], G["shape"]; d = X - C; L = np.linalg.norm(d, axis=1); d = d / L[:, None]; end = L - G["margin"] - 3 * sd
    with np.errstate(divide="ignore", invalid="ignore"): t0, t1 = (org - C) / d, (org + st * (sh - 1) - C) / d
    near = np.maximum(np.nanmax(np.minimum(t0, t1), 1), .3); near = np.maximum(near, L - G["reach"]); k = end > near + st; d, near, end = d[k], near[k], end[k]
    if not len(d): return np.zeros(0, np.int64), np.zeros(0, np.int32)
    n = np.floor((end - near) / st).astype(int) + 1; ids = []
    for c in np.array_split(np.arange(len(d)), max(1, n.sum() // 2000000 + 1)):
        r = np.repeat(c, n[c]); q = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n[c])[:-1]], n[c]); P = C + d[r] * (near[r] + q * st)[:, None]; i = np.rint((P - org) / st).astype(np.int64); ok = ((i >= 0) & (i < sh)).all(1); i, r = i[ok], r[ok]; ids.append((i[:, 0] * sh[1] + i[:, 1]) * sh[2] + i[:, 2])
    u, cnt = np.unique(np.concatenate(ids), return_counts=True); return u, cnt.astype(np.int32)


def some_points(a):
    """per cell: how many different points have a line of sight through it (for these points)"""
    C, X, sd, op = a; org, st, sh = G["org"], G["st"], G["shape"]; d = X - C; L = np.linalg.norm(d, axis=1); d = d / L[:, None]; end = L - G["margin"] - 3 * sd
    with np.errstate(divide="ignore", invalid="ignore"): t0, t1 = (org - C) / d, (org + st * (sh - 1) - C) / d
    near = np.maximum(np.nanmax(np.minimum(t0, t1), 1), .3); near = np.maximum(near, L - G["reach"]); k = end > near + st; d, near, end, op, C = d[k], near[k], end[k], op[k], C[k]
    if not len(d): return np.zeros(0, np.int64), np.zeros(0, np.int32)
    n = np.floor((end - near) / st).astype(int) + 1; r = np.repeat(np.arange(len(d)), n); q = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n); i = np.rint((C[r] + d[r] * (near[r] + q * st)[:, None] - org) / st).astype(np.int64); ok = ((i >= 0) & (i < sh)).all(1); i, r = i[ok], r[ok]; e = ((i[:, 0] * sh[1] + i[:, 1]) * sh[2] + i[:, 2]) * 4096 + (op[r] - op.min()); u = np.unique(e) >> 12
    c, cnt = np.unique(u, return_counts=True); return c, cnt.astype(np.int32)


def see_through(path, cams, every=0):
    """per photo: camera centre and directions of the pixels that show the background through the ship (patches shrunk by a pixel); every: leave out every n-th shot (to test with)"""
    import cv2, re
    z = np.load(path); ix = {c["name"]: c for c in cams}; names = [str(n) for n in z["names"]]; st, n, idx, sh = z["open_start"], z["open_n"], z["open_idx"], z["shape"]; shots = sorted({re.sub(r"_\d+\.jpg$", "", m) for m, k in zip(names, n) if k > 0}); held = set(shots[every // 2::every]) if every else set(); out = []
    for i, m in enumerate(names):
        shot = re.sub(r"_\d+\.jpg$", "", m)
        if n[i] == 0 or m not in ix or shot in held: continue
        c = ix[m]; H, W = sh[i]; a = np.zeros(H * W, np.uint8); a[idx[st[i]:st[i] + n[i]]] = 1; k = np.flatnonzero(cv2.erode(a.reshape(H, W), np.ones((3, 3), np.uint8)))
        if not len(k): continue
        s = W / c["w"]; u, v = (k % W + .5) / s, (k // W + .5) / s; d = np.stack([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], np.ones(len(u))], 1) @ np.asarray(c["R"]); out.append((-np.asarray(c["R"]).T @ np.asarray(c["t"]), d / np.linalg.norm(d, axis=1, keepdims=True), shots.index(shot)))
    return out, held


def through_cells(a):
    """cells on see-through lines of one photo, all the way through the grid"""
    C, d, shot = a; org, st, sh = G["org"], G["st"], G["shape"]
    with np.errstate(divide="ignore", invalid="ignore"): t0, t1 = (org - C) / d, (org + st * (sh - 1) - C) / d
    near, end = np.maximum(np.nanmax(np.minimum(t0, t1), 1), .5), np.nanmin(np.maximum(t0, t1), 1); k = end > near + st; d, near, end = d[k], near[k], end[k]
    if not len(d): return np.zeros(0, np.int64), shot
    n = np.floor((end - near) / (st * .7)).astype(int) + 1; r = np.repeat(np.arange(len(d)), n); q = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n); i = np.rint((C + d[r] * (near[r] + q * st * .7)[:, None] - org) / st).astype(np.int64); i = i[((i >= 0) & (i < sh)).all(1)]
    return np.unique((i[:, 0] * sh[1] + i[:, 1]) * sh[2] + i[:, 2]), shot


def box3(a, r=1):
    """sum over the (2r+1)^3 cells around each cell"""
    for ax in range(3):
        c = np.cumsum(a, axis=ax, dtype=np.int32); n = a.shape[ax]; hi = np.minimum(np.arange(n) + r, n - 1); lo = np.arange(n) - r - 1; b = np.take(c, hi, axis=ax); k = np.flatnonzero(lo >= 0); s = [slice(None)] * 3; s[ax] = k; b[tuple(s)] -= np.take(c, lo[k], axis=ax); a = b
    return a


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--points", action="append", default=[]); ap.add_argument("--prior", default="work-rs-data2/usermodel/prior_run13.npz"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--margin", type=float, default=.2, help="m: a line counts up to this far before its point"); ap.add_argument("--reach", type=float, default=14., help="m: ... and from this far before it")
    ap.add_argument("--photos", type=int, default=3); ap.add_argument("--lines", type=int, default=4); ap.add_argument("--around", type=int, default=15, help="open cells among the 27 around"); ap.add_argument("--skip-every", type=int, default=0, help="leave out every n-th extra point, to test the finished model with"); ap.add_argument("--ties", help="surface points with their flat patches (tools_tie_planes.py), files separated by commas"); ap.add_argument("--different", type=int, default=2, help="different points"); ap.add_argument("--stray", type=float, default=1, help="this many points around a cell are no objection whatever the number of lines"); ap.add_argument("--share", type=float, default=.05, help="points in the 27 cells around may be at most this share of the lines"); ap.add_argument("--max-sd", type=float, default=.12); ap.add_argument("--through", help="see-through pixels (tools_ship_through.py)"); ap.add_argument("--through-photos", type=int, default=2); ap.add_argument("--through-every", type=int, default=0, help="leave out every n-th shot"); ap.add_argument("--object", action="append", default=[], help="point sets whose points speak against open space next to them, without their lines"); o = ap.parse_args(); t0 = time.time()
    z = np.load(o.prior); g, org, st = z["grid"], z["org"].astype(float), float(z["step"]); air0 = z["air"].astype(bool); sh = g.shape; cams, X, sd, op, oc, w = load_points(o.points, o.max_sd, o.skip_every); log(f"{len(X)} points ({', '.join(str(int((w == j).sum())) for j in range(w.max() + 1))} per set), {len(op)} lines of sight from {len(np.unique(oc))} photos")
    lines, photos = np.zeros(g.size, np.int32), np.zeros(g.size, np.int16); C = np.array([-c["R"].T @ c["t"] for c in cams]); jobs = [(C[i], X[op[oc == i]], sd[op[oc == i]]) for i in np.unique(oc)]
    with ProcessPoolExecutor(o.workers, initializer=init, initargs=(org, st, sh, o.margin, o.reach)) as ex:
        for u, c in ex.map(one_photo, jobs, chunksize=4): lines[u] += c; photos[u] += 1
        o_ = np.argsort(op, kind="stable"); cut = np.searchsorted(op[o_], np.arange(0, len(X) + 2500, 2500)); npts = np.zeros(g.size, np.int16)
        for u, c in ex.map(some_points, ((C[oc[q]], X[op[q]], sd[op[q]], op[q]) for q in (o_[a:b] for a, b in zip(cut[:-1], cut[1:])) if len(q)), chunksize=2): npts[u] += c.astype(np.int16)
    lines, photos, npts = lines.reshape(sh), photos.reshape(sh), npts.reshape(sh); log(f"lines counted ({time.time() - t0:.0f} s)"); i = np.rint((X - org) / st).astype(int); ok = ((i >= 0) & (i < sh)).all(1); pts = np.zeros(sh, np.int32); np.add.at(pts, tuple(i[ok].T), 1)
    for f in o.object: q = np.load(Path(f) / "points.npz"); k = (q["sd"].max(1) < .07) & (q["n_sc"] >= 2); k &= (np.arange(len(k)) % 10 != 0) if Path(f).name == "p3" else True; i = np.rint((q["X"][k] - org) / st).astype(int); ok = ((i >= 0) & (i < sh)).all(1); np.add.at(pts, tuple(i[ok].T), 1)
    near = box3(pts)
    op_ = (photos >= o.photos) & (lines >= o.lines) & (npts >= o.different) & (near <= np.maximum(o.share * lines, o.stray)); nb = box3(op_.astype(np.int32)); op_ &= nb >= o.around                            # no lone cells, no thin skins
    if o.ties:                                                                                              # right behind a measured flat patch the ship is solid (unless many lines say otherwise)
        T = [np.load(f) for f in o.ties.split(",")]; Xt, n = np.concatenate([t["X"] for t in T]).astype(float), np.concatenate([t["n"] for t in T]).astype(float); e = np.concatenate([t["eff"] for t in T]); k = (np.abs(n).sum(1) > 0) & (e < .06); Xt, n = Xt[k], n[k]
        def cell(P): i = np.rint((P - org) / st).astype(int); return np.clip(i, 0, np.array(sh) - 1).T
        side = lines[tuple(cell(Xt + .35 * n))].astype(int) - lines[tuple(cell(Xt - .35 * n))]; n *= np.where(side >= 0, 1.0, -1.0)[:, None]; u = np.cross(n, [0, 0, 1.0]); f = np.linalg.norm(u, axis=1) < .2; u[f] = np.cross(n[f], [1.0, 0, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(n, u); wall = np.zeros(sh, np.int32)
        for d in (0, .1, .2, .3):
            for a, b in ((0, 0), (.12, 0), (-.12, 0), (0, .12), (0, -.12)): np.add.at(wall, tuple(cell(Xt - d * n + a * u + b * v)), 1)
        off = op_ & (wall >= 2) & (lines < 40); op_ &= ~off; log(f"{len(Xt)} flat patches: {off.sum() * st ** 3:.0f} m3 right behind them not counted as open")
    if o.through:
        L, held = see_through(o.through, cams, o.through_every); tp, ts = np.zeros(g.size, np.int16), np.zeros(g.size, np.int16); last = np.full(g.size, -1, np.int16)
        with ProcessPoolExecutor(o.workers, initializer=init, initargs=(org, st, sh, o.margin, o.reach)) as ex:
            for u, shot in ex.map(through_cells, L, chunksize=4): tp[u] += 1; k = last[u] != shot; ts[u[k]] += 1; last[u[k]] = shot
        tp, ts = tp.reshape(sh), ts.reshape(sh); see = (tp >= o.through_photos) & (near <= np.maximum(.25 * (lines + 8 * tp), 2)); see &= box3(see.astype(np.int32)) >= 9; more = see & ~op_ & ~air0; log(f"see-through lines from {len(L)} photos ({len(held)} shots left out for the check): {see.sum() * st ** 3:.0f} m3 crossed by {o.through_photos} photos or more ({(see & (ts >= 2)).sum() * st ** 3:.0f} m3 from 2 shots or more), {more.sum() * st ** 3:.0f} m3 of it new; {(more & (g < 0)).sum() * st ** 3:.1f} m3 of the new space was solid in the core"); op_ |= see
    was = g < 0; both = op_ & was; g2 = g.copy(); wide = box3(op_.astype(np.int32)) > 0; g2[wide & (g2 < .1)] = .1; air = air0 | op_; log(f"open space {op_.sum() * st ** 3:.0f} m3 (deck air was {air0.sum() * st ** 3:.0f} m3, together {air.sum() * st ** 3:.0f}); {both.sum() * st ** 3:.1f} m3 of it was solid in the core and is emptied")
    Path(o.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(o.out, grid=g2, org=z["org"], step=z["step"], air=air, info=np.array(f"{z['info']}; open space from points {o.points}"), open=op_); np.savez_compressed(str(o.out).replace(".npz", "_votes.npz"), lines=lines.clip(0, 32000).astype(np.int16), photos=photos, npts=npts, near=near.clip(0, 32000).astype(np.int16), org=org, step=st); log(f"wrote {o.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
