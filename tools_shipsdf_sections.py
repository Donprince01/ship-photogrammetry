"""Hull sections for Rhino: stations, waterlines and buttocks cut from a ShipSDF mesh, in Rhino coordinates (mm).

    python tools_shipsdf_sections.py <mesh.obj> <ba_to_rhino.json> <out-dir> --layer ShipSDF::run9_sections
        [--station 2000] [--waterline 1000] [--buttock 1000] [--sheer-step 600] [--sheer-max 17600] [--no-hull]
        [--hull-mesh other.obj] [--weld mm] [--join mm] [--send]

The mesh (BA frame, metres; use the *_straight.obj, bend taken out) is first moved into the Rhino frame
(X_mm = (s X R^T + t) 1000), so the cutting planes are Rhino X = const (stations), Z = const (waterlines) and
Y = const (buttocks; Y = 0 is the centreline profile), at round millimetre values. Each cut is stitched into polylines,
lightly smoothed (corners over 35 degrees kept) and thinned to 3 mm (Douglas-Peucker). These full cuts go through
everything, superstructure included.
Hull lines (unless --no-hull): the hull side only, as seen from abeam, from the waterline cut up to the sheer (the first
inward step of more than --sheer-step mm going up: deck edge or bulwark top; never above --sheer-max, for where the
superstructure side is flush with the hull side). Families "Hull stations" (per side),
"Hull waterlines" (joined through the stem and the stern where they reach them) and "Hull outline" (sheer line per
side, stem and stern profile on the centreline).
Writes <out-dir>/sections.txt (one curve per line), rhino_put_sections.py (new sub-layers of <layer>, one per family;
curves named like "Station X 52000") and sections_preview.png / hull_preview.png (profile, plan, body plan);
--send runs the put script in Rhino through the listener (tools_rhino_send.py).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from tools_sil_eval import read_obj

FAMILIES = (("Stations", 0, "Station X"), ("Waterlines", 2, "Waterline Z"), ("Buttocks", 1, "Buttock Y"))  # name, axis, label
COLORS = {"Stations": (200, 40, 40), "Waterlines": (40, 90, 220), "Buttocks": (30, 150, 60),
          "Hull stations": (150, 0, 0), "Hull waterlines": (0, 50, 170), "Hull outline": (20, 20, 20)}    # rgb


def cut(V, F, axis, c):
    """Mesh / plane (coordinate `axis` = c) intersection as segments: edge keys (K, 2) and points (K, 2, 3)."""
    d = V[:, axis] - c
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    ia, ib = F, F[:, [1, 2, 0]]
    da, db = d[ia], d[ib]
    ecross = (da > 0) != (db > 0)
    tri = ecross.sum(1) == 2
    ia, ib, da, db, ecross = ia[tri], ib[tri], da[tri], db[tri], ecross[tri]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = da / (da - db)
        P = V[ia] + (V[ib] - V[ia]) * t[..., None]
    key = np.minimum(ia, ib).astype(np.int64) * len(V) + np.maximum(ia, ib)
    order = np.argsort(~ecross, axis=1, kind="stable")[:, :2]
    r = np.arange(len(P))[:, None]
    return key[r, order], P[r, order]


def stitch(keys, pts):
    """Chain segments that share mesh edges into polylines; returns [(points (n, 3), closed)]."""
    adj = defaultdict(list)
    pos = {}
    for i, (a, b) in enumerate(keys):
        adj[a].append(i); adj[b].append(i)
        pos[a] = pts[i, 0]; pos[b] = pts[i, 1]
    used = np.zeros(len(keys), bool)
    out = []
    starts = [k for k, v in adj.items() if len(v) == 1] + list(adj.keys())   # open chains first, then loops
    for s in starts:
        if all(used[i] for i in adj[s]):
            continue
        chain, cur = [s], s
        while True:
            nxt = [i for i in adj[cur] if not used[i]]
            if not nxt:
                break
            i = nxt[0]; used[i] = True
            a, b = keys[i]
            cur = b if a == cur else a
            chain.append(cur)
            if cur == s:
                break
        closed = len(chain) > 3 and chain[-1] == chain[0]
        out.append((np.array([pos[k] for k in (chain[:-1] if closed else chain)]), closed))
    return out


def join(pieces, tol):
    """Join open polylines whose end points lie within tol (pieces cut from separate surfaces); [(P, closed)]."""
    closed = [(P, True) for P, c in pieces if c]
    op = [P for P, c in pieces if not c]
    while True:
        best = None
        for i in range(len(op)):
            for j in range(len(op)):
                if i == j:
                    continue
                d = np.linalg.norm(op[i][-1] - op[j][0])        # end of i to start of j
                if d <= tol and (best is None or d < best[0]):
                    best = (d, i, j, False)
                d2 = np.linalg.norm(op[i][-1] - op[j][-1])      # end of i to end of j (j reversed)
                if d2 <= tol and (best is None or d2 < best[0]):
                    best = (d2, i, j, True)
        if best is None:
            break
        _, i, j, rev = best
        q = op[j][::-1] if rev else op[j]
        merged = np.vstack([op[i], q[1:] if np.linalg.norm(op[i][-1] - q[0]) < 1e-6 else q])
        op = [P for k, P in enumerate(op) if k not in (i, j)] + [merged]
    out = closed
    for P in op:
        if len(P) > 3 and np.linalg.norm(P[0] - P[-1]) <= tol:
            out.append((P[:-1] if np.linalg.norm(P[0] - P[-1]) < 1e-6 else P, True))
        else:
            out.append((P, False))
    return out


def smooth(P, closed, corner_deg=35.0, passes=2):
    """[1/4 1/2 1/4] smoothing of a polyline; vertices turning more than corner_deg (real corners) stay put."""
    if len(P) < 5:
        return P
    for _ in range(passes):
        prev = np.roll(P, 1, 0); nxt = np.roll(P, -1, 0)
        a, b = P - prev, nxt - P
        cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        move = cosang > np.cos(np.radians(corner_deg))
        if not closed:
            move[0] = move[-1] = False
        Q = 0.25 * prev + 0.5 * P + 0.25 * nxt
        P = np.where(move[:, None], Q, P)
    return P


def thin(P, tol):
    """Douglas-Peucker: keep the vertices needed to stay within tol of the polyline."""
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        ab = b - a
        L = np.linalg.norm(ab)
        seg = P[i + 1:j] - a
        if L < 1e-9:
            dist = np.linalg.norm(seg, axis=1)
        else:
            dist = np.linalg.norm(np.cross(seg, ab / L), axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return P[keep]


def finish(P, closed, tol, axis=None):
    """Smooth, keep the curve in its cutting plane (axis), thin."""
    P = np.asarray(P, float)
    c = P[0, axis] if axis is not None else None
    P = smooth(P, closed)
    if axis is not None:
        P[:, axis] = c
    P = thin(np.vstack([P, P[:1]]) if closed else P, tol)
    return P[:-1] if closed else P


def length(P, closed):
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())


def env(pts, coord, z0, dz, nz):
    """Largest and smallest coordinate `coord` of the cut segments pts (K, 2, 3) on the lines z = z0 + j dz, j < nz
    (-inf / +inf where none). Segment end points count at their nearest line, so horizontal pieces (deck edges) count."""
    a, b = pts[:, 0], pts[:, 1]
    za, zb = a[:, 2], b[:, 2]
    j0 = np.ceil((np.minimum(za, zb) - z0) / dz).astype(np.int64)
    j1 = np.floor((np.maximum(za, zb) - z0) / dz).astype(np.int64)
    n = np.clip(j1 - j0 + 1, 0, None)
    seg = np.repeat(np.arange(len(a)), n)
    j = j0[seg] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    den = zb[seg] - za[seg]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    t = np.clip((z0 + j * dz - za[seg]) / den, 0.0, 1.0)
    v = a[seg, coord] + t * (b[seg, coord] - a[seg, coord])
    e = pts.reshape(-1, 3)
    j = np.concatenate([j, np.round((e[:, 2] - z0) / dz).astype(np.int64)])
    v = np.concatenate([v, e[:, coord]])
    ok = (j >= 0) & (j < nz)
    mx = np.full(nz, -np.inf); mn = np.full(nz, np.inf)
    np.maximum.at(mx, j[ok], v[ok]); np.minimum.at(mn, j[ok], v[ok])
    return mx, mn


def med5(v):
    """Running median over 5 values (ends padded)."""
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(v, 2, mode="edge"), 5), axis=1)


def runs(ok):
    """(first, last) index of each run of True."""
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def hull_lines(X, F, o, capz):
    """Outer half-breadth per side on fine stations (every 250 mm, rows every 20 mm), from the waterline cut up to the
    sheer; then hull stations, hull waterlines, sheer lines and the stem / stern profiles. Returns [(fam, name, P, closed)].
    capz: top of the waterline cut in Rhino Z (the cut is level in the BA frame, slightly tilted in Rhino); rows start above it."""
    dz, dx = 20.0, 250.0
    z0 = np.ceil((capz + 30.0) / dz) * dz
    nz = int((X[:, 2].max() - z0) / dz) + 1
    zs = z0 + dz * np.arange(nz)
    xs = np.arange(np.ceil(X[:, 0].min() / dx) * dx, X[:, 0].max(), dx)
    H = np.full((2, len(xs), nz), np.nan)                        # [port, starboard] half-breadth of the outer surface
    for i, c in enumerate(xs):
        _, pts = cut(X, F, 0, c)
        if len(pts):
            mx, mn = env(pts, 1, z0, dz, nz)
            H[0, i] = np.where(mx > 0, mx, np.nan); H[1, i] = np.where(mn < 0, -mn, np.nan)
    _, pc = cut(X, F, 1, 0.0)
    stem, stern = env(pc, 0, z0, dz, nz)                         # centreline: most forward / most aft x per row
    stem[~np.isfinite(stem)] = np.nan; stern[~np.isfinite(stern)] = np.nan
    k = int(round(200 / dz))
    J = np.full((2, len(xs), 2), -1, np.int64)                   # first row, sheer row
    for s in range(2):
        for i in range(len(xs)):
            Y = H[s, i]; ok = np.isfinite(Y)
            if not ok.any():
                continue
            top = nz - 1 if o.sheer_max <= 0 else min(nz - 1, int((o.sheer_max - z0) // dz))
            best = None
            for a, _ in runs(ok):                                # walk up from each separate piece; keep the longest
                if a > top:
                    break
                js = j = a
                while j + 1 <= top and ok[j + 1] and Y[j + 1] >= Y[max(js, j - k + 1):j + 1].max() - o.sheer_step:
                    j += 1
                if best is None or j - js > best[1] - best[0]:
                    best = (js, j)
            if best is not None and best[1] - best[0] >= 5:
                J[s, i] = best
        # the hull is one piece: going from midships to each end, stop where the bottom row jumps (things beyond the ends)
        mid = len(xs) // 2
        for rng in (range(mid, len(xs)), range(mid, -1, -1)):
            last, miss = None, 0
            for i in rng:
                if miss > 4:                                     # more than 1 m without hull: the end of the ship
                    J[s, i] = -1; continue
                if J[s, i, 0] < 0:
                    miss += last is not None
                    continue
                if last is not None and abs(zs[J[s, i, 0]] - zs[J[s, last, 0]]) > o.max_jump:
                    J[s, i] = -1; miss += 1; continue
                last, miss = i, 0
    out = []
    sign, sname = (1.0, -1.0), ("port", "starboard")
    for i, c in enumerate(xs):                                   # hull stations
        if abs(c / o.station - round(c / o.station)) > 1e-6:
            continue
        for s in range(2):
            js, je = J[s, i]
            if js >= 0:
                r = np.arange(js, je + 1)
                out.append(("Hull stations", f"Hull station X {c:.0f} {sname[s]}",
                            finish(np.c_[np.full(len(r), c), sign[s] * H[s, i, r], zs[r]], False, o.tol, 0), False))
    tops = []
    for s in range(2):                                           # sheer lines
        for a, b in runs(J[s, :, 0] >= 0):
            if b - a >= 12:
                ii = np.arange(a, b + 1); je = J[s, ii, 1]
                P = np.c_[xs[ii], sign[s] * med5(H[s, ii, je]), med5(zs[je])]          # median of 5 stations: no spikes
                out.append(("Hull outline", f"Sheer line {sname[s]}", finish(P, False, o.tol), False))
    valid = np.flatnonzero((J[0, :, 0] >= 0) | (J[1, :, 0] >= 0))
    if len(valid):
        fwd, aft = valid[-8:], valid[:8]
        for name, prof, ends in (("Stem profile", stem, fwd), ("Stern profile", stern, aft)):
            top = max(J[s, i, 1] for s in range(2) for i in ends if J[s, i, 1] >= 0)
            r = np.flatnonzero(np.isfinite(prof[:top + 1]))
            for a, b in runs(np.isin(np.arange(top + 1), r)):
                if b - a >= 5:
                    rr = np.arange(a, b + 1)
                    out.append(("Hull outline", name, finish(np.c_[prof[rr], np.zeros(len(rr)), zs[rr]], False, o.tol, 1), False))
    for c in np.arange(np.ceil(zs[0] / o.waterline) * o.waterline, zs[-1], o.waterline):   # hull waterlines
        j = int(round((c - z0) / dz))
        if j < 2:
            continue
        rs_ = [runs((J[s, :, 0] >= 0) & (J[s, :, 0] <= j) & (J[s, :, 1] >= j) & np.isfinite(H[s, :, j])) for s in range(2)]
        # pieces of at least 3 m; port and starboard joined through the stem / the stern where both reach it
        R = [[(a, b, np.c_[xs[a:b + 1], sign[s] * H[s, a:b + 1, j], np.full(b - a + 1, c)]) for a, b in rs_[s] if b - a >= 12]
             for s in range(2)]
        name = f"Hull waterline Z {c:.0f}"
        bow = bool(R[0] and R[1] and abs(R[0][-1][1] - R[1][-1][1]) <= 2 and np.isfinite(stem[j])
                   and -300 <= stem[j] - xs[max(R[0][-1][1], R[1][-1][1])] < 1000)
        aft = bool(R[0] and R[1] and abs(R[0][0][0] - R[1][0][0]) <= 2 and np.isfinite(stern[j])
                   and -300 <= xs[min(R[0][0][0], R[1][0][0])] - stern[j] < 2000)
        if bow:
            stem[j] = max(stem[j], xs[max(R[0][-1][1], R[1][-1][1])])   # the stem point not behind the last station
        if aft:
            stern[j] = min(stern[j], xs[min(R[0][0][0], R[1][0][0])])
        if bow and aft and len(R[0]) == 1 and len(R[1]) == 1:
            P = np.vstack([R[0][0][2], [[stem[j], 0.0, c]], R[1][0][2][::-1], [[stern[j], 0.0, c]]])
            out.append(("Hull waterlines", name, finish(P, True, o.tol, 2), True))
            continue
        if bow:
            P = np.vstack([R[0][-1][2], [[stem[j], 0.0, c]], R[1][-1][2][::-1]])
            out.append(("Hull waterlines", name + " bow", finish(P, False, o.tol, 2), False))
            R = [R[0][:-1], R[1][:-1]]
        if aft and R[0] and R[1]:
            P = np.vstack([R[0][0][2][::-1], [[stern[j], 0.0, c]], R[1][0][2]])
            out.append(("Hull waterlines", name + " stern", finish(P, False, o.tol, 2), False))
            R = [R[0][1:], R[1][1:]]
        for s in range(2):
            for a, b, P in R[s]:
                out.append(("Hull waterlines", f"{name} {sname[s]}", finish(P, False, o.tol, 2), False))
    sheer = [zs[J[s, i, 1]] for s in range(2) for i in range(len(xs)) if J[s, i, 1] >= 0]
    print(f"hull lines: {len(valid)} of {len(xs)} fine stations on the hull, sheer height {min(sheer):.0f}..{max(sheer):.0f} mm; "
          + ", ".join(f"{f}: {sum(1 for c in out if c[0] == f)}" for f in ("Hull stations", "Hull waterlines", "Hull outline")), flush=True)
    return out


def preview(curves, path, prof, plan, body, labels):
    """Profile (x, z) of the families in prof, plan (x, y) of those in plan, body plan (y, z) of those in body:
    stations aft of midships on the left (starboard half), forward on the right (port half)."""
    S, bs = 0.012, 0.03                                          # pixels per mm
    allp = np.vstack([P for f, _, P, _ in curves if f in prof + plan + body])
    lo, hi = allp.min(0), allp.max(0)
    W = int((hi[0] - lo[0]) * S) + 40
    pim = np.full((int((hi[2] - lo[2]) * S) + 40, W, 3), 255, np.uint8)
    lim = np.full((int((hi[1] - lo[1]) * S) + 40, W, 3), 255, np.uint8)
    bim = np.full((int((hi[2] - lo[2]) * bs) + 40, int((hi[1] - lo[1]) * bs) + 40, 3), 255, np.uint8)
    xmid = 0.5 * (lo[0] + hi[0])
    for fam, _, P, closed in curves:
        rgb = COLORS[fam][::-1]
        if fam in prof:
            q = np.c_[(P[:, 0] - lo[0]) * S + 20, (hi[2] - P[:, 2]) * S + 20]
            cv2.polylines(pim, [q.astype(np.int32)], closed, rgb, 1, cv2.LINE_AA)
        if fam in plan:
            q = np.c_[(P[:, 0] - lo[0]) * S + 20, (hi[1] - P[:, 1]) * S + 20]
            cv2.polylines(lim, [q.astype(np.int32)], closed, rgb, 1, cv2.LINE_AA)
        if fam in body:
            side = P[:, 1] >= 0 if P[:, 0].mean() > xmid else P[:, 1] <= 0
            Q = P.copy(); Q[~side] = np.nan
            for seg in np.split(Q, np.flatnonzero(np.isnan(Q[:, 0])) + 1):
                seg = seg[~np.isnan(seg[:, 0])]
                if len(seg) > 1:
                    q = np.c_[(seg[:, 1] - lo[1]) * bs + 20, (hi[2] - seg[:, 2]) * bs + 20]
                    cv2.polylines(bim, [q.astype(np.int32)], False, rgb, 1, cv2.LINE_AA)
    for im, label in zip((pim, lim, bim), labels):
        cv2.putText(im, label, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    bw = cv2.copyMakeBorder(bim, 0, 0, 0, max(0, W - bim.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :W]
    cv2.imwrite(str(path), np.vstack([pim, lim, bw]))


PUT = r'''import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
TXT = r"__TXT__"
ROOT = "__LAYER__"
COLS = __COLS__
parent = ROOT.split("::")[0]
if not rs.IsLayer(parent): rs.AddLayer(parent)
if not rs.IsLayer(ROOT): rs.AddLayer(ROOT)
idx = {}
for fam, c in COLS.items():
    lay = ROOT + "::" + fam
    if not rs.IsLayer(lay): rs.AddLayer(lay, SD.Color.FromArgb(c[0], c[1], c[2]))
    idx[fam] = sc.doc.Layers.FindByFullPath(lay, -1)
old = [o for o in sc.doc.Objects if o.Attributes.LayerIndex in idx.values()]
for o in old: sc.doc.Objects.Delete(o, True)
n = 0
for line in System.IO.File.ReadAllLines(TXT):
    fam, name, closed, pts = line.split(";")
    v = [float(s) for s in pts.split(",")]
    P = [Rhino.Geometry.Point3d(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
    if closed == "1": P.append(P[0])
    a = Rhino.DocObjects.ObjectAttributes()
    a.LayerIndex = idx[fam]; a.Name = name
    sc.doc.Objects.AddPolyline(P, a); n += 1
sc.doc.Views.Redraw()
print("removed %d old, added %d section curves on %s" % (len(old), n, ROOT))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("tf"); ap.add_argument("out")
    ap.add_argument("--layer", required=True)
    ap.add_argument("--station", type=float, default=2000.0); ap.add_argument("--waterline", type=float, default=1000.0)
    ap.add_argument("--buttock", type=float, default=1000.0)
    ap.add_argument("--min-length", type=float, default=1000.0, help="drop curves shorter than this (mm): bits of fittings")
    ap.add_argument("--tol", type=float, default=3.0, help="thinning tolerance (mm)")
    ap.add_argument("--sheer-step", type=float, default=600.0, help="hull lines stop at an inward step of this much (mm)")
    ap.add_argument("--sheer-max", type=float, default=0.0, help="hull lines stay below this height (mm; 0 = no limit)")
    ap.add_argument("--max-jump", type=float, default=1500.0, help="hull ends where the bottom of the hull side jumps more than this (mm) from one 250 mm station to the next")
    ap.add_argument("--no-hull", action="store_true"); ap.add_argument("--send", action="store_true")
    ap.add_argument("--hull-mesh", help="take the hull lines from this mesh instead (e.g. without pods)")
    ap.add_argument("--hull-tf", help="transform of --hull-mesh to Rhino (default: the main one)")
    ap.add_argument("--weld", type=float, default=0.0, help="merge vertices closer than this (mm) before cutting (meshes of separate faces)")
    ap.add_argument("--join", type=float, default=0.0, help="join cut pieces whose ends are closer than this (mm)")
    o = ap.parse_args()
    out = Path(o.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    V, F = read_obj(o.mesh, False)
    T = json.load(open(o.tf, encoding="utf-8"))
    X = (T["s"] * V @ np.array(T["R"]).T + np.array(T["t"])) * 1000.0           # Rhino mm
    capz = X[V[:, 2] < V[:, 2].min() + 0.15, 2].max()                           # bottom 15 cm: the cut and its rounding
    if o.weld > 0:                                                               # one vertex per position
        _, first, inv = np.unique(np.round(X / o.weld).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        n0 = len(X); X = X[first]; F = inv[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        print(f"weld {o.weld:g} mm: {n0} -> {len(X)} vertices, {len(F)} faces", flush=True)
    lo, hi = X.min(0), X.max(0)
    curves = []
    for fam, axis, label in FAMILIES:
        step = {"Stations": o.station, "Waterlines": o.waterline, "Buttocks": o.buttock}[fam]
        vals = np.arange(np.ceil(lo[axis] / step) * step, hi[axis], step)
        if fam == "Waterlines":
            vals = vals[vals >= lo[2] + 0.5 * step]                                # not right at the waterline cut
        for c in vals:
            keys, pts = cut(X, F, axis, c)
            if len(keys) == 0:
                continue
            pieces = stitch(keys, pts)
            if o.join > 0:
                pieces = join(pieces, o.join)
            for P, closed in pieces:
                if length(P, closed) >= o.min_length:
                    curves.append((fam, f"{label} {c:.0f}", finish(P, closed, o.tol, axis), closed))
        print(f"{fam}: {sum(1 for f, *_ in curves if f == fam)} curves at {len(vals)} positions every {step:g} mm", flush=True)
    preview(curves, out / "sections_preview.png", ("Buttocks",), ("Waterlines",), ("Stations",),
            ("profile: buttocks", "plan: waterlines", "body plan: stations (aft left, fore right)"))
    if not o.no_hull:
        if o.hull_mesh:
            V, F = read_obj(o.hull_mesh, False)
            if o.hull_tf:
                T = json.load(open(o.hull_tf, encoding="utf-8"))
            X = (T["s"] * V @ np.array(T["R"]).T + np.array(T["t"])) * 1000.0
            capz = X[V[:, 2] < V[:, 2].min() + 0.15, 2].max()
        hull = hull_lines(X, F, o, capz)
        preview(hull, out / "hull_preview.png", ("Hull outline", "Hull stations"), ("Hull waterlines", "Hull outline"), ("Hull stations",),
                ("profile: sheer, stem, stern, hull stations", "plan: hull waterlines, sheer", "body plan: hull stations (aft left, fore right)"))
        curves += hull
    fams = [f for f in COLORS if any(c[0] == f for c in curves)]
    with open(out / "sections.txt", "w", encoding="utf-8") as f:
        for fam, name, P, closed in curves:
            f.write(f"{fam};{name};{int(closed)};" + ",".join(f"{v:.1f}" for v in P.reshape(-1)) + "\n")
    put = (PUT.replace("__TXT__", str(out / "sections.txt")).replace("__LAYER__", o.layer)
           .replace("__COLS__", repr({f: COLORS[f] for f in fams})))
    (out / "rhino_put_sections.py").write_text(put, encoding="utf-8")
    print(f"wrote {len(curves)} curves ({sum(len(P) for *_, P, _ in curves)} points) to {out / 'sections.txt'}; previews in {out}")
    if o.send:
        from tools_rhino_send import send
        print(send(put))


if __name__ == "__main__":
    main()
