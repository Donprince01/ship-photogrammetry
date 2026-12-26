"""Snap the large flat areas of a photogrammetry mesh onto their best-fit planes.

    python tools_flatten_planes.py <in.obj> <out.obj> [--cell 0.75] [--snap 0.25] [--min-area 6]

Only the 'v' lines are rewritten (texture coordinates, faces and material stay as they are), so the
texture still fits. Steps:
  1. smoothed face normals; faces are put in cells of (voxel <cell> m, normal direction bin);
  2. per cell a weighted plane fit; region growing over neighbouring cells whose plane agrees with the
     region's plane (angle < --angle deg, offset < --offset m) gives the flat regions;
  3. regions larger than --min-area m^2 get a robust final plane; their vertices within --snap m of it are
     moved onto it; the move fades out over the next rings of vertices so no step appears at the border.
Curved parts and small details stay as they are. A report (.json next to <out.obj>) lists every plane.
"""
import argparse, collections, json, sys, time
from collections import deque
from pathlib import Path

import numpy as np


def load_obj(path):
    V, F, vlines = [], [], []
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    for i, ln in enumerate(lines):
        if ln[:2] == b"v ":
            V.append(ln.split()[1:4]); vlines.append(i)
        elif ln[:2] == b"f ":
            F.append([int(t.split(b"/")[0]) for t in ln.split()[1:4]])
    return lines, np.array(V, float), np.array(F, np.int64) - 1, np.array(vlines)


def fib_dirs(n=60):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def plane_from_moments(S0, S1, S2):
    m = S1 / S0; C = S2 / S0 - np.outer(m, m)
    w, U = np.linalg.eigh(C)
    return m, U[:, 0], np.sqrt(max(w[0], 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--cell", type=float, default=0.75)
    ap.add_argument("--angle", type=float, default=10.0)
    ap.add_argument("--offset", type=float, default=0.12)
    ap.add_argument("--seed-rms", type=float, default=0.06)
    ap.add_argument("--min-area", type=float, default=6.0)
    ap.add_argument("--snap", type=float, default=0.25)
    ap.add_argument("--fade-rings", type=int, default=20)
    ap.add_argument("--merge-min", type=float, default=1.0, help="regions of at least this many m2 may merge")
    ap.add_argument("--merge-angle", type=float, default=6.0)
    ap.add_argument("--merge-offset", type=float, default=0.15)
    ap.add_argument("--normal-tol", type=float, default=35.0, help="vertex normal vs panel normal, deg")
    o = ap.parse_args()
    t0 = time.time()
    lines, V, F, vlines = load_obj(o.inp)
    print(f"{len(V)} vertices, {len(F)} faces ({time.time()-t0:.0f} s)", flush=True)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(B - A, C - A); area = 0.5 * np.linalg.norm(cr, axis=1)
    cen = (A + B + C) / 3
    # smoothed normals (area weighted, a few vertex<->face passes)
    fn = cr.copy()
    for _ in range(6):
        vn = np.zeros_like(V)
        for k in range(3): np.add.at(vn, F[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        fn = vn[F].sum(1); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    dirs = fib_dirs()
    dbin = np.argmax(fn @ dirs.T, axis=1)
    vox = np.floor(cen / o.cell).astype(np.int64)
    vmin = vox.min(0) - 2; vox -= vmin
    key = ((vox[:, 0] * 4096 + vox[:, 1]) * 4096 + vox[:, 2]) * 64 + dbin
    ukey, fcell = np.unique(key, return_inverse=True)
    nc = len(ukey)
    S0 = np.bincount(fcell, area, nc)
    S1 = np.stack([np.bincount(fcell, area * cen[:, i], nc) for i in range(3)], 1)
    S2 = np.array([[np.bincount(fcell, area * cen[:, i] * cen[:, j], nc) for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
    cp, cn, crms = np.zeros((nc, 3)), np.zeros((nc, 3)), np.full(nc, np.inf)
    for c in range(nc):
        if S0[c] > 0.02:
            cp[c], cn[c], crms[c] = plane_from_moments(S0[c], S1[c], S2[c])
    cvox = ukey // 64
    by_vox = {}
    for c, vk in enumerate(cvox): by_vox.setdefault(int(vk), []).append(c)
    offs = [((dx * 4096) + dy) * 4096 + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    print(f"{nc} cells ({time.time()-t0:.0f} s)", flush=True)
    # region growing
    label = np.full(nc, -1); regions = []
    cosmax = np.cos(np.radians(o.angle))
    for seed in np.argsort(crms):
        if crms[seed] > o.seed_rms: break
        if label[seed] >= 0: continue
        rid = len(regions); members = [seed]; label[seed] = rid
        M0, M1, M2 = S0[seed], S1[seed].copy(), S2[seed].copy()
        p, n, _ = plane_from_moments(M0, M1, M2); refit_at = M0 * 1.25
        q = deque([seed])
        while q:
            c = q.popleft()
            for d in offs:
                for nb in by_vox.get(int(cvox[c]) + d, ()):
                    if label[nb] >= 0 or not np.isfinite(crms[nb]) or crms[nb] > 2 * o.offset: continue
                    if abs(cn[nb] @ n) < cosmax or abs((cp[nb] - p) @ n) > o.offset: continue
                    label[nb] = rid; members.append(nb); q.append(nb)
                    M0 += S0[nb]; M1 += S1[nb]; M2 += S2[nb]
                    if M0 > refit_at:
                        p, n, _ = plane_from_moments(M0, M1, M2); refit_at = M0 * 1.25
        regions.append((members, M0))
    # merge neighbouring regions that lie in one plane (dents split one panel into pieces)
    cand = [r for r, (m, a) in enumerate(regions) if a >= o.merge_min]
    rplane = {}
    for r in cand:
        m = regions[r][0]
        rplane[r] = plane_from_moments(S0[m].sum(), S1[m].sum(0), S2[m].sum(0))[:2]
    parent = list(range(len(regions)))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    cos_m = np.cos(np.radians(o.merge_angle)); candset = set(cand)
    for r in cand:
        nbr = set()
        for c in regions[r][0]:
            for d in offs:
                for nb in by_vox.get(int(cvox[c]) + d, ()):
                    if label[nb] >= 0 and label[nb] != r and label[nb] in candset: nbr.add(int(label[nb]))
        pa, na = rplane[r]
        for s in nbr:
            pb, nb_ = rplane[s]
            if abs(na @ nb_) >= cos_m and abs((pb - pa) @ na) < o.merge_offset and abs((pa - pb) @ nb_) < o.merge_offset:
                parent[find(s)] = find(r)
    root = np.array([find(r) for r in range(len(regions))] + [-1])
    label = np.where(label >= 0, root[label], -1)
    marea = collections.Counter()
    for r, (m, a) in enumerate(regions): marea[int(root[r])] += a
    keep = sorted(r for r, a in marea.items() if a >= o.min_area)
    print(f"{len(regions)} regions, {len(keep)} merged panels with >= {o.min_area} m2 ({time.time()-t0:.0f} s)", flush=True)
    remap = np.full(len(regions) + 1, -1); remap[keep] = np.arange(len(keep))
    flab = remap[label[fcell]]                     # face -> kept plane (or -1)
    # robust final plane per region
    order = np.argsort(flab); bounds = np.searchsorted(flab[order], np.arange(len(keep) + 1))
    planes, report = [], []
    for k in range(len(keep)):
        fi = order[bounds[k]:bounds[k + 1]]
        X, w = cen[fi], area[fi]
        p, n, _ = plane_from_moments(w.sum(), (w[:, None] * X).sum(0), np.einsum("i,ij,ik->jk", w, X, X))
        for _ in range(4):
            r = (X - p) @ n; ww = w * (np.abs(r) < max(2.5 * np.sqrt(np.average(r ** 2, weights=w)), 0.03))
            p, n, _ = plane_from_moments(ww.sum(), (ww[:, None] * X).sum(0), np.einsum("i,ij,ik->jk", ww, X, X))
        r = (X - p) @ n
        planes.append((p, n))
        report.append({"plane": k, "area_m2": round(float(w.sum()), 1), "normal": n.round(4).tolist(), "point": p.round(3).tolist(),
                       "abs_dev_median_mm": round(float(np.median(np.abs(r)) * 1000)), "abs_dev_p90_mm": round(float(np.percentile(np.abs(r), 90) * 1000))})
    # vertex snapping: candidates = vertices inside a panel's footprint (its voxels, grown by one), with a normal
    # roughly like the panel's; each vertex goes to the candidate plane it is closest to
    P = np.array([p for p, n in planes]); N = np.array([n for p, n in planes])
    fvk = ukey[fcell] // 64
    foot = {}                                       # voxel key -> panels
    for k in range(len(keep)):
        fi = order[bounds[k]:bounds[k + 1]]
        for vk in np.unique(fvk[fi]):
            for d in offs: foot.setdefault(int(vk) + d, set()).add(k)
    vvox = np.floor(V / o.cell).astype(np.int64) - vmin
    vkey = (vvox[:, 0] * 4096 + vvox[:, 1]) * 4096 + vvox[:, 2]
    vl, pll = [], []
    for i, kk in enumerate(vkey.tolist()):
        s = foot.get(kk)
        if s:
            for k in s: vl.append(i); pll.append(k)
    vv, pl = np.array(vl), np.array(pll)
    cosn = np.cos(np.radians(o.normal_tol))
    okn = np.abs(np.einsum("ij,ij->i", vn[vv], N[pl])) >= cosn
    vv, pl = vv[okn], pl[okn]
    d = np.einsum("ij,ij->i", V[vv] - P[pl], N[pl])
    o2 = np.lexsort((np.abs(d), vv)); vv, pl, d = vv[o2], pl[o2], d[o2]
    first = np.r_[True, vv[1:] != vv[:-1]]
    vv, pl, d = vv[first], pl[first], d[first]
    ok = np.abs(d) < o.snap
    disp = np.zeros_like(V); fixed = np.zeros(len(V), bool)
    disp[vv[ok]] = -d[ok, None] * N[pl[ok]]; fixed[vv[ok]] = True
    # fade the move out into the free vertices next to the snapped ones
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    deg = np.bincount(E[:, 0], minlength=len(V)).astype(float)
    free = ~fixed
    for _ in range(o.fade_rings):
        s = np.zeros_like(V); np.add.at(s, E[:, 0], disp[E[:, 1]])
        nd = 0.85 * s / np.maximum(deg, 1)[:, None]
        disp[free] = nd[free]
    V2 = V + disp
    mv = np.linalg.norm(disp, axis=1)
    print(f"snapped {ok.sum()} vertices ({ok.sum()/len(V):.0%}), {(fixed==False).sum() - (mv[free]<1e-4).sum()} faded; "
          f"move median {np.median(mv[fixed])*1000:.0f} mm, p90 {np.percentile(mv[fixed],90)*1000:.0f} mm ({time.time()-t0:.0f} s)", flush=True)
    # write: replace only the v lines (keep any colour values after xyz)
    for i, li in enumerate(vlines):
        parts = lines[li].split()
        lines[li] = b"v %.6f %.6f %.6f" % tuple(V2[i]) + (b" " + b" ".join(parts[4:]) if len(parts) > 4 else b"")
    o.out.write_bytes(b"\n".join(lines))
    json.dump({"args": {k: str(v) for k, v in vars(o).items()}, "snapped_vertices": int(ok.sum()), "vertices": len(V),
               "planes": sorted(report, key=lambda r: -r["area_m2"])}, open(o.out.with_suffix(".planes.json"), "w"), indent=1)
    print("wrote", o.out, flush=True)


if __name__ == "__main__":
    main()
