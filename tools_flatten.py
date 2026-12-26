"""Flatten the flat parts of a photogrammetry mesh (plating, decks, superstructure walls).

    python tools_flatten.py <in.obj> <out.obj> [angle_deg] [tol] [min_area] [rms_max]

Independent of any reference model: the planes come from the mesh itself.
1. Face normals are smoothed over neighbouring faces (photogrammetry bumps make raw
   normals noisy).
2. Region growing: neighbouring faces join a region while their smoothed normal is
   within angle_deg (default 12) of the region's plane and their centre lies within
   tol (default 150, mesh units) of it; the plane is refitted as the region grows.
3. Regions larger than min_area (default 4e6 = 4 m^2 in mm) are kept if their RMS
   distance to the fitted plane is below rms_max (default 0.25*tol). Curved surfaces
   such as the bow flare fit a plane badly and are left alone instead of faceted.
   Small islands (faces whose neighbours mostly belong to one kept plane, and lie
   within tol of it) join that plane, so no bumpy speckles remain inside a flat area.
4. Vertices are moved onto their plane. A vertex on the border of two or three planes
   goes to the nearest point on all of them, which makes crisp edges and corners.
   Moves larger than 2*tol are skipped (that vertex probably isn't on the plane).
Only v lines change, so the texture stays valid. Writes <out>.planes.txt (one plane per
line: normal, offset, area, RMS) for later use, e.g. as Rhino planar surfaces.
"""
import sys
from collections import deque

import numpy as np

from tools_icp import read_obj


def adjacency(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(1)
    face = np.tile(np.arange(len(F)), 3)
    key = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    k, f = key[order], face[order]
    same = k[1:] == k[:-1]
    a, b = f[:-1][same], f[1:][same]
    nbr = [[] for _ in range(len(F))]
    for x, y in zip(a.tolist(), b.tolist()):
        nbr[x].append(y)
        nbr[y].append(x)
    return nbr, a, b


def fit_plane(pts, w):
    c = (pts * w[:, None]).sum(0) / w.sum()
    d = pts - c
    cov = (d * w[:, None]).T @ d / w.sum()
    val, vec = np.linalg.eigh(cov)
    n = vec[:, 0]
    return n, float(n @ c), float(np.sqrt(max(val[0], 0)))


def main(src, dst, angle=12.0, tol=150.0, min_area=4e6, rms_max=None):
    angle, tol, min_area = float(angle), float(tol), float(min_area)
    rms_max = 0.25 * tol if rms_max is None else float(rms_max)
    V, F = read_obj(src)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n_raw = cr / np.maximum(2 * area[:, None], 1e-12)
    cen = (a + b + c) / 3
    nbr, pa, pb = adjacency(F)
    n_s = n_raw * area[:, None]
    for _ in range(6):                                   # smooth normals over neighbours
        acc = n_s.copy()
        np.add.at(acc, pa, n_s[pb])
        np.add.at(acc, pb, n_s[pa])
        n_s = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    cos_lim = np.cos(np.radians(angle))
    region = -np.ones(len(F), int)
    planes = []
    # seeds: most locally consistent faces first
    consist = np.einsum("ij,ij->i", n_raw, n_s)
    for seed in np.argsort(-consist * np.sqrt(area)):
        if region[seed] != -1:                          # taken, or tried as a too-small region
            continue
        rid = len(planes)
        n, d = n_s[seed], float(n_s[seed] @ cen[seed])
        members = [seed]
        region[seed] = rid
        q = deque([seed])
        since = 0
        while q:
            f = q.popleft()
            for g in nbr[f]:
                if region[g] >= 0:
                    continue
                if abs(n_s[g] @ n) < cos_lim or abs(cen[g] @ n - d) > tol:
                    continue
                region[g] = rid
                members.append(g)
                q.append(g)
                since += 1
                if since >= max(50, len(members) // 4):   # refit as the region grows
                    m = np.array(members)
                    n_new, d, _ = fit_plane(cen[m], area[m])
                    n = n_new if n_new @ n > 0 else -n_new
                    d = float(n @ (cen[m] * area[m, None]).sum(0) / area[m].sum())
                    since = 0
        m = np.array(members)
        if area[m].sum() < min_area:
            region[m] = -2                                # too small: leave as is, don't reseed
            planes.append(None)
            continue
        n_fit, d_fit, rms = fit_plane(cen[m], area[m])
        planes.append((n_fit, d_fit, float(area[m].sum()), rms))
    good = [i for i, p in enumerate(planes) if p is not None and p[3] < rms_max]
    curved = sum(1 for p in planes if p is not None and p[3] >= rms_max)
    good_set = set(good)
    for _ in range(4):                                   # absorb islands inside a plane
        changed = 0
        for f in np.nonzero(~np.isin(region, good))[0]:
            votes = {}
            for g in nbr[f]:
                if region[g] in good_set:
                    votes[region[g]] = votes.get(region[g], 0) + 1
            if not votes:
                continue
            r, cnt = max(votes.items(), key=lambda kv: kv[1])
            n_, d_ = planes[r][0], planes[r][1]
            if cnt >= 2 and abs(cen[f] @ n_ - d_) < tol:
                region[f] = r
                changed += 1
        if not changed:
            break
    print(f"{len(good)} planes kept ({curved} rejected as curved), covering "
          f"{area[np.isin(region, good)].sum() / area.sum():.0%} of the surface")

    # vertices -> set of good planes of their faces
    vplanes = [set() for _ in range(len(V))]
    for fi in np.nonzero(np.isin(region, good))[0]:
        for vi in F[fi]:
            vplanes[vi].add(region[fi])
    newV = V.copy()
    moved = skipped = 0
    for vi, ps in enumerate(vplanes):
        if not ps:
            continue
        ps = sorted(ps, key=lambda r: -planes[r][2])[:3]
        N = np.array([planes[r][0] for r in ps])
        D = np.array([planes[r][1] for r in ps])
        # nearest point to V[vi] on all planes: x = v - N^T (N N^T)^-1 (N v - D)
        G = N @ N.T + 1e-9 * np.eye(len(ps))
        if np.linalg.cond(G) > 1e6:                         # (near-)parallel planes: use the biggest
            N, D, G = N[:1], D[:1], N[:1] @ N[:1].T
        x = V[vi] - N.T @ np.linalg.solve(G, N @ V[vi] - D)
        if np.linalg.norm(x - V[vi]) > 2 * tol:
            skipped += 1
            continue
        newV[vi] = x
        moved += 1
    disp = np.linalg.norm(newV - V, axis=1)
    print(f"moved {moved} vertices (median move {np.median(disp[disp > 0]):.0f}, max {disp.max():.0f}); skipped {skipped}")

    i = 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            if line.startswith("v "):
                f = line.split()
                line = " ".join(["v", *(f"{x:.3f}" for x in newV[i]), *f[4:]]) + "\n"
                i += 1
            fout.write(line)
    with open(str(dst) + ".planes.txt", "w", encoding="utf-8") as fp:
        fp.write("# nx ny nz d area rms   (plane: n . x = d)\n")
        for r in good:
            n_, d_, ar, rms = planes[r]
            fp.write(f"{n_[0]:.6f} {n_[1]:.6f} {n_[2]:.6f} {d_:.3f} {ar:.0f} {rms:.1f}\n")
    print("->", dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
