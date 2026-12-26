"""Plane-direction grid for ShipSDF --axes, from the user's Rhino model (2026-12-17). The user's faces are grouped into plane
families (normals within --tol degrees of a common direction, at least --min-area m2: walls, decks, the wheelhouse facets);
for every voxel within --band m of the user's surfaces: the family of the nearest face (lab, direction in dirs), or -1
(curved or small faces, hull layers, blocks, or two families equally near). The hull layers are left out (a hull
traced from the fire plan is no evidence of flat sides). Rhino's axes are the ship's; in BA they are the rows of R of
ba12_to_rhino.json.
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_axes.py <out.npz> [--step 0.1] [--band 0.8] [--tol 2] [--preview x.jpg]"""
import sys, json, argparse, time, numpy as np, torch
import torch.nn.functional as Fn
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--step", type=float, default=0.1)
ap.add_argument("--band", type=float, default=0.8, help="m: label only this close to the user's surfaces")
ap.add_argument("--tol", type=float, default=2.0, help="degrees: a face this close to an axis is square")
ap.add_argument("--preview")
ap.add_argument("--max-fam", type=int, default=200, help="at most this many plane families")
ap.add_argument("--min-area", type=float, default=0.5, help="m2: smaller families count as other")
o = ap.parse_args()
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.4)
t00 = time.time()
V, F, G, names = load()
blk = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid")) or n.split("|")[0].lower().endswith("hull")
       or n.split("|")[0].startswith(("Layer_01_NORDIC", "Container_ship"))]      # hull layers (the bow hull is Layer_01_NORDIC)
T = V[F] / 1000.0                                                        # Rhino metres
nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
ar = np.linalg.norm(nrm, axis=1)
okf = ar > 1e-8
T, nrm, ar, Gf = T[okf], nrm[okf] / ar[okf, None], ar[okf] / 2, G[okf]
other = np.isin(Gf, blk)                                                 # hull layers and blocks: no target, but they block
# plane families: area-weighted peaks of the face normals (sign-free), each the faces within --tol degrees of it
cn = nrm * np.where(nrm[np.arange(len(nrm)), np.abs(nrm).argmax(1)] < 0, -1.0, 1.0)[:, None]
free = ~other
fams = []
ct = np.cos(np.radians(o.tol))
for _ in range(o.max_fam):
    if not free.any():
        break
    th = np.degrees(np.arccos(np.clip(cn[free, 2], -1, 1))); ph = np.degrees(np.arctan2(cn[free, 1], cn[free, 0]))
    H, xe, ye = np.histogram2d(th, ph, bins=[90, 180], range=[[0, 180], [-180, 180]], weights=ar[free])
    i, j = np.unravel_index(H.argmax(), H.shape)
    if H[i, j] < o.min_area:
        break
    t_, p_ = np.radians((xe[i] + xe[i + 1]) / 2), np.radians((ye[j] + ye[j + 1]) / 2)
    c = np.array([np.sin(t_) * np.cos(p_), np.sin(t_) * np.sin(p_), np.cos(t_)])
    for _ in range(3):                                                   # refine: principal direction of the members
        mem = free & (np.abs(cn @ c) > ct)
        M_ = (cn[mem] * ar[mem, None]).T @ cn[mem]
        c = np.linalg.eigh(M_)[1][:, -1]
    mem = free & (np.abs(cn @ c) > ct)
    if ar[mem].sum() < o.min_area:
        break
    fams.append((c, float(ar[mem].sum()), mem))
    free &= ~mem
lab_f = np.full(len(T), -1, np.int64)                                    # -1: other (curved, small, hull, blocks)
for k, (c, a_, mem) in enumerate(fams):
    lab_f[mem] = k
dirs_rh = np.array([c for c, _, _ in fams])
print(f"{len(T)} faces; {len(fams)} plane families from {sum(a_ for _, a_, _ in fams):.0f} m2 (largest: " +
      ", ".join(f"{a_:.0f} m2 {np.round(c, 2).tolist()}" for c, a_, _ in fams[:6]) + f"); other {ar[lab_f < 0].sum():.0f} m2", flush=True)
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
Tba = ((T - t0) / s0) @ R0                                               # BA metres
dirs = dirs_rh @ R0                                                      # Rhino direction (row) -> BA
st = o.step
org = np.array([2.0, -10.5, 4.0]); top = np.array([102.0, 10.5, 26.0])
n = (np.round((top - org) / st) + 1).astype(int)
print(f"grid {n.tolist()} = {np.prod(n) / 1e6:.0f} M voxels of {st} m", flush=True)
keep = (Tba[:, :, 2].max(1) > org[2] - o.band) & (Tba[:, :, 2].min(1) < top[2] + o.band)
Tba, lab_f = Tba[keep], lab_f[keep]
K = len(fams)
fam_vox = torch.full(tuple(n), -2, dtype=torch.int16, device=dev)      # family of the faces in a voxel: -2 none, -1 other/mixed
nT = torch.tensor(n, device=dev); orgT = torch.tensor(org, dtype=torch.float32, device=dev)
edge = np.max(np.linalg.norm(Tba - np.roll(Tba, 1, axis=1), axis=2), axis=1)
kk = np.clip(np.ceil(edge / (0.5 * st)), 1, 400).astype(int)
for k in np.unique(kk):
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    ok = i + j <= k
    w = torch.tensor(np.c_[(k - i[ok] - j[ok]), i[ok], j[ok]] / k, dtype=torch.float32, device=dev)   # L x 3
    sel = np.nonzero(kk == k)[0]
    per = max(1, 20_000_000 // len(w))
    for c0 in range(0, len(sel), per):
        s_ = sel[c0:c0 + per]
        tri = torch.tensor(Tba[s_], dtype=torch.float32, device=dev)                                      # B x 3 x 3
        P = torch.einsum("lk,bkd->bld", w, tri)                                                           # B x L x 3
        idx = torch.round((P - orgT) / st).long()
        lab = torch.tensor(lab_f[s_], device=dev)[:, None].expand(-1, len(w))
        good = ((idx >= 0) & (idx < nT)).all(-1)
        idx, lab = idx[good], lab[good].to(torch.int16)
        cur = fam_vox[idx[:, 0], idx[:, 1], idx[:, 2]]
        fam_vox[idx[:, 0], idx[:, 1], idx[:, 2]] = torch.where(cur == -2, lab, torch.where(cur == lab, cur, torch.full_like(cur, -1)))
        # a second pass catches voxels written twice in this batch with different families
        cur = fam_vox[idx[:, 0], idx[:, 1], idx[:, 2]]
        fam_vox[idx[(cur != lab)][:, 0], idx[(cur != lab)][:, 1], idx[(cur != lab)][:, 2]] = -1
print(f"voxelised ({time.time() - t00:.0f} s): {int((fam_vox >= 0).sum())} cells with one plane family, {int((fam_vox == -1).sum())} other or mixed", flush=True)
# distance in cells by dilation (alternating 6- and 26-neighbourhood: octagonal, close to Euclidean), family by family;
# the nearest family wins, a tie with another family or with "other" leaves the cell unlabelled
B = int(round(o.band / st))
best = torch.full(tuple(n), 255, dtype=torch.uint8, device=dev)
lab = torch.full(tuple(n), -1, dtype=torch.int16, device=dev)
tie = torch.zeros(tuple(n), dtype=torch.bool, device=dev)
for c in list(range(K)) + [-1]:
    m = fam_vox == c
    if not m.any():
        continue
    d = torch.full(tuple(n), 255, dtype=torch.uint8, device=dev); d[m] = 0
    for it in range(1, B + 1):
        if it % 2:
            g = Fn.max_pool3d(m[None, None].half(), 3, 1, 1)[0, 0] > 0
        else:
            g = m.clone()
            g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]; g[:, :, 1:] |= m[:, :, :-1]; g[:, :, :-1] |= m[:, :, 1:]
        d[g & ~m] = it
        m = g
    better = d < best
    tie = torch.where(better, torch.zeros_like(tie), tie | ((d == best) & (d <= B) & (lab != c)))
    lab = torch.where(better, torch.full_like(lab, c), lab)
    best = torch.minimum(best, d)
    del m, g, d, better
lab = torch.where((best <= B) & ~tie & (lab >= 0), lab, torch.full_like(lab, -1))
cnt = torch.bincount(lab[lab >= 0].long(), minlength=K).tolist()
print(f"labelled cells: {sum(cnt)} ({sum(cnt) * st ** 3:.0f} m3) in {sum(1 for c_ in cnt if c_)} families; per family (first 8) {cnt[:8]}", flush=True)
labn = lab.cpu().numpy()
np.savez_compressed(o.out, lab=labn, org=org, step=st, dirs=dirs.astype(np.float32), band=o.band, tol=o.tol)
print(f"wrote {o.out} ({time.time() - t00:.0f} s)", flush=True)
if o.preview:
    import cv2
    col = np.array([[60, 60, 230], [60, 180, 60], [230, 120, 40], [255, 255, 255]], np.uint8)        # BGR: x red, y green, z blue, slanted grey
    fam_ax = np.abs(dirs).argmax(1); fam_sq = np.abs(dirs).max(1) > np.cos(np.radians(2.0))
    def img(a):
        k = np.where(a < 0, 3, np.where(fam_sq[np.maximum(a, 0)], fam_ax[np.maximum(a, 0)], 4))
        return np.concatenate([col, [[150, 150, 150]]]).astype(np.uint8)[k]
    cut = lambda X, ax_: int(round((X - org[ax_]) / st))
    panels = []
    for zc in (8.0, 13.0, 17.0, 20.0, 23.5):                       # plan cuts (x right, y up)
        p = img(labn[:, :, cut(zc, 2)].T[::-1]); cv2.putText(p, f"z {zc:g}", (5, 20), 0, 0.6, (0, 0, 0), 2); panels.append(p)
    for yc in (-6.0, -3.0, 0.0):                                   # side cuts (x right, z up)
        p = img(labn[:, cut(yc, 1), :].T[::-1]); cv2.putText(p, f"y {yc:g}", (5, 20), 0, 0.6, (0, 0, 0), 2); panels.append(p)
    w_ = max(p.shape[1] for p in panels)
    out = np.concatenate([np.pad(p, ((0, 6), (0, w_ - p.shape[1]), (0, 0)), constant_values=200) for p in panels], 0)
    cv2.imwrite(o.preview, out); print("preview", o.preview, out.shape)
