"""Mesh a ShipSDF run with recesses cut out (2026-12-19).

Why a cut at meshing time and not in training: the network is mirror-symmetric (fine grid on |y|) with only a coarse
(~0.4 m), penalised one-sided correction, so a port-only opening (the lifeboat bay) loses to the closed starboard wall at
the same spot; a hard solid prior from the user's model and the network's own "lid" over dark openings close it further.
The recess volumes come from photo-measured outlines and tie-point depths (work-rs-data2/shipsdf/recess/build_recess.py).

usage (same arguments as tools_shipsdf.py mesh, plus --carve):
  PYTHONPATH=. python tools_shipsdf_carve.py mesh <ba> <run-dir> --carve work-rs-data2/shipsdf/recess/recess_v1.npz
         --step 0.12 --name sdf_recess [--cp-clicks ...]
The carve file holds n and, per recess box i, grid_i (nx, ny, nz, metres, negative inside the recess), org_i (centre
of voxel 0,0,0, BA metres, the training frame with its bend) and step_i; optional kind_i: 0 = cut (default), 1 = add (2026-12-20,
compass deck: grid_i is then a solid's signed distance and the field becomes min(sdf, solid); all cuts are applied before
all adds). The final field is max(sdf, -carve), applied after the line-of-sight and void
fills (so a cut is never filled again) and before marching tetrahedra; the colours come from the run's colour network.
tools_shipsdf.py itself is not changed (a wrapper around its fill_voids step)."""
import sys, numpy as np, torch
import tools_shipsdf as T

CARVE = []            # per box: (grid (nz, ny, nx) metres on DEV, org (3,), step)
BOX_LO = None         # the run's box_lo: grid origin of extract() in x and z


def carve_at(P, box):
    """carve distance (metres) of one box at BA points P (N x 3), +inf outside its grid"""
    g, org, step = box[:3]
    nz, ny, nx = g.shape
    u = (P - org) / step
    lim = torch.tensor([nx - 1, ny - 1, nz - 1], dtype=u.dtype, device=u.device)
    inb = ((u >= 0) & (u <= lim)).all(-1)
    uc = torch.minimum(torch.maximum(u, torch.zeros_like(u)), lim - 1e-3)
    i0 = uc.floor().long(); f = uc - i0.to(uc.dtype)
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]; fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c = lambda dx, dy, dz: g[iz + dz, iy + dy, ix + dx]
    c0 = (c(0, 0, 0) * (1 - fx) + c(1, 0, 0) * fx) * (1 - fy) + (c(0, 1, 0) * (1 - fx) + c(1, 1, 0) * fx) * fy
    c1 = (c(0, 0, 1) * (1 - fx) + c(1, 0, 1) * fx) * (1 - fy) + (c(0, 1, 1) * (1 - fx) + c(1, 1, 1) * fx) * fy
    v = c0 * (1 - fz) + c1 * fz
    return torch.where(inb, v, torch.full_like(v, float("inf")))


@torch.no_grad()
def apply_carve(G, step):
    for box in CARVE:                 # cuts first, then adds
        if box[3] == 0:
            apply_box(G, step, box)
    for box in CARVE:
        if box[3] == 1:
            apply_box(G, step, box)


def apply_box(G, step, box):
    """G: extract()'s grid (nx, ny, nz), normalized sdf; x = lo_x + i step, y = (j - ny_half) step, z = lo_z + k step"""
    g, org, cstep, kind = box
    nx, ny, nz = G.shape
    ny_half = (ny - 1) // 2
    hi = org + (torch.tensor(g.shape, device=org.device).flip(0) - 1).float() * cstep
    i0 = max(0, int(np.floor((float(org[0]) - BOX_LO[0]) / step))); i1 = min(nx - 1, int(np.ceil((float(hi[0]) - BOX_LO[0]) / step)))
    j0 = max(0, int(np.floor(float(org[1]) / step)) + ny_half); j1 = min(ny - 1, int(np.ceil(float(hi[1]) / step)) + ny_half)
    k0 = max(0, int(np.floor((float(org[2]) - BOX_LO[2]) / step))); k1 = min(nz - 1, int(np.ceil((float(hi[2]) - BOX_LO[2]) / step)))
    if i1 < i0 or j1 < j0 or k1 < k0:          # this recess box is outside the meshed box
        return
    xs = BOX_LO[0] + torch.arange(i0, i1 + 1, device=G.device) * step
    ys = (torch.arange(j0, j1 + 1, device=G.device) - ny_half) * step
    zs = BOX_LO[2] + torch.arange(k0, k1 + 1, device=G.device) * step
    cut = 0
    for a in range(len(xs)):
        P = torch.stack(torch.meshgrid(xs[a:a + 1], ys, zs, indexing="ij"), -1).reshape(-1, 3)
        cv = carve_at(P, box).view(len(ys), len(zs))
        sub = G[i0 + a, j0:j1 + 1, k0:k1 + 1]
        if kind == 1:
            new = torch.minimum(sub, cv / T.SCALE)
            cut += int(((sub >= 0) & (new < 0)).sum())
        else:
            new = torch.maximum(sub, -cv / T.SCALE)
            cut += int(((sub < 0) & (new >= 0)).sum())
        G[i0 + a, j0:j1 + 1, k0:k1 + 1] = new
    print(f"{'solid add' if kind == 1 else 'recess cut'} (box at {[round(float(v), 1) for v in org]}): {cut * step ** 3:.1f} m3 of "
          f"{'air filled' if kind == 1 else 'solid opened'} ({len(xs)} x {len(ys)} x {len(zs)} grid points checked)", flush=True)


_fill_voids = T.fill_voids


def fill_voids_then_carve(G, step, keep_air=None):
    _fill_voids(G, step, keep_air)
    apply_carve(G, step)


def main():
    global CARVE, BOX_LO
    argv = sys.argv[1:]
    if "--carve" not in argv:
        sys.exit("tools_shipsdf_carve.py: --carve <npz> is required")
    k = argv.index("--carve"); path = argv[k + 1]; del argv[k:k + 2]
    if argv[0] != "mesh":
        sys.exit("tools_shipsdf_carve.py: only 'mesh'")
    z = np.load(path)
    for i in range(int(z["n"])):
        CARVE.append((torch.as_tensor(np.asarray(z[f"grid_{i}"], dtype=np.float32), device=T.DEV).permute(2, 1, 0).contiguous(),
                      torch.as_tensor(np.asarray(z[f"org_{i}"], dtype=np.float32), device=T.DEV), float(z[f"step_{i}"]),
                      int(z[f"kind_{i}"]) if f"kind_{i}" in z.files else 0))
    ck = torch.load(f"{argv[2]}/model.pt", map_location="cpu", weights_only=False)
    BOX_LO = [float(v) for v in ck["box_lo"]]; del ck
    print(f"carve {path}: {len(CARVE)} boxes, {sum(float((b[0] < 0).sum()) * b[2] ** 3 for b in CARVE if b[3] == 0):.1f} m3 of recess volume, "
          f"{sum(float((b[0] < 0).sum()) * b[2] ** 3 for b in CARVE if b[3] == 1):.1f} m3 of added solid"
          + (f" ({str(z['info'])})" if "info" in z.files else ""), flush=True)
    T.fill_voids = fill_voids_then_carve
    sys.argv = [sys.argv[0]] + argv
    T.main()


if __name__ == "__main__":
    main()
