"""Line-of-sight test on an SDF grid: depth maps of every camera (sphere tracing) and, per grid cell, how many
cameras see it (cell in front of the first surface along the camera's ray)."""
import math
import numpy as np
import torch
import torch.nn.functional as Fn

DEV = "cuda"
DM = 256          # depth map size (DM x DM over the whole photo; pixels need not be square)


@torch.no_grad()
def sdf_grid(model, lo, hi, step, center, scale, chunk=500_000):
    """SDF (metres) on a regular grid from lo (inclusive) in `step` steps. Returns G (nx, ny, nz), origin."""
    xs = torch.arange(lo[0], hi[0] + 1e-6, step, device=DEV)
    ys = torch.arange(lo[1], hi[1] + 1e-6, step, device=DEV)
    zs = torch.arange(lo[2], hi[2] + 1e-6, step, device=DEV)
    P = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    c = center.to(DEV)
    G = torch.cat([model.sdf((q - c) / scale) for q in P.split(chunk)]) * scale
    return G.view(len(xs), len(ys), len(zs)), torch.tensor([float(lo[0]), float(lo[1]), float(lo[2])], device=DEV)


def sample(G, org, step, P):
    n = torch.tensor(G.shape, device=DEV, dtype=torch.float32)
    g = ((P - org) / step / (n - 1) * 2 - 1)[:, [2, 1, 0]]
    return Fn.grid_sample(G[None, None], g.view(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border",
                          align_corners=True).view(-1)


@torch.no_grad()
def depth_maps(G, org, step, cams, batch=48, max_iter=500):
    """cams: dict of tensors R (n,3,3 world->camera), C (n,3), fx, fy, cx, cy, W, H. Distance along each ray to the
    first surface (inf: no hit), DM x DM rays per camera."""
    n = len(cams["C"])
    lo = org; hi = org + (torch.tensor(G.shape, device=DEV, dtype=torch.float32) - 1) * step
    out = torch.full((n, DM, DM), float("inf"), device=DEV)
    a = (torch.arange(DM, device=DEV, dtype=torch.float32) + 0.5) / DM
    for c0 in range(0, n, batch):
        cid = torch.arange(c0, min(n, c0 + batch), device=DEV)
        u = a[None, None, :] * cams["W"][cid, None, None]; v = a[None, :, None] * cams["H"][cid, None, None]
        u, v = u.expand(-1, DM, DM), v.expand(-1, DM, DM)
        dc = torch.stack([(u - cams["cx"][cid, None, None]) / cams["fx"][cid, None, None],
                          (v - cams["cy"][cid, None, None]) / cams["fy"][cid, None, None], torch.ones_like(u)], -1)
        d = torch.einsum("cji,cyxj->cyxi", cams["R"][cid], dc).reshape(-1, 3)     # R^T dc
        d = d / d.norm(dim=-1, keepdim=True)
        o = cams["C"][cid].repeat_interleave(DM * DM, 0)
        ds = torch.where(d >= 0, d.clamp(min=1e-9), d.clamp(max=-1e-9))
        t0, t1 = (lo - o) / ds, (hi - o) / ds
        near = torch.minimum(t0, t1).amax(-1).clamp(min=0.05); far = torch.maximum(t0, t1).amin(-1)
        t = near.clone(); depth = torch.full_like(t, float("inf"))
        alive = torch.nonzero(far > near).squeeze(1)
        for _ in range(max_iter):
            if len(alive) == 0:
                break
            s = sample(G, org, step, o[alive] + d[alive] * t[alive, None])
            hit = s < 0
            depth[alive[hit]] = t[alive[hit]] + s[hit]                 # back off by the overshoot
            t[alive] += (0.9 * s).clamp(min=0.5 * step)
            alive = alive[~hit & (t[alive] < far[alive])]
        if len(alive):
            depth[alive] = t[alive]                                    # still marching (grazing): call it a hit
        out[cid] = depth.view(len(cid), DM, DM)
    return out


@torch.no_grad()
def tie_occlusion(depth, cams, ties, obs_t, obs_c, radius=0.25):
    """Lower each camera's depth map where it observed a tie point: the tie is on an opaque surface, so nothing
    behind it along that line of sight is seen by that camera. Each observation is splatted as a disc of `radius` m."""
    n = len(cams["C"])
    X = ties[obs_t]; c = obs_c
    rel = X - cams["C"][c]
    Xc = torch.einsum("nij,nj->ni", cams["R"][c], rel)
    z = Xc[:, 2]
    ok = z > 0.5
    X, rel, Xc, z, c = X[ok], rel[ok], Xc[ok], z[ok], c[ok]
    u = (cams["fx"][c] * Xc[:, 0] / z + cams["cx"][c]) / cams["W"][c] * DM
    v = (cams["fy"][c] * Xc[:, 1] / z + cams["cy"][c]) / cams["H"][c] * DM
    ru = (cams["fx"][c] * radius / z / cams["W"][c] * DM).clamp(0.5, 12)
    rv = (cams["fy"][c] * radius / z / cams["H"][c] * DM).clamp(0.5, 12)
    t = rel.norm(dim=-1)
    flat = depth.reshape(-1).clone()
    for du in range(-12, 13):
        for dv in range(-12, 13):
            inside = (du / ru) ** 2 + (dv / rv) ** 2 <= 1.0
            iu = (u + du).floor().long(); iv = (v + dv).floor().long()
            k = inside & (iu >= 0) & (iu < DM) & (iv >= 0) & (iv < DM)
            if k.any():
                flat.scatter_reduce_(0, (c[k] * DM + iv[k]) * DM + iu[k], t[k], reduce="amin")
    return flat.view(n, DM, DM)


@torch.no_grad()
def seen_counts(depth, cams, P, margin, chunk=1_000_000, batch=32):
    """Number of cameras for which point P (metres) lies in front of the first surface by more than `margin`."""
    dmin = -Fn.max_pool2d(-depth[:, None], 3, 1, 1)[:, 0]              # nearest surface in a 3 x 3 pixel neighbourhood
    cnt = torch.zeros(len(P), dtype=torch.int32, device=DEV)
    n = len(cams["C"])
    for k in range(0, len(P), chunk):
        p = P[k:k + chunk]
        for c0 in range(0, n, batch):
            cid = torch.arange(c0, min(n, c0 + batch), device=DEV)
            rel = p[None] - cams["C"][cid, None]
            X = torch.einsum("cij,cnj->cni", cams["R"][cid], rel)
            z = X[..., 2]
            zs = torch.where(z > 0.1, z, torch.ones_like(z))
            iu = torch.floor((cams["fx"][cid, None] * X[..., 0] / zs + cams["cx"][cid, None]) / cams["W"][cid, None] * DM).long()
            iv = torch.floor((cams["fy"][cid, None] * X[..., 1] / zs + cams["cy"][cid, None]) / cams["H"][cid, None] * DM).long()
            ok = (z > 0.1) & (iu >= 0) & (iu < DM) & (iv >= 0) & (iv < DM)
            dd = dmin[cid[:, None], iv.clamp(0, DM - 1), iu.clamp(0, DM - 1)]
            cnt[k:k + chunk] += (ok & (rel.norm(dim=-1) < dd - margin)).sum(0).int()
    return cnt


def grow(mask, within, cells):
    """Geodesic dilation of `mask` by `cells` steps (6-neighbourhood), staying inside `within`."""
    for _ in range(cells):
        g = mask.clone()
        g[1:] |= mask[:-1]; g[:-1] |= mask[1:]; g[:, 1:] |= mask[:, :-1]; g[:, :-1] |= mask[:, 1:]
        g[:, :, 1:] |= mask[:, :, :-1]; g[:, :, :-1] |= mask[:, :, 1:]
        mask = g & within
    return mask


@torch.no_grad()
def unseen_air(G, org, step, cams, k=1, margin=None, near=3.0, grow_m=0.5):
    """Empty cells that fewer than k cameras see, after growing the seen air by grow_m metres into empty space (keeps
    the air layer right in front of surfaces, which the depth test cannot resolve). Cells further than `near` metres
    from any surface count as seen. Returns a bool grid and the per-cell counts for the tested cells."""
    margin = 1.5 * step if margin is None else margin
    empty = G >= 0
    test = empty & (G < near)
    idx = torch.nonzero(test)
    P = org + idx.float() * step
    dm = depth_maps(G, org, step, cams)
    cnt = seen_counts(dm, cams, P, margin)
    seen = empty & ~test
    seen[idx[:, 0], idx[:, 1], idx[:, 2]] = cnt >= k
    seen = grow(seen, empty, int(round(grow_m / step)))
    C = torch.full(G.shape, -1, dtype=torch.int32, device=DEV)
    C[idx[:, 0], idx[:, 1], idx[:, 2]] = cnt
    return empty & ~seen, C, dm


def cams_from_data(data, ids=None):
    ids = torch.arange(len(data.meta), device=DEV) if ids is None else ids
    return dict(R=data.Rw[ids], C=data.C[ids], fx=data.fx[ids], fy=data.fy[ids], cx=data.cx[ids], cy=data.cy[ids],
                W=data.W[ids].float(), H=data.H[ids].float())


def cams_from_list(cams):
    t = lambda k: torch.tensor(np.array([c[k] for c in cams]), dtype=torch.float32, device=DEV)
    return dict(R=t("R"), C=torch.tensor(np.array([-c["R"].T @ c["t"] for c in cams]), dtype=torch.float32, device=DEV),
                fx=t("fx"), fy=t("fy"), cx=t("cx"), cy=t("cy"), W=t("w"), H=t("h"))
