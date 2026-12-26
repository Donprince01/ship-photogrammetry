"""Ship SDF: our own surface reconstruction from the BA cameras, the photos and the SAM ship masks (PyTorch, GPU).

    python tools_shipsdf.py train <ba-dir> <out-dir> [--iters 20000] [--holdout 20] [--points] [--zmin 4.6] ...
    python tools_shipsdf.py mesh  <ba-dir> <out-dir> [--step 0.1]

A neural signed distance field rendered with NeuS volume rendering, fitted to every photo at once:
  * colour loss inside the ship masks, with a per-photo appearance code (light, exposure, white balance);
  * mask loss: the rendered outline must match the SAM mask (photos taken from outside the ship only);
  * carving: points that at least 20 % (and 3) of the trusted photos seeing them put outside the mask must be outside
    the ship, checked for random points and for every point that carries weight on the rendered rays; --trust drops
    photos whose mask disagrees with the hull (wrong pose / wrong object) and takes the outline vote from photos where
    the ship is partly hidden (cranes, piers, shore);
  * mirror symmetry about the centreline (BA frame Y = 0): the fine geometry is a function of (x, |y|, z);
    a coarse (~0.4 m) non-symmetric correction, kept small by a penalty, lets real asymmetric parts appear;
  * BA tie points pulled onto the surface with a robust (Cauchy) loss, weighted by how well each is triangulated
    (optionally the control points too, --points); the line of sight from each photo to each tie point it sees must be
    empty (free space), except for photos taken from inside the model and lines to ties deep inside it (wrong matches);
  * eikonal term, normal smoothness (5 cm) and coarse-to-fine hash levels keep the surface smooth;
  * below the lowest open deck (--solid-below) the hull is solid: a point with hull wall further out to its side is inside;
  * --flat ids: a flat clear deck (helideck) lies on the plane of its control points, with free space above it;
  * --bend: the mirror plane may bend sideways (quadratic along the ship) where the camera solution is bent; control points
    and flat decks move with it, and the mesh is also written straight (bend taken out) for Rhino;
  * --ema-start: the saved model is the average of the weights over the last part of the run;
  * --tie-floor/--tie-gain/--tie-fade: tie weights from their measured precision, fading in the second half;
  * --pose: a small learned rotation per photo (bounded by --pose-max) absorbs camera pose errors;
  * --w-fair: fairness batten along the ship, robust third difference of the SDF over 3 m (flattens swells, keeps edges);
  * newly switched-on parts (asymmetric correction, camera corrections) get their learning rate ramped in (--ramp).
The volume is cut at the waterline (--zmin): nothing below it is visible in the photos.
Out-dir gets model.pt, train.log, and from "mesh": sdf_mesh.obj (BA frame, metres, Z up) + sdf_mesh_colors.npy;
loose pieces smaller than 2 % of the ship (floaters) are dropped unless --keep-loose, and enclosed empty space is
filled (no inner walls).
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools_sil_eval import read_cameras

DEV = "cuda"
CENTER = torch.tensor([52.0, 0.0, 22.0])
SCALE = 56.0
OFF8 = torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])


# ----------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, ba, max_side, holdout, box_lo, box_hi, cache=None, trust=None):
        t0 = time.time()
        if cache is not None and Path(cache).is_file():
            self.load(torch.load(cache, weights_only=False), holdout, trust)
            print(f"photos from cache {cache} ({time.time() - t0:.0f} s)", flush=True)
            return
        ba = Path(ba)
        cams = read_cameras(ba)
        lo, hi = np.array(box_lo), np.array(box_hi)
        pix, msk, iin, iband = [], [], [], []
        meta = []
        off = 0
        kern = np.ones((31, 31), np.uint8)
        for c in cams:
            im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
            m = cv2.imread(str(ba / "fusion-masks-orig" / (c["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
            if im is None or m is None:
                continue
            if im.shape[:2] != (c["h"], c["w"]):
                raise ValueError(f"{c['name']}: image {im.shape[:2]} vs camera {(c['h'], c['w'])}")
            s = min(1.0, max_side / max(c["w"], c["h"]))
            W, H = max(1, round(c["w"] * s)), max(1, round(c["h"] * s))
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            C = -c["R"].T @ c["t"]
            onboard = bool(np.all(C > lo - 8) and np.all(C < hi + 8))
            inside = np.flatnonzero(m.ravel() >= 200)
            band = np.flatnonzero(((cv2.dilate((m >= 128).astype(np.uint8), kern) > 0) & (m < 128)).ravel())
            if len(inside) < 50:
                continue
            pix.append(torch.from_numpy(np.ascontiguousarray(im).reshape(-1, 3)))
            msk.append(torch.from_numpy(m.ravel().copy()))
            iin.append(torch.from_numpy(inside.astype(np.int32)))
            iband.append(torch.from_numpy(band.astype(np.int32)))
            meta.append(dict(name=c["name"], R=c["R"], C=C, fx=c["fx"] * s, fy=c["fy"] * s, cx=c["cx"] * s, cy=c["cy"] * s,
                             W=W, H=H, off=off, maskcam=not onboard))
            off += W * H
        for m in meta:
            m["hold"] = False
        state = dict(meta=meta, pix=torch.cat(pix), mask=torch.cat(msk), iin=iin, iband=iband)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, cache)
        self.load(state, holdout, trust)
        print(f"photos loaded ({time.time() - t0:.0f} s)", flush=True)

    def load(self, state, holdout, trust=None, mask_max=0.1, drop_min=0.6):
        """trust: {photo name: share of hull points that the photo's mask wrongly puts outside} (tools_photo_trust).
        Above mask_max the photo's outline is not used (ship partly hidden by cranes, piers, shore); above drop_min the
        photo is not used at all (wrong camera pose or the mask is of another object)."""
        meta, iin, iband = state["meta"], state["iin"], state["iband"]
        names = sorted(m["name"] for m in meta)
        hold = {names[i] for i in range(0, len(names), holdout)} if holdout else set()
        trust = trust or {}
        for m in meta:
            m["hold"] = m["name"] in hold
            m["rate"] = trust.get(m["name"], 0.0)
            m["maskcam_ok"] = m["maskcam"] and m["rate"] <= mask_max
            m["drop"] = m["rate"] > drop_min
        self.meta = meta
        n = len(meta)
        t = lambda key, dt=torch.float32: torch.tensor([m[key] for m in meta], dtype=dt, device=DEV)
        self.fx, self.fy, self.cx, self.cy = t("fx"), t("fy"), t("cx"), t("cy")
        self.W, self.H, self.off = t("W", torch.long), t("H", torch.long), t("off", torch.long)
        self.maskcam = t("maskcam_ok", torch.bool)
        self.hold = t("hold", torch.bool)
        self.drop = t("drop", torch.bool)
        self.Rt = torch.tensor(np.array([m["R"].T for m in meta]), dtype=torch.float32, device=DEV)   # camera -> world
        self.Rw = torch.tensor(np.array([m["R"] for m in meta]), dtype=torch.float32, device=DEV)     # world -> camera
        self.C = torch.tensor(np.array([m["C"] for m in meta]), dtype=torch.float32, device=DEV)
        self.pix = state["pix"].to(DEV)
        self.mask = state["mask"].to(DEV)
        self.cnt_in = torch.tensor([len(a) for a in iin], device=DEV)
        self.cnt_band = torch.tensor([len(a) for a in iband], device=DEV)
        self.off_in = torch.cumsum(torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), self.cnt_in[:-1]]), 0)
        self.off_band = torch.cumsum(torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), self.cnt_band[:-1]]), 0)
        self.in_flat = torch.cat(iin + [torch.zeros(1, dtype=torch.int32)]).to(DEV)          # int32: half the memory
        self.band_flat = torch.cat(iband + [torch.zeros(1, dtype=torch.int32)]).to(DEV)
        self.train_ids = torch.nonzero(~self.hold & ~self.drop).squeeze(1)
        self.carve_ids = torch.nonzero(~self.hold & ~self.drop & self.maskcam).squeeze(1)
        print(f"{n} photos ({int(self.hold.sum())} held out, {int(self.drop.sum())} dropped, "
              f"{int((self.maskcam & ~self.drop).sum())} with mask loss), {self.pix.shape[0] / 1e6:.0f} M pixels on the GPU", flush=True)

    def sample(self, n_img, n_per):
        """Rays of n_img random training photos: half inside the ship mask, a quarter in a 15 px band around it,
        a quarter anywhere in the photo (photos taken from outside the ship; on-board photos: all inside)."""
        ids = self.train_ids[torch.randint(len(self.train_ids), (n_img,), device=DEV)].repeat_interleave(n_per)
        slot = torch.arange(n_img * n_per, device=DEV) % n_per
        mc = self.maskcam[ids]
        band = (slot >= n_per // 2) & (slot < 3 * n_per // 4) & mc & (self.cnt_band[ids] > 0)
        anywhere = (slot >= 3 * n_per // 4) & mc
        r = torch.rand(len(ids), device=DEV)
        k_in = torch.minimum((r * self.cnt_in[ids]).long(), self.cnt_in[ids] - 1)
        k_band = torch.minimum((r * self.cnt_band[ids]).long(), (self.cnt_band[ids] - 1).clamp(min=0))
        W = self.W[ids]
        k_any = torch.minimum((r * W * self.H[ids]).long(), W * self.H[ids] - 1)
        flat = torch.where(band, self.band_flat[self.off_band[ids] + k_band].long(), self.in_flat[self.off_in[ids] + k_in].long())
        flat = torch.where(anywhere, k_any, flat)
        row, col = flat // W, flat % W
        rgb = self.pix[self.off[ids] + flat].float() / 255
        m = self.mask[self.off[ids] + flat].float() / 255
        o, d = self.rays(ids, col.float() + 0.5, row.float() + 0.5)
        return o, d, rgb, m, ids

    def rays(self, ids, u, v):
        dc = torch.stack([(u - self.cx[ids]) / self.fx[ids], (v - self.cy[ids]) / self.fy[ids], torch.ones_like(u)], -1)
        d = torch.einsum("nij,nj->ni", self.Rt[ids], dc)
        d = d / d.norm(dim=-1, keepdim=True)
        o = (self.C[ids] - CENTER.to(DEV)) / SCALE
        return o, d

    def carve_votes(self, P, chunk=64):
        """For BA-frame points P: number of mask photos that see each point, and how many put it outside the mask."""
        cids = self.carve_ids
        nvis = torch.zeros(len(P), device=DEV); nout = torch.zeros(len(P), device=DEV)
        for c0 in range(0, len(cids), chunk):
            cid = cids[c0:c0 + chunk]
            X = torch.einsum("cij,nj->cni", self.Rw[cid], P) - torch.einsum("cij,cj->ci", self.Rw[cid], self.C[cid])[:, None]
            z = X[..., 2]
            zs = torch.where(z > 0.1, z, torch.ones_like(z))
            u = self.fx[cid, None] * X[..., 0] / zs + self.cx[cid, None]
            v = self.fy[cid, None] * X[..., 1] / zs + self.cy[cid, None]
            iu, iv = torch.floor(u).long(), torch.floor(v).long()
            W, H = self.W[cid, None], self.H[cid, None]
            vis = (z > 0.1) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            val = self.mask[self.off[cid, None] + torch.where(vis, iv.clamp(min=0) * W + iu.clamp(min=0), torch.zeros_like(iu))]
            nvis += vis.sum(0); nout += (vis & (val < 64)).sum(0)
        return nvis, nout


# ----------------------------------------------------------------------------------------------- model
class HashGrid(nn.Module):
    """Multi-resolution hash encoding (Instant-NGP), all levels in one table and one gather."""

    def __init__(self, L=16, F=2, log2T=19, base=16, finest=2048):
        super().__init__()
        b = math.exp(math.log(finest / base) / max(L - 1, 1))
        self.res = [int(math.floor(base * b ** l)) for l in range(L)]
        self.L, self.F, self.T = L, F, 2 ** log2T
        self.emb = nn.Parameter(torch.empty(L * self.T, F).uniform_(-1e-4, 1e-4))
        self.register_buffer("off", OFF8.clone())
        self.register_buffer("r", torch.tensor(self.res, dtype=torch.float32))
        self.register_buffer("rp1", torch.tensor([r + 1 for r in self.res]))
        self.register_buffer("dense", torch.tensor([(r + 1) ** 3 <= self.T for r in self.res]))
        self.register_buffer("lvl_off", torch.arange(L) * self.T)
        self.n_active = L

    def forward(self, x):            # x in [0, 1)^3
        x = x.clamp(0, 1 - 1e-6)
        xs = x[:, None, :] * self.r[None, :, None]                       # N, L, 3
        x0 = torch.floor(xs)
        w = xs - x0
        c = x0.long()[:, :, None, :] + self.off[None, None]              # N, L, 8, 3
        rp1 = self.rp1[None, :, None]
        dense_idx = c[..., 0] + c[..., 1] * rp1 + c[..., 2] * rp1 * rp1
        hash_idx = (c[..., 0] ^ (c[..., 1] * 2654435761) ^ (c[..., 2] * 805459861)) & (self.T - 1)
        idx = torch.where(self.dense[None, :, None], dense_idx, hash_idx) + self.lvl_off[None, :, None]
        f = self.emb.index_select(0, idx.reshape(-1)).view(x.shape[0], self.L, 8, self.F)
        ww = torch.where(self.off[None, None].bool(), w[:, :, None, :], 1 - w[:, :, None, :])
        wt = ww[..., 0] * ww[..., 1] * ww[..., 2]                        # explicit product: .prod() backward is very slow
        out = (f * wt[..., None]).sum(2)                                 # N, L, F
        if self.n_active < self.L:
            out = out * (torch.arange(self.L, device=x.device) < self.n_active)[None, :, None]
        return out.reshape(x.shape[0], -1)


def mlp(n_in, n_out, hidden=64, act=None):
    act = act or (lambda: nn.Softplus(beta=100))
    m = nn.Sequential(nn.Linear(n_in, hidden), act(), nn.Linear(hidden, hidden), act(), nn.Linear(hidden, n_out))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


class ShipSDF(nn.Module):
    def __init__(self, n_img, box_lo, box_hi, feat=15, app=8):
        super().__init__()
        self.grid = HashGrid(16, 2, 19, 16, 2048)          # symmetric fine geometry, ~5 cm finest
        self.agrid = HashGrid(8, 2, 17, 8, 256)            # non-symmetric coarse correction, ~0.4 m finest
        self.cgrid = HashGrid(12, 2, 18, 16, 1024)         # colour (port and starboard differ: letters)
        self.g = mlp(self.grid.L * 2 + 3, 1 + feat)
        self.h = mlp(self.agrid.L * 2 + 3, 1)
        self.c = mlp(self.cgrid.L * 2 + feat + 3 + 3 + app, 3, act=nn.ReLU)
        self.app = nn.Embedding(n_img, app); nn.init.zeros_(self.app.weight)
        self.variance = nn.Parameter(torch.tensor(0.3))
        self.bend = nn.Parameter(torch.zeros(3))          # mirror plane y = b0 + b1 x + b2 x^2 (normalized); 0 = the plane y = 0
        self.cam_rot = nn.Parameter(torch.zeros(n_img, 3)) # per-photo small rotation (tanh-bounded, see --pose)
        self.asym_on = True
        lo = (torch.tensor(box_lo) - CENTER) / SCALE; hi = (torch.tensor(box_hi) - CENTER) / SCALE
        self.register_buffer("lo", lo); self.register_buffer("hi", hi)
        # starting shape: a box a little inside the volume, open at the bottom (waterline cut)
        sl = (torch.tensor([1.0, -10.5, box_lo[2] - 5]) - CENTER) / SCALE
        sh = (torch.tensor([103.0, 10.5, 36.0]) - CENTER) / SCALE
        self.register_buffer("sc", (sl + sh) / 2); self.register_buffer("sh", (sh - sl) / 2)

    def box_sdf(self, p):
        q = (p - self.sc).abs() - self.sh
        return q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)

    def geometry(self, p):
        """sdf, feature, asymmetric part for normalized points p (N x 3)."""
        yc = self.bend[0] + self.bend[1] * p[:, 0] + self.bend[2] * p[:, 0] * p[:, 0]
        ps = torch.stack([p[:, 0], (p[:, 1] - yc).abs(), p[:, 2]], -1)
        out = self.g(torch.cat([self.grid((ps + 1) / 2), ps], -1))
        if self.asym_on:
            h = self.h(torch.cat([self.agrid((p + 1) / 2), p], -1))[:, 0]
        else:
            h = torch.zeros_like(out[:, 0])
        return self.box_sdf(p) + out[:, 0] + h, out[:, 1:], h

    def sdf(self, p):
        return self.geometry(p)[0]

    def sdf_grad(self, p):
        with torch.enable_grad():
            p = p.detach().requires_grad_(True)
            s, feat, h = self.geometry(p)
            g = torch.autograd.grad(s, p, torch.ones_like(s), create_graph=True)[0]
        return s, feat, h, g

    def color(self, p, n, d, feat, ids):
        x = torch.cat([self.cgrid((p + 1) / 2), feat, n, d, self.app(ids)], -1)
        return torch.sigmoid(self.c(x))

    def inv_s(self):
        return torch.exp(self.variance * 10).clamp(1e-6, 1e6)


# ----------------------------------------------------------------------------------------------- rendering
def ray_box(o, d, lo, hi):
    ds = torch.where(d >= 0, d.clamp(min=1e-9), d.clamp(max=-1e-9))
    t0, t1 = (lo - o) / ds, (hi - o) / ds
    near = torch.minimum(t0, t1).amax(-1).clamp(min=1e-3)
    far = torch.maximum(t0, t1).amin(-1)
    return near, far, far > near + 1e-4


def sample_pdf(bins, weights, n):
    w = weights + 1e-5
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), torch.cumsum(pdf, -1)], -1)
    u = torch.linspace(0.5 / n, 1 - 0.5 / n, n, device=bins.device).expand(cdf.shape[0], n).contiguous()
    i = torch.searchsorted(cdf, u, right=True)
    lo_i, hi_i = (i - 1).clamp(min=0), i.clamp(max=cdf.shape[1] - 1)
    c0, c1 = torch.gather(cdf, 1, lo_i), torch.gather(cdf, 1, hi_i)
    b0, b1 = torch.gather(bins, 1, lo_i), torch.gather(bins, 1, hi_i)
    den = torch.where(c1 - c0 < 1e-5, torch.ones_like(c0), c1 - c0)
    return b0 + (u - c0) / den * (b1 - b0)


def up_sample(z, sdf, n, inv_s):
    prev_s, next_s = sdf[:, :-1], sdf[:, 1:]
    prev_z, next_z = z[:, :-1], z[:, 1:]
    mid = (prev_s + next_s) * 0.5
    cos = (next_s - prev_s) / (next_z - prev_z + 1e-5)
    cos = torch.minimum(torch.cat([torch.zeros_like(cos[:, :1]), cos[:, :-1]], -1), cos).clamp(-1e3, 0)
    dist = next_z - prev_z
    pc = torch.sigmoid((mid - cos * dist * 0.5) * inv_s)
    nc = torch.sigmoid((mid + cos * dist * 0.5) * inv_s)
    alpha = (pc - nc + 1e-5) / (pc + 1e-5)
    wts = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-7], -1), -1)[:, :-1]
    return sample_pdf(z, wts, n).detach()


def render(model, o, d, ids, n_coarse=48, n_up=16, steps=3, cos_anneal=1.0, perturb=True, color=True):
    near, far, hit = ray_box(o, d, model.lo, model.hi)
    o, d, ids, near, far = o[hit], d[hit], ids[hit], near[hit], far[hit]
    B = o.shape[0]
    t = torch.linspace(0, 1, n_coarse, device=o.device)[None].expand(B, n_coarse)
    if perturb:
        t = (t + (torch.rand_like(t) - 0.5) / (n_coarse - 1)).clamp(0, 1).sort(-1).values
    z = near[:, None] + (far - near)[:, None] * t
    with torch.no_grad():
        sdf = model.sdf((o[:, None] + d[:, None] * z[..., None]).reshape(-1, 3)).view(B, -1)
        for i in range(steps):
            nz = up_sample(z, sdf, n_up, 64 * 2 ** i)
            ns = model.sdf((o[:, None] + d[:, None] * nz[..., None]).reshape(-1, 3)).view(B, -1)
            z, order = torch.cat([z, nz], -1).sort(-1)
            sdf = torch.gather(torch.cat([sdf, ns], -1), 1, order)
    dists = z[:, 1:] - z[:, :-1]
    dists = torch.cat([dists, dists[:, -1:]], -1)
    mid = z + dists * 0.5
    pts = (o[:, None] + d[:, None] * mid[..., None]).reshape(-1, 3)
    s, feat, h, g = model.sdf_grad(pts)
    dirs = d[:, None].expand(B, mid.shape[1], 3).reshape(-1, 3)
    true_cos = (dirs * g).sum(-1)
    iter_cos = -(Fn.relu(-true_cos * 0.5 + 0.5) * (1 - cos_anneal) + Fn.relu(-true_cos) * cos_anneal)
    dz = dists.reshape(-1)
    inv_s = model.inv_s()
    pc = torch.sigmoid((s - iter_cos * dz * 0.5) * inv_s)
    nc = torch.sigmoid((s + iter_cos * dz * 0.5) * inv_s)
    alpha = ((pc - nc + 1e-5) / (pc + 1e-5)).view(B, -1).clamp(0, 1)
    w = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-7], -1), -1)[:, :-1]
    out = dict(hit=hit, opacity=w.sum(-1), grad=g, h=h, weights=w, depth=(w * mid).sum(-1), sdf=s, pts=pts.detach())
    if color:
        nrm = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        rgb = model.color(pts, nrm, dirs, feat, ids[:, None].expand(B, mid.shape[1]).reshape(-1)).view(B, -1, 3)
        out["rgb"] = (w[..., None] * rgb).sum(1)
    return out


# ----------------------------------------------------------------------------------------------- training
def sdf_normal(model, p):
    """SDF value and unit normal (no graph kept) for normalized points p."""
    with torch.enable_grad():
        p = p.detach().requires_grad_(True)
        s = model.sdf(p)
        g = torch.autograd.grad(s.sum(), p)[0]
    return s.detach(), g / (g.norm(dim=-1, keepdim=True) + 1e-6)


def load_ties(ba, names, box_lo, box_hi, max_err=2.0, min_track=3, px_sigma=0.8):
    """BA tie points inside the box: positions, depth uncertainty (m, from distance, focal length and the widest
    triangulation angle of the track) and observations (tie index, photo index in names)."""
    inp = Path(ba) / "realityscan/input"
    lines = [l for l in open(inp / "images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
    id2name = {}
    for line in lines[0::2]:
        p = line.split(maxsplit=9)
        if len(p) >= 10:
            id2name[int(p[0])] = p[9].strip()
    cams = {c["name"]: c for c in read_cameras(ba)}
    centre = {n: -c["R"].T @ c["t"] for n, c in cams.items()}
    idx = {n: i for i, n in enumerate(names)}
    lo, hi = np.array(box_lo) + 0.3, np.array(box_hi) - 0.3
    P, sig, op, oc = [], [], [], []
    for line in open(inp / "points3D.txt", encoding="utf-8"):
        if line.startswith("#"):
            continue
        p = line.split()
        if float(p[7]) > max_err or (len(p) - 8) // 2 < min_track:
            continue
        X = np.array([float(v) for v in p[1:4]])
        if not (np.all(X > lo) and np.all(X < hi)):
            continue
        obs = [n for n in (id2name.get(int(v)) for v in p[8::2]) if n in cams]
        if len(obs) < 2:
            continue
        C = np.array([centre[n] for n in obs])
        v = X - C
        d = np.linalg.norm(v, axis=1)
        v = v / d[:, None]
        ang = math.acos(float(np.clip(v @ v.T, -1, 1).min()))
        lateral = float(np.median(d * px_sigma / np.array([cams[n]["fx"] for n in obs])))
        k = len(P)
        P.append(X); sig.append(lateral / max(math.sin(ang), 0.02))
        for n in obs:
            if n in idx:
                op.append(k); oc.append(idx[n])
    return np.array(P), np.array(sig), np.array(op), np.array(oc)


def bend_y(model, x):
    """Sideways offset (m) of the mirror plane at BA x (m); differentiable."""
    xn = (x - float(CENTER[0])) / SCALE
    return (model.bend[0] + model.bend[1] * xn + model.bend[2] * xn * xn) * SCALE


@torch.no_grad()
def enclosed_points(model, blo, bhi, below, step=0.25):
    """Grid points of the lower hull (z < below) with ship further out at the same x and z (both sides). They must be
    inside: photos only see the outside, so without this the model stays a hollow shell."""
    xs = torch.arange(float(blo[0]) + step / 2, float(bhi[0]), step, device=DEV)
    ys = torch.arange(step / 2, float(bhi[1]), step, device=DEV)
    zs = torch.arange(float(blo[2]) + step / 2, below, step, device=DEV)
    G = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1)
    s = torch.cat([model.sdf((q - CENTER.to(DEV)) / SCALE) for q in G.reshape(-1, 3).split(200_000)]).reshape(G.shape[:3])
    inside = (s < 0).int()
    further = torch.flip(torch.cummax(torch.flip(inside, [1]), 1).values, [1]).bool()      # inside here or further out
    further = torch.cat([further[:, 1:], torch.zeros_like(further[:, :1])], 1)               # strictly further out
    P = G[further]
    Pm = P.clone(); Pm[:, 1] = 2 * bend_y(model, P[:, 0]) - P[:, 1]                         # mirror image (bent plane)
    return torch.cat([P, Pm])


def bend_cm(model):
    """Mirror plane offset in cm at x = 5, 50 and 95 m."""
    x = (torch.tensor([5.0, 50.0, 95.0]) - CENTER[0]) / SCALE
    b = model.bend.detach().cpu()
    return "/".join(f"{v:+.1f}" for v in ((b[0] + b[1] * x + b[2] * x * x) * SCALE * 100).tolist())


def flat_patch(points, ids, shrink=0.5):
    """A flat, clear deck given by control points: plane z = a + b x (no roll, the model is mirror-symmetric) and the
    convex outline of the points and their mirror images, shrunk by `shrink` metres. Returns (a, b, outline ccw)."""
    H = np.array([points[f"point {i}"] for i in ids if f"point {i}" in points])
    A = np.c_[np.ones(len(H)), H[:, 0]]
    a, b = np.linalg.lstsq(A, H[:, 2], rcond=None)[0]
    q = np.r_[H[:, :2], H[:, :2] * [1, -1]]
    q = q[np.lexsort((q[:, 1], q[:, 0]))]
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    outline = np.array(half(q)[:-1] + half(q[::-1])[:-1])
    res = H[:, 2] - (a + b * H[:, 0])
    print(f"flat deck from {len(H)} control points: z = {a:.3f} + {b:.5f} x, residual RMS {np.sqrt((res ** 2).mean()) * 100:.1f} cm", flush=True)
    return a, b, outline, shrink


def sample_flat(patch, n):
    a, b, outline, shrink = patch
    lo, hi = outline.min(0), outline.max(0)
    xy = torch.rand(n * 3, 2, device=DEV) * torch.tensor(hi - lo, dtype=torch.float32, device=DEV) + torch.tensor(lo, dtype=torch.float32, device=DEV)
    ok = torch.ones(len(xy), dtype=torch.bool, device=DEV)
    for k in range(len(outline)):
        p0, p1 = outline[k], outline[(k + 1) % len(outline)]
        e = p1 - p0
        nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)                    # inward for a ccw outline
        ok &= ((xy[:, 0] - float(p0[0])) * float(nrm[0]) + (xy[:, 1] - float(p0[1])) * float(nrm[1])) > shrink
    xy = xy[ok][:n]
    P = torch.stack([xy[:, 0], xy[:, 1], a + b * xy[:, 0]], -1)
    nz = torch.tensor([-b, 0.0, 1.0], dtype=torch.float32, device=DEV)
    return P, nz / nz.norm()


def read_ba_points(ba):
    import csv
    return {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(Path(ba) / "ba-points.csv", encoding="utf-8"))
            if all(r[k] not in ("", "nan") for k in "xyz")}


def train(o):
    torch.manual_seed(0)
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    box_lo, box_hi = [0.0, -13.0, o.zmin], [104.0, 13.0, 40.0]
    trust = None
    if o.trust:
        trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(o.trust, encoding="utf-8") if "\t" in l}
    data = Data(o.ba, o.max_side, o.holdout, box_lo, box_hi, cache=out.parent / f"cache_{int(o.max_side)}_z{o.zmin:g}.pt", trust=trust)
    model = ShipSDF(len(data.meta), box_lo, box_hi).to(DEV)
    tP, tsig, op, oc = load_ties(o.ba, [m["name"] for m in data.meta], box_lo, box_hi)
    ties = torch.tensor(tP, dtype=torch.float32, device=DEV)
    tie_sig = torch.tensor(tsig, dtype=torch.float32, device=DEV)
    tie_eff = o.tie_floor + o.tie_gain * tie_sig          # real scatter of BA12 ties: about 0.14 m + 0.9 x the estimate
    tie_w = (0.1 / tie_eff).pow(2).clamp(max=1.0)         # full weight for ties known to 10 cm or better
    keep = ~data.hold[torch.tensor(oc, device=DEV)] & ~data.drop[torch.tensor(oc, device=DEV)]   # training photos only
    obs_p = torch.tensor(op, device=DEV)[keep]; obs_c = torch.tensor(oc, device=DEV)[keep]
    cps = torch.tensor(np.array(list(read_ba_points(o.ba).values())), dtype=torch.float32, device=DEV) if o.points else None
    print(f"{len(ties)} tie points (depth sigma median {tie_sig.median() * 100:.0f} cm, {int((tie_sig <= 0.1).sum())} within 10 cm), "
          f"{len(obs_p)} free-space rays" + (f", {len(cps)} control points" if cps is not None else ""), flush=True)
    blo, bhi = torch.tensor(box_lo, device=DEV), torch.tensor(box_hi, device=DEV)
    patches = [flat_patch(read_ba_points(o.ba), [int(v) for v in g.split(",")]) for g in (o.flat or [])]
    grids = [model.grid.emb, model.cgrid.emb]
    nets = [p for n, p in model.named_parameters() if not n.endswith(".emb") and not n.startswith("h.") and n not in ("variance", "bend", "cam_rot")]
    opt = torch.optim.Adam([dict(params=grids, lr=1e-2), dict(params=nets, lr=1e-3), dict(params=[model.variance], lr=1e-3),
                            dict(params=[model.bend], lr=o.lr_bend if o.bend else 0.0),
                            dict(params=[model.agrid.emb], lr=1e-2), dict(params=list(model.h.parameters()), lr=1e-3),
                            dict(params=[model.cam_rot], lr=o.lr_pose if o.pose else 0.0)],
                           betas=(0.9, 0.99), eps=1e-15)
    base_lr = [g["lr"] for g in opt.param_groups]
    lo, hi = model.lo, model.hi
    log = open(out / "train.log", "a", encoding="utf-8")
    solid_pts, ema = None, None
    ema_it = int(o.ema_start * o.iters) if o.ema_start < 1 else o.iters + 1
    half = o.iters // 2
    print(f"tie weight mean {tie_w.mean():.2f}; tie pull fades to {o.tie_fade:g} after step {half}; "
          f"weights averaged from step {ema_it}" + (f"; mirror plane may bend from step {o.bend_start}" if o.bend else ""), flush=True)
    t0 = time.time()
    for it in range(1, o.iters + 1):
        f = min(1.0, it / 300) * 0.1 ** (it / o.iters)
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * f
        opt.param_groups[3]["lr"] = base_lr[3] * f * (it >= o.bend_start)   # the mirror plane may bend once the shape exists
        ramp = lambda start: min(1.0, max(0.0, (it - start + 1) / o.ramp))     # new parts start gently: Adam's first steps
        for k in (4, 5):                                                       # are full size and would jolt the surface
            opt.param_groups[k]["lr"] = base_lr[k] * f * ramp(o.asym_start)
        opt.param_groups[6]["lr"] = base_lr[6] * f * ramp(o.pose_start) if o.pose else 0.0
        model.grid.n_active = min(16, 5 + it // o.level_every)
        model.asym_on = it >= o.asym_start            # symmetric shape first, asymmetric correction later
        cos_anneal = min(1.0, it / 4000)
        ro, rd, rgb, m, ids = data.sample(o.images, o.rays)
        if o.pose and it >= o.pose_start:     # small per-photo rotation of the rays (camera centre fixed)
            wrot = o.pose_max * torch.tanh(model.cam_rot[ids])
            rd = rd + torch.cross(wrot, rd, dim=-1)
            rd = rd / rd.norm(dim=-1, keepdim=True)
        r = render(model, ro, rd, ids, n_coarse=o.coarse, n_up=o.up, steps=o.up_steps, cos_anneal=cos_anneal)
        hit = r["hit"]
        rgb, m, ids = rgb[hit], m[hit], ids[hit]
        inside = m >= 0.5
        l_rgb = (torch.sqrt((r["rgb"] - rgb) ** 2 + 1e-4).sum(-1) * inside).sum() / inside.sum().clamp(min=1)
        mc = data.maskcam[ids]
        op = r["opacity"].clamp(1e-3, 1 - 1e-3)
        l_mask = (Fn.binary_cross_entropy(op, m, reduction="none") * mc).sum() / mc.sum().clamp(min=1)
        l_eik = ((r["grad"].norm(dim=-1) - 1) ** 2).mean()
        l_asym = r["h"].abs().mean() * SCALE                                  # metres
        # carving: points that enough photos put outside the ship mask must be outside the ship. Candidates: random
        # points in the box, and points that carry weight on the rendered rays (floaters in front of the surface)
        with torch.no_grad():
            Pc = torch.rand(o.carve, 3, device=DEV) * (bhi - blo) + blo
            cand = r["pts"][r["weights"].reshape(-1) > 0.02]
            if len(cand) > o.carve_rays:
                cand = cand[torch.randperm(len(cand), device=DEV)[:o.carve_rays]]
            Pc = torch.cat([Pc, cand * SCALE + CENTER.to(DEV)])
            nvis, nout = data.carve_votes(Pc)
            out_pts = (nout >= 3) & (nout >= o.carve_frac * nvis)   # wrong cameras / mask holes give ~10 % false votes
        l_carve = torch.zeros((), device=DEV)
        if out_pts.any():
            sc, _, _, gc = model.sdf_grad((Pc[out_pts] - CENTER.to(DEV)) / SCALE)
            l_carve = Fn.relu(0.02 - sc * SCALE).mean()                       # metres
            l_eik = l_eik + ((gc.norm(dim=-1) - 1) ** 2).mean() * 0.5
        # tie points (and control points) onto the surface
        kt = torch.randint(len(ties), (o.ties,), device=DEV)
        tp = ties[kt]
        st = model.sdf((tp - CENTER.to(DEV)) / SCALE)
        rt = st * SCALE                                                         # metres
        cauchy = 0.5 * o.tie_scale ** 2 * torch.log1p((rt / o.tie_scale) ** 2)  # ties far off the surface barely pull
        l_tie = (cauchy * tie_w[kt]).sum() / tie_w[kt].sum()
        # free space: the line of sight from a photo to a tie point it sees is empty up to just before the point
        l_free = torch.zeros((), device=DEV)
        if o.w_free > 0:
            kf = torch.randint(len(obs_p), (o.free,), device=DEV)
            X, Cc = ties[obs_p[kf]], data.C[obs_c[kf]]
            dist = (X - Cc).norm(dim=-1)
            dn = (X - Cc) / dist[:, None]
            s_tie, n_tie = sdf_normal(model, (X - CENTER.to(DEV)) / SCALE)
            with torch.no_grad():
                s_tie = s_tie * SCALE
                s_cam = model.sdf((Cc - CENTER.to(DEV)) / SCALE) * SCALE
                graze = (dn * n_tie).sum(-1).abs().clamp(min=0.15)             # sine of the angle to the surface
                margin = ((0.3 + 2 * tie_sig[obs_p[kf]]) / graze).clamp(max=6.0)
                trust = torch.exp(-(s_tie.clamp(max=0) / 0.5) ** 2)             # tie 1 m inside the model: weight 0.02
                near, _, okb = ray_box(Cc, dn, blo, bhi)
                t_end = dist - margin
                span = (t_end - near).clamp(min=0)
                u = torch.rand(len(kf), device=DEV)
                tf = torch.where(torch.arange(len(kf), device=DEV) % 2 == 0, near + u * span, t_end - u * span.clamp(max=3.0))
                ok = okb & (span > 0.1) & (s_cam > 0.5)
            if ok.any():
                sf = model.sdf((Cc[ok] + dn[ok] * tf[ok, None] - CENTER.to(DEV)) / SCALE) * SCALE
                l_free = (Fn.relu(0.05 - sf) * trust[ok]).sum() / trust[ok].sum().clamp(min=1e-6)   # metres
        l_cp = torch.zeros((), device=DEV)
        if cps is not None:
            cpe = cps
            if o.bend:      # the BA forced mirror pairs symmetric about y = 0: keep them symmetric about the bent plane
                cpe = torch.stack([cps[:, 0], cps[:, 1] + bend_y(model, cps[:, 0]), cps[:, 2]], -1)
            l_cp = Fn.huber_loss(model.sdf((cpe - CENTER.to(DEV)) / SCALE) * SCALE, torch.zeros(len(cps), device=DEV), delta=0.05)
        # smoothness: normals 5 cm apart on the surface should agree (rendered surface points + tie points)
        l_smooth = torch.zeros((), device=DEV)
        if o.w_smooth > 0:
            with torch.no_grad():
                hro, hrd = ro[hit], rd[hit]
                good = r["opacity"] > 0.5
                ps = torch.cat([hro[good] + hrd[good] * r["depth"][good, None], (tp[:2048] - CENTER.to(DEV)) / SCALE])
                eps = torch.randn_like(ps)
                eps = eps / eps.norm(dim=-1, keepdim=True) * (0.05 / SCALE)
            _, _, _, g1 = model.sdf_grad(ps)
            _, _, _, g2 = model.sdf_grad(ps + eps)
            n1 = g1 / (g1.norm(dim=-1, keepdim=True) + 1e-6); n2 = g2 / (g2.norm(dim=-1, keepdim=True) + 1e-6)
            l_smooth = ((n1 - n2) ** 2).sum(-1).mean()
        # fairness ("batten" along the ship): the third difference of the SDF at +-0.5h and +-1.5h along the surface, in the
        # surface direction closest to the ship's length, is h^3 f'''. It is zero for any constant curvature (bilge, camber,
        # flare) and for lines running along the ship (strakes, deck edges); swells a few metres long make it large.
        # Robust: saturates at real edges, openings and fittings. Normals are too noisy for this (about 10 degrees point to point).
        l_fair = torch.zeros((), device=DEV)
        if o.w_fair > 0 and it >= o.fair_start:
            with torch.no_grad():
                good = r["opacity"] > 0.5
                p0 = (ro[hit][good] + rd[hit][good] * r["depth"][good, None])[:o.fair]
                _, n0 = sdf_normal(model, p0)
                tg = torch.tensor([1.0, 0.0, 0.0], device=DEV) - n0[:, :1] * n0
                keep = tg.norm(dim=-1) > 0.6                       # not on walls facing fore or aft
                p0, tg = p0[keep], tg[keep] / tg[keep].norm(dim=-1, keepdim=True)
                q = torch.cat([p0 + tg * (k * o.fair_h / SCALE) for k in (1.5, 0.5, -0.5, -1.5)])
            if len(p0):
                sq = model.sdf(q).reshape(4, -1) * SCALE           # metres
                d3 = sq[0] - 3 * sq[1] + 3 * sq[2] - sq[3]
                l_fair = (d3 ** 2 / (d3 ** 2 + o.fair_c ** 2)).mean() * ramp(o.fair_start)
        # solid hull: below the lowest open deck (--solid-below) a point with hull wall further out to its side (same x
        # and z) is inside the ship. Photos only see the outside, so without this the model stays a hollow shell
        l_solid = torch.zeros((), device=DEV)
        if o.w_solid > 0 and it >= o.solid_start:
            if solid_pts is None or (it - o.solid_start) % o.solid_every == 0:
                solid_pts = enclosed_points(model, blo, bhi, o.solid_below)        # changes slowly: refresh now and then
            if len(solid_pts):
                Ps = solid_pts[torch.randint(len(solid_pts), (o.solid,), device=DEV)] + (torch.rand(o.solid, 3, device=DEV) - 0.5) * 0.25
                l_solid = Fn.relu(model.sdf((Ps - CENTER.to(DEV)) / SCALE) * SCALE + 0.05).mean()   # metres
        # flat clear decks (--flat): the surface lies on the plane of their control points, with free space above
        l_flat = torch.zeros((), device=DEV)
        for patch in patches:
            Pf, nf = sample_flat(patch, 2048)
            if o.bend:
                Pf = torch.stack([Pf[:, 0], Pf[:, 1] + bend_y(model, Pf[:, 0]), Pf[:, 2]], -1)
            s0 = model.sdf((Pf - CENTER.to(DEV)) / SCALE) * SCALE
            s1 = model.sdf((Pf + 0.3 * nf - CENTER.to(DEV)) / SCALE) * SCALE
            l_flat = l_flat + Fn.huber_loss(s0, torch.zeros_like(s0), delta=0.05) + Fn.relu(0.25 - s1).mean()
        fade = 1.0 if it <= half else 1.0 - (1.0 - o.tie_fade) * (it - half) / max(1, o.iters - half)
        loss = (l_rgb + o.w_mask * l_mask + o.w_eik * l_eik + o.w_carve * l_carve + o.w_tie * fade * l_tie
                + o.w_asym * l_asym + o.w_cp * l_cp + o.w_smooth * l_smooth + o.w_free * l_free + o.w_solid * l_solid
                + o.w_flat * l_flat + o.w_fair * l_fair)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it >= ema_it:                 # average of the weights over the last part: the surface stops wandering
            with torch.no_grad():
                if ema is None:
                    ema = [q.detach().clone() for q in model.parameters()]
                else:
                    torch._foreach_mul_(ema, o.ema_decay)
                    torch._foreach_add_(ema, [q.detach() for q in model.parameters()], alpha=1 - o.ema_decay)
        if it % 100 == 0 or it == 1:
            msg = (f"it {it:6d}  loss {loss.item():.4f}  rgb {l_rgb.item():.4f}  mask {l_mask.item():.4f}  eik {l_eik.item():.4f}  "
                   f"carve {l_carve.item():.5f}  free {l_free.item():.5f}  solid {l_solid.item():.4f}  flat {l_flat.item():.4f}  cp {l_cp.item():.4f}  tie {l_tie.item():.5f}  smooth {l_smooth.item():.4f}  fair {l_fair.item():.4f}  asym {l_asym.item() * 100:.1f}cm  "
                   f"inv_s {model.inv_s().item():.0f}  levels {model.grid.n_active}  rays {int(hit.sum())}  "
                   + (f"mirror y at x 5/50/95: {bend_cm(model)}  " if o.bend else "") +
                   f"{(time.time() - t0) / 60:.1f} min")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if it % 2000 == 0 or it == o.iters:
            sd = dict(model.state_dict())
            if ema is not None:
                for (n_, _), e in zip(model.named_parameters(), ema):
                    sd[n_] = e.clone()
            torch.save(dict(model=sd, n_img=len(data.meta), iteration=it, box_lo=box_lo, box_hi=box_hi, averaged=ema is not None,
                            names=[m["name"] for m in data.meta], hold=[m["hold"] for m in data.meta]), out / "model.pt")
            if o.pose:
                w = (o.pose_max * torch.tanh(model.cam_rot.detach())).cpu().numpy()
                with open(out / "camera_corrections.csv", "w", encoding="utf-8") as fh:
                    fh.write("photo,rx_mrad,ry_mrad,rz_mrad,pixels\n")
                    for k_, m_ in enumerate(data.meta):
                        fh.write(f"{m_['name']},{w[k_, 0] * 1e3:.3f},{w[k_, 1] * 1e3:.3f},{w[k_, 2] * 1e3:.3f},{np.linalg.norm(w[k_]) * float(m_['fx']):.2f}\n")


# ----------------------------------------------------------------------------------------------- meshing
TETS = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]


def tet_table():
    """For each of 16 inside-codes: up to 2 triangles, each as 3 edges (local vertex pairs); -1 = none."""
    tab = -np.ones((16, 2, 3, 2), np.int64)
    for code in range(16):
        ins = [k for k in range(4) if code >> k & 1]
        outs = [k for k in range(4) if not code >> k & 1]
        if len(ins) in (1, 3):
            a = ins[0] if len(ins) == 1 else outs[0]
            others = [k for k in range(4) if k != a]
            tab[code, 0] = [(a, others[0]), (a, others[1]), (a, others[2])]
        elif len(ins) == 2:
            (a, b), (c, d) = ins, outs
            tab[code, 0] = [(a, c), (a, d), (b, d)]
            tab[code, 1] = [(a, c), (b, d), (b, c)]
    return torch.tensor(tab, device=DEV)


@torch.no_grad()
def fill_voids(G, step):
    """Make empty cells that cannot be reached from the sides or the top of the volume solid (hollow insides).
    The bottom face is the waterline cut, so it does not count as open air."""
    empty = G >= 0
    reach = torch.zeros_like(empty)
    reach[0] = empty[0]; reach[-1] = empty[-1]
    reach[:, 0] |= empty[:, 0]; reach[:, -1] |= empty[:, -1]; reach[:, :, -1] |= empty[:, :, -1]
    for _ in range(20000):
        g = reach.clone()
        g[1:] |= reach[:-1]; g[:-1] |= reach[1:]
        g[:, 1:] |= reach[:, :-1]; g[:, :-1] |= reach[:, 1:]
        g[:, :, 1:] |= reach[:, :, :-1]; g[:, :, :-1] |= reach[:, :, 1:]
        g &= empty
        if torch.equal(g, reach):
            break
        reach = g
    void = empty & ~reach
    G[void] = -step
    print(f"filled {int(void.sum()) * step ** 3:.0f} m3 of enclosed empty space", flush=True)


@torch.no_grad()
def extract(model, lo, hi, step, chunk=200_000, fill=True):
    """Marching tetrahedra on a grid symmetric in y (centre sample on Y = 0). Returns V (BA metres), F."""
    ny_half = int(math.ceil(hi[1] / step))
    xs = torch.arange(lo[0], hi[0] + 1e-6, step, device=DEV)
    ys = torch.arange(-ny_half, ny_half + 1, device=DEV) * step
    zs = torch.arange(lo[2], hi[2] + 1e-6, step, device=DEV)
    nx, ny, nz = len(xs), len(ys), len(zs)
    G = torch.empty(nx, ny, nz, device=DEV)
    for i in range(nx):
        P = torch.stack(torch.meshgrid(xs[i:i + 1], ys, zs, indexing="ij"), -1).reshape(-1, 3)
        s = torch.cat([model.sdf((P[k:k + chunk] - CENTER.to(DEV)) / SCALE) for k in range(0, len(P), chunk)])
        G[i] = s.view(ny, nz)
    if fill:
        fill_voids(G, step)
    tab = tet_table()
    off = OFF8.to(DEV)
    Vs, Fs, keys_all = [], [], []
    stride = torch.tensor([ny * nz, nz, 1], device=DEV)
    slab = 64
    for i0 in range(0, nx - 1, slab):
        i1 = min(nx - 1, i0 + slab)
        sub = G[i0:i1 + 1]
        corners = torch.stack([sub[o[0]:o[0] + i1 - i0, o[1]:o[1] + ny - 1, o[2]:o[2] + nz - 1] for o in off.tolist()], -1)
        cell = (corners.min(-1).values < 0) & (corners.max(-1).values >= 0)
        ci = torch.nonzero(cell)
        if len(ci) == 0:
            continue
        ci[:, 0] += i0
        cv = (ci[:, None, :] + off[None])                          # M x 8 x 3 grid vertex coords
        vid = (cv * stride).sum(-1)                               # M x 8 global vertex ids
        val = G[cv[..., 0], cv[..., 1], cv[..., 2]]               # M x 8
        tv = torch.tensor(TETS, device=DEV)
        tvid = vid[:, tv].reshape(-1, 4)                          # (6M) x 4
        tval = val[:, tv].reshape(-1, 4)
        tco = cv[:, tv].reshape(-1, 4, 3)
        code = ((tval < 0).long() * torch.tensor([1, 2, 4, 8], device=DEV)).sum(-1)
        keep = (code > 0) & (code < 15)
        tvid, tval, tco, code = tvid[keep], tval[keep], tco[keep], code[keep]
        tri = tab[code]                                           # T x 2 x 3 x 2
        valid = tri[:, :, 0, 0] >= 0                              # T x 2
        tidx = torch.nonzero(valid)                               # rows: (tet, which)
        e = tri[tidx[:, 0], tidx[:, 1]]                           # K x 3 x 2 local vertex pairs
        t_of = tidx[:, 0]
        ga = torch.gather(tvid[t_of], 1, e[..., 0]); gb = torch.gather(tvid[t_of], 1, e[..., 1])
        va = torch.gather(tval[t_of], 1, e[..., 0]); vb = torch.gather(tval[t_of], 1, e[..., 1])
        ca = tco[t_of][torch.arange(len(t_of), device=DEV)[:, None], e[..., 0]].float()
        cb = tco[t_of][torch.arange(len(t_of), device=DEV)[:, None], e[..., 1]].float()
        tt = (va / (va - vb)).clamp(0, 1)[..., None]
        pos = ca + (cb - ca) * tt                                 # K x 3 x 3 in grid units
        a_, b_ = torch.minimum(ga, gb), torch.maximum(ga, gb)
        keys = a_ * (nx * ny * nz) + b_
        # orientation: normal must point from inside (sdf < 0) to outside
        ins = (tval[t_of] < 0).float()
        cin = (tco[t_of].float() * ins[..., None]).sum(1) / ins.sum(1, keepdim=True)
        cout = (tco[t_of].float() * (1 - ins)[..., None]).sum(1) / (1 - ins).sum(1, keepdim=True)
        nrm = torch.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], dim=-1)
        flip = (nrm * (cout - cin)).sum(-1) < 0
        keys[flip] = keys[flip][:, [0, 2, 1]]
        pos[flip] = pos[flip][:, [0, 2, 1]]
        keys_all.append(keys.reshape(-1)); Vs.append(pos.reshape(-1, 3))
    keys = torch.cat(keys_all); pos = torch.cat(Vs)
    uk, inv = torch.unique(keys, return_inverse=True)
    V = torch.zeros(len(uk), 3, device=DEV).index_copy_(0, inv, pos)
    F = inv.view(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    org = torch.tensor([lo[0], -ny_half * step, lo[2]], device=DEV)
    return (V * step + org).cpu().numpy(), F.cpu().numpy()


@torch.no_grad()
def drop_loose(V, F, min_share):
    """Keep the largest connected piece and every piece with at least min_share of its faces; drop the rest."""
    Ft = torch.as_tensor(F, device=DEV).long()
    lab = torch.arange(len(V), device=DEV)
    for _ in range(100000):
        m = lab[Ft].min(1).values
        new = lab.clone().scatter_reduce_(0, Ft.reshape(-1), m.repeat_interleave(3), reduce="amin")
        new = new[new]                                            # pointer jumping
        if torch.equal(new, lab):
            break
        lab = new
    flab = lab[Ft[:, 0]]
    ids, cnt = torch.unique(flab, return_counts=True)
    keep_ids = ids[cnt >= cnt.max() * min_share]
    keepf = torch.isin(flab, keep_ids)
    used = torch.zeros(len(V), dtype=torch.bool, device=DEV); used[Ft[keepf].reshape(-1)] = True
    remap = torch.cumsum(used.long(), 0) - 1
    V2 = V[used.cpu().numpy()]
    F2 = remap[Ft[keepf]].cpu().numpy()
    info = (f"pieces: {len(ids)}; kept {len(keep_ids)} (largest {int(cnt.max())} faces), "
            f"dropped {int((~keepf).sum())} faces in {len(ids) - len(keep_ids)} loose pieces")
    return V2, F2, info


@torch.no_grad()
def vertex_colors(model, V, chunk=100_000):
    out = []
    Vt = torch.tensor(V, dtype=torch.float32, device=DEV)
    code = model.app.weight.mean(0, keepdim=True)
    for k in range(0, len(Vt), chunk):
        p = (Vt[k:k + chunk] - CENTER.to(DEV)) / SCALE
        s, feat, h, g = model.sdf_grad(p)
        n = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        x = torch.cat([model.cgrid((p + 1) / 2), feat, n, -n, code.expand(len(p), -1)], -1)
        out.append(torch.sigmoid(model.c(x)).detach())
    return (torch.cat(out).cpu().numpy() * 255).round().astype(np.uint8)


def write_obj(path, V, F):
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def mesh(o):
    out = Path(o.out)
    ck = torch.load(out / "model.pt", map_location=DEV, weights_only=False)
    model = ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(DEV)
    ck["model"].setdefault("bend", torch.zeros(3, device=DEV))     # runs from before --bend
    ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=DEV))     # runs from before --pose
    model.load_state_dict(ck["model"])
    model.eval()
    t0 = time.time()
    V, F = extract(model, ck["box_lo"], ck["box_hi"], o.step)
    print(f"mesh: {len(V)} vertices, {len(F)} faces ({time.time() - t0:.0f} s)", flush=True)
    if not o.keep_loose:
        V, F, info = drop_loose(V, F, o.min_piece)
        print(info, flush=True)
    rgb = vertex_colors(model, V)
    name = o.name or "sdf_mesh"
    write_obj(out / f"{name}.obj", V, F)
    np.save(out / f"{name}_colors.npy", rgb)
    print(f"wrote {out / (name + '.obj')}", flush=True)
    if model.bend.detach().abs().max() > 0:     # same mesh with the bend of the camera solution taken out (for Rhino)
        V2 = np.array(V, dtype=np.float64)
        with torch.no_grad():
            V2[:, 1] -= bend_y(model, torch.tensor(V2[:, 0], dtype=torch.float32, device=DEV)).cpu().numpy()
        write_obj(out / f"{name}_straight.obj", V2, F)
        np.save(out / f"{name}_straight_colors.npy", rgb)
        print(f"mirror plane offset at x 5/50/95 m: {bend_cm(model)} cm; wrote {name}_straight.obj (bend taken out)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "mesh"])
    ap.add_argument("ba"); ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--images", type=int, default=64); ap.add_argument("--rays", type=int, default=16)
    ap.add_argument("--coarse", type=int, default=32); ap.add_argument("--up", type=int, default=16)
    ap.add_argument("--up-steps", type=int, default=3)
    ap.add_argument("--max-side", type=float, default=800); ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--zmin", type=float, default=4.6)
    ap.add_argument("--carve", type=int, default=16384); ap.add_argument("--ties", type=int, default=8192)
    ap.add_argument("--points", action="store_true"); ap.add_argument("--carve-frac", type=float, default=0.2)
    ap.add_argument("--trust", help="photo trust file: name<TAB>false-outside rate (from tools_photo_trust.py)")
    ap.add_argument("--carve-rays", type=int, default=8192)
    ap.add_argument("--level-every", type=int, default=700)
    ap.add_argument("--w-mask", type=float, default=0.3); ap.add_argument("--w-eik", type=float, default=0.1)
    ap.add_argument("--w-carve", type=float, default=0.1); ap.add_argument("--w-tie", type=float, default=0.5)
    ap.add_argument("--w-asym", type=float, default=0.1); ap.add_argument("--w-cp", type=float, default=2.0)
    ap.add_argument("--w-smooth", type=float, default=0.05); ap.add_argument("--asym-start", type=int, default=4000)
    ap.add_argument("--w-free", type=float, default=0.1); ap.add_argument("--free", type=int, default=16384)
    ap.add_argument("--tie-scale", type=float, default=0.15)
    ap.add_argument("--w-solid", type=float, default=0.1); ap.add_argument("--solid", type=int, default=8192)
    ap.add_argument("--solid-below", type=float, default=7.0); ap.add_argument("--solid-start", type=int, default=1000)
    ap.add_argument("--flat", action="append", help="control point ids of a flat clear deck, e.g. 2,23,44,45,46,47,48,49,50,51,52")
    ap.add_argument("--w-flat", type=float, default=1.0)
    ap.add_argument("--bend", action="store_true", help="let the mirror plane bend (y = a + b x + c x^2) to follow the cameras")
    ap.add_argument("--lr-bend", type=float, default=1e-4); ap.add_argument("--bend-start", type=int, default=2000)
    ap.add_argument("--solid-every", type=int, default=200, help="refresh the enclosed lower-hull points every n steps")
    ap.add_argument("--ramp", type=int, default=500, help="steps over which a newly switched-on part reaches full learning rate")
    ap.add_argument("--pose", action="store_true", help="learn a small rotation per photo (camera pose correction)")
    ap.add_argument("--pose-start", type=int, default=3000); ap.add_argument("--pose-max", type=float, default=0.004, help="radians")
    ap.add_argument("--lr-pose", type=float, default=5e-3)
    ap.add_argument("--w-fair", type=float, default=0.0, help="fairness weight (0 = off)"); ap.add_argument("--fair", type=int, default=1024)
    ap.add_argument("--fair-h", type=float, default=1.0, help="metres (probe spans 3h)"); ap.add_argument("--fair-c", type=float, default=0.1, help="metres")
    ap.add_argument("--fair-start", type=int, default=6000)
    ap.add_argument("--ema-start", type=float, default=1.0, help="average the weights from this fraction of the run (1 = off)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--tie-floor", type=float, default=0.0, help="tie precision (m) = floor + gain x estimate; BA12: 0.14 and 0.9")
    ap.add_argument("--tie-gain", type=float, default=1.0)
    ap.add_argument("--tie-fade", type=float, default=1.0, help="tie pull falls to this fraction over the second half")
    ap.add_argument("--step", type=float, default=0.1); ap.add_argument("--name")
    ap.add_argument("--keep-loose", action="store_true"); ap.add_argument("--min-piece", type=float, default=0.02)
    o = ap.parse_args()
    train(o) if o.cmd == "train" else mesh(o)


if __name__ == "__main__":
    main()
