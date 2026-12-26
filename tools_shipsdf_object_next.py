"""Object-only ShipSDF run: one part of the ship (a crane, a davit, the lifeboat, the work boat) reconstructed on its own
from its masks in every photo that shows it, then pasted into the model (2026-12-21).

Inputs, in work-rs-data2/objects/<name>/ (made by tools_object_masks.py): object.json (box = the volume reconstructed,
own = where the run's mesh has the object's blob), masks/<photo>.png (SAM mask of the object, full resolution). Cameras as
the ShipSDF run uses them (BA12, on-deck overrides, the run's learned per-photo rotation); the run's mesh without the blob
says what stands in front of or behind the object.

Per photo a crop around the object's box (full resolution up to --max-px). Per pixel:
  * object pixel (in the mask): the ray must hit the object inside the box (opacity 1), and its colour is the photo's;
  * any other pixel: the ray must not hit the object before the first surface of the rest of the ship (deck, bulwark,
    superstructure behind it) or, with nothing behind, anywhere in the box (sky, water). Where the rest of the ship stands
    in front of the box the pixel says nothing.
The object is a signed distance field in metres (hash grid, --finest cells over the box's longest side), NeuS volume
rendering, eikonal term, carving (points that enough photos see as background, in front of the rest of the ship, are
outside), normal smoothness, per-photo appearance codes. No mirror symmetry, no prior; the object stays inside the box
except at its floor (a crane pedestal stands on the deck).
check: per-photo agreement of the rendered outline with the SAM mask (IoU over the pixels that count). Photos of another
pose of the object or with a bad mask stand out; list them in <tag>_drop.txt (or pass --drop) for the next run.

usage (PYTHONPATH=.):
  python tools_shipsdf_object.py train <name> [--tag v1] [--iters 8000] [--drop file] [--gpu-frac 0.35]
  python tools_shipsdf_object.py check <name> [--tag v1]       per-photo IoU (<tag>/iou.csv) and overlay sheets
  python tools_shipsdf_object.py mesh <name> [--tag v1] [--step 0.01]
Writes work-rs-data2/objects/<name>/<tag>/: model.pt, train.log, iou.csv, sheets/, object_mesh.obj (BA frame, metres)
with object_mesh_colors.npy.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import tools_shipsdf as T
import tools_object_masks as M

DEV = "cuda"


def log(*a, fh=None):
    msg = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n"); fh.flush()


# ----------------------------------------------------------------------------------------------- shapes
class Shapes(nn.Module):
    """union of boxes in their own frames (object.json "env", "hide"): distance, rays, random points"""

    def __init__(self, shapes):
        super().__init__()
        q = [M.shape_box(s_) for s_ in shapes]
        f = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=DEV)
        self.register_buffer("c", f([a[0] for a in q]), persistent=False); self.register_buffer("A", f([a[1] for a in q]), persistent=False)
        self.register_buffer("h", f([a[2] for a in q]), persistent=False)
        self.register_buffer("vol", self.h.prod(1), persistent=False)

    def sdf(self, X):
        d = torch.einsum("kij,nkj->nki", self.A, X[:, None] - self.c[None]).abs() - self.h[None]
        return (d.clamp(min=0).norm(dim=-1) + d.max(-1).values.clamp(max=0)).min(1).values

    def rays(self, o, d):
        """first entry and last exit of the rays (the gaps between the shapes are included) and whether they hit any"""
        oo = torch.einsum("kij,nkj->nki", self.A, o[:, None] - self.c[None]); dd = torch.einsum("kij,nj->nki", self.A, d)
        dd = torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
        a, b = (-self.h[None] - oo) / dd, (self.h[None] - oo) / dd
        t0 = torch.minimum(a, b).max(-1).values.clamp(min=0.0); t1 = torch.maximum(a, b).min(-1).values
        ok = t1 > t0
        inf = torch.full_like(t0, 1e9)
        return torch.where(ok, t0, inf).min(1).values, torch.where(ok, t1, -inf).max(1).values, ok.any(1)

    def points(self, n, surface=False):
        """random points in the shapes (by volume) or on their faces"""
        k = torch.multinomial(self.vol, n, replacement=True)
        u = torch.rand(n, 3, device=DEV) * 2 - 1
        if surface:
            ar = self.h[k].prod(1, keepdim=True) / self.h[k]                         # face areas per axis
            ax = torch.multinomial(ar, 1)[:, 0]; i = torch.arange(n, device=DEV); u[i, ax] = torch.sign(u[i, ax] + 1e-6)
        return self.c[k] + torch.einsum("nij,ni->nj", self.A[k], u * self.h[k])


# ----------------------------------------------------------------------------------------------- photos
def nudge(X, w, mid, turn_only=False):
    """a small turn w[:3] (radians, about mid) and shift w[3:]"""
    q = X if turn_only else X - mid; k = w[:3]; a = (k ** 2).sum().add(1e-16).sqrt(); k = k.expand_as(q); c1 = torch.cross(k, q, dim=-1); q = q + torch.sinc(a / math.pi) * c1 + 0.5 * torch.sinc(a / (2 * math.pi)) ** 2 * torch.cross(k, c1, dim=-1)
    return q if turn_only else q + mid + w[3:]


class Photos:
    """Crops of the photos that have an object mask: colours, mask, distance to the rest of the ship per pixel."""

    def __init__(self, d, ob, cams, term, max_px=900, drop=(), tol=0.12, band_px=4, min_pxm=0.0, tol_obj=0.15, masks="masks"):
        env = Shapes(ob["env"]) if ob.get("env") else None
        ymid = float((ob["box"][2] + ob["box"][3]) / 2)
        lo, hi = np.array(ob["box"][0::2], np.float64), np.array(ob["box"][1::2], np.float64)
        self.lo = torch.tensor(lo, dtype=torch.float32, device=DEV); self.hi = torch.tensor(hi, dtype=torch.float32, device=DEV); self.mid = (self.lo + self.hi) / 2; self.twin = None
        corners = torch.as_tensor(M.box_corners(np.array(ob["box"])), dtype=torch.float32, device=DEV)
        have = {p.name[:-4] for p in (d / masks).glob("*.png")}
        meta, rgb, msk, trm, i_obj, i_band, i_bg = [], [], [], [], [], [], []
        off = 0
        kern = np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)
        for c in cams:
            n = c["name"]
            if n not in have or n in drop or M.excluded(n, ob):
                continue
            u, v, z, dist = M.project(corners, c)
            if (z <= 0.05).any() or c["fx"] / float(dist.mean()) < min_pxm:
                continue
            W, H = c["w"], c["h"]
            x0, y0 = int(max(0, math.floor(float(u.min())) - 4)), int(max(0, math.floor(float(v.min())) - 4))
            x1, y1 = int(min(W, math.ceil(float(u.max())) + 4)), int(min(H, math.ceil(float(v.max())) + 4))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            s = min(1.0, max_px / max(x1 - x0, y1 - y0))
            Wc, Hc = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
            im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / n), np.uint8), cv2.IMREAD_COLOR)
            mk = cv2.imread(str(d / masks / (n + ".png")), cv2.IMREAD_GRAYSCALE)
            if im is None or mk is None or mk.shape != im.shape[:2]:
                continue
            if mk[y0:y1, x0:x1].max() < 128:
                continue
            ci = cv2.resize(im[y0:y1, x0:x1], (Wc, Hc), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            cm = cv2.resize(mk[y0:y1, x0:x1], (Wc, Hc), interpolation=cv2.INTER_AREA)
            # distance from the camera to the first surface of the rest of the ship, per crop pixel (depth cells ~4 cm)
            pxm = c["fx"] / float(dist.mean())
            sc = min(1.0, (1 / 0.04) / pxm)
            zt = M.depth_map(term, c, (x0, y0, x1, y1), sc)
            Hs, Ws = zt.shape
            g = int(round(min(0.5, c.get("shift", 0.0)) * pxm * sc))      # the camera is corrected at the object: the rest of
            if g > 0:                                                     # the ship may be off by up to that correction
                zt = -Fn.max_pool2d(-zt[None, None], 2 * g + 1, 1, g)[0, 0]
            jj, ii = torch.meshgrid(torch.arange(Wc, device=DEV), torch.arange(Hc, device=DEV), indexing="xy")
            uf = x0 + (jj.reshape(-1).float() + 0.5) / s; vf = y0 + (ii.reshape(-1).float() + 0.5) / s
            iz = ((vf - y0) * sc).long().clamp(0, Hs - 1) * Ws + ((uf - x0) * sc).long().clamp(0, Ws - 1)
            tt = zt.reshape(-1)[iz]
            meta.append(dict(name=n, R=c["R"], C=c["C"], rot=c["rot"], fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"],
                             x0=x0, y0=y0, s=s, Wc=Wc, Hc=Hc, off=off, pxm=pxm, foot=2.0 / (pxm * s)))
            k = len(meta) - 1
            Cc = torch.as_tensor(c["C"], dtype=torch.float32, device=DEV).expand(len(uf), 3)
            dd = self._dirs(c, uf, vf)
            t0, t1, hit = env.rays(Cc, dd) if env else T.ray_box(Cc, dd, self.lo, self.hi)
            m = torch.as_tensor(cm.reshape(-1), device=DEV).clone()
            hide = [h_ for h_ in ob.get("hide", []) if M.applies(h_, n, c["C"], ymid)]
            if hide:                                                      # something not in the ship's mesh stands in front: unknown
                h0, _, hh = Shapes(hide).rays(Cc, dd)
                m[hh & (h0 < t0)] = 110
            # an object pixel's ray ends tol_obj behind the first surface of the rest of the ship: the object cannot be
            # seen through the deck, the bulwark or anything else that stands in front of it
            obj = (m >= 128) & hit & (torch.minimum(t1, tt + tol_obj) > t0 + 0.05)
            foot = 2.0 / (pxm * s)                                             # two crop pixels at the object (m)
            bg = (m < 50) & hit & (torch.minimum(t1, tt - tol - foot) > t0 + 0.05)
            edge = torch.as_tensor(((cv2.dilate((cm >= 128).astype(np.uint8), kern) > 0) & (cm < 128)).reshape(-1), device=DEV)
            band = edge & bg
            rgb.append(torch.as_tensor(np.ascontiguousarray(ci).reshape(-1, 3), device=DEV))
            msk.append(m); trm.append(tt - tol - foot)
            for lst, sel in ((i_obj, obj), (i_band, band), (i_bg, bg & ~band)):
                lst.append((torch.nonzero(sel).flatten() + off).to(torch.int32))
            meta[-1].update(n_obj=int(obj.sum()), n_band=int(band.sum()), n_bg=int((bg & ~band).sum()))
            off += Wc * Hc
        self.meta = meta
        n = len(meta)
        t = lambda key, dt=torch.float32: torch.tensor([m_[key] for m_ in meta], dtype=dt, device=DEV)
        self.fx, self.fy, self.cx, self.cy, self.s = t("fx"), t("fy"), t("cx"), t("cy"), t("s")
        self.x0, self.y0 = t("x0"), t("y0")
        self.foot = t("foot")
        self.tol, self.tol_obj = tol, tol_obj
        self.Wc, self.Hc, self.off = t("Wc", torch.long), t("Hc", torch.long), t("off", torch.long)
        self.Rt = torch.tensor(np.array([m_["R"].T for m_ in meta]), dtype=torch.float32, device=DEV)
        self.Rw = torch.tensor(np.array([m_["R"] for m_ in meta]), dtype=torch.float32, device=DEV)
        self.C = torch.tensor(np.array([m_["C"] for m_ in meta]), dtype=torch.float32, device=DEV)
        self.rot = torch.tensor(np.array([m_["rot"] for m_ in meta]), dtype=torch.float32, device=DEV)
        self.rgb, self.mask, self.term = torch.cat(rgb), torch.cat(msk), torch.cat(trm)
        self.lists = []
        for lst in (i_obj, i_band, i_bg):
            cnt = torch.tensor([len(a) for a in lst], device=DEV)
            offs = torch.cumsum(torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), cnt[:-1]]), 0)
            self.lists.append((torch.cat(lst + [torch.zeros(1, dtype=torch.int32, device=DEV)]), cnt, offs))
        self.ids = torch.arange(n, device=DEV)[self.lists[0][1] > 0]
        # video frames of one scene are near-duplicates: photos are drawn with weight 1 / sqrt(frames in the scene)
        sc_ = [M.scene_of(m_["name"]) for m_ in meta]
        cnt = {s_: sc_.count(s_) for s_ in set(sc_)}
        wt = torch.tensor([1.0 / math.sqrt(cnt[s_]) for s_ in sc_], device=DEV)
        self.pick_w = wt[self.ids] / wt[self.ids].sum()
        self.mM = torch.eye(3, device=DEV).expand(n, 3, 3).clone(); self.mT = torch.zeros(n, 3, device=DEV); self.flipped = False        # (see add_twin)
        log(f"{n} photos ({len(cnt)} scenes), {self.rgb.shape[0] / 1e6:.1f} M crop pixels: {int(self.lists[0][1].sum())} object, "
            f"{int(self.lists[1][1].sum())} edge band, {int(self.lists[2][1].sum())} background in front of the rest of the ship")

    def add_twin(self, b, M_, T_):
        """--mirror (26 Dec 2026): the photos b of the same thing on the ship's other side count as flipped photos of this one: x_here = M x_there + T"""
        px = self.rgb.shape[0]; na = len(self.meta); self.meta += [dict(m, off=m["off"] + px, twin=True) for m in b.meta]; nb = len(b.meta)
        b.mM = torch.as_tensor(np.array(M_), dtype=torch.float32, device=DEV).expand(nb, 3, 3).clone(); b.mT = torch.as_tensor(np.array(T_), dtype=torch.float32, device=DEV).expand(nb, 3).clone(); b.off = b.off + px
        for k in ("fx", "fy", "cx", "cy", "s", "x0", "y0", "foot", "Wc", "Hc", "off", "Rt", "Rw", "C", "rot", "mM", "mT", "rgb", "mask", "term"):
            setattr(self, k, torch.cat([getattr(self, k), getattr(b, k)])); setattr(b, k, None)
        self.lists = [(torch.cat([ia[:-1], ib[:-1] + px, ia[-1:]]), torch.cat([ca, cb]), torch.cat([oa, ob_ + len(ia) - 1])) for (ia, ca, oa), (ib, cb, ob_) in zip(self.lists, b.lists)]
        self.is_twin = torch.arange(na + nb, device=DEV) >= na; share = 0.5; self.pick_w = torch.cat([self.pick_w * (1 - share), b.pick_w * share]); self.ids = torch.cat([self.ids, b.ids + na]); self.flipped = True
        log(f"with the twin's {nb} photos, flipped: {na + nb} photos, both sides drawn equally often")

    def flip(self, X, w=None):
        """places on the ship's other side -> here (the twin's transform as it is now, plus the small move w that is being learned)"""
        i = int(self.is_twin.nonzero()[0]); Y = X @ self.mM[i].T + self.mT[i]; return Y if w is None else nudge(Y, w, self.mid)

    @torch.no_grad()
    def settle(self, w):
        """takes the learned small move w (turn, shift) into the twin's transform"""
        i = self.is_twin.nonzero()[0]; R = nudge(torch.eye(3, device=DEV), torch.cat([w[:3], torch.zeros(3, device=DEV)]), torch.zeros(3, device=DEV)).T; M_, T_ = R @ self.mM[i][0], R @ (self.mT[i][0] - self.mid) + self.mid + w[3:]
        u, _, v = torch.linalg.svd(M_); self.mM[self.is_twin] = u @ v; self.mT[self.is_twin] = T_; w.zero_()

    @staticmethod
    def _dirs(c, u, v):
        dc = torch.stack([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], torch.ones_like(u)], -1)
        d = dc @ torch.as_tensor(c["R"], dtype=torch.float32, device=DEV)            # R^T dc, row vectors
        d = d / d.norm(dim=-1, keepdim=True)
        w = torch.as_tensor(c["rot"], dtype=torch.float32, device=DEV)
        d = d + torch.cross(w.expand_as(d), d, dim=-1)                              # the run's learned rotation
        return d / d.norm(dim=-1, keepdim=True)

    def rays(self, ids, flat):
        """world rays of crop pixels (flat index into the pixel arrays) of photos ids"""
        loc = flat - self.off[ids]
        jx, iy = (loc % self.Wc[ids]).float(), (loc // self.Wc[ids]).float()
        u = self.x0[ids] + (jx + 0.5) / self.s[ids]; v = self.y0[ids] + (iy + 0.5) / self.s[ids]
        dc = torch.stack([(u - self.cx[ids]) / self.fx[ids], (v - self.cy[ids]) / self.fy[ids], torch.ones_like(u)], -1)
        d = torch.einsum("nij,nj->ni", self.Rt[ids], dc)
        d = d / d.norm(dim=-1, keepdim=True)
        d = d + torch.cross(self.rot[ids], d, dim=-1); d = d / d.norm(dim=-1, keepdim=True)
        if self.flipped:
            return torch.einsum("nij,nj->ni", self.mM[ids], self.C[ids]) + self.mT[ids], torch.einsum("nij,nj->ni", self.mM[ids], d)
        return self.C[ids], d

    def sample(self, n_img, n_per):
        """n_img photos x n_per rays: half object pixels, a quarter in the band around the mask, a quarter other background"""
        k = torch.multinomial(self.pick_w, n_img, replacement=True)
        ids = self.ids[k].repeat_interleave(n_per)
        slot = torch.arange(len(ids), device=DEV) % n_per
        cat = torch.where(slot < n_per // 2, 0, torch.where(slot < 3 * n_per // 4, 1, 2))
        flat = torch.zeros(len(ids), dtype=torch.long, device=DEV)
        r = torch.rand(len(ids), device=DEV)
        for ci, (idx, cnt, offs) in enumerate(self.lists):
            sel = cat == ci
            c_ = cnt[ids]
            ok = sel & (c_ > 0)
            kk = torch.minimum((r * c_).long(), (c_ - 1).clamp(min=0))
            flat = torch.where(ok, idx[offs[ids] + kk].long(), flat)
            cat = torch.where(sel & ~ok, torch.zeros_like(cat), cat)              # no band / background: object pixel
        o0 = cat == 0
        idx, cnt, offs = self.lists[0]
        kk = torch.minimum((r * cnt[ids]).long(), cnt[ids] - 1)
        flat = torch.where(o0, idx[offs[ids] + kk].long(), flat)
        return ids, flat

    def votes(self, X, tol_out=0.0, chunk=24):
        """for world points X: photos that see each point inside the object mask, and photos that see it as background
        in front of the rest of the ship"""
        nin = torch.zeros(len(X), device=DEV); nout = torch.zeros(len(X), device=DEV)
        n = len(self.meta)
        for k0 in range(0, n, chunk):
            ks = torch.arange(k0, min(n, k0 + chunk), device=DEV)
            Xk = torch.einsum("kji,knj->kni", self.mM[ks], X[None] - self.mT[ks][:, None]) if self.flipped else X[None]
            dv = Xk - self.C[ks][:, None]
            dist = dv.norm(dim=-1).clamp(min=1e-6)
            dn = dv / dist[..., None]
            dc = dn - torch.cross(self.rot[ks][:, None].expand_as(dn), dn, dim=-1)
            q = torch.einsum("kij,knj->kni", self.Rw[ks], dc)
            z = q[..., 2]
            zs = torch.where(z > 1e-3, z, torch.ones_like(z))
            u = self.fx[ks, None] * q[..., 0] / zs + self.cx[ks, None]
            v = self.fy[ks, None] * q[..., 1] / zs + self.cy[ks, None]
            jx = torch.floor((u - self.x0[ks, None]) * self.s[ks, None]).long()
            iy = torch.floor((v - self.y0[ks, None]) * self.s[ks, None]).long()
            Wc, Hc = self.Wc[ks, None], self.Hc[ks, None]
            inb = (z > 1e-3) & (jx >= 0) & (jx < Wc) & (iy >= 0) & (iy < Hc)
            flat = self.off[ks, None] + iy.clamp(min=0) * Wc + jx.clamp(min=0)
            flat = torch.where(inb, flat, torch.zeros_like(flat))
            mv = self.mask[flat]
            nin += (inb & (mv >= 128)).sum(0)
            nout += (inb & (mv < 50) & (dist < self.term[flat] - tol_out)).sum(0)
        return nin, nout


# ----------------------------------------------------------------------------------------------- model
class ObjSDF(nn.Module):
    def __init__(self, n_img, lo, hi, init_lo, init_hi, finest=512, log2T=19, feat=15, app=8, env=None, shrink=0.12):
        super().__init__()
        self.env, self.shrink = env, shrink
        lo, hi = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
        self.register_buffer("lo", lo); self.register_buffer("hi", hi)
        self.ext = float((hi - lo).max())
        self.grid = T.HashGrid(16, 2, log2T, 16, finest)
        self.cgrid = T.HashGrid(16, 2, log2T, 16, finest)
        self.g = T.mlp(self.grid.L * 2 + 3, 1 + feat)
        self.c = T.mlp(self.cgrid.L * 2 + feat + 3 + 3 + app, 3, act=nn.ReLU)
        self.app = nn.Embedding(n_img, app); nn.init.zeros_(self.app.weight)
        self.variance = nn.Parameter(torch.tensor(0.3))                 # inv_s = exp(10 v) per metre: 20 at the start
        self.s_floor = 0.0                                              # --s-floor: lower bound on inv_s (1/m)
        il, ih = torch.as_tensor(init_lo, dtype=torch.float32), torch.as_tensor(init_hi, dtype=torch.float32)
        self.register_buffer("ic", (il + ih) / 2); self.register_buffer("ih", (ih - il) / 2)

    def init_sdf(self, X):
        if self.env is not None:
            return self.env.sdf(X) + self.shrink
        q = (X - self.ic).abs() - self.ih
        return q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)

    def geometry(self, X, raw=False):
        q = (X - self.lo) / self.ext
        out = self.g(torch.cat([self.grid(q), q * 2 - 1], -1))
        s = self.init_sdf(X) + out[:, 0]
        if self.env is not None and not raw:                            # the surface stays inside the envelope
            s = torch.maximum(s, self.env.sdf(X))
        return s, out[:, 1:]

    def sdf(self, X):
        return self.geometry(X)[0]

    def sdf_grad(self, X, create_graph=True):
        with torch.enable_grad():
            X = X.detach().requires_grad_(True)
            s, feat = self.geometry(X)
            g = torch.autograd.grad(s, X, torch.ones_like(s), create_graph=create_graph)[0]
        return s, feat, g

    def color(self, X, n, d, feat, ids=None, code=None):
        q = (X - self.lo) / self.ext
        a = self.app(ids) if code is None else code.expand(len(X), -1)
        return torch.sigmoid(self.c(torch.cat([self.cgrid(q), feat, n, d, a], -1)))

    def inv_s(self):
        return torch.exp(self.variance * 10).clamp(max(1e-6, self.s_floor), 1e6)


def render(model, o, d, t0, t1, ids, n_coarse=64, n_up=16, steps=4, up0=16.0, perturb=True, cos_anneal=1.0, color=None,
           create_graph=True):
    """NeuS rendering of the rays o + t d, t in [t0, t1]; color: bool per ray (colour only for those) or None"""
    B = o.shape[0]
    t = torch.linspace(0, 1, n_coarse, device=DEV)[None].expand(B, n_coarse)
    if perturb:
        t = (t + (torch.rand_like(t) - 0.5) / (n_coarse - 1)).clamp(0, 1).sort(-1).values
    z = t0[:, None] + (t1 - t0)[:, None] * t
    with torch.no_grad():
        sdf = model.sdf((o[:, None] + d[:, None] * z[..., None]).reshape(-1, 3)).view(B, -1)
        for i in range(steps):
            nz = T.up_sample(z, sdf, n_up, up0 * 2 ** i)
            ns = model.sdf((o[:, None] + d[:, None] * nz[..., None]).reshape(-1, 3)).view(B, -1)
            z, order = torch.cat([z, nz], -1).sort(-1)
            sdf = torch.gather(torch.cat([sdf, ns], -1), 1, order)
    dists = z[:, 1:] - z[:, :-1]
    dists = torch.cat([dists, (t1[:, None] - z[:, -1:]).clamp(min=1e-4)], -1)        # the last interval ends at t1
    mid = z + dists * 0.5
    pts = (o[:, None] + d[:, None] * mid[..., None]).reshape(-1, 3)
    s, feat, g = model.sdf_grad(pts, create_graph=create_graph)
    if pts.requires_grad: s = s + ((pts - pts.detach()) * g.detach()).sum(-1)        # --mirror: a moved ray moves the distance
    dirs = d[:, None].expand(B, mid.shape[1], 3).reshape(-1, 3)
    true_cos = (dirs * g).sum(-1)
    iter_cos = -(Fn.relu(-true_cos * 0.5 + 0.5) * (1 - cos_anneal) + Fn.relu(-true_cos) * cos_anneal)
    dz = dists.reshape(-1)
    inv_s = model.inv_s()
    pc = torch.sigmoid((s - iter_cos * dz * 0.5) * inv_s)
    nc = torch.sigmoid((s + iter_cos * dz * 0.5) * inv_s)
    alpha = ((pc - nc + 1e-5) / (pc + 1e-5)).view(B, -1).clamp(0, 1)
    w = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-7], -1), -1)[:, :-1]
    out = dict(opacity=w.sum(-1), weights=w, grad=g, depth=(w * mid).sum(-1), pts=pts.detach(), sdf=s, mid=mid)
    if color is not None and bool(color.any()):
        S = mid.shape[1]
        cr = torch.nonzero(color).flatten()
        sel = (cr[:, None] * S + torch.arange(S, device=DEV)[None]).reshape(-1)
        nrm = g[sel] / (g[sel].norm(dim=-1, keepdim=True) + 1e-6)
        rgb = model.color(pts[sel], nrm, dirs[sel], feat[sel], ids[cr][:, None].expand(len(cr), S).reshape(-1)).view(len(cr), S, 3)
        out["rgb"] = (w[cr][..., None] * rgb).sum(1)
        out["rgb_rays"] = cr
    return out


# ----------------------------------------------------------------------------------------------- patches between photos
class Patches:
    """--w-ncc (25 Dec 2026): the crops in grey with their cameras, for T.patch_compare: small patches around a surface place must look alike in other photos"""

    def __init__(self, ph, env, lo, hi, step=0.04):
        self.C, self.W, self.H, self.w, self.h, self.off, self.mask, self.train_ids = ph.C, ph.Wc, ph.Hc, ph.Wc, ph.Hc, ph.off, ph.mask, ph.ids
        self.fx, self.fy, self.cx, self.cy = ph.fx * ph.s, ph.fy * ph.s, (ph.cx - ph.x0) * ph.s, (ph.cy - ph.y0) * ph.s
        self.x0 = self.y0 = torch.zeros_like(ph.Wc); w = ph.rot                                    # the run's own small rotation goes into the camera
        K = torch.zeros(len(w), 3, 3, device=DEV); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -w[:, 2], w[:, 1], w[:, 2], -w[:, 0], -w[:, 1], w[:, 0]
        self.Rt = ph.Rt + K @ ph.Rt; self.Rw = self.Rt.transpose(1, 2)
        self.pix = (ph.rgb.float() @ torch.tensor([0.299, 0.587, 0.114], device=DEV)).round().to(torch.uint8)
        self.lo, self.step = lo.clone(), step; self.n = torch.ceil((hi - lo) / step).long() + 1; self.g = None

    sample = T.GreyPool.sample

    @torch.no_grad()
    def refresh(self, model):
        nx, ny, nz = (int(v) for v in self.n); k = torch.arange(nx * ny * nz, device=DEV)
        P = self.lo + torch.stack([k // (ny * nz), (k // nz) % ny, k % nz], -1).float() * self.step
        self.g = torch.cat([model.sdf(a) for a in P.split(40000)]).clamp(-5, 5)

    def free(self, X, d, start=0.35, far=14.0, n=44, deep=0.1):
        """the part itself does not stand in the way (the rest of the ship does not either where the photo's mask shows the part)"""
        return T.SeenFrom.free(self, X, d, start=0.10, far=float((self.n * self.step).max()), n=40, deep=0.03)


def patch_loss(r, ro, rd, ids, use, pat, best=4, wide=0.33, half=4):
    B = len(ro); s, z, g = r["sdf"].view(B, -1), r["mid"], r["grad"].view(B, -1, 3)
    cr = (s[:, :-1] > 0) & (s[:, 1:] <= 0); i = cr.float().argmax(1); k = torch.nonzero(use & cr.any(1) & (r["opacity"].detach() > 0.5)).squeeze(1)
    if len(k) < 8:
        return torch.zeros((), device=DEV), None
    i, o, d, ids = i[k], ro[k], rd[k], ids[k]; a, b = s[k, i], s[k, i + 1]; f = a / (a - b).clamp(min=1e-9)
    X = o + d * (z[k, i] * (1 - f) + z[k, i + 1] * f)[:, None]; n = g[k, i] * (1 - f[:, None]) + g[k, i + 1] * f[:, None]; n = n / (n.norm(dim=-1, keepdim=True) + 1e-6)
    return T.patch_compare(pat, pat, pat, X, n, d, ids, None, half=half, best=best, wide=wide)


# ----------------------------------------------------------------------------------------------- setup
def setup(o):
    d, ob = M.load_object(o.name)
    run = Path(o.run)
    cams, _ = M.cameras(run, align=o.align)
    V, F = M.load_mesh(run, o.mesh)
    own = M.own_faces(V, F, ob, run, o.mesh)
    Vt = torch.as_tensor(V, device=DEV)
    Ft = torch.as_tensor(F.astype(np.int64), device=DEV)
    keep = torch.as_tensor(~own, device=DEV)
    term = torch.cat([Vt[Ft[keep]].mean(1), Vt[torch.unique(Ft[keep])]])           # the rest of the ship
    del Vt, Ft
    drop = set()
    for f_ in (o.drop.split(",") if o.drop else []):
        if f_ and Path(f_).is_file():
            drop |= {l.strip().split("\t")[0] for l in open(f_, encoding="utf-8") if l.strip() and not l.startswith("#")}
    if drop:
        log(f"{len(drop)} photos left out (--drop {o.drop})")
    ph = Photos(d, ob, cams, term, max_px=o.max_px, drop=drop, tol=o.tol, min_pxm=o.min_pxm, tol_obj=o.tol_obj, masks=o.masks)
    del term
    if getattr(o, "mirror", None):
        assert o.w_ncc == 0, "--mirror does not go with --w-ncc"; J = json.load(open(d / o.mirror, encoding="utf-8")); d2 = d.parent / J["other"]; o2 = argparse.Namespace(**{**vars(o), "name": J["other"], "mirror": None})
        for k in ("align", "drop"): setattr(o2, k, (getattr(o, k) or "").replace(f"/{o.name}/", f"/{J['other']}/") or None)
        ph.twin = J; ph.add_twin(setup(o2)[2], J["M"], J["T"]); del d2
    torch.cuda.empty_cache()
    return d, ob, ph


def model_for(ob, n_img, o):
    lo, hi = np.array(ob["box"][0::2], np.float64), np.array(ob["box"][1::2], np.float64)
    sh = (hi - lo) * o.init_shrink
    env = Shapes(ob["env"]) if ob.get("env") else None
    return ObjSDF(n_img, lo, hi, lo + sh, hi - sh, finest=o.finest, log2T=o.log2T, env=env).to(DEV)


def surface_points(o, d, env, ph=None, box=None, flip=False):
    """--points: measured 3D points on the object (npz with X, sd, inliers; tools_object_tracks.py): position, sd per axis. "ties:<file>": the whole
    ship's checked points, each smoothed over the flat patch around it (tools_tie_planes.py), those inside this object's box"""
    P, S = [], []
    for f in o.points.split(","):
        if f.startswith("ties:"):
            z = np.load(f[5:]); X, eff = z["X"], z["eff"]
            if flip: X = X @ np.array(ph.twin["M"]).T + np.array(ph.twin["T"])      # the twin's own points, flipped over (and back below)
            i = ((X >= box[0]) & (X <= box[1])).all(1); X = X[i].astype(np.float32); sd = np.repeat(eff[i][:, None], 3, 1).astype(np.float32)
        else:
            z = np.load(d / f); X, sd = z["X"].astype(np.float32), z["sd"].astype(np.float32)
        k = np.isfinite(X).all(1) & (sd.max(1) < o.points_sd)
        if "inliers" in z.files:
            k &= z["inliers"] >= o.points_min
        X, sd = torch.as_tensor(X[k], device=DEV), torch.as_tensor(sd[k], device=DEV)
        if env is not None:
            i = env.sdf(X) < -0.01; X, sd = X[i], sd[i]
        if o.points_mask and ph is not None and len(X):                          # the photos that see it must see it on the object
            nin, nout = ph.votes(X); i = (nin >= 3) & (nin > 1.5 * nout); log(f"{f}: {int((~i).sum())} of {len(X)} points lie outside the object's masks"); X, sd = X[i], sd[i]
        log(f"{f}: {len(X)} surface points (sd < {100 * o.points_sd:.0f} cm in every direction, {o.points_min}+ photos, inside the envelope)")
        P.append(X); S.append(sd)
    return P, S


def warm_start(model, o, d, names):
    """--init: the weights of an earlier run of the same object; the per-photo codes go by photo name"""
    ck = torch.load(d / o.init, map_location=DEV, weights_only=False); st, own = dict(ck["model"]), model.state_dict()
    code = own["app.weight"].clone(); idx = {n: i for i, n in enumerate(ck["names"])}; n_ = 0
    for i, n in enumerate(names):
        if n in idx:
            code[i] = st["app.weight"][idx[n]]; n_ += 1
    st["app.weight"] = code; bad = [k for k in own if k not in st or st[k].shape != own[k].shape]
    if bad:
        raise SystemExit(f"--init {o.init} does not fit this run: {bad}")
    model.load_state_dict({k: st[k] for k in own})
    log(f"started from {o.init} (iteration {ck['iteration']}), {n_} of {len(names)} photo codes kept")


def train(o):
    from tools_gpu_gentle import gentle
    log("other programs go first on the GPU: " + gentle())
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    d, ob, ph = setup(o)
    out = d / o.tag; out.mkdir(exist_ok=True)
    fh = open(out / "train.log", "a", encoding="utf-8")
    log(f"object {o.name}, box {ob['box']}, {len(ph.meta)} photos; " + " ".join(f"--{k.replace('_', '-')} {v}" for k, v in vars(o).items()
                                                                          if k not in ("cmd", "name")), fh=fh)
    model = model_for(ob, len(ph.meta), o)
    if o.init:
        warm_start(model, o, d, [m_["name"] for m_ in ph.meta])
    pts = surface_points(o, d, model.env, ph, np.array(ob["box"], float).reshape(3, 2).T) if o.points else None; n_own = len(pts[0]) if pts else 0
    twin_w = None
    if ph.flipped:                                              # --mirror: the twin's exact place against this one is learned along
        twin_w = nn.Parameter(torch.zeros(6, device=DEV))
        if pts:
            P2, S2 = surface_points(o, d, model.env, ph, np.array(ob["box"], float).reshape(3, 2).T, flip=True)
            with torch.no_grad(): back = [(P - ph.mT[-1]) @ ph.mM[-1] for P in P2]
            pts[0].extend(back); pts[1].extend(S2)

    def place(k):                                               # the drawn points, those of the twin flipped to here
        return torch.cat([a[i] if j < n_own else ph.flip(a[i], twin_w) for j, (a, i) in enumerate(zip(pts[0], k))])
    grids = [model.grid.emb, model.cgrid.emb]
    nets = [p for n, p in model.named_parameters() if not n.endswith(".emb") and n != "variance"]
    opt = torch.optim.Adam([dict(params=grids, lr=1e-2), dict(params=nets, lr=1e-3), dict(params=[model.variance], lr=1e-3)],
                           betas=(0.9, 0.99), eps=1e-15)
    if twin_w is not None: opt.add_param_group(dict(params=[twin_w], lr=o.mirror_lr))
    base_lr = [g["lr"] for g in opt.param_groups]; m0 = (ph.mM[-1].clone(), ph.mT[-1].clone())

    def twin_moved():
        R = ph.mM[-1] @ m0[0].T; a = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2; q = (ph.mM[-1] @ m0[0].T @ (ph.mid - m0[1]) + ph.mT[-1] - ph.mid)
        return "twin moved " + ", ".join(f"{100 * v:+.1f}" for v in q.tolist()) + " cm, turned " + ", ".join(f"{math.degrees(v):+.2f}" for v in a.tolist()) + " deg"
    lo, hi = model.lo, model.hi
    faces = [k for k in range(6) if k != 4]                     # box faces the object must not touch (not the floor)
    env = model.env; pat = Patches(ph, env, lo, hi) if o.w_ncc > 0 else None; like = []
    t0_ = time.time()
    sf = [float(v) for v in o.s_floor.split(",")] if o.s_floor else None
    lv0 = 4
    if pts is not None and o.warm > 0:                          # head start: shape from the measured points alone, no photos
        lv0 = o.warm_level; wopt = torch.optim.Adam([dict(params=[model.grid.emb], lr=1e-2), dict(params=list(model.g.parameters()), lr=1e-3)] + ([dict(params=[twin_w], lr=o.mirror_lr)] if twin_w is not None else []), betas=(0.9, 0.99), eps=1e-15)
        for it in range(1, o.warm + 1):
            model.grid.n_active = model.cgrid.n_active = min(lv0, 5 + 8 * it // o.warm)
            for g, b in zip(wopt.param_groups, (1e-2, 1e-3, o.mirror_lr)):
                g["lr"] = b * min(1.0, it / 100) * 0.2 ** (it / o.warm)
            k = [torch.randint(len(a), (8192,), device=DEV) for a in pts[0]]
            Xp, Sp = place(k), torch.cat([a[i] for a, i in zip(pts[1], k)])
            sp, _, gp = model.sdf_grad(Xp); sp = sp + ((Xp - Xp.detach()) * gp.detach()).sum(-1); gn = gp.norm(dim=-1); g_ = gp.detach() / (gn.detach()[:, None] + 1e-6)
            w = 1 / (1 + ((g_ * Sp).norm(dim=-1) / 0.02) ** 2); c = 0.05 + 0.35 * max(0.0, 1 - it / (0.6 * o.warm)); a = sp.abs()
            l_p = (w * c * a / (a + c)).sum() / w.sum()
            Xe = torch.cat([env.points(8192) if env else lo + torch.rand(8192, 3, device=DEV) * (hi - lo), Xp + 0.06 * torch.randn_like(Xp)])
            _, _, ge = model.sdf_grad(Xe); l_e = ((ge.norm(dim=-1) - 1) ** 2).mean() + ((gn - 1) ** 2).mean()
            _, _, g2 = model.sdf_grad(Xp[:8192].detach() + o.warm_smooth_r * torch.randn_like(Xp[:8192])); l_s = ((g2 / (g2.norm(dim=-1, keepdim=True) + 1e-6) - gp[:8192] / (gn[:8192, None] + 1e-6)) ** 2).sum(-1).mean()
            with torch.no_grad():
                Pc = env.points(8192) if env else lo + torch.rand(8192, 3, device=DEV) * (hi - lo); nin, nout = ph.votes(Pc); outp = (nout >= o.carve_min) & (nout >= o.carve_frac * (nin + nout))
            l_c = Fn.relu(0.02 - model.sdf(Pc[outp])).mean() if outp.any() else torch.zeros((), device=DEV)
            (l_p + 0.05 * l_e + 1.0 * l_c + o.warm_smooth * l_s).backward(); wopt.step(); wopt.zero_grad(set_to_none=True)
            if twin_w is not None and it % 50 == 0: ph.settle(twin_w.data)
            if it % max(1, o.warm // 6) == 0:
                with torch.no_grad():
                    q = [float(model.sdf(a[torch.randint(len(a), (20000,), device=DEV)] if j < n_own else ph.flip(a[torch.randint(len(a), (20000,), device=DEV)])).abs().median()) for j, a in enumerate(pts[0])]
                log(f"head start {it:4d}/{o.warm}: points {l_p.item():.4f} (median distance " + " / ".join(f"{100 * v:.1f}" for v in q) + f" cm)  eik {l_e.item():.4f}  carve {l_c.item():.5f}  smooth {l_s.item():.3f}  {(time.time() - t0_) / 60:.1f} min  " + (twin_moved() if twin_w is not None else ""), fh=fh)
        opt.zero_grad(set_to_none=True); del wopt; t0_ = time.time()
    for it in range(1, o.iters + 1):
        if sf:
            model.s_floor = sf[0] * (sf[1] / sf[0]) ** min(1.0, it / (0.8 * o.iters))
        f = min(1.0, it / 300) * 0.1 ** (it / o.iters)
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * f
        lv = min(16, lv0 + it // o.level_every)
        model.grid.n_active = lv; model.cgrid.n_active = lv
        cos_anneal = min(1.0, it / min(2000, 0.3 * o.iters))
        ids, flat = ph.sample(o.images, o.rays)
        ro, rd = ph.rays(ids, flat)
        if twin_w is not None:
            tw_ = ph.is_twin[ids][:, None]; ro, rd = torch.where(tw_, nudge(ro, twin_w, ph.mid), ro), torch.where(tw_, nudge(rd, twin_w, ph.mid, True), rd)
        rgb = ph.rgb[flat].float() / 255
        m = ph.mask[flat].float() / 255
        with torch.no_grad(): t0, t1, hit = env.rays(ro, rd) if env else T.ray_box(ro, rd, lo, hi)
        obj = m >= 0.5
        tend = torch.minimum(t1, ph.term[flat] + torch.where(obj, ph.tol + ph.foot[ids] + ph.tol_obj, torch.zeros_like(t1)))
        ok = hit & (tend > t0 + 0.02)
        ro, rd, t0, tend, ids, rgb, m, obj = ro[ok], rd[ok], t0[ok], tend[ok], ids[ok], rgb[ok], m[ok], obj[ok]
        r = render(model, ro, rd, t0, tend, ids, n_coarse=o.coarse, n_up=o.up, steps=o.up_steps, cos_anneal=cos_anneal, color=obj)
        op = r["opacity"].clamp(1e-4, 1 - 1e-4)
        l_mask = Fn.binary_cross_entropy(op, m)
        l_rgb = torch.zeros((), device=DEV)
        if "rgb" in r:
            cr = r["rgb_rays"]
            pred = r["rgb"] / op.detach()[cr, None].clamp(min=0.05)
            err = torch.sqrt((pred - rgb[cr]) ** 2 + 1e-4).sum(-1)
            wcol = op.detach()[cr]
            l_rgb = (err * wcol).sum() / wcol.sum().clamp(min=1)
        l_ncc = torch.zeros((), device=DEV)                          # small patches at the surface look alike in the other photos
        if pat is not None and it >= o.ncc_start:
            if pat.g is None or it % 250 == 0:
                pat.refresh(model)
            l_ncc, inf_ = patch_loss(r, ro, rd, ids, obj, pat); like.append((inf_["ncc"], inf_["n"]) if inf_ else (0.0, 0)); l_ncc = l_ncc * min(1.0, (it - o.ncc_start + 1) / 300)
        # eikonal at the ray samples and at random points in the box
        Pr = env.points(o.eik) if env else lo + torch.rand(o.eik, 3, device=DEV) * (hi - lo)
        _, _, gr = model.sdf_grad(Pr)
        l_eik = ((r["grad"].norm(dim=-1) - 1) ** 2).mean() + ((gr.norm(dim=-1) - 1) ** 2).mean()
        # carving: points that enough photos see as background in front of the rest of the ship are outside
        l_carve = torch.zeros((), device=DEV)
        if it >= o.carve_start:
            with torch.no_grad():
                Pc = env.points(o.carve) if env else lo + torch.rand(o.carve, 3, device=DEV) * (hi - lo)
                cand = r["pts"][r["weights"].reshape(-1) > 0.02]
                if len(cand) > o.carve // 2:
                    cand = cand[torch.randperm(len(cand), device=DEV)[:o.carve // 2]]
                Pc = torch.cat([Pc, cand])
                nin, nout = ph.votes(Pc)
                outp = (nout >= o.carve_min) & (nout >= o.carve_frac * (nin + nout))
            if outp.any():
                l_carve = Fn.relu(0.01 - model.sdf(Pc[outp])).mean()
        # the object stays inside the box, except at its floor
        k = torch.tensor(faces, device=DEV)[torch.randint(len(faces), (o.wall,), device=DEV)]
        Pw = lo + torch.rand(o.wall, 3, device=DEV) * (hi - lo)
        ax = k // 2
        Pw[torch.arange(o.wall, device=DEV), ax] = torch.where(k % 2 == 0, lo[ax], hi[ax])
        if env:                                                 # ... and inside its envelope, except at the deck
            Pw = env.points(o.wall, surface=True)
            Pw = Pw[(env.sdf(Pw) > -0.02) & (Pw[:, 2] > lo[2] + 0.10)]
        l_wall = Fn.relu(0.03 - model.geometry(Pw, raw=True)[0]).mean()
        # normal smoothness on the rendered surface
        l_smooth = torch.zeros((), device=DEV)
        if o.w_smooth > 0:
            with torch.no_grad():
                good = r["opacity"] > 0.5
                ps = ro[good] + rd[good] * (r["depth"][good] / r["opacity"][good])[:, None]
                ps = ps[:4096]
                e = torch.randn_like(ps); e = e / e.norm(dim=-1, keepdim=True) * (o.smooth_r if not o.smooth_robust else 0.04 + 0.11 * torch.rand(len(ps), 1, device=DEV))
            if len(ps):
                _, _, g1 = model.sdf_grad(ps); _, _, g2 = model.sdf_grad(ps + e)
                n1 = g1 / (g1.norm(dim=-1, keepdim=True) + 1e-6); n2 = g2 / (g2.norm(dim=-1, keepdim=True) + 1e-6)
                l_smooth = ((n1 - n2) ** 2).sum(-1); l_smooth = (torch.sqrt(l_smooth + o.smooth_robust ** 2) - o.smooth_robust).mean() if o.smooth_robust else l_smooth.mean()
        # measured points lie on the surface; each counts by its error along the surface normal, far-off ones hardly pull
        l_pts = torch.zeros((), device=DEV)
        if pts is not None and it >= o.points_start:
            k = [torch.randint(len(a), (1024,), device=DEV) for a in pts[0]]                                  # the same number from every file
            Xp, Sp = place(k), torch.cat([a[i] for a, i in zip(pts[1], k)])
            sp, _, gp = model.sdf_grad(Xp); sp = sp + ((Xp - Xp.detach()) * gp.detach()).sum(-1); gp = gp.detach(); gp = gp / (gp.norm(dim=-1, keepdim=True) + 1e-6)
            w = 1 / (1 + ((gp * Sp).norm(dim=-1) / 0.02) ** 2)
            c = 0.06 + 0.24 * max(0.0, 1 - (it - o.points_start) / (0.35 * o.iters)); a = sp.abs()
            l_pts = (w * c * a / (a + c)).sum() / w.sum()
        p_fade = 1.0
        if o.points_fade:                                       # the points give the rough shape; later the photos decide
            a_, b_ = (float(v) for v in o.points_fade.split(",")); p_fade = 1 + (b_ - 1) * min(1.0, it / (a_ * o.iters))
        loss = (l_rgb + o.w_mask * l_mask + o.w_eik * l_eik + o.w_carve * l_carve + o.w_wall * l_wall + o.w_smooth * l_smooth
                + o.w_points * p_fade * l_pts + o.w_ncc * l_ncc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if twin_w is not None and it % 50 == 0: ph.settle(twin_w.data)
        if it % 100 == 0 or it == 1:
            log(f"it {it:5d}  loss {loss.item():.4f}  rgb {l_rgb.item():.4f}  mask {l_mask.item():.4f}  eik {l_eik.item():.4f}  "
                f"carve {l_carve.item():.5f}  wall {l_wall.item():.5f}  smooth {l_smooth.item():.4f}  points {l_pts.item():.4f}  " + (f"patches alike {sum(a * b for a, b in like) / max(1, sum(b for _, b in like)):.3f} ({sum(b for _, b in like) // len(like)} a step)  " if like else "") + f"inv_s {model.inv_s().item():.0f}/m  "
                f"levels {lv}  rays {len(ids)} ({int(obj.sum())} object)  gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB  "
                f"{(time.time() - t0_) / 60:.1f} min  " + (twin_moved() if twin_w is not None else ""), fh=fh)
            torch.cuda.reset_peak_memory_stats(); like = []
        if it % o.save_every == 0 or it == o.iters:
            torch.save(dict(model=model.state_dict(), names=[m_["name"] for m_ in ph.meta], box=ob["box"], env=ob.get("env"), iteration=it,
                            args=vars(o), s_floor=model.s_floor, twin=dict(other=ph.twin["other"], M=ph.mM[-1].tolist(), T=ph.mT[-1].tolist()) if twin_w is not None else None), out / "model.pt")
    log(f"saved {out / 'model.pt'}", fh=fh)


def load_model(o, d, ob):
    ck = torch.load(d / o.tag / "model.pt", map_location=DEV, weights_only=False)
    a = argparse.Namespace(**{**vars(o), **{k: v for k, v in ck["args"].items() if k in ("init_shrink", "finest", "log2T")}})
    ob = dict(ob, env=ck["env"]) if "env" in ck else {k: v for k, v in ob.items() if k != "env"}       # runs before v3 had none
    model = model_for(ob, len(ck["names"]), a)
    model.load_state_dict(ck["model"]); model.eval()
    model.s_floor = float(ck.get("s_floor", 0.0))
    return model, ck


def check(o):
    """per-photo IoU of the rendered outline with the SAM mask over the pixels that count (object pixels and background
    pixels with some box in front of the rest of the ship), every --check-step crop pixel; overlay sheets"""
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    d, ob, ph = setup(o)
    model, ck = load_model(o, d, ob)
    out = d / o.tag; (out / "sheets").mkdir(exist_ok=True)
    trained = set(ck["names"])
    idx_of = {n: i for i, n in reversed(list(enumerate(ck["names"])))}
    rows, tiles = [], []
    for k, m_ in enumerate(ph.meta):
        Wc, Hc, off = m_["Wc"], m_["Hc"], m_["off"]
        st = max(1, int(o.check_step))
        jj, ii = np.meshgrid(np.arange(0, Wc, st), np.arange(0, Hc, st))
        flat = torch.as_tensor((ii * Wc + jj).reshape(-1) + off, device=DEV)
        ids = torch.full((len(flat),), k, dtype=torch.long, device=DEV)
        ro, rd = ph.rays(ids, flat)
        t0, t1, hit = model.env.rays(ro, rd) if model.env else T.ray_box(ro, rd, model.lo, model.hi)
        mm = ph.mask[flat]
        hit = hit & ((mm >= 128) | (mm < 50))                            # not the unknown pixels
        obj = mm >= 128
        tend = torch.minimum(t1, ph.term[flat] + torch.where(obj, ph.tol + ph.foot[ids] + ph.tol_obj, torch.zeros_like(t1)))
        ok = hit & (tend > t0 + 0.02)
        opv = torch.zeros(len(flat), device=DEV)
        sel = torch.nonzero(ok).flatten()
        aid = torch.full((len(flat),), idx_of.get(m_["name"], 0), dtype=torch.long, device=DEV)
        for c0 in range(0, len(sel), 2048):
            s_ = sel[c0:c0 + 2048]
            r = render(model, ro[s_], rd[s_], t0[s_], tend[s_], aid[s_], n_coarse=o.coarse, n_up=o.up, steps=o.up_steps,
                       perturb=False, color=None, create_graph=False)
            opv[s_] = r["opacity"].detach()
        pred = (opv > 0.5) & ok
        gt = obj & ok
        inter, union = int((pred & gt).sum()), int((pred | gt).sum())
        iou = inter / max(1, union)
        rows.append(dict(photo=("flipped " if m_.get("twin") else "") + m_["name"], scene=M.scene_of(m_["name"]), trained=int(m_["name"] in trained), iou=round(iou, 3),
                         mask_px=int(gt.sum()), model_px=int(pred.sum()), extra=int((pred & ~gt).sum()), missing=int((gt & ~pred).sum()),
                         px_per_m=round(m_["pxm"], 1)))
        # overlay tile: SAM mask outline red, model outline green, background pixels behind the rest of the ship dimmed
        hh, ww = ii.shape
        img = ph.rgb[flat].view(hh, ww, 3).cpu().numpy()[:, :, ::-1].copy()
        okn = ok.view(hh, ww).cpu().numpy()
        img[~okn] = (img[~okn] * 0.45).astype(np.uint8)
        sc_ = 300 / max(hh, ww)
        img = cv2.resize(img, (max(1, round(ww * sc_)), max(1, round(hh * sc_))), interpolation=cv2.INTER_NEAREST)
        for msk, col in ((gt, (0, 0, 255)), (pred, (0, 255, 0))):
            mk = cv2.resize(msk.view(hh, ww).cpu().numpy().astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, col, 1)
        tile = np.full((324, 300, 3), 32, np.uint8)
        tile[24:24 + img.shape[0], :img.shape[1]] = img
        cv2.putText(tile, m_["name"][:46], (2, 10), 0, 0.34, (255, 255, 255), 1)
        cv2.putText(tile, f"IoU {iou:.2f}  {m_['pxm']:.0f} px/m", (2, 21), 0, 0.36, (0, 255, 0) if iou >= 0.7 else (0, 128, 255) if iou >= 0.5 else (0, 0, 255), 1)
        tiles.append((iou, tile))
    rows.sort(key=lambda r: r["iou"])
    with open(out / "iou.csv", "w", newline="", encoding="utf-8") as fh_:
        wr = csv.DictWriter(fh_, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    ious = np.array([r["iou"] for r in rows])
    log(f"IoU per photo: median {np.median(ious):.3f}, p10 {np.percentile(ious, 10):.3f}, {int((ious < 0.5).sum())} below 0.5, "
        f"{int((ious < 0.7).sum())} below 0.7 of {len(ious)}; worst: " + ", ".join(f"{r['photo'][:40]} {r['iou']:.2f}" for r in rows[:12]))
    tiles.sort(key=lambda t: t[0])
    tl = [t for _, t in tiles]
    per = 30
    for k in range(0, len(tl), per):
        part = tl[k:k + per]
        part += [np.zeros_like(tl[0])] * ((-len(part)) % 6)
        sheet = np.vstack([np.hstack(part[i:i + 6]) for i in range(0, len(part), 6)])
        f_ = out / "sheets" / f"check_{k // per}.jpg"
        cv2.imwrite(str(f_), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    log(f"wrote {out / 'iou.csv'} and {len(range(0, len(tl), per))} sheets in {out / 'sheets'} (worst first)")


@torch.no_grad()
def shape_sdf(q, X, Y, Z):
    """signed distance (negative inside) of one finishing shape on the grid lines X, Y, Z -> (len X, len Y, len Z)
    box [x0,x1,y0,y1,z0,z1] | prism [[x,z],...] with y [y0,y1] | bar [x,y,z,x,y,z] with r (round, flat ends); "but": shapes left out of it"""
    def slab(d2, lo, hi, C, axis):
        a = (C - (lo + hi) / 2).abs() - (hi - lo) / 2; a = a.view([-1 if k == axis else 1 for k in range(3)])
        return torch.maximum(d2, a) if d2 is not None else a
    if "box" in q:
        b = q["box"]; f = torch.stack(torch.broadcast_tensors(*[slab(None, b[2 * k], b[2 * k + 1], C, k) for k, C in enumerate((X, Y, Z))]), -1)
        f = f.clamp(min=0).norm(dim=-1) + f.max(-1).values.clamp(max=0)
    elif "prism" in q:
        P = torch.tensor(q["prism"], dtype=torch.float32, device=DEV); a, b = P, P.roll(-1, 0); g = torch.stack(torch.meshgrid(X, Z, indexing="ij"), -1); e = b - a
        w = g[:, :, None] - a; t = ((w * e).sum(-1) / (e * e).sum(-1)).clamp(0, 1); dist = (w - t[..., None] * e).norm(dim=-1).min(-1).values
        c1, c2 = g[:, :, None, 1] >= a[:, 1], g[:, :, None, 1] < b[:, 1]; cr = e[:, 0] * w[..., 1] - e[:, 1] * w[..., 0]
        wind = ((c1 & c2 & (cr > 0)).int() - (~c1 & ~c2 & (cr < 0)).int()).sum(-1); f = torch.where(wind != 0, -dist, dist)[:, None, :]
        y = ((Y - sum(q["y"]) / 2).abs() - (q["y"][1] - q["y"][0]) / 2)[None, :, None]; f, y = torch.broadcast_tensors(f, y); f = torch.hypot(f.clamp(min=0), y.clamp(min=0)) + torch.maximum(f, y).clamp(max=0)
    else:
        A, B = (torch.tensor(q["bar"][k:k + 3], dtype=torch.float32, device=DEV) for k in (0, 3)); L = (B - A).norm(); u = (B - A) / L
        w = torch.stack(torch.meshgrid(X, Y, Z, indexing="ij"), -1) - A; t = w @ u; rad = (w - t[..., None] * u).norm(dim=-1) - q["r"]; ax = (t - L / 2).abs() - L / 2
        f = torch.hypot(rad.clamp(min=0), ax.clamp(min=0)) + torch.maximum(rad, ax).clamp(max=0)
    for b in q.get("but", []):
        f = torch.maximum(f, -shape_sdf(b, X, Y, Z))
    return f


def finish(G, xs, ys, zs, ops, smooth=0.0):
    """object.json "finish": shapes measured in the photos, applied to the trained field when it is meshed. "cut" clears what the
    photos show to be air (blobs where no photo looks), "add" closes parts they show to be solid; in this order."""
    if smooth > 0:
        r = max(1, int(math.ceil(2.5 * smooth))); k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=DEV) / smooth) ** 2); k = k / k.sum()
        for a in range(3):
            sh = [1, 1, 1, 1, 1]; sh[2 + a] = -1; pad = [0] * 6; pad[2 * (2 - a)] = pad[2 * (2 - a) + 1] = r; G = Fn.conv3d(Fn.pad(G[None, None], pad, mode="replicate"), k.view(sh))[0, 0]
    for i in range(0, len(xs), 48):
        X = xs[i:i + 48]; g = G[i:i + 48]
        for q in ops:
            f = shape_sdf(q, X, ys, zs) - 3e-4; g = torch.maximum(g, -f) if q["op"] == "cut" else torch.minimum(g, f)
        G[i:i + 48] = g
    return G


@torch.no_grad()
def mesh(o):
    d, ob = M.load_object(o.name)
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    model, ck = load_model(o, d, ob)
    lo, hi = model.lo.cpu().numpy(), model.hi.cpu().numpy()
    st = o.step
    xs, ys, zs = (torch.arange(float(lo[a]), float(hi[a]) + 1e-6, st, device=DEV) for a in range(3))
    nx, ny, nz = len(xs), len(ys), len(zs)
    G = torch.empty(nx, ny, nz, device=DEV)
    for i in range(nx):
        P = torch.stack(torch.meshgrid(xs[i:i + 1], ys, zs, indexing="ij"), -1).reshape(-1, 3)
        G[i] = torch.cat([model.sdf(P[k:k + 262144]) for k in range(0, len(P), 262144)]).view(ny, nz)
    if o.finish and ob.get("finish"):
        G = finish(G, xs, ys, zs, ob["finish"], o.smooth); log(f"finished with {sum(q['op'] == 'cut' for q in ob['finish'])} cleared and {sum(q['op'] == 'add' for q in ob['finish'])} closed shapes (object.json), smoothing {o.smooth} cells")
    # one cell of air all round, so the mesh is closed where the object stands on the box floor (a pedestal on the deck)
    G = Fn.pad(G[None, None], (1, 1, 1, 1, 1, 1), mode="constant", value=st)[0, 0]
    V, F = marching_tets(G, torch.tensor([float(lo[0]) - st, float(lo[1]) - st, float(lo[2]) - st], device=DEV), st)
    log(f"mesh: {len(V)} vertices, {len(F)} faces at {st * 100:.1f} cm")
    V, F, info = T.drop_loose(V, F, o.min_piece)
    log(info)
    # vertex colours: the colour network with the mean appearance code, seen along the normal
    out = []
    Vt = torch.as_tensor(V, dtype=torch.float32, device=DEV)
    code = model.app.weight.mean(0, keepdim=True)
    for k in range(0, len(Vt), 100_000):
        p = Vt[k:k + 100_000]
        s, feat, g = model.sdf_grad(p, create_graph=False)
        n = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        out.append(model.color(p, n, -n, feat, code=code))
    rgb = (torch.cat(out).cpu().numpy() * 255).round().astype(np.uint8)
    name = o.out or "object_mesh"
    T.write_obj(d / o.tag / f"{name}.obj", V, F)
    np.save(d / o.tag / f"{name}_colors.npy", rgb)
    log(f"wrote {d / o.tag / (name + '.obj')}: bbox {np.round(V.min(0), 2)} - {np.round(V.max(0), 2)}")


@torch.no_grad()
def marching_tets(G, org, step):
    """marching tetrahedra on the grid G (nx, ny, nz; negative inside) with voxel [0,0,0] at org; V (metres), F"""
    nx, ny, nz = G.shape
    tab = T.tet_table()
    off = T.OFF8.to(DEV)
    Vs, keys_all = [], []
    stride = torch.tensor([ny * nz, nz, 1], device=DEV)
    for i0 in range(0, nx - 1, 32):
        i1 = min(nx - 1, i0 + 32)
        sub = G[i0:i1 + 1]
        corners = torch.stack([sub[a:a + i1 - i0, b:b + ny - 1, c:c + nz - 1] for a, b, c in off.tolist()], -1)
        cell = (corners.min(-1).values < 0) & (corners.max(-1).values >= 0)
        ci = torch.nonzero(cell)
        if len(ci) == 0:
            continue
        ci[:, 0] += i0
        cv = ci[:, None, :] + off[None]
        vid = (cv * stride).sum(-1)
        val = G[cv[..., 0], cv[..., 1], cv[..., 2]]
        tv = torch.tensor(T.TETS, device=DEV)
        tvid = vid[:, tv].reshape(-1, 4); tval = val[:, tv].reshape(-1, 4); tco = cv[:, tv].reshape(-1, 4, 3)
        code = ((tval < 0).long() * torch.tensor([1, 2, 4, 8], device=DEV)).sum(-1)
        keep = (code > 0) & (code < 15)
        tvid, tval, tco, code = tvid[keep], tval[keep], tco[keep], code[keep]
        tri = tab[code]
        tidx = torch.nonzero(tri[:, :, 0, 0] >= 0)
        e = tri[tidx[:, 0], tidx[:, 1]]
        t_of = tidx[:, 0]
        ga = torch.gather(tvid[t_of], 1, e[..., 0]); gb = torch.gather(tvid[t_of], 1, e[..., 1])
        va = torch.gather(tval[t_of], 1, e[..., 0]); vb = torch.gather(tval[t_of], 1, e[..., 1])
        ar = torch.arange(len(t_of), device=DEV)[:, None]
        ca = tco[t_of][ar, e[..., 0]].float(); cb = tco[t_of][ar, e[..., 1]].float()
        tt = (va / (va - vb)).clamp(0, 1)[..., None]
        pos = ca + (cb - ca) * tt
        a_, b_ = torch.minimum(ga, gb), torch.maximum(ga, gb)
        keys = a_ * (nx * ny * nz) + b_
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
    return (V * step + org).cpu().numpy(), F.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "check", "mesh"])
    ap.add_argument("name")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--run", default="work-rs-data2/shipsdf/run31")
    ap.add_argument("--mesh", default="sdf_recess7_obj", help="the run's mesh: the rest of the ship (occluders, background)")
    ap.add_argument("--align", help="align.json of tools_object_align.py: only its photos, with their cameras corrected at the object")
    ap.add_argument("--masks", default="masks", help="mask folder (masks_parts: tools_object_masks.py parts)")
    ap.add_argument("--drop", help="comma list of files with photo names (first column) to leave out")
    ap.add_argument("--mirror", help="json of tools_part_mirror.py in the object's folder: the photos of the same part on the ship's other side count too, flipped")
    ap.add_argument("--mirror-lr", type=float, default=5e-4, help="how fast the twin's place is learned (0 = keep it)")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--images", type=int, default=24); ap.add_argument("--rays", type=int, default=64)
    ap.add_argument("--coarse", type=int, default=64); ap.add_argument("--up", type=int, default=16)
    ap.add_argument("--up-steps", type=int, default=4)
    ap.add_argument("--max-px", type=float, default=900, help="longest side of a photo's crop around the box (px)")
    ap.add_argument("--tol-obj", type=float, default=0.15, help="m: object rays end this far behind the first surface of the rest of the ship")
    ap.add_argument("--min-pxm", type=float, default=10, help="leave out photos with fewer pixels per metre at the object")
    ap.add_argument("--tol", type=float, default=0.12, help="m: background rays stop this far (plus two pixels) before the rest of the ship")
    ap.add_argument("--finest", type=int, default=512, help="finest hash-grid resolution over the box's longest side")
    ap.add_argument("--log2T", type=int, default=19)
    ap.add_argument("--init-shrink", type=float, default=0.12, help="starting shape: the box shrunk by this share per side")
    ap.add_argument("--level-every", type=int, default=400)
    ap.add_argument("--s-floor", default="", help="a,b: inv_s at least a/m at the start rising to b/m at 80 %% of the run (sharper surface)")
    ap.add_argument("--w-mask", type=float, default=0.5); ap.add_argument("--w-eik", type=float, default=0.1)
    ap.add_argument("--w-carve", type=float, default=1.0); ap.add_argument("--carve", type=int, default=8192)
    ap.add_argument("--carve-start", type=int, default=500)
    ap.add_argument("--carve-min", type=int, default=3, help="carving: at least this many photos see the point as background")
    ap.add_argument("--carve-frac", type=float, default=0.4, help="... and at least this share of the photos that see it")
    ap.add_argument("--w-wall", type=float, default=1.0); ap.add_argument("--wall", type=int, default=4096)
    ap.add_argument("--w-ncc", type=float, default=0.0, help="small patches compared between photos at the surface, weight"); ap.add_argument("--ncc-start", type=int, default=600)
    ap.add_argument("--smooth-robust", type=float, default=0.0, help="as in tools_shipsdf.py: every bend above this size is pulled equally, places 4 to 15 cm apart")
    ap.add_argument("--w-smooth", type=float, default=0.02); ap.add_argument("--smooth-r", type=float, default=0.01)
    ap.add_argument("--eik", type=int, default=4096)
    ap.add_argument("--points", help="comma list of npz files in the object folder with measured surface points (X, sd, inliers)")
    ap.add_argument("--w-points", type=float, default=0.5); ap.add_argument("--points-start", type=int, default=400)
    ap.add_argument("--points-sd", type=float, default=0.10, help="leave out points with a larger sd in any direction (m)")
    ap.add_argument("--points-min", type=int, default=3, help="leave out points seen in fewer photos")
    ap.add_argument("--warm", type=int, default=0, help="steps that fit the shape to the --points alone before the photos come in")
    ap.add_argument("--warm-level", type=int, default=10, help="grid levels of the head start"); ap.add_argument("--warm-smooth", type=float, default=0.01); ap.add_argument("--warm-smooth-r", type=float, default=0.03)
    ap.add_argument("--points-fade", default="", help="a,b: the points' weight falls to b times by the share a of the run"); ap.add_argument("--points-mask", action="store_true", help="only points that the photos see on the object")
    ap.add_argument("--init", help="start from this model.pt (path in the object folder) of an earlier run")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--gpu-frac", type=float, default=0.35)
    ap.add_argument("--check-step", type=int, default=1, help="check: every n-th crop pixel")
    ap.add_argument("--step", type=float, default=0.01, help="mesh: grid step (m)")
    ap.add_argument("--min-piece", type=float, default=0.02, help="mesh: drop loose pieces smaller than this share")
    ap.add_argument("--out", help="mesh: file name (default object_mesh)")
    ap.add_argument("--raw", dest="finish", action="store_false", help="mesh: the trained field as it is, without object.json's finish")
    ap.add_argument("--smooth", type=float, default=0.8, help="mesh, with finish: smoothing first (grid cells)")
    o = ap.parse_args()
    {"train": train, "check": check, "mesh": mesh}[o.cmd](o)


if __name__ == "__main__":
    main()
