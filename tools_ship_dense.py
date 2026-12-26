"""Many extra surface points in the detailed areas, found by laying small picture patches of different photos over each other.  (25 Dec 2026)

For full-size pixels that look into a detailed area (zone_rays.npz of tools_shipsdf_zones.py): every depth along the pixel's line of sight inside the
area is tried. The 9 x 9 pixels around it are laid on a plane through that place (a side wall, a bulkhead, a deck, or facing the photo) and looked up
in up to 10 other photos. A depth counts only if the best 5 look alike (--alike) and clearly better than at every other depth (--ahead); then rays of
at least --agree other photos, one of them from another video, must have found the same place (within --near). Nothing is taken from a model except
where to start looking. The result is a point set like those of tools_ship_points.py.

  sweep  <out dir>  [--per 120] [--dev cpu] [--zones a,b] [--n 0]     all rays, one npz with the best and second best depth of each
  points <out dir>  [--alike .7] [--ahead .05] [--agree 3]   the checked points; prints how well they hit held-back points
On a computer with many processors (the server): prepare <out dir> chooses the pixels once and writes slim copies of what the search needs; then
sweep <out dir> --dev cpu --threads 1 --chunk 80 --part 0/88 ... 87/88 at the same time, each its share; points --workers 40. --areas <json>: more areas than the 19 of
tools_shipsdf_zones.py ({name: {box: [x0, x1, y0, y1, z0, z1], front, back, per}}); --run / --pool / --prior: which run to start from.
"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import tools_shipsdf as T
import tools_ship_points as SP

RUN = "work-rs-data2/shipsdf/run35"; POOL = "work-rs-data2/shipsdf/run36_inputs/zone_rays.npz"; PRIOR = "work-rs-data2/shipsdf/run36_inputs/prior_run36.npz"; TRUST = "work-rs-data2/shipsdf/run32_inputs/photo_trust_ba13.txt"
GROW = "work-rs-data2/shipsdf/run32_inputs/mask_growth_ba13.tsv"; BA = "work-rs-data2/control-mesh-ba13"; GREY = "work-rs-data2/shipsdf/cache_grey_ba13.pt"


AREAS = {}                                                                   # --areas


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def box(z): return np.array(AREAS[z]["box"] if z in AREAS else SP.RECESS[z] if z in SP.RECESS else SP.AREAS[z], float).reshape(3, 2)


def scene(n):
    """the video shot (or single photo) a picture belongs to"""
    k = n.rfind("_s"); return n[:k + 5] if k > 0 and n[k + 2:k + 5].isdigit() else n


class Views:
    """the training photos as the trainer keeps them (outline, camera), without its colours"""

    def __init__(self, ck):
        trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(TRUST, encoding="utf-8") if "\t" in l}; per = {}
        for l in open(GROW, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if len(f) >= 2: per[f[0]] = float(np.clip(-float(f[1]), 0, 6))
        T.THROUGH = dict(file="work-rs-data2/shipsdf/run36_inputs/through.npz", held=["79-Dl9gWnEE_s003", "VMKR3S6uJhY_s001", "ep_fitburg_2025-12-31_s000"])
        dev = T.DEV; T.DEV = "cpu"                                           # read on the processor, then only what is needed goes to the card
        self.d = T.Data(BA, 1600, 20, ck["box_lo"], ck["box_hi"], cache=Path("work-rs-data2/shipsdf") / f"cache_1600_z4.6_e3.5_{Path(GROW).stem}.pt", trust=trust, erode=(3.5, per))
        self.d.pix = None; T.DEV = dev                                       # the colours are not needed here
        for k, v in list(vars(self.d).items()):
            if torch.is_tensor(v) and k not in ("in_flat", "band_flat"): setattr(self.d, k, v.to(dev))

    def __getattr__(self, k): return getattr(self.__dict__["d"], k)


def setup(dev, frac=.3):
    if dev == "cuda": torch.cuda.set_per_process_memory_fraction(frac)
    T.DEV = dev; ck = torch.load(RUN if RUN.endswith(".pt") else f"{RUN}/model_33000.pt", map_location=dev, weights_only=False); data = Views(ck); pool = T.GreyPool(BA, data, ck["box_lo"], ck["box_hi"], cache=Path(GREY))
    lo, hi = torch.tensor(ck["box_lo"], device=dev).float(), torch.tensor(ck["box_hi"], device=dev).float(); seen = T.SeenFrom(lo, hi, .2); f = (Path(RUN).parent if RUN.endswith(".pt") else Path(RUN)) / "seen_20cm.pt"
    if f.is_file(): seen.g = torch.load(f, map_location=dev)
    else:
        m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); m.load_state_dict(ck["model"]); m = m.to(dev).eval(); m.asym_on = True; seen.refresh(m); torch.save(seen.g.cpu(), f); del m
    z = np.load(PRIOR); prior = dict(org=torch.tensor(z["org"], device=dev), step=float(z["step"]), air=torch.tensor(z["air"], device=dev), core=torch.tensor(z["grid"].astype(np.float32) < -.25, device=dev))
    return ck, data, pool, seen, prior


def field(seen, X):
    """the coarse distance field at X (trilinear)"""
    p = (X - seen.lo) / seen.step; i = p.floor().long(); f = p - i; i = torch.minimum(i.clamp(min=0), seen.n - 2); out = 0; g = lambda a, b, c: seen.g[((i[..., 0] + a) * seen.n[1] + i[..., 1] + b) * seen.n[2] + i[..., 2] + c].float()
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): out = out + g(a, b, c) * (f[..., 0] if a else 1 - f[..., 0]) * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2])
    return out


def cell(prior, k, X):
    i = torch.round((X - prior["org"]) / prior["step"]).long(); n = torch.tensor(prior[k].shape, device=X.device); ok = ((i >= 0) & (i < n)).all(-1); i = torch.minimum(i.clamp(min=0), n - 1); return ok & prior[k][i[..., 0], i[..., 1], i[..., 2]]


def boxes(zones):
    """per area: box (with a margin) and how far in front of / behind the present surface to look"""
    B, F, K = [], [], []
    for z in zones: b = box(z); a = AREAS.get(z, {}); m = .25; B.append([b[:, 0] - m, b[:, 1] + m]); F.append(a.get("front", .8)); K.append(a.get("back", 2.4 if z in SP.RECESS else .9))
    return np.array(B, np.float32), np.array(F, np.float32), np.array(K, np.float32)


@torch.no_grad()
def look(data, pool, seen, prior, ids, uv, lo, hi, front, back, step=.05, n_src=10, best=5):
    """ids, uv: photo and full-size pixel of every ray; lo, hi: box to look in. Returns per ray the best depth, its likeness, the next best one, plane, photos"""
    dev = uv.device; N = len(ids); C = data.C[ids]; dc = torch.stack([(uv[:, 0] - pool.cx[ids]) / pool.fx[ids], (uv[:, 1] - pool.cy[ids]) / pool.fy[ids], torch.ones(N, device=dev)], -1); d = torch.einsum("nij,nj->ni", data.Rt[ids], dc); d = d / d.norm(dim=-1, keepdim=True)
    inv = 1 / torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d); a, b = (lo - C) * inv, (hi - C) * inv; t0, t1 = torch.minimum(a, b).amax(-1).clamp(min=.5), torch.maximum(a, b).amin(-1); ok = t1 > t0 + .1
    s = torch.linspace(0, 1, 200, device=dev); hit = torch.full((N,), float("nan"), device=dev)                          # where the present model is met inside the box
    for c in range(0, N, 20000):
        k = slice(c, c + 20000); tt = t0[k, None] + (t1 - t0)[k, None] * s; v = field(seen, C[k, None] + d[k, None] * tt[..., None]); m = v < .03; i = m.float().argmax(1); hit[k] = torch.where(m.any(1), tt.gather(1, i[:, None])[:, 0], tt[:, 100])
    t0, t1 = torch.maximum(t0, hit - front), torch.minimum(t1, hit + back); ok &= t1 > t0 + .1; n = int(torch.ceil((t1 - t0)[ok].max() / step)) + 1 if ok.any() else 1; face = -d; hor = face * torch.tensor([1., 1, 0], device=dev); hor = hor / hor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ax = [torch.tensor(v, device=dev).float().expand(N, 3) for v in ((0, 1, 0), (1, 0, 0), (0, 0, 1))] + [hor]; ax = [torch.where((v * d).sum(-1, keepdim=True) > 0, -v, v) for v in ax]
    near = torch.minimum(hit + .1, t1); S1, _, _ = T.patch_photos(data, pool, seen, C + d * near[:, None], face, ids, n_src=n_src, n_try=40, start=1.2, face=.15, deep=.3); far = torch.minimum(hit + 1.6, t1)
    S2, _, _ = T.patch_photos(data, pool, seen, C + d * far[:, None], face, ids, n_src=n_src, n_try=40, start=9., face=.15, deep=9.)
    G1 = torch.ones_like(S1, dtype=torch.bool); score = torch.full((n, N), -1., device=dev); plane = torch.zeros((n, N), dtype=torch.long, device=dev); sa = None
    def like(t, v, st=1.0):
        far_ = t > hit + .85; src = torch.where(far_[:, None], S2, S1); X = C + d * t[:, None]; l, g, sa = T.patch_likeness(data, pool, X, v, d, ids, src, G1, half=4, st=st); l = torch.where(g, l.clamp(min=0), torch.zeros_like(l)); q, w = l.topk(best, 1)
        return q.mean(1), torch.gather(src, 1, w), sa
    for i in range(n):
        t = t0 + i * step; X = C + d * t[:, None]; use = ok & (t <= t1) & ~cell(prior, "air", X) & ~cell(prior, "core", X)
        if not use.any(): continue
        for j, v in enumerate(ax):
            q, _, sa = like(t, v); q = torch.where(use, q, torch.full_like(q, -1.)); m = q > score[i]; score[i], plane[i] = torch.where(m, q, score[i]), torch.where(m, torch.full_like(plane[i], j), plane[i])
    top, i = score.max(0); tb = t0 + i * step; pl = plane.gather(0, i[None])[0]; tt = t0 + torch.arange(n, device=dev)[:, None] * step; nxt = torch.where((tt - tb).abs() > .22, score, torch.full_like(score, -1.)).max(0).values.clamp(min=0)
    v = torch.stack(ax)[pl, torch.arange(N, device=dev)]; bt, bs = tb.clone(), torch.full_like(top, -1.); bp = None                    # finer steps around the best depth
    for e in torch.arange(-4, 5, device=dev) * step / 4:
        q, w, _ = like(tb + e, v); m = q > bs; bs = torch.where(m, q, bs); bt = torch.where(m, tb + e, bt); bp = w if bp is None else torch.where(m[:, None], w, bp)
    sa = sa if sa is not None else torch.zeros(N, device=dev); return dict(X=C + d * bt[:, None], t=bt, top=torch.where(ok, bs, torch.zeros_like(bs)), nxt=nxt, plane=pl, n=v, src=bp, sa=sa, off=bt - hit, ok=ok)


def rays(data, pool, per, zones, dev, seed=0):
    """pixels with a pattern around them, about the same number from every photo and area"""
    z = np.load(POOL); Z = [str(v) for v in z["zones"]]; nm = {m["name"]: i for i, m in enumerate(data.meta)}; ph = np.array([nm.get(str(n), -1) for n in z["names"]]); gp, gz, ga, gn = z["g_photo"], z["g_zone"], z["g_start"], z["g_n"]; tr = np.zeros(len(data.meta), bool); tr[data.train_ids.cpu().numpy()] = True
    keep = (ph[gp] >= 0) & tr[ph[gp]] & np.array([zones is None or Z[g] in zones for g in gz]); gp, gz, ga, gn = gp[keep], gz[keep], ga[keep], gn[keep]; uv = z["uv"]; r = np.random.default_rng(seed); I, Q, U = [], [], []
    pz = np.array([AREAS[Z[g]].get("per", per) if Z[g] in AREAS else per for g in gz]); m = np.minimum(gn, pz * 5); g = np.repeat(np.arange(len(gn)), m); k = ga[g] + (r.random(len(g)) * gn[g]).astype(np.int64); u = torch.tensor(uv[k].astype(np.float32) + .5, device=dev); i = torch.tensor(ph[gp[g]], device=dev); w = torch.arange(-4, 5, device=dev).float(); dv, du = torch.meshgrid(w, w, indexing="ij"); sa = torch.zeros(len(u), device=dev); co = torch.zeros(len(u), device=dev)
    for c in range(0, len(u), 100000):                                       # pattern in both directions (a corner): a lone straight edge fits at many depths
        s = slice(c, c + 100000); A, ok = pool.sample(i[s], u[s, :1] + du.reshape(-1), u[s, 1:] + dv.reshape(-1)); sa[s] = A.std(1) * ok.all(1); A = A.view(-1, 9, 9); gx, gy = (A[:, 1:-1, 2:] - A[:, 1:-1, :-2]) / 2, (A[:, 2:, 1:-1] - A[:, :-2, 1:-1]) / 2
        a, b, e = (gx ** 2).mean((1, 2)), (gy ** 2).mean((1, 2)), (gx * gy).mean((1, 2)); co[s] = ((a + b) / 2 - (((a - b) / 2) ** 2 + e ** 2).sqrt()).clamp(min=0).sqrt()
    sa, co = sa.cpu().numpy(), co.cpu().numpy(); o = np.lexsort((-(co * (.6 + .8 * r.random(len(sa)))), g)); first = np.r_[0, np.cumsum(m)[:-1]]; rank = np.arange(len(g)) - first[g[o]]; o = o[(rank < pz[g[o]]) & (sa[o] > 4)]
    return i[torch.tensor(o, device=dev)], u[torch.tensor(o, device=dev)], gz[g[o]], Z


def held(data, zones, Z):
    """held-back points (every 10th of p3) as extra rays: their true depth is known"""
    z = np.load("work-rs-data2/ship-points/p3/points.npz"); z = {k: z[k] for k in ("X", "sd", "op", "oc", "ouv", "names", "n_ph", "n_sc")}; sd = z["sd"].max(1); X = z["X"]; test = (np.arange(len(sd)) % 10 == 0) & (sd < .05) & (z["n_sc"] >= 2) & (z["n_ph"] >= 5); zone = np.full(len(X), -1)
    for k in range(len(Z) - 1, -1, -1):
        b = box(Z[k]); zone[((X > b[:, 0]) & (X < b[:, 1])).all(1)] = k
    nm = {n["name"]: i for i, n in enumerate(data.meta)}; ix = np.array([nm.get(str(n), -1) for n in z["names"]]); tr = data.train_ids.cpu().numpy(); k = np.flatnonzero(test[z["op"]] & (zone[z["op"]] >= 0) & np.isin(ix[z["oc"]], tr)); r = np.random.default_rng(1); k = r.permutation(k); o = np.argsort(z["op"][k], kind="stable"); k = k[o]
    f = np.r_[True, z["op"][k][1:] != z["op"][k][:-1]]; st = np.flatnonzero(f); rank = np.arange(len(k)) - np.repeat(st, np.diff(np.r_[st, len(k)])); k = k[rank < 3]; q = z["op"][k]; m = np.array([zones is None or Z[v] in zones for v in zone[q]], bool); k, q = k[m], q[m]
    return ix[z["oc"][k]], z["ouv"][k], zone[q], X[q], q


KEEP = ("train_ids", "C", "Rw", "Rt", "fx", "fy", "cx", "cy", "W", "H", "off", "mask")


def chosen(o, data, pool):
    """all rays with a pattern, and after them the held-back points as rays"""
    zones = o.zones.split(",") if o.zones else None; t = time.time(); ids, uv, gz, Z = rays(data, pool, o.per, zones, o.dev); log(f"{len(ids)} rays with a pattern, {len(set(ids.tolist()))} photos ({time.time() - t:.0f} s)"); hi_, hu, hz, hX, hP = held(data, zones, Z)
    if o.n: r = np.random.default_rng(0); k = r.permutation(len(ids))[:o.n]; ids, uv, gz = ids[torch.tensor(k, device=o.dev)], uv[torch.tensor(k, device=o.dev)], gz[k]; k = r.permutation(len(hi_))[:o.n // 3]; hi_, hu, hz, hX, hP = hi_[k], hu[k], hz[k], hX[k], hP[k]
    ids = torch.cat([ids, torch.tensor(hi_, device=o.dev)]); uv = torch.cat([uv, torch.tensor(hu, device=o.dev).float()]); return dict(ids=ids, uv=uv, zone=np.r_[gz, hz], zones=np.array(Z), n_rays=len(ids) - len(hi_), held_X=hX, held_P=hP, names=np.array([m["name"] for m in data.meta]))


def prepare(o):
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True); ck, data, pool, seen, prior = setup(o.dev, o.gpu_frac); r = chosen(o, data, pool); cpu = lambda v: v.cpu() if torch.is_tensor(v) else v
    torch.save(dict(rays={k: cpu(v) for k, v in r.items()}, areas=AREAS, data={k: cpu(getattr(data, k)) for k in KEEP}, pool={k: cpu(getattr(pool, k)) for k in ("fx", "fy", "cx", "cy", "x0", "y0", "w", "h", "off", "pix")}, seen=dict(lo=cpu(seen.lo), step=seen.step, n=cpu(seen.n), g=cpu(seen.g)), prior={k: cpu(v) for k, v in prior.items()}), out / "prep.pt"); log(f"wrote {out / 'prep.pt'}")


def slim(cls, d):
    x = cls.__new__(cls); x.__dict__.update(d); return x


def sweep(o):
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True); part, parts = (int(v) for v in o.part.split("/")) if o.part else (0, 1)
    if (out / "prep.pt").is_file():
        z = torch.load(out / "prep.pt", map_location=o.dev, weights_only=False, mmap=o.shared); T.DEV = o.dev; AREAS.update(z["areas"]); r = z["rays"]; data, pool, seen, prior = SimpleNamespace(**z["data"]), slim(T.GreyPool, z["pool"]), slim(T.SeenFrom, z["seen"]), z["prior"]; log(f"part {part} of {parts}: {len(r['ids'])} rays in all")
    else: ck, data, pool, seen, prior = setup(o.dev, o.gpu_frac); r = chosen(o, data, pool)
    ids, uv, gz = r["ids"], r["uv"], r["zone"]; B, F, K = boxes([str(v) for v in r["zones"]]); order = np.argsort(K[gz] + F[gz], kind="stable"); R, rows = {}, []; t = time.time(); C_ = [c for c in range(0, len(ids), o.chunk)][part::parts]
    for i, c in enumerate(C_[:o.pieces or None]):
        k = order[c:c + o.chunk]; kt = torch.tensor(k, device=o.dev); q = gz[k]; f = lambda v: torch.tensor(v, device=o.dev); rows.append(k)
        for key, v in look(data, pool, seen, prior, ids[kt], uv[kt], f(B[q, 0]), f(B[q, 1]), f(F[q]), f(K[q]), step=o.step).items(): R.setdefault(key, []).append(v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy())
        if i % max(10, len(C_) // 12) == 0 or i == len(C_) - 1: log(f"{i + 1} of {len(C_)} pieces of {o.chunk} rays, {time.time() - t:.0f} s")
        if parts > 1 and i % max(20, len(C_) // 6) == max(20, len(C_) // 6) - 1: np.savez(out / f"tmp_{part}.npz", rows=np.concatenate(rows), **{k: np.concatenate(v) for k, v in R.items()}); os.replace(out / f"tmp_{part}.npz", out / f"sweep_{part}of{parts}.npz")     # usable before the end
    rows, R = np.concatenate(rows), {k: np.concatenate(v) for k, v in R.items()}
    if parts > 1: np.savez(out / f"sweep_{part}of{parts}.npz", rows=rows, **R); log(f"wrote {out / f'sweep_{part}of{parts}.npz'}"); return
    full = {k: np.zeros((len(ids),) + v.shape[1:], v.dtype) for k, v in R.items()}
    for k, v in R.items(): full[k][rows] = v
    np.savez(out / "sweep.npz", ids=ids.cpu().numpy(), uv=uv.cpu().numpy(), **{k: r[k] for k in ("zone", "zones", "n_rays", "held_X", "held_P", "names")}, **full); log(f"wrote {out / 'sweep.npz'}")


def gather(out):
    """sweep.npz, or its parts put together (rays no part has done count as not ok)"""
    if (out / "sweep.npz").is_file(): z = np.load(out / "sweep.npz"); return {k: z[k] for k in z.files}
    p = torch.load(out / "prep.pt", map_location="cpu", weights_only=False); AREAS.update(p["areas"]); r = p["rays"]; z = {k: v.numpy() if torch.is_tensor(v) else v for k, v in r.items()}; N = len(z["ids"]); done = 0
    for f in sorted(out.glob("sweep_*of*.npz")):
        q = np.load(f); rows = q["rows"]; done += len(rows)
        for k in q.files:
            if k == "rows": continue
            v = q[k]; z.setdefault(k, np.zeros((N,) + v.shape[1:], v.dtype))[rows] = v
    log(f"{done} of {N} rays done"); return z


def pairs(P, X, r):
    """index pairs (i of X, j of P) closer than r"""
    key = lambda q: (q[:, 0] + 4000) * 10 ** 10 + (q[:, 1] + 4000) * 10 ** 5 + q[:, 2] + 4000; kk = key(np.floor(P / r).astype(np.int64)); o = np.argsort(kk, kind="stable"); ks = kk[o]; q = np.floor(X / r).astype(np.int64); I, J = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = key(q + (dx, dy, dz)); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = b - a; i = np.repeat(np.arange(len(X)), m); j = o[np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; k = np.linalg.norm(P[j] - X[i], axis=1) < r; I.append(i[k]); J.append(j[k])
    return np.concatenate(I), np.concatenate(J)


WORK = {}


def vote_init(folder): WORK["a"] = {k: np.load(Path(folder) / f"v_{k}.npy", mmap_mode="r") for k in ("X", "d", "n", "ph", "sc")}


def vote_piece(folder, m, w, lat, reach, h):
    """one block of rays: only the voters around it are read"""
    A = WORK["a"]; V, q = np.load(Path(folder) / f"v_voters{m}.npy", mmap_mode="r"), np.load(Path(folder) / f"v_q{m}.npy", mmap_mode="r")[w]; bx = np.load(Path(folder) / f"v_order{m}.npy", mmap_mode="r"), np.load(Path(folder) / f"v_xs{m}.npy", mmap_mode="r"); x = np.asarray(A["X"][q]); lo, hi = x.min(0) - reach, x.max(0) + reach; a, b = np.searchsorted(bx[1], lo[0]), np.searchsorted(bx[1], hi[0], side="right"); v = np.asarray(bx[0][a:b]); P = np.asarray(A["X"][v]); v = v[((P >= lo) & (P <= hi)).all(1)]
    i = np.r_[v, q]; g = {k: np.asarray(A[k][i]) for k in A}; vs = np.r_[np.ones(len(v), bool), np.zeros(len(q), bool)]; c, a_, b_, e, (i_, j_) = vote_(g["X"], g["d"], g["n"], g["ph"], g["sc"], vs, np.arange(len(v), len(i)), lat, reach, h); near = np.unique(np.asarray(w)[i_].astype(np.int64) * 100000 + g["ph"][j_]) if len(i_) else np.zeros(0, np.int64)
    return w, c, a_, b_, e, near


def vote_many(X, d, n, ph, sc, voters, q, lat, reach, h, piece=12000):
    folder = WORK["folder"]; WORK["m"] = m = WORK.get("m", 0) + 1; v = np.flatnonzero(voters); o = np.argsort(X[v, 0], kind="stable"); np.save(folder / f"v_order{m}.npy", v[o]); np.save(folder / f"v_xs{m}.npy", X[v[o], 0]); np.save(folder / f"v_voters{m}.npy", voters); np.save(folder / f"v_q{m}.npy", q)
    r = X[q]; o = np.lexsort((np.floor(r[:, 2] / 1.), np.floor(r[:, 1] / 1.), np.floor(r[:, 0] / 1.))); c, a, b, e = np.zeros(len(q)), *(np.zeros(len(q), int) for _ in range(3)); near = [np.zeros(0, np.int64)]
    for f in [WORK["ex"].submit(vote_piece, str(folder), m, o[k:k + piece], lat, reach, h) for k in range(0, len(q), piece)]: w, c_, a_, b_, e_, nn = f.result(); c[w], a[w], b[w], e[w] = c_, a_, b_, e_; near.append(nn)
    near = np.concatenate(near); return c, a, b, e, np.stack([near // 100000, near % 100000], 1)


def vote(X, d, n, ph, sc, voters, q, lat=.15, reach=.4, h=.05, piece=40000):
    """vote_ in pieces: with half a million rays all pairs at once would not fit in memory. The last item: agreeing pairs (place in q, photo), each once"""
    if WORK.get("ex"): return vote_many(X, d, n, ph, sc, voters, q, lat, reach, h)
    r = X[q]; o = np.lexsort(np.floor(r / .5).T[::-1]) if len(q) > piece else np.arange(len(q)); c, a, b, e = np.zeros(len(q)), *(np.zeros(len(q), int) for _ in range(3)); near = [np.zeros((0, 2), np.int64)]
    for k in range(0, len(q), piece):
        w = o[k:k + piece]; lo, hi = X[q[w]].min(0) - reach, X[q[w]].max(0) + reach; vs = voters & ((X >= lo) & (X <= hi)).all(1); c[w], a[w], b[w], e[w], (i, j) = vote_(X, d, n, ph, sc, vs, q[w], lat, reach, h)
        if len(i): near.append(np.unique(np.stack([w[i], ph[j]], 1), axis=0))
    near = np.concatenate(near); return c, a, b, e, near


def vote_(X, d, n, ph, sc, voters, q, lat=.15, reach=.4, h=.05):
    """per ray q: the depth on which rays of other photos agree. Every voter within `lat` of the ray extends its own small plane to the ray; the peak nearest
    to the ray's own depth counts. Returns the shift along the ray, and how many other photos and video shots lie within 10 cm of that depth, and how many further off"""
    v = np.flatnonzero(voters); i, j = pairs(X[v], X[q], reach); j = v[j]; m = ph[q][i] != ph[j]; i, j = i[m], j[m]; e = X[j] - X[q][i]; D = d[q][i]; al = np.einsum("ij,ij->i", e, D); la = np.sqrt(np.maximum(np.einsum("ij,ij->i", e, e) - al ** 2, 0)); den = np.einsum("ij,ij->i", D, n[j]); k = (la < lat) & (np.abs(den) > .25); i, j, e, den, la = i[k], j[k], e[k], den[k], la[k]
    s = np.einsum("ij,ij->i", e, n[j]) / den; k = np.abs(s) < reach; i, j, s, la = i[k], j[k], s[k], la[k]; lw = np.exp(-(la / .1) ** 2 / 2); c = np.zeros(len(q))
    for _ in range(8): w = lw * np.exp(-((s - c[i]) / h) ** 2 / 2); own = np.exp(-(c / h) ** 2 / 2); c = np.bincount(i, w * s, len(q)) / (np.bincount(i, w, len(q)) + own)
    near = np.abs(s - c[i]) < .1; u = lambda k, a: np.bincount(np.unique(np.stack([i[k], a[j[k]]], 1), axis=0)[:, 0], minlength=len(q)) if k.any() else np.zeros(len(q), int)
    return c, u(near, ph), u(near, sc), u(~near, ph), (i[near], j[near])


def points(o):
    z = gather(Path(o.out)); nr = int(z["n_rays"]); names = [str(v) for v in z["names"]]; S = [scene(v) for v in names]; u = {v: i for i, v in enumerate(dict.fromkeys(S))}; ph = z["ids"]; sc = np.array([u[v] for v in S])[ph]; X = z["X"].astype(np.float64); n = z["n"].astype(np.float64); held_ = np.arange(len(X)) >= nr
    cam = {c["name"]: -np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in SP.cameras()}; C = np.array([cam.get(v, [np.nan] * 3) for v in names])[ph]; d = X - C; d /= np.linalg.norm(d, axis=1, keepdims=True); Zn = [str(v) for v in z["zones"]]; tr = np.full(len(X), np.nan); tr[nr:] = np.linalg.norm(z["held_X"] - C[nr:], axis=1); at = np.linalg.norm(X - C, axis=1)
    if o.workers:
        from concurrent.futures import ProcessPoolExecutor
        WORK["folder"] = fo = Path(o.out) / "tmp_vote"; fo.mkdir(exist_ok=True)
        for k_, v_ in dict(X=X, d=np.nan_to_num(d), n=n, ph=ph.astype(np.int64), sc=sc.astype(np.int64)).items(): np.save(fo / f"v_{k_}.npy", v_)
        WORK["ex"] = ProcessPoolExecutor(min(o.workers, 60), initializer=vote_init, initargs=(str(fo),))
    f = lambda e: f"{len(e):6d} rays " + " ".join(f"{100 * (e <= t).mean():3.0f} %" for t in (.05, .1, .2, .4)) if len(e) > 5 else "few"
    pas = lambda a, h: z["ok"] & np.isfinite(d[:, 0]) & (z["top"] >= a) & (z["top"] - z["nxt"] >= h) & (z["sa"] > 4); print("held-back points: share of the rays that end within 5 / 10 / 20 / 40 cm of the true depth"); print("the start run's surface, all rays", f(np.abs(at - z["off"] - tr)[held_ & z["ok"]]))
    for a, h in ((.7, .05), (.75, .08), (.8, .1)):
        good = pas(a, h) & ~held_; q = np.flatnonzero(held_ & pas(a, h)); c, np_, ns, no, _ = vote(X, d, n, ph, sc, good, q, lat=o.lat); e0, e1, em = np.abs(at[q] - tr[q]), np.abs(at[q] + c - tr[q]), np.abs(at[q] - z["off"][q] - tr[q]); print(f"alike {a:.2f}, ahead {h:.2f}: {good.sum()} of {nr} rays\n   {'one ray alone':34s}", f(e0), "   start run there", f(em))
        for m, sm in ((1, 1), (2, 1), (3, 1), (3, 2), (5, 2), (8, 3)): k = (np_ >= m) & (ns >= sm); k2 = k & (np_ > no); print(f"   {m} more photos agree, {sm} more shots   ", f(e1[k]), "   start run there", f(em[k]), "   and they are the majority", f(e1[k2]))
    good = pas(o.alike, o.ahead) & ~held_; q = np.flatnonzero(good); c, np_, ns, no, near = vote(X, d, n, ph, sc, good, q, lat=o.lat); k = (np_ >= o.agree) & (ns >= 1) & (np_ >= no * o.major); Y = X[q] + c[:, None] * d[q]; print(f"{k.sum()} of {len(q)} rays kept")
    cell = np.floor(Y[k] / o.cell).astype(np.int64); _, inv = np.unique(cell, axis=0, return_inverse=True); inv = inv.reshape(-1); m = np.bincount(inv); P = np.stack([np.bincount(inv, Y[k][:, a]) / m for a in range(3)], 1); N = np.stack([np.bincount(inv, n[q][k][:, a]) for a in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    pr = np.load(PRIOR); air = pr["air"]; er = air.copy()                    # a point 20 cm or more inside space that many lines of sight prove empty is a wrong match
    for ax in range(3): er = er & np.roll(er, 1, ax) & np.roll(er, -1, ax)
    ci = np.rint((P - pr["org"]) / float(pr["step"])).astype(int).clip(0, np.array(air.shape) - 1).T; bad = er[tuple(ci)]; print(f"{bad.sum()} of {len(P)} points dropped, they float in proven open space")
    # photos that see it: the ray's own photo, the ones it matched best, and the photos of the rays that agree
    g = np.full(len(q), -1); g[k] = inv; o1 = np.stack([inv, ph[q][k]], 1); o2 = np.concatenate([np.stack([inv, z["src"][q][k][:, a]], 1) for a in range(3)]); o3 = np.stack([g[near[:, 0]], near[:, 1]], 1); o3 = o3[o3[:, 0] >= 0]; uq = lambda a: (lambda k_: np.stack([k_ // 100000, k_ % 100000], 1))(np.unique(a[:, 0].astype(np.int64) * 100000 + a[:, 1])); vis = uq(np.concatenate([o1, o2, o3])); ag = uq(np.concatenate([o1, o3])); n_ph = np.bincount(ag[:, 0], minlength=len(P)); ns_ = np.array([u[v] for v in S]); n_sc = np.bincount(uq(np.stack([ag[:, 0], ns_[ag[:, 1]]], 1))[:, 0], minlength=len(P))
    eff = np.maximum(.1 / np.sqrt(n_ph), .03); zone = np.zeros(len(P), int); zone[inv] = z["zone"][q][k]; np.savez(Path(o.out) / "points.npz", X=P, sd=np.repeat(eff[:, None], 3, 1), eff=eff, n_ph=n_ph, n_sc=n_sc, n=N, zone=zone, zones=z["zones"], op=vis[:, 0], oc=vis[:, 1], names=z["names"])
    if bad.any():
        q_ = np.load(Path(o.out) / "points.npz"); q_ = {k_: q_[k_] for k_ in q_.files}; nw = np.cumsum(~bad) - 1; k_ = ~bad[q_["op"]]; q_.update(op=nw[q_["op"][k_]], oc=q_["oc"][k_], **{a: q_[a][~bad] for a in ("X", "sd", "eff", "n_ph", "n_sc", "n", "zone")}); np.savez(Path(o.out) / "points.npz", **q_); P, n_ph, zone = P[~bad], n_ph[~bad], zone[~bad]
    print(f"wrote {Path(o.out) / 'points.npz'}: {len(P)} points, each agreed on by {np.median(n_ph):.0f} photos (median); " + ", ".join(f"{Zn[a]} {b}" for a, b in enumerate(np.bincount(zone, minlength=len(Zn))) if b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("prepare", "sweep", "points")); ap.add_argument("out"); ap.add_argument("--per", type=int, default=150); ap.add_argument("--dev", default="cuda"); ap.add_argument("--zones"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--chunk", type=int, default=6000); ap.add_argument("--gpu-frac", type=float, default=.3); ap.add_argument("--step", type=float, default=.075)
    ap.add_argument("--part", help="i/n: this share of the rays"); ap.add_argument("--shared", action="store_true", help="many programs read one copy of the photos (saves memory, slower)"); ap.add_argument("--pieces", type=int, default=0, help="stop after so many pieces (speed test)"); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--workers", type=int, default=0, help="points: vote on so many processors")
    ap.add_argument("--areas"); ap.add_argument("--run"); ap.add_argument("--pool"); ap.add_argument("--prior")
    ap.add_argument("--alike", type=float, default=.7); ap.add_argument("--ahead", type=float, default=.05); ap.add_argument("--agree", type=int, default=3); ap.add_argument("--lat", type=float, default=.15); ap.add_argument("--near", type=float, default=.1); ap.add_argument("--cell", type=float, default=.05); ap.add_argument("--major", type=float, default=1.0, help="agreeing photos per photo that says otherwise"); o = ap.parse_args(); torch.set_num_threads(o.threads) if o.threads else None
    if o.run: RUN = o.run
    if o.pool: POOL = o.pool
    if o.prior: PRIOR = o.prior
    if o.areas: AREAS.update(json.load(open(o.areas, encoding="utf-8")))
    dict(prepare=prepare, sweep=sweep, points=points)[o.what](o)
