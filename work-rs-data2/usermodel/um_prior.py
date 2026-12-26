"""Solid prior for ShipSDF (--prior) from the user's Rhino model: a signed distance grid in the BA12 frame (metres,
negative inside).  What is enclosed by the user's surfaces (gaps up to 2 x --close sealed) is solid; the deck from the
superstructure front to the bow is raised with the helideck (photos, ties and control points put the helideck about 1 m
above the user's 16.3 m): the helideck (the user's faces at 16.30-16.65 m) up to its plane, the forecastle deck around
it --fc-step lower (2026-12-17; ties beside and just behind the
helideck sit 0.15-0.2 m under its plane; the user's model has 16.1 vs 16.3); the result is shrunk by --margin so it
stays inside the real ship.
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_prior.py <out.npz> [--margin 0.15] [--step 0.1]"""
import sys, json, argparse, time, numpy as np, torch
import torch.nn.functional as Fn
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--margin", type=float, default=0.15, help="prior surface this far (m) inside the user's surfaces")
ap.add_argument("--step", type=float, default=0.1)
ap.add_argument("--close", type=float, default=0.2, help="surfaces are thickened by this (m) to seal gaps")
ap.add_argument("--band", type=float, default=2.0, help="distances are exact up to this (m)")
ap.add_argument("--bow-from", type=float, default=62.0, help="Rhino x (m): bow solid and raised forecastle deck from here")
ap.add_argument("--fc-step", type=float, default=0.2, help="forecastle deck this far (m) under the helideck plane")
ap.add_argument("--core-in", type=float, default=1.0, help="superstructure core: this far (m) in from deck edges")
ap.add_argument("--core-y", type=float, default=6.0, help="superstructure core: within this (m) of the centreline")
ap.add_argument("--carve-ba", help="BA folder: drop prior where the photo masks show air (needs the ShipSDF photo cache)")
ap.add_argument("--trust", help="photo trust file (as for training)")
ap.add_argument("--carve-frac", type=float, default=0.2)
ap.add_argument("--env-run", help="ShipSDF run dir: keep the prior inside its outer envelope (sideways and lengthways)")
ap.add_argument("--env-in", type=float, default=0.15, help="m inside that envelope")
ap.add_argument("--deck-air", action="store_true", help="add the air layer above the open decks (grid 'air')")
ap.add_argument("--air-in", type=float, default=0.5, help="deck air stays this far (m) in from deck edges and walls")
o = ap.parse_args()
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
t00 = time.time()
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
keep = ~np.isin(G, app); F, G = F[keep], G[keep]
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
to_ba = lambda X: ((X - t0) / s0) @ R0                      # Rhino m -> BA m
Vb = to_ba(V / 1000.0)
st = o.step
org = np.array([2.0, -10.5, 4.0]); top = np.array([102.0, 10.5, 24.5])
n = (np.round((top - org) / st) + 1).astype(int)            # nx, ny, nz; voxel i has its centre at org + i * st
print(f"grid {n.tolist()} = {np.prod(n) / 1e6:.0f} M voxels of {st} m", flush=True)

# ---- surfaces -> voxels
tri = Vb[F]                                                  # T x 3 x 3
tri = tri[(tri[:, :, 2].max(1) > org[2] - 0.5) & (tri[:, :, 2].min(1) < top[2])]
edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
kk = np.clip(np.ceil(edge / (0.4 * st)), 1, 32).astype(int)
surf = torch.zeros(tuple(n), dtype=torch.bool, device=dev)
nT = torch.tensor(n, device=dev)
orgT = torch.tensor(org, dtype=torch.float32, device=dev)
npts = 0
for k in np.unique(kk):
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    ok = i + j <= k
    w = torch.tensor(np.c_[(k - i[ok] - j[ok]), i[ok], j[ok]] / k, dtype=torch.float32, device=dev)   # L x 3
    T_ = tri[kk == k]
    for c in range(0, len(T_), max(1, 4_000_000 // len(w))):
        A = torch.tensor(T_[c:c + max(1, 4_000_000 // len(w))], dtype=torch.float32, device=dev)          # t x 3 x 3
        P = torch.einsum("lk,tkd->tld", w, A).reshape(-1, 3)
        idx = torch.round((P - orgT) / st).long()
        idx = idx[((idx >= 0) & (idx < nT)).all(1)]
        surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        npts += len(P)
print(f"{len(tri)} triangles, {npts / 1e6:.0f} M surface points, {int(surf.sum()) / 1e6:.1f} M surface voxels ({time.time() - t00:.0f} s)", flush=True)

INF = 1e9


def shifted(d, k, ax):
    """d shifted by k along axis ax (value at i comes from i - k), INF where nothing comes in."""
    m = d.shape[ax]
    pad_shape = list(d.shape); pad_shape[ax] = abs(k)
    pad = torch.full(pad_shape, INF, dtype=d.dtype, device=d.device)
    if k > 0:
        return torch.cat([pad, d.narrow(ax, 0, m - k)], ax)
    return torch.cat([d.narrow(ax, -k, m + k), pad], ax)


def edt(src, K):
    """Euclidean distance (voxels) to the nearest True voxel of src, exact up to K voxels (separable, squared)."""
    d = torch.where(src, torch.zeros((), device=src.device), torch.full((), INF, device=src.device))
    for ax in range(src.dim()):
        out = d.clone()
        for k in range(1, K + 1):
            out = torch.minimum(out, shifted(d, k, ax) + k * k)
            out = torch.minimum(out, shifted(d, -k, ax) + k * k)
        d = out
        torch.cuda.empty_cache()
    return d.clamp(max=float(K * K)).sqrt()


# ---- seal gaps, flood the outside from the sides and the top (not from the bottom: the hull continues below)
rc = o.close / st
barrier = edt(surf, int(np.ceil(rc)) + 1) <= rc
free = ~barrier
outside = torch.zeros(tuple(n), dtype=torch.float16, device=dev)
for sl in (np.s_[0, :, :], np.s_[-1, :, :], np.s_[:, 0, :], np.s_[:, -1, :], np.s_[:, :, -1]):
    outside[sl] = 1.0
outside = outside * free
fr = free.half()[None, None]
x = outside[None, None]
prev, it = -1, 0
while True:
    for _ in range(25):
        x = Fn.max_pool3d(x, 3, 1, 1) * fr
    it += 25
    cnt = int((x > 0.5).sum().item())
    if cnt == prev:
        break
    prev = cnt
outside = x[0, 0] > 0.5
del x, fr
inside = ~outside
print(f"flood fill: {it} steps; inside {int(inside.sum()) * st ** 3:.0f} m3 ({time.time() - t00:.0f} s)", flush=True)

# ---- the user's surfaces are not closed everywhere (open recesses, missing walls), so add two more solids:
# bow: each horizontal slice filled inside the hull outline, cut off at --bow-from;  superstructure core: columns under
# the 13.35 / 16.1 / 18.75 m decks, at least --core-in from deck edges and within --core-y of the centreline
gi = [i for i, nm in enumerate(names) if nm.split("|")[0] == "Default"]
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
cr = np.cross(b - a, c - a); nzv = cr[:, 2] / (np.linalg.norm(cr, axis=1) + 1e-12)
cz = (a[:, 2] + b[:, 2] + c[:, 2]) / 3
G2 = G
gx, gy = torch.meshgrid(torch.arange(n[0], device=dev) * st + org[0], torch.arange(n[1], device=dev) * st + org[1], indexing="ij")
zc = torch.arange(n[2], device=dev) * st + org[2]
xb = lambda x_rh: float(to_ba(np.array([[x_rh, 0.0, 10.0]]))[0, 0])
zb = lambda z_rh: float(to_ba(np.array([[50.0, 0.0, z_rh]]))[0, 2])


def deck(level_mm, tol=5):
    """Footprint (nx x ny bool) and BA height (-inf outside) of the user's horizontal faces at level_mm +- tol (layer Default)."""
    sel = (np.abs(nzv) > 0.995) & (np.abs(cz - level_mm) < tol) & np.isin(G2, gi)
    T_ = to_ba(np.stack([a[sel], b[sel], c[sel]], 1).reshape(-1, 3) / 1000.0).reshape(-1, 3, 3)
    e_ = np.max(np.linalg.norm(T_ - np.roll(T_, 1, axis=1), axis=2), axis=1)
    k_ = np.clip(np.ceil(e_ / (0.4 * st)), 1, 64).astype(int)
    hz = torch.full((n[0] * n[1],), -1e9, device=dev)
    for k in np.unique(k_):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij"); ok = i + j <= k
        w = torch.tensor(np.c_[(k - i[ok] - j[ok]), i[ok], j[ok]] / k, dtype=torch.float32, device=dev)
        P = torch.einsum("lk,tkd->tld", w, torch.tensor(T_[k_ == k], dtype=torch.float32, device=dev)).reshape(-1, 3)
        ij = torch.round((P[:, :2] - orgT[:2]) / st).long()
        okc = (ij >= 0).all(1) & (ij[:, 0] < n[0]) & (ij[:, 1] < n[1])
        hz.scatter_reduce_(0, ij[okc, 0] * n[1] + ij[okc, 1], P[okc, 2], reduce="amax")
    hz = hz.view(n[0], n[1])
    hz = Fn.max_pool2d(hz[None, None], 3, 1, 1)[0, 0]                     # close pinholes
    fp = hz > -1e8
    fp = -Fn.max_pool2d(-fp.float()[None, None], 3, 1, 1)[0, 0] > 0.5
    return fp, torch.where(fp, hz, torch.full_like(hz, -1e9))


def erode(fp, d):
    return fp & (edt(~fp, int(np.ceil(d / st)) + 1) * st >= d)


# bow: horizontal-only flood fill with a cut at --bow-from
i_seal = int(round((xb(o.bow_from) - org[0]) / st))
bar2 = barrier.clone(); bar2[i_seal] = True
fr2 = (~bar2).half()[None, None]
x = torch.zeros(tuple(n), dtype=torch.float16, device=dev)
x[-1] = 1; x[:, 0] = 1; x[:, -1] = 1
x = x[None, None] * fr2; prev = -1
while True:
    for _ in range(25):
        x = Fn.max_pool3d(x, (3, 3, 1), 1, (1, 1, 0)) * fr2
    cnt = int((x > 0.5).sum().item())
    if cnt == prev:
        break
    prev = cnt
bow = (x[0, 0] < 0.5) & (torch.arange(n[0], device=dev) > i_seal)[:, None, None] & (zc <= zb(16.3))[None, None, :]
del x, fr2, bar2
add = bow & ~inside; inside |= bow
print(f"bow slices: {int(add.sum()) * st ** 3:.0f} m3 added", flush=True)
# forecastle deck from --bow-from to the bow: --fc-step under the helideck plane (BA z = 15.788 + 0.01194 x), the
# helideck itself (the user's 16.30 m plate and the faces on it up to 16.65 m, holes filled) up to the plane; + close
# like the user's surfaces, so after shrinking they end --margin under their decks
fp16, hz16 = deck(16100)
fpf = erode(fp16, 0.3) & (gx >= xb(o.bow_from))
fph = deck(16475, tol=180)[0]
ring = torch.zeros_like(fph, dtype=torch.float16); ring[0] = 1; ring[-1] = 1; ring[:, 0] = 1; ring[:, -1] = 1
fr_ = (~fph).half()[None, None]; ring = ring[None, None] * fr_; prev = -1
while True:                                                      # 2-D flood from the border: what it misses is a hole
    for _ in range(25):
        ring = Fn.max_pool2d(ring, 3, 1, 1) * fr_
    cnt = int((ring > 0.5).sum().item())
    if cnt == prev:
        break
    prev = cnt
fph = erode(ring[0, 0] < 0.5, 0.3) & (gx >= xb(o.bow_from))
del ring, fr_
z_pl = 15.788 + 0.01194 * gx
z_top = torch.where(fph, z_pl, z_pl - o.fc_step) + o.close
blk = (fpf | fph)[:, :, None] & (zc[None, None, :] >= zb(15.9)) & (zc[None, None, :] <= z_top[:, :, None])
add = blk & ~inside; inside |= blk
print(f"forecastle raised to {o.fc_step:g} m under the helideck plane: footprint {int(fpf.sum()) * st * st:.0f} m2; helideck up to "
      f"the plane: {int(fph.sum()) * st * st:.0f} m2; {int(add.sum()) * st ** 3:.0f} m3 added", flush=True)
del blk
# superstructure core
ztop = torch.full((n[0], n[1]), -1e9, device=dev)
for lev in (13350, 16100, 18750):
    fp_, hz_ = (fp16, hz16) if lev == 16100 else deck(lev)
    fe = erode(fp_, o.core_in) & (gy.abs() <= o.core_y)
    ztop = torch.where(fe, torch.maximum(ztop, hz_), ztop)
    print(f"  core under the {lev / 1000:g} m deck: {int(fe.sum()) * st * st:.0f} m2", flush=True)
col = (ztop > -1e8)[:, :, None] & (zc[None, None, :] <= (ztop + o.close)[:, :, None])
# compass deck: control points 38-41 put it at Rhino 23.13, the user's at 22.956
fpc = erode(deck(22956)[0], 0.3)
col |= fpc[:, :, None] & (zc[None, None, :] >= zb(21.0)) & (zc[None, None, :] <= zb(23.13) + o.close)
add = col & ~inside; inside |= col
print(f"superstructure core: {int(add.sum()) * st ** 3:.0f} m3 added ({time.time() - t00:.0f} s)", flush=True)
del col, add, gx, gy, barrier, free, surf
torch.cuda.empty_cache()

# ---- where the photos' ship outlines show open air (outside the mask in >= --carve-frac of the photos that frame the
# point, at least 3), the user's model is wrong (e.g. its stem is 4 m ahead of the photos at the waterline): no prior there
if o.carve_ba:
    sys.path.insert(0, ".")
    import tools_shipsdf as TS
    trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(o.trust, encoding="utf-8") if "\t" in l} if o.trust else None
    data = TS.Data(o.carve_ba, 1200, 20, [0.0, -13.0, 4.6], [104.0, 13.0, 40.0], cache="work-rs-data2/shipsdf/cache_1200_z4.6.pt", trust=trust)
    sub = inside[::2, ::2, ::2]
    idx = torch.nonzero(sub)
    P = orgT + idx.float() * (2 * st)
    carved = torch.zeros(len(P), dtype=torch.bool, device=dev)
    for k in range(0, len(P), 200_000):
        nvis, nout = data.carve_votes(P[k:k + 200_000])
        carved[k:k + 200_000] = (nout >= 3) & (nout >= o.carve_frac * nvis)
    cm = torch.zeros_like(sub); cm[idx[carved, 0], idx[carved, 1], idx[carved, 2]] = True
    cm = cm.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)[:n[0], :n[1], :n[2]]
    cm = edt(cm, 4) * st <= 0.3
    rem = inside & cm
    inside &= ~cm
    print(f"photo outlines show air in {int(rem.sum()) * st ** 3:.0f} m3 of it: removed ({time.time() - t00:.0f} s)", flush=True)
    del data, cm, rem, sub
    torch.cuda.empty_cache()

# ---- and nothing outboard of (or ahead of / behind) a photo model's outer envelope: the sides and ends of the hull are
# well seen, so where the user's model sticks out there (fuller bow at the waterline) the photos win
run_sol = None
if o.env_run:
    sys.path.insert(0, ".")
    import tools_shipsdf as TS
    ck = torch.load(o.env_run + "/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    mr = TS.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); mr.load_state_dict(ck["model"]); mr.eval()
    sol = torch.zeros(tuple(n), dtype=torch.bool, device=dev)
    ys = torch.arange(n[1], device=dev) * st + org[1]; zs_ = torch.arange(n[2], device=dev) * st + org[2]
    YY, ZZ = torch.meshgrid(ys, zs_, indexing="ij")
    with torch.no_grad():
        for i in range(n[0]):
            P = torch.stack([torch.full_like(YY, org[0] + i * st), YY, ZZ], -1).reshape(-1, 3)
            sol[i] = (mr.sdf((P - TS.CENTER.to(dev)) / TS.SCALE) < 0).view(n[1], n[2])
    del mr
    ya = ys.abs()[None, :, None].expand(n[0], n[1], n[2])
    ymax = torch.where(sol, ya, torch.full_like(ya, -1.0)).amax(1)                    # nx x nz
    xs_ = torch.arange(n[0], device=dev) * st + org[0]
    xx = xs_[:, None, None].expand(n[0], n[1], n[2])
    xmax = torch.where(sol, xx, torch.full_like(xx, -1e3)).amax(0)                    # ny x nz
    xmin = torch.where(sol, xx, torch.full_like(xx, 1e3)).amin(0)
    keep = (ya <= ymax[:, None, :] - o.env_in) & (xx >= xmin[None] + o.env_in) & (xx <= xmax[None] - o.env_in)
    rem = inside & ~keep
    inside &= keep
    print(f"outside the photo model's envelope ({o.env_run}): {int(rem.sum()) * st ** 3:.0f} m3 removed ({time.time() - t00:.0f} s)", flush=True)
    run_sol = sol
    del ya, xx, keep, rem
    torch.cuda.empty_cache()

# ---- deck air (--deck-air): the open decks are flat and clear, so a layer above them is air.  Photos from the water
# never see a deck's surface, and without this the model keeps a lid at bulwark / railing height.  Only decks whose
# height is confirmed (control points, camera heights); columns where the photo model (--env-run) has something tall
# (mast, crane, dome: solid 1.6 - 4 m above the deck) are left to the photos
air = torch.zeros(tuple(n), dtype=torch.bool, device=dev)
if o.deck_air:
    gx, gy = torch.meshgrid(torch.arange(n[0], device=dev) * st + org[0], torch.arange(n[1], device=dev) * st + org[1], indexing="ij")
    levs = (7850, 13350, 16100, 18750, 22956)
    fps = {lev: (fp16 if lev == 16100 else deck(lev)[0]) for lev in levs}
    # level (mm), highest likely deck z (Rhino m, BA12 frame), band from / to (m above it), Rhino x range, |y| max.
    # Heights: aft deck control points 26, 62-66, 75, 76 at 7.79-8.04; bridge deck front corners 36/37 at 19.07;
    # compass deck corners 38-41 at 23.09-23.17; 13.35 and 16.1 m are the user's (a video camera on the 13.35 deck
    # allows up to about 13.7): their band starts higher
    DECKS = [(7850, 7.95, 0.15, 1.45, (6.0, 28.0), 4.5),          # aft working deck: clear wooden deck between the side gear
             (13350, 13.35, 0.45, 1.45, (30.0, 38.5), 9.0),
             (16100, 16.1, 0.45, 1.4, (36.0, 46.0), 9.0),             # aft end of the superstructure (not seen from on board)
             (18750, 19.07, 0.15, 1.15, (40.0, 70.0), 9.5),
             (22956, 23.13, 0.15, 1.2, (40.0, 70.0), 9.0)]            # compass deck
    to_rh = lambda X: s0 * X @ R0.T + t0
    xg = np.arange(n[0]) * st + org[0]
    x_rh = to_rh(np.c_[xg, np.zeros_like(xg), np.full_like(xg, 15.0)])[:, 0]
    zba = lambda z_rh: torch.tensor(to_ba(np.c_[x_rh, np.zeros_like(x_rh), np.full_like(x_rh, z_rh)])[:, 2], dtype=torch.float32, device=dev)
    for lev, h, c0, c1, (xa, xe), ym in DECKS:
        ex = fps[lev].clone()
        for m_ in levs:
            if m_ > lev:
                ex &= ~fps[m_]
        ex = erode(ex, o.air_in) & (gx >= xb(xa)) & (gx <= xb(xe)) & (gy.abs() <= ym)
        a0 = int(ex.sum())
        if run_sol is not None:
            kz = (zc[None, :] >= zba(h + 1.6)[:, None]) & (zc[None, :] <= zba(h + 4.0)[:, None])       # nx x nz
            tall = (run_sol & kz[:, None, :]).any(-1)
            tall = edt(tall, 5) * st <= 0.3
            ex &= ~tall
        zr = (zc[None, :] >= zba(h + c0)[:, None]) & (zc[None, :] <= zba(h + c1)[:, None])           # nx x nz
        a_ = ex[:, :, None] & zr[:, None, :] & ~inside
        air |= a_
        print(f"deck air above {lev / 1000:g} m (Rhino {h}): {a0 * st * st:.0f} m2 open deck, {int(ex.sum()) * st * st:.0f} m2 "
              f"without tall things, {int(a_.sum()) * st ** 3:.0f} m3 of air from {h + c0:.2f} to {h + c1:.2f}", flush=True)
    del gx, gy
if run_sol is not None:
    del run_sol
torch.cuda.empty_cache()

# ---- signed distance (m), shrunk by close + margin
K = int(np.ceil(o.band / st))
d_out = edt(~inside, K)                     # inside voxels: distance to the nearest outside voxel
sdf = torch.where(inside, -(d_out - 0.5), torch.zeros((), device=dev))
del d_out; torch.cuda.empty_cache()
d_in = edt(inside, K)
sdf = torch.where(inside, sdf, d_in - 0.5) * st + (o.close + o.margin)
del d_in; torch.cuda.empty_cache()
prior = sdf.half().cpu().numpy()
vol = float((sdf < 0).sum()) * st ** 3
np.savez_compressed(o.out, air=air.cpu().numpy(), grid=prior, org=org.astype(np.float32), step=np.float32(st),
                    info=f"user model 12CL, margin {o.margin}, close {o.close}, bow from Rhino x {o.bow_from}, core {o.core_in}/{o.core_y}, "
                         f"forecastle {o.fc_step} m under the helideck")
print(f"prior solid {vol:.0f} m3; wrote {o.out} ({time.time() - t00:.0f} s)", flush=True)
