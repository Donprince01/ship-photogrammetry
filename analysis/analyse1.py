import time, numpy as np, torch
import tools_shipsdf as T, tools_mesh_metrics as M
DEV = 'cuda'; C, S = T.CENTER.to(DEV), T.SCALE
torch.cuda.set_per_process_memory_fraction(0.75)
box_lo, box_hi = [0.0, -13.0, 4.6], [104.0, 13.0, 40.0]
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12.txt', encoding="utf-8") if "\t" in l}
data = T.Data('work-rs-data2/control-mesh-ba12', 800, 20, box_lo, box_hi, cache='work-rs-data2/shipsdf/cache_800_z4.6.pt', trust=trust)
def load(p):
    ck = torch.load(p, weights_only=False, map_location=DEV)
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(DEV); ck["model"].setdefault("bend", torch.zeros(3, device=DEV))
    m.load_state_dict(ck["model"]); return m, ck
model, ck = load('work-rs-data2/shipsdf/run7/model.pt')
blo, bhi = torch.tensor(box_lo, device=DEV), torch.tensor(box_hi, device=DEV)
def tm(fn, n=6):
    fn(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000
print("=== 1. time per training step, by part (ms) ===")
npix = int(data.pix.shape[0]) if hasattr(data, 'pix') else -1
def rend(ni, nr):
    def f():
        model.zero_grad(set_to_none=True)
        ro, rd, rgb, m, ids = data.sample(ni, nr)
        r = T.render(model, ro, rd, ids, n_coarse=32, n_up=16, steps=3, cos_anneal=1.0)
        hit = r['hit']; ((r['rgb'] - rgb[hit]) ** 2).mean().add(r['opacity'].mean()).add(r['grad'].norm(dim=-1).mean()).backward()
    return f
for ni, nr in ((64, 16), (64, 32), (64, 64)):
    torch.cuda.reset_peak_memory_stats(); print(f"   render + backward, {ni * nr} rays: {tm(rend(ni, nr)):.0f} ms, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
Pc = torch.rand(24576, 3, device=DEV) * (bhi - blo) + blo
print(f"   carve votes, 24576 points over {int(data.carve_ids.sum()) if data.carve_ids.dtype == torch.bool else len(data.carve_ids)} photos: {tm(lambda: data.carve_votes(Pc)):.0f}")
def solid():
    with torch.no_grad():
        Ps = torch.rand(8192, 3, device=DEV) * (bhi - blo) + blo; Ps[:, 2] = blo[2] + torch.rand(8192, device=DEV) * (7.0 - blo[2])
        yq = Ps[:, 1].abs()[:, None] + torch.arange(1, 53, device=DEV)[None] * 0.25
        Q = torch.stack([Ps[:, 0, None].expand_as(yq), yq, Ps[:, 2, None].expand_as(yq)], -1).reshape(-1, 3)
        model.sdf((Q - C) / S)
print(f"   solid-hull test (8192 x 52 points, no gradient): {tm(solid):.0f}")
P7 = torch.rand(16384, 3, device=DEV) * (bhi - blo) + blo
def free():
    model.zero_grad(set_to_none=True)
    s, n = T.sdf_normal(model, (P7 - C) / S)
    with torch.no_grad(): model.sdf((P7 - C) / S)
    model.sdf((P7 * 0.99 - C) / S).sum().backward()
print(f"   free-space lines (16384): {tm(free):.0f}")
def ties():
    model.zero_grad(set_to_none=True); model.sdf((P7[:8192] - C) / S).sum().backward()
print(f"   tie points (8192): {tm(ties):.0f}")
def smooth():
    model.zero_grad(set_to_none=True)
    _, _, _, g1 = model.sdf_grad((P7[:3000] - C) / S); _, _, _, g2 = model.sdf_grad((P7[:3000] * 1.001 - C) / S)
    ((g1 - g2) ** 2).sum().backward()
print(f"   smoothness (3000 pairs): {tm(smooth):.0f}")
opt = torch.optim.Adam(model.parameters(), lr=1e-9)
print(f"   optimizer step: {tm(lambda: opt.step()):.0f}")
print(f"   GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
tot = sum(int(w) * int(h) for w, h in zip(data.W.tolist(), data.H.tolist()))
print(f"   training pixels in the cache: {tot / 1e6:.0f} M; one run of 16000 steps x ~1000 rays looks at {16e6 / tot * 100:.0f} % of them once")

print("=== 2. how much the surface still moves late in a run (hull and superstructure walls) ===")
for a, b in (('run6_it8000', 'run6_final'), ('run7_it8000', 'run7')):
    ma, _ = load(f'work-rs-data2/shipsdf/{a}/model.pt')
    mesh = f'work-rs-data2/shipsdf/{b}/sdf_final.obj'
    V, F = M.read_obj(mesh, False); P, N = M.samples(V, F, 4_000_000)
    sel = (P[:, 2] > 5) & (N[:, 1].abs() > 0.7) & (P[:, 1].abs() > 3)
    with torch.no_grad():
        d = torch.cat([ma.sdf((P[sel][k:k + 200000] - C) / S) for k in range(0, int(sel.sum()), 200000)]) * S
    print(f"   {a} -> {b}: side walls moved {d.abs().mean() * 100:.1f} cm on average (90 % within {d.abs().quantile(0.9) * 100:.1f} cm)")
    del ma

print("=== 3. tie points: real scatter around the surface vs the precision the tool assumes ===")
tP, tsig, op, oc = T.load_ties('work-rs-data2/control-mesh-ba12', ck['names'], ck['box_lo'], ck['box_hi'])
tP = torch.tensor(tP, dtype=torch.float32, device=DEV); tsig = torch.tensor(tsig, dtype=torch.float32, device=DEV)
with torch.no_grad():
    r = torch.cat([model.sdf((tP[k:k + 50000] - C) / S) for k in range(0, len(tP), 50000)]) * S
for a_, b_ in ((0, .05), (.05, .1), (.1, .2), (.2, .5), (.5, 9)):
    m = (tsig >= a_) & (tsig < b_)
    rr = r[m]; mad = 1.4826 * (rr - rr.median()).abs().median()
    print(f"   assumed {a_*100:3.0f}-{b_*100:3.0f} cm: {int(m.sum()):6d} ties, real scatter (robust) {mad*100:5.1f} cm, within 10 cm of surface {(rr.abs() < .1).float().mean()*100:3.0f} %")
