import sys, torch, numpy as np, math
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
import tools_shipsdf as T
ba = 'C:/Projects/Turva-Photogrammetry/work-rs-data2/control-mesh-ba12'
pts = T.read_ba_points(ba)
aft = np.array([pts[f'point {i}'] for i in [62, 63, 64, 65, 66, 67, 26, 33, 34, 76] if f'point {i}' in pts])
heli = np.array([pts[f'point {i}'] for i in [2, 23, 44, 45, 46, 47, 48, 49, 50, 51, 52] if f'point {i}' in pts])
print('aft deck points x', aft[:, 0].min().round(1), aft[:, 0].max().round(1), ' |y| max', np.abs(aft[:, 1]).max().round(1), ' z', aft[:, 2].min().round(2), aft[:, 2].max().round(2))
print('helideck points x', heli[:, 0].min().round(1), heli[:, 0].max().round(1), ' z', heli[:, 2].min().round(2), heli[:, 2].max().round(2))
ck = torch.load('C:/Projects/Turva-Photogrammetry/work-rs-data2/shipsdf/run3_it4000/model.pt', weights_only=False)
data = T.Data(ba, 800, 20, ck['box_lo'], ck['box_hi'], cache='C:/Projects/Turva-Photogrammetry/work-rs-data2/shipsdf/cache_800_z4.6.pt')
dev = 'cuda'
zdeck = float(np.median(aft[:, 2]))
# points just below the aft deck (inside the hull for sure)
g = torch.Generator(device=dev).manual_seed(0)
P = torch.stack([torch.rand(20000, device=dev, generator=g) * 20 + 4, (torch.rand(20000, device=dev, generator=g) - 0.5) * 10,
                 torch.rand(20000, device=dev, generator=g) * (zdeck - 1.0 - 5.0) + 5.0], 1)
nvis, nout = data.carve_votes(P)
carved = (nout >= 3) & (nout >= 0.4 * nvis)
print(f'below aft deck (z 5..{zdeck - 1:.1f}): nvis median {nvis.median():.0f}, nout median {nout.median():.0f}, carved by masks: {carved.float().mean():.1%}')
Ph = torch.stack([torch.rand(20000, device=dev, generator=g) * 14 + float(heli[:, 0].min()) + 2, (torch.rand(20000, device=dev, generator=g) - 0.5) * 8,
                  torch.rand(20000, device=dev, generator=g) * 2 + float(np.median(heli[:, 2])) - 2.5], 1)
nvis, nout = data.carve_votes(Ph)
carved = (nout >= 3) & (nout >= 0.4 * nvis)
print(f'just below helideck: nvis median {nvis.median():.0f}, nout median {nout.median():.0f}, carved by masks: {carved.float().mean():.1%}')
# free-space segments crossing the box below the aft deck
tP, tsig, op, oc = T.load_ties(ba, [m['name'] for m in data.meta], ck['box_lo'], ck['box_hi'])
X = torch.tensor(tP, dtype=torch.float32, device=dev)[torch.tensor(op, device=dev)]
C = data.C[torch.tensor(oc, device=dev)]
sig = torch.tensor(tsig, dtype=torch.float32, device=dev)[torch.tensor(op, device=dev)]
dist = (X - C).norm(dim=-1); dn = (X - C) / dist[:, None]
t_end = dist - (0.3 + 2 * sig).clamp(max=3.0)
def crossing(lo, hi):
    lo = torch.tensor(lo, device=dev); hi = torch.tensor(hi, device=dev)
    near, far, ok = T.ray_box(C, dn, lo, hi)
    return ok & (near < t_end)
for name, lo, hi in [('aft hull below deck', [4, -5, 5.0], [24, 5, zdeck - 1.0]), ('below helideck', [float(heli[:, 0].min()) + 2, -4, float(np.median(heli[:, 2])) - 2.5], [float(heli[:, 0].min()) + 16, 4, float(np.median(heli[:, 2])) - 0.5])]:
    cr = crossing(lo, hi)
    cams = torch.unique(torch.tensor(oc, device=dev)[cr])
    onb = (~data.maskcam[cams]).sum().item()
    print(f'{name}: {int(cr.sum())} free-space lines pass through it, from {len(cams)} photos ({onb} on board)')
    if len(cams):
        cnt = torch.bincount(torch.tensor(oc, device=dev)[cr], minlength=len(data.meta))
        top = torch.argsort(cnt, descending=True)[:8]
        for i in top.tolist():
            if cnt[i] == 0: break
            m = data.meta[i]
            print(f'   {cnt[i].item():5d}  {m["name"]}  C={np.round(m["C"], 1)}  onboard={not m["maskcam"]}')
