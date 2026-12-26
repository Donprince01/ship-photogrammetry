"""Which photos see the decks, from how high up? For deck samples of a run's mesh (faces facing up, per deck region of
um_deck_heights.py), count the training cameras that see each sample (in the image, not hidden: sphere tracing in the
run's SDF), split by the elevation of the line of sight above the deck. usage: deck_views.py run"""
import sys, json, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras
run = sys.argv[1]; dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.1)
REG = [("aft working deck 7.85", 7.85, 5.0, 28.0, 0, 8.0), ("deck 10.7 aft pieces", 10.7, 29.5, 35.0, 5.0, 8.6),
       ("deck 13.35 exposed", 13.35, 33.5, 37.5, 0, 8.0), ("deck 16.1 superstructure aft", 16.1, 38.3, 44.8, 0, 7.7),
       ("deck 18.75 aft of wheelhouse", 18.75, 45.7, 46.8, 0, 7.6), ("deck 18.75 bridge wings", 18.75, 48.0, 64.0, 7.75, 8.1),
       ("deck 18.75 front of wheelhouse", 18.75, 65.2, 68.4, 0, 7.6), ("compass deck 22.956", 22.956, 47.6, 64.2, 0, 7.1),
       ("forecastle 16.1 behind helideck", 16.1, 70.0, 76.4, 0, 7.6), ("helideck top", 16.3, 78.0, 96.0, 0, 6.8),
       ("forecastle 16.1 beside helideck", 16.1, 78.0, 95.0, 7.45, 8.0)]
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")); s, R, t = tf["s"], np.array(tf["R"]), np.array(tf["t"])
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", map_location=dev, weights_only=False)
names = [n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if not d]
cams = [c for c in read_cameras("work-rs-data2/control-mesh-ba12") if c["name"] in set(names)]
print(f"{len(cams)} training cameras; keys {sorted(cams[0].keys())}")
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); ck["model"].setdefault("bend", torch.zeros(3, device=dev))
m.load_state_dict(ck["model"]); m.eval()
# deck samples: mesh faces facing up, inside each region (Rhino box -> BA)
V, F = [], []
for line in open(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", encoding="utf-8"):
    if line[:2] == "v ": V.append(line[2:].split())
    elif line[:2] == "f ": F.append(line[2:].split())
V = np.array(V, dtype=np.float64); F = np.array(F, dtype=np.int64) - 1
A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; N = np.cross(B - A, C - A); area = np.linalg.norm(N, axis=1) / 2
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; G = (A + B + C) / 3
Grh = (s * G @ R.T + t)
rng = np.random.default_rng(0)
Cc = np.array([-c["R"].T @ c["t"] for c in cams])
def visible(P):
    """P (n,3) BA points just above the deck; returns vis (n, ncam) bool and elevation (deg)"""
    n = len(P); vis = np.zeros((n, len(cams)), bool); elev = np.zeros((n, len(cams)))
    for j, c in enumerate(cams):
        q = (P - Cc[j]) @ c["R"].T
        z = q[:, 2]; u = c["fx"] * q[:, 0] / z + c["cx"]; v = c["fy"] * q[:, 1] / z + c["cy"]
        inim = (z > 0.5) & (u >= 0) & (u < c["w"]) & (v >= 0) & (v < c["h"])
        d = Cc[j] - P; L = np.linalg.norm(d, axis=1); elev[:, j] = np.degrees(np.arcsin(d[:, 2] / L))
        vis[:, j] = inim & (elev[:, j] > 0)
    # occlusion: march from each point toward each visible camera through the SDF (inside the box only)
    idx = np.argwhere(vis)
    lo = np.array(ck["box_lo"]); hi = np.array(ck["box_hi"])
    for k0 in range(0, len(idx), 200000):
        ii = idx[k0:k0 + 200000]
        o = torch.tensor(P[ii[:, 0]], dtype=torch.float32, device=dev)
        dr = torch.tensor(Cc[ii[:, 1]] - P[ii[:, 0]], dtype=torch.float32, device=dev); Lr = dr.norm(dim=1); dr = dr / Lr[:, None]
        tt = torch.full_like(Lr, 0.15); hit = torch.zeros_like(Lr, dtype=torch.bool); alive = torch.ones_like(hit)
        lo_t = torch.tensor(lo, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi, dtype=torch.float32, device=dev)
        for _ in range(96):
            x = o + dr * tt[:, None]
            inside = ((x >= lo_t) & (x <= hi_t)).all(1) & (tt < Lr)
            alive &= inside
            if not alive.any(): break
            with torch.no_grad():
                sd = m.sdf((x[alive] - T.CENTER.to(dev)) / T.SCALE) * T.SCALE
            st = torch.zeros_like(tt); st[alive] = sd
            hit |= alive & (st < 0.02)
            alive &= ~hit
            tt = tt + torch.clamp(st, min=0.05)
        vis[ii[hit.cpu().numpy(), 0], ii[hit.cpu().numpy(), 1]] = False
    return vis, elev
print(f"{'region':34s} {'n':>4s}  photos seeing it: top>25deg  mid 12-25  low<12 | per sample, top views: median  share with >=3 | low views median")
for name, zu, x0, x1, y0, y1 in REG:
    k = np.flatnonzero((N[:, 2] > 0.95) & (Grh[:, 0] > x0) & (Grh[:, 0] < x1) & (np.abs(Grh[:, 1]) >= y0) & (np.abs(Grh[:, 1]) < y1)
                       & (np.abs(Grh[:, 2] - zu) < 1.5))
    if len(k) == 0: print(f"{name:34s}    0"); continue
    k = rng.choice(k, size=min(150, len(k)), replace=False, p=area[k] / area[k].sum())
    P = G[k] + N[k] * 0.05
    vis, elev = visible(P)
    top = vis & (elev > 25); mid = vis & (elev > 12) & (elev <= 25); low = vis & (elev <= 12)
    cam_top = int((top.mean(0) > 0.3).sum()); cam_mid = int((mid.mean(0) > 0.3).sum()); cam_low = int((low.mean(0) > 0.3).sum())
    nt = top.sum(1)
    print(f"{name:34s} {len(k):4d}  {cam_top:16d}  {cam_mid:9d}  {cam_low:6d} | {np.median(nt):20.0f}  {np.mean(nt >= 3) * 100:12.0f} % | {np.median(low.sum(1)):8.0f}")
tops = sorted({cams[j]["name"].rsplit("_", 2)[0][:22] for j in range(len(cams)) if False})
