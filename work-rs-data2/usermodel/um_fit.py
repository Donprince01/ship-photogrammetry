"""Fit the user's Rhino model to a ShipSDF run: per-axis stretch + shift + small rotation that best puts the user's
surfaces on the photo model's surface (robust: missing cranes / railings and inner faces are outliers).
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_fit.py <run-dir> [out.json]"""
import sys, json, numpy as np, torch
sys.path.insert(0, "work-rs-data2/usermodel")
import tools_shipsdf as T
from um_load import load
torch.manual_seed(0)
run = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else run + "/usermodel_fit.json"
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
F = F[~np.isin(G, app)]; G = G[~np.isin(G, app)]
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
Vb = ((V / 1000.0 - t0) / s0) @ R0                                    # Rhino mm -> BA m
a, b, c = Vb[F[:, 0]], Vb[F[:, 1]], Vb[F[:, 2]]
cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
rng = np.random.default_rng(0)
n = 1_500_000
pick = rng.choice(len(F), n, p=area / area.sum())
u, v = rng.random(n), rng.random(n); fl = u + v > 1; u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
P = a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])
keep = P[:, 2] > 5.0                                                    # above our waterline cut
P = P[keep]; gp = G[pick][keep]
dev = "cuda"
ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
for q in m.parameters():
    q.requires_grad_(False)
Pt = torch.tensor(P, dtype=torch.float32, device=dev)
ctr = torch.tensor([52.0, 0.0, 12.0], device=dev)
def sdf(X):
    out = []
    for k in range(0, len(X), 200_000):
        out.append(m.sdf((X[k:k + 200_000] - T.CENTER.to(dev)) / T.SCALE) * T.SCALE)
    return torch.cat(out).squeeze(-1)
def rot(r):
    rx, ry, rz = r
    cx, sx_, cy, sy_, cz, sz_ = torch.cos(rx), torch.sin(rx), torch.cos(ry), torch.sin(ry), torch.cos(rz), torch.sin(rz)
    o, z = torch.ones(()), torch.zeros(())
    Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cx, -sx_]), torch.stack([z, sx_, cx])]).to(dev)
    Ry = torch.stack([torch.stack([cy, z, sy_]), torch.stack([z, o, z]), torch.stack([-sy_, z, cy])]).to(dev)
    Rz = torch.stack([torch.stack([cz, -sz_, z]), torch.stack([sz_, cz, z]), torch.stack([z, z, o])]).to(dev)
    return Rz @ Ry @ Rx
def apply(X, p):
    return (rot(p[6:9].cpu()) @ ((X - ctr) * p[0:3]).T).T + ctr + p[3:6]
with torch.no_grad():
    d0 = sdf(Pt).abs()
sig = 0.3
def stats(d):
    d = d.cpu().numpy()
    return f"median {np.median(d) * 100:.0f} cm, share within 10 cm {np.mean(d < 0.1) * 100:.0f} %, within 30 cm {np.mean(d < 0.3) * 100:.0f} %"
print("as drawn:", stats(d0), flush=True)
p = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32, device=dev, requires_grad=True)
opt = torch.optim.Adam([p], lr=2e-3)
for it in range(600):
    idx = torch.randint(0, len(Pt), (200_000,), device=dev)
    X = apply(Pt[idx], p)
    d = m.sdf((X - T.CENTER.to(dev)) / T.SCALE).squeeze(-1) * T.SCALE
    loss = (d ** 2 / (d ** 2 + sig ** 2)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p[3] = p[3]; p[4].zero_(); p[6].zero_(); p[8].zero_()           # symmetric ship: no sideways shift, roll or yaw
    if it in (100, 300) :
        for g_ in opt.param_groups: g_["lr"] *= 0.3
    if it % 100 == 0 or it == 599:
        print(f"it {it} loss {loss.item():.4f}  stretch x {p[0].item():.4f} y {p[1].item():.4f} z {p[2].item():.4f}  shift x {p[3].item():+.3f} z {p[5].item():+.3f} m  pitch {np.degrees(p[7].item()):+.3f} deg", flush=True)
with torch.no_grad():
    X1 = apply(Pt, p); d1 = sdf(X1).abs()
print("fitted:", stats(d1))
res = dict(stretch=[float(x) for x in p[0:3]], shift_m=[float(x) for x in p[3:6]], rot_rad=[float(x) for x in p[6:9]], center_ba=[52.0, 0.0, 12.0],
           note="BA frame: X' = Rot(rot) ((X - c) * stretch) + c + shift, X = user model point in BA metres")
json.dump(res, open(out, "w"), indent=1)
# per-part residual after the fit (where the user's faces sit on our surface)
d1n = d1.cpu().numpy(); d0n = d0.cpu().numpy()
print("residual by part (median cm as drawn -> fitted, share within 30 cm fitted):")
for lab, ids in (("hull aft (hull layer)", [i for i, n in enumerate(names) if n.startswith("hull|")]),
                 ("hull fore (NORDIC)", [i for i, n in enumerate(names) if n.startswith("Layer_01_NORDIC")]),
                 ("Default (decks, superstructure)", [i for i, n in enumerate(names) if n.startswith("Default|")])):
    sel = np.isin(gp, ids)
    if sel.any():
        print(f"   {lab}: {np.median(d0n[sel]) * 100:.0f} -> {np.median(d1n[sel]) * 100:.0f} cm, {np.mean(d1n[sel] < 0.3) * 100:.0f} % within 30 cm (n {sel.sum()})")
np.save(run + "/usermodel_fit_resid.npy", np.c_[P, d0n, d1n, gp])
