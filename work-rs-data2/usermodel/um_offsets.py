"""Per face of the user's Rhino model: where is the photo model's surface along the face normal (within +-1.5 m)?
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_offsets.py <run-dir> <out-prefix>
Writes <out-prefix>_faces.csv (one row per Rhino object: area, direction, median offset ours - yours, coverage) and
<out-prefix>_samples.npy (Rhino-frame sample points with offsets) for the colour render."""
import sys, json, csv, numpy as np, torch
sys.path.insert(0, "work-rs-data2/usermodel")
import tools_shipsdf as T
from um_load import load
run, pre = sys.argv[1], sys.argv[2]
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
sel = ~np.isin(G, app); F = F[sel]; G = G[sel]
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
to_ba = lambda X: ((X / 1000.0 - t0) / s0) @ R0
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1); nrm = cr / (2 * area[:, None] + 1e-12)
rng = np.random.default_rng(1)
n = 600_000
pick = rng.choice(len(F), n, p=area / area.sum())
u, v = rng.random(n), rng.random(n); fl = u + v > 1; u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
P = a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])      # Rhino mm
N = nrm[pick]; gp = G[pick]
Pb = to_ba(P); Nb = N @ R0                                                               # BA frame (rotation only)
keep = Pb[:, 2] > 4.9
P, N, gp, Pb, Nb = P[keep], N[keep], gp[keep], Pb[keep], Nb[keep]
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
ts = torch.arange(-1.5, 1.5001, 0.02, device=dev)                                        # metres along the normal (BA)
best = np.full(len(Pb), np.nan, np.float32)
with torch.no_grad():
    for k in range(0, len(Pb), 2_500):
        p = torch.tensor(Pb[k:k + 2_500], dtype=torch.float32, device=dev); nn_ = torch.tensor(Nb[k:k + 2_500], dtype=torch.float32, device=dev)
        X = p[:, None] + nn_[:, None] * ts[None, :, None]
        d = (m.sdf((X.reshape(-1, 3) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).view(len(p), len(ts))
        sgn = d > 0
        cross = sgn[:, 1:] != sgn[:, :-1]                                                # zero crossing between t_i and t_i+1
        t0_, t1_ = ts[:-1], ts[1:]
        d0_, d1_ = d[:, :-1], d[:, 1:]
        tc = t0_ + (t1_ - t0_) * (d0_ / (d0_ - d1_ + 1e-12))
        tc = torch.where(cross, tc, torch.full_like(tc, float("inf")))
        j = tc.abs().argmin(1)
        tb = tc.gather(1, j[:, None]).squeeze(1)
        best[k:k + 2_500] = torch.where(torch.isfinite(tb), tb, torch.full_like(tb, float("nan"))).cpu().numpy()
# signed offset in Rhino terms (metres): positive = our surface further along the face's outward axis direction
ax = np.argmax(np.abs(N), 1)
off = best * s0                                                                           # BA m -> Rhino m (scale)
sgn_axis = np.sign(N[np.arange(len(N)), ax])
# report "ours minus yours" along +X (forward), +|Y| (outboard), +Z (up)
outward = np.where(ax == 1, np.sign(P[:, 1]) * sgn_axis, sgn_axis)
delta = off * outward          # for ax 0: + = ours more forward along +x ; ax 1: + = ours more outboard ; ax 2: + = ours higher
np.save(pre + "_samples.npy", np.c_[P, ax, delta, gp])
rows = []
for g in np.unique(gp):
    s = gp == g
    lay, nm, oid = names[g].split("|")
    tot_area = area[G == g].sum() / 1e6
    d_ = delta[s]; ok = np.isfinite(d_)
    axn = np.bincount(ax[s], minlength=3).argmax()
    rows.append(dict(layer=lay, name=nm, id=oid, area_m2=round(float(tot_area), 1), axis="XYZ"[axn], n=int(s.sum()),
                     coverage=round(float(ok.mean()), 2), median_m=round(float(np.median(d_[ok])), 3) if ok.sum() > 10 else "",
                     p25_m=round(float(np.percentile(d_[ok], 25)), 3) if ok.sum() > 10 else "", p75_m=round(float(np.percentile(d_[ok], 75)), 3) if ok.sum() > 10 else "",
                     bbox_mm=" ".join(f"{x:.0f}" for x in np.r_[P[s].min(0), P[s].max(0)])))
rows.sort(key=lambda r: -r["area_m2"])
with open(pre + "_faces.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(P)} samples above the waterline cut; crossing found for {np.isfinite(delta).mean() * 100:.0f} %")
print("largest faces (median offset ours - yours: X forward / Y outboard / Z up, metres; coverage):")
for r in rows[:45]:
    print(f"  {r['layer'][:14]:14s} {r['area_m2']:7.1f} m2  {r['axis']}  {str(r['median_m']):>7s}  [{str(r['p25_m']):>7s} {str(r['p75_m']):>7s}]  cov {r['coverage']:.2f}  bbox {r['bbox_mm']}")
