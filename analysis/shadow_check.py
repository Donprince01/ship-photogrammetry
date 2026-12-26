"""Is the network shadowed by the prior union?  At each control point: union / network-only / prior distance, and the
top surface (first air->solid crossing going down) of union, network and prior on the vertical line through it.
usage: PYTHONPATH=. python shadow_check.py <run-dir> [point numbers...]"""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.3)
run = sys.argv[1]
want = set(sys.argv[2:])
ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
C, S = T.CENTER.to(dev), T.SCALE


def net(p):
    if hasattr(m, "net_sdf"):
        return m.net_sdf(p)
    yc = m.bend[0] + m.bend[1] * p[:, 0] + m.bend[2] * p[:, 0] * p[:, 0]
    ps = torch.stack([p[:, 0], (p[:, 1] - yc).abs(), p[:, 2]], -1)
    out = m.g(torch.cat([m.grid((ps + 1) / 2), ps], -1))
    h = m.h(torch.cat([m.agrid((p + 1) / 2), p], -1))[:, 0]
    return m.box_sdf(p) + out[:, 0] + h


pts = {r["point"].split()[-1]: np.array([float(r[k]) for k in "xyz"]) for r in
       csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
ids = [k for k in pts if not want or k in want]
P = torch.tensor(np.array([pts[k] for k in ids]), dtype=torch.float32, device=dev)
zs = torch.arange(1.5, -1.5, -0.01, device=dev)                       # from 1.5 m above the point to 1.5 m below
L = P[:, None, :] + torch.stack([torch.zeros_like(zs), torch.zeros_like(zs), zs], -1)[None]
with torch.no_grad():
    q = (L.reshape(-1, 3) - C) / S
    du = (m.sdf(q) * S).view(len(ids), -1); dn = (net(q) * S).view(len(ids), -1); dp = (m.prior_sdf(q) * S).view(len(ids), -1)
    p0 = (P - C) / S
    u0, n0, q0 = m.sdf(p0) * S, net(p0) * S, m.prior_sdf(p0) * S


def top(d):
    hit = (d[:, :-1] > 0) & (d[:, 1:] <= 0)
    j = torch.where(hit.any(1), hit.int().argmax(1), torch.full_like(hit[:, 0], -1, dtype=torch.long))
    out = []
    for i, jj in enumerate(j.tolist()):
        out.append(float("nan") if jj < 0 else float(zs[jj] - 0.01 * d[i, jj] / (d[i, jj] - d[i, jj + 1] + 1e-9)))
    return np.array(out) * 100


tu, tn, tp = top(du), top(dn), top(dp)
print("point      x      y      z |  dist at point (cm): union   net  prior | top surface vs point (cm): union   net  prior   shadowed")
for i, k in enumerate(ids):
    sh = "YES" if (q0[i] < n0[i] and abs(u0[i]) > 0.05) else ""
    print(f"{k:>5s} {pts[k][0]:6.2f} {pts[k][1]:6.2f} {pts[k][2]:6.2f} | {u0[i] * 100:16.0f} {n0[i] * 100:5.0f} {q0[i] * 100:6.0f} |"
          f" {tu[i]:31.0f} {tn[i]:5.0f} {tp[i]:6.0f}   {sh}")
