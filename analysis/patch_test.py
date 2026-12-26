"""Replica of the --cpx-patch term on a finished run: how far off the surface is the disc around each trained point?"""
import sys, csv, math, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
run, r = sys.argv[1], float(sys.argv[2])
rows = [x for x in csv.DictReader(open("work-rs-data2/auto_points/auto_all.csv", encoding="utf-8")) if int(x["point"].split()[-1]) % 5 != 0]
cpx = torch.tensor([[float(x[k]) for k in "xyz"] for x in rows], dtype=torch.float32, device=dev)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
model = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); model.load_state_dict(ck["model"]); model.eval()
SCALE, CENTER = T.SCALE, T.CENTER
with torch.no_grad():
    hh = 0.3; c0 = CENTER.to(dev)
    g = torch.stack([model.sdf((cpx + hh * e - c0) / SCALE) - model.sdf((cpx - hh * e - c0) / SCALE) for e in torch.eye(3, device=dev)], -1) * SCALE / (2 * hh)
    gn = g.norm(dim=-1); nrm = g / gn[:, None].clamp(min=1e-6)
    okp = (gn > 0.6) & (gn < 1.4)
    ref = torch.where(nrm[:, 2:3].abs() < 0.9, torch.tensor([0.0, 0.0, 1.0], device=dev), torch.tensor([1.0, 0.0, 0.0], device=dev))
    t1 = torch.cross(nrm, ref.expand_as(nrm), dim=-1); t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    t2 = torch.cross(nrm, t1, dim=-1)
    K = 64
    th = torch.rand(len(cpx), K, device=dev) * 2 * math.pi
    rr = r * torch.sqrt(torch.rand(len(cpx), K, device=dev))
    Qp = cpx[:, None] + rr[..., None] * (torch.cos(th)[..., None] * t1[:, None] + torch.sin(th)[..., None] * t2[:, None])
    sq = (model.sdf((Qp.reshape(-1, 3) - c0) / SCALE) * SCALE).reshape(len(cpx), K) * 100
    s0 = (model.sdf((cpx - c0) / SCALE) * SCALE * 100)
    print(f"{run} r {r}: usable normals {int(okp.sum())} of {len(cpx)} (|grad| median {gn.median():.2f}); at the point |sdf| median {s0.abs().median():.1f} cm;"
          f" on the disc: per-point median |sdf| median {sq.abs().median(1).values[okp].median():.1f} cm, p90 {sq.abs().median(1).values[okp].quantile(0.9):.1f} cm")
    # how the normal compares with the one from autograd at the point
    _, na = T.sdf_normal(model, (cpx - c0) / SCALE)
    ang = torch.rad2deg(torch.acos((na * nrm).sum(-1).abs().clamp(max=1)))
    print(f"   angle between the +-{hh} m normal and the local one: median {ang[okp].median():.0f} deg, p90 {ang[okp].quantile(0.9):.0f} deg")
