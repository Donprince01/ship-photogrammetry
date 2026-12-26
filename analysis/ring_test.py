"""How the outer ring (r0..r1, face gate cos, off-surface limit maxoff) around the trained automatic points sits on a
run's surface: share of samples kept and |sdf| on the kept ones (= how far the surface is from the point's plane)."""
import sys, csv, math, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
run, r0, r1, cosg, maxoff = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
f = sys.argv[6] if len(sys.argv) > 6 else "work-rs-data2/auto_points/auto_all20.csv"
k = 32
rows = [r_ for r_ in csv.DictReader(open(f, encoding="utf-8")) if int(r_["point"].split()[-1]) % 5 != 0]
cpx = torch.tensor([[float(r_[c]) for c in "xyz"] for r_ in rows], dtype=torch.float32, device=dev)
reg = np.array([r_["region"] for r_ in rows])
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
c0 = T.CENTER.to(dev); S = T.SCALE
sdf = lambda Q: m.sdf((Q - c0) / S) * S
torch.manual_seed(0)
with torch.no_grad():
    hh = 0.3
    g = torch.stack([sdf(cpx + hh * e) - sdf(cpx - hh * e) for e in torch.eye(3, device=dev)], -1) / (2 * hh)
    gn = g.norm(dim=-1); nrm = g / gn[:, None].clamp(min=1e-6); okp = (gn > 0.6) & (gn < 1.4)
    ref = torch.where(nrm[:, 2:3].abs() < 0.9, torch.tensor([0.0, 0.0, 1.0], device=dev), torch.tensor([1.0, 0.0, 0.0], device=dev))
    t1 = torch.cross(nrm, ref.expand_as(nrm), dim=-1); t1 = t1 / t1.norm(dim=-1, keepdim=True); t2 = torch.cross(nrm, t1, dim=-1)
    th = torch.rand(len(cpx), k, device=dev) * 2 * math.pi
    rr = torch.sqrt(r0 ** 2 + (r1 ** 2 - r0 ** 2) * torch.rand(len(cpx), k, device=dev))
    Qp = cpx[:, None] + rr[..., None] * (torch.cos(th)[..., None] * t1[:, None] + torch.sin(th)[..., None] * t2[:, None])
    Qn = nrm[okp][:, None].expand(-1, k, -1).reshape(-1, 3); Qp = Qp[okp].reshape(-1, 3); rq = rr[okp].reshape(-1)
    gq = torch.stack([sdf(Qp + 0.05 * e) - sdf(Qp - 0.05 * e) for e in torch.eye(3, device=dev)], -1)
    gq = gq / gq.norm(dim=-1, keepdim=True).clamp(min=1e-9); s0 = sdf(Qp)
    keep = ((gq * Qn).sum(-1) > cosg) & (s0.abs() < maxoff)
    print(f"{run} ring {r0}-{r1} cos {cosg} maxoff {maxoff}: points usable {int(okp.sum())}/{len(cpx)}; samples kept {keep.float().mean()*100:.0f} %")
    edges = np.linspace(r0, r1, 4)
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (rq >= a) & (rq < b)
        print(f"   ring {a:.2f}-{b:.2f} m: kept {keep[sel].float().mean()*100:3.0f} %, |sdf| on kept median {s0[sel & keep].abs().median()*100:.1f} cm, "
              f"p90 {s0[sel & keep].abs().quantile(0.9)*100:.1f} cm; on dropped median {s0[sel & ~keep].abs().median()*100:.1f} cm")
    kp = keep.reshape(-1, k).float().mean(1).cpu().numpy(); sk = (s0.abs() * keep).reshape(-1, k).sum(1).cpu().numpy() / np.maximum(keep.reshape(-1, k).sum(1).cpu().numpy(), 1)
    rg = reg[okp.cpu().numpy()]
    print("   per region: kept share, mean |sdf| on kept (cm)")
    for r_ in sorted(set(rg)):
        s_ = rg == r_
        print(f"      {r_:14s} n {s_.sum():3d}  kept {kp[s_].mean()*100:3.0f} %  |sdf| {np.median(sk[s_])*100:4.1f}")
