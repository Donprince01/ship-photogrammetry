"""Do the trained automatic points sit on local bumps? For each point: plane fitted to the mesh in a ring 0.25-0.6 m
around it; distance of the point to that plane (signed along the plane normal pointing to air) vs. its distance to
the mesh. Trained points on a bump: near the mesh, but far from the ring plane."""
import sys, csv, numpy as np, torch
from tools_sil_eval import read_obj
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.10)
rows = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all.csv", encoding="utf-8")))
P = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=dev)
held = np.array([int(r["point"].split()[-1]) % 5 == 0 for r in rows]); reg = np.array([r["region"] for r in rows])
for run in sys.argv[1:]:
    V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", False)
    V = torch.tensor(np.asarray(V, dtype=np.float32), device=dev)
    lo = P.min(0).values - 1; hi = P.max(0).values + 1
    V = V[((V >= lo) & (V <= hi)).all(-1)]
    dm, dp = [], []
    for i in range(len(P)):
        d = (V - P[i]).norm(dim=-1)
        dm.append(float(d.min()))
        ring = V[(d > 0.25) & (d < 0.6)]
        if len(ring) < 30: dp.append(np.nan); continue
        c = ring.mean(0); U, S_, Vh = torch.linalg.svd(ring - c, full_matrices=False)
        n = Vh[-1]
        dp.append(abs(float((P[i] - c) @ n)))
    dm = np.array(dm) * 100; dp = np.array(dp) * 100
    for lab, s in (("trained", ~held), ("held out", held)):
        print(f"{run} {lab:9s} n {s.sum():3d}: distance to mesh median {np.nanmedian(dm[s]):5.1f} cm; to the plane of the mesh 0.25-0.6 m around: median {np.nanmedian(dp[s]):5.1f}, p75 {np.nanpercentile(dp[s],75):5.1f} cm")
    big = (~held) & (dp - dm > 4)
    print(f"   trained points sitting >4 cm off their ring plane but on the mesh: {big.sum()} of {(~held).sum()}; by region:",
          {g: int((big & (reg == g)).sum()) for g in sorted(set(reg[big]))})
