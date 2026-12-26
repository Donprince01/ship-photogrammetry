import sys, csv, numpy as np, torch
import tools_mesh_metrics as M
ba = 'work-rs-data2/control-mesh-ba12'
pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(ba + "/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
near = {k: v.round(2) for k, v in pts.items() if 30 < v[0] < 60 and 4 < v[2] < 12 and abs(v[1]) > 6}
print("control points near the hull test area:", near)
for mesh in sys.argv[1:]:
    V, F = M.read_obj(mesh, False)
    P, N = M.samples(V, F, 20_000_000)
    for side, sgn in (("port", 1), ("stbd", -1)):
        sel = (P[:, 0] > 35) & (P[:, 0] < 55) & (P[:, 2] > 6) & (P[:, 2] < 10) & (P[:, 1] * sgn > 7) & (N[:, 1] * sgn > 0.7)
        X = P[sel]; x, z, y = X[:, 0] - 45, X[:, 2] - 8, X[:, 1] * sgn
        A = torch.stack([torch.ones_like(x), x, z, x * x, z * z, x * z], 1); w = torch.ones_like(y)
        for _ in range(4):
            c = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]; r = y - A @ c
            s = 1.4826 * r.abs().median() + 1e-4; w = (r.abs() < 3 * s).float()
        ok = w > 0; xi = ((x + 10) // 2).long().clamp(0, 9); zi = ((z + 2) // 1).long().clamp(0, 3)
        b = xi * 4 + zi
        cnt = torch.bincount(b[ok], minlength=40).float().clamp(min=1)
        mean = torch.bincount(b[ok], weights=r[ok], minlength=40) / cnt
        within = r[ok] - mean[b[ok]]
        print(f"{mesh.split('/')[-2]} {side}: rms {r[ok].pow(2).mean().sqrt()*100:.1f} cm = between 2x1 m cells {mean[cnt>1].pow(2).mean().sqrt()*100:.1f} + within cells {within.pow(2).mean().sqrt()*100:.1f}; outliers {100*(1-ok.float().mean()):.1f}%")
        print("   cell mean offset cm, rows z 9.5..6.5, cols x 36..54:")
        for zz in (3, 2, 1, 0):
            print("   " + " ".join(f"{mean[xx*4+zz].item()*100:5.0f}" for xx in range(10)))
