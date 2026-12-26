import sys, csv, numpy as np, torch
from pathlib import Path
import tools_mesh_metrics as M
from tools_sil_eval import read_obj
import os; ba = os.environ.get("SHIPSDF_BA", "work-rs-data2/control-mesh-ba12")
pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(Path(ba) / "ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
Q = torch.tensor(np.array(list(pts.values())), dtype=torch.float32, device=M.DEV)
res = {}
A, B = sys.argv[1], sys.argv[2]
for lab, path in ((A, f"work-rs-data2/shipsdf/{A}/sdf_final_straight.obj"), (B, f"work-rs-data2/shipsdf/{B}/sdf_final_straight.obj")):
    V, F = read_obj(path, False)
    F = F[V[F].mean(1)[:, 2] >= 4.7]
    P, N = M.samples(V, F, 20_000_000)
    res[lab] = M.nearest(Q, P).cpu().numpy() * 100
    del P, N; torch.cuda.empty_cache()
names = list(pts)
order = np.argsort(-(res[B] - res[A]))
print(f"point        x      y      z   {A} cm  {B} cm   (median {np.median(res[A]):.1f} / {np.median(res[B]):.1f}, p90 {np.percentile(res[A], 90):.1f} / {np.percentile(res[B], 90):.1f})")
for i in order[:25]:
    p = pts[names[i]]
    print(f"{names[i]:10s} {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f}  {res[A][i]:7.1f}  {res[B][i]:7.1f}")
