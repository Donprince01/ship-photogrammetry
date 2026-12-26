"""Per control point: network |sdf| and exact distance to sdf_final.obj / sdf_final_straight.obj, for each run."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T, tools_mesh_metrics as M
from tools_sil_eval import read_obj
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.15)
ba = "work-rs-data2/control-mesh-ba12"
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(f"{ba}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(sys.argv[1] if sys.argv[1].endswith(".csv") else "work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
if sys.argv[1].endswith(".csv"): sys.argv.pop(1)
names = list(pts); X = torch.tensor([pts[k] for k in names], dtype=torch.float32, device=dev)
res = {}
for run in sys.argv[1:]:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        res[(run, "net")] = np.abs((m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy().ravel())
    del m, ck; torch.cuda.empty_cache()
    for kind in ("sdf_final_straight",):
        V, F = read_obj(f"work-rs-data2/shipsdf/{run}/{kind}.obj", False)
        F = F[V[F].mean(1)[:, 2] >= 4.7]
        P, N = M.samples(V, F, 20_000_000)
        res[(run, kind)] = M.nearest(X, P).cpu().numpy() * 100
        del P, N; torch.cuda.empty_cache()
cols = list(res)
print(f"medians / p90 (cm), {len(names)} points (57/87/88/89 at their re-solved positions):")
for c in cols:
    print(f"  {c[0]} {c[1]:18s} median {np.median(res[c]):4.1f}  p90 {np.percentile(res[c], 90):4.1f}")
import pickle; pickle.dump((names, {f"{k[0]}:{k[1]}": v for k, v in res.items()}), open(sys.argv[0].replace(".py", ".pkl"), "wb"))
print("point     " + " ".join(f"{c[0]}:{c[1][:4]:>4s}" for c in cols))
for i in sorted(range(len(names)), key=lambda i: -max(res[c][i] for c in cols if c[1] != "net")):
    print(f"  {names[i]:9s} " + "  ".join(f"{res[c][i]:9.1f}" for c in cols))
