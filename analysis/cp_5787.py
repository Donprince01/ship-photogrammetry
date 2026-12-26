"""Network sdf and exact mesh distance at the old point 57 and the new 57 / 87 positions, per run."""
import sys, numpy as np, torch
import tools_shipsdf as T, tools_mesh_metrics as M
from tools_sil_eval import read_obj
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.15)
Q = {"57 old (BA12, both clusters)": (40.80, 8.43, 17.00), "57 new": (41.1124, 8.3620, 16.9425), "87 new": (37.5045, 8.3704, 16.8927)}
X = torch.tensor(list(Q.values()), dtype=torch.float32, device=dev)
for run in sys.argv[1:]:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        s = (m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy().ravel()
    del m, ck; torch.cuda.empty_cache()
    V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final_straight.obj", False)
    F = F[V[F].mean(1)[:, 2] >= 4.7]
    sel = (np.abs(V[F].mean(1) - np.array([39.3, 8.4, 17.0])) < np.array([4, 2, 2])).all(1)
    P, N = M.samples(V, F[sel], 2_000_000)
    d = M.nearest(X, P).cpu().numpy() * 100
    for (k, _), a, b in zip(Q.items(), s, d):
        print(f"{run}  {k:30s} network sdf {a:+6.1f} cm   mesh distance {b:5.1f} cm")
