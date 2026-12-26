"""Why is a control point far from a run's mesh although the SDF passes through it? Nearest mesh vertex + SDF profile along x and y."""
import sys, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_obj
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
run, cps = sys.argv[1], sys.argv[2].split(",")
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final_straight.obj", False); V = np.asarray(V)
import os; bp = T.read_ba_points(os.environ.get("SHIPSDF_BA", "work-rs-data2/control-mesh-ba12"))
f = lambda P: (m.sdf((torch.tensor(np.array(P), dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).detach().cpu().numpy()
ts = np.arange(-0.8, 0.81, 0.2)
for k, X in bp.items():
    if k.split()[-1] not in cps: continue
    X = np.array(X); d = np.linalg.norm(V - X, axis=1); i = d.argmin()
    print(f"{k}: nearest mesh vertex {d[i]*100:.0f} cm away, offset {np.round((V[i]-X)*100).astype(int)} cm")
    for ax in (0, 1, 2):
        P = [X + t * np.eye(3)[ax] for t in ts]
        print(f"   sdf along {'xyz'[ax]} {ts[0]:+.1f}..{ts[-1]:+.1f} m: " + " ".join(f"{v:+.0f}" for v in f(P)))
