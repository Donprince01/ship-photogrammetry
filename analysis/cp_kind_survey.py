"""CPU survey (safe next to training): for every control point whose mesh is far from it, the field along the mean
direction to the cameras that clicked it (outward, toward the viewers) and the opposite way (inward).
  thin spike:  outward +, inward + (or 0)  -> the body behind is missing   -> --cp-solid
  dimple:      outward ~0 / -, inward -    -> a wall stands in front of it  -> air toward the cameras
usage: cp_kind_survey.py <run> [min mesh distance cm]"""
import sys, ntpath, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_obj, read_cameras
T.DEV = "cpu"; torch.set_num_threads(4)
run = sys.argv[1]; dmin = float(sys.argv[2]) if len(sys.argv) > 2 else 7.0
BA = "work-rs-data2/control-mesh-ba12"
bp = T.read_ba_points(BA)
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location="cpu")
ck["model"].setdefault("bend", torch.zeros(3)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); m.load_state_dict(ck["model"]); m.eval()
V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final_straight.obj", False); V = torch.tensor(np.asarray(V), dtype=torch.float32)
cams = {c["name"]: -np.asarray(c["R"]).T @ np.asarray(c["t"]).reshape(3) for c in read_cameras(BA)}
views = {}
for line in open("work-rs-data2/shipsdf/clicks_sight_20261219.csv", encoding="utf-8"):
    f = line.strip().split(",")
    if len(f) >= 4 and ntpath.basename(f[0]) in cams:
        views.setdefault(f[1], []).append(cams[ntpath.basename(f[0])])
def field(P):
    P = torch.tensor(np.asarray(P), dtype=torch.float32)
    with torch.no_grad():
        P2 = P.clone(); P2[:, 1] = P2[:, 1] + T.bend_y(m, P2[:, 0])
        return (m.sdf((P2 - T.CENTER) / T.SCALE) * T.SCALE * 100).numpy()
ts = np.array([0.05, 0.1, 0.2, 0.3, 0.45])
print(f"{run}: field (cm) along the mean viewing direction; mesh distance from {run}/sdf_final_straight.obj")
print(f"{'point':>9} {'mesh':>5} {'views':>5} {'spread':>6}  {'outward t=' + ' '.join(f'{t:.2f}' for t in ts):<40} inward")
for k, X in bp.items():
    if k.split()[-1] in ("57", "87", "88", "89"):
        continue
    X = np.asarray(X, dtype=np.float64)
    dm = float(torch.cdist(torch.tensor(X[None], dtype=torch.float32), V).min()) * 100
    if dm < dmin or k not in views:
        continue
    D = np.array(views[k]) - X; D /= np.linalg.norm(D, axis=1, keepdims=True)
    u = D.mean(0); spread = np.degrees(np.arccos(np.clip(D @ (u / np.linalg.norm(u)), -1, 1))).mean(); u /= np.linalg.norm(u)
    fo = field([X + t * u for t in ts]); fi = field([X - t * u for t in ts]); f0 = field([X])[0]
    print(f"{k:>9} {dm:5.1f} {len(D):5d} {spread:5.0f}d  {f0:+4.0f} | " + " ".join(f"{v:+4.0f}" for v in fo) + "   | " + " ".join(f"{v:+4.0f}" for v in fi)
          + f"   dir ({u[0]:+.2f},{u[1]:+.2f},{u[2]:+.2f})")
