"""CPU unit test of tools_shipsdf.cp_air_setup / cp_air_loss on a finished run (sight lines from the clicks + BA cameras)."""
import sys, ntpath, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras
T.DEV = "cpu"; torch.set_num_threads(4); torch.manual_seed(0)
run = sys.argv[1]; want = set(sys.argv[2].split(","))
BA = "work-rs-data2/control-mesh-ba12"
cpd = T.read_ba_points(BA); keys = list(cpd.keys())
cps = torch.tensor(np.array(list(cpd.values())), dtype=torch.float32)
cams = read_cameras(BA); idx = {c["name"]: i for i, c in enumerate(cams)}
C = torch.tensor(np.array([-np.asarray(c["R"]).T @ np.asarray(c["t"]).reshape(3) for c in cams]), dtype=torch.float32)
pos = {k: i for i, k in enumerate(keys)}; A, B = [], []
for line in open("work-rs-data2/shipsdf/clicks_sight_20261219.csv", encoding="utf-8"):
    f = line.strip().split(",")
    if len(f) >= 4 and ntpath.basename(f[0]) in idx and f[1] in pos:
        A.append(idx[ntpath.basename(f[0])]); B.append(pos[f[1]])
sl_cam, sl_pt = torch.tensor(A), torch.tensor(B); sl_open = torch.ones(len(cams), dtype=torch.bool)
air = T.cp_air_setup(cps, keys, want, sl_cam, sl_pt, sl_open, C)
print("setup:", [tuple(v.shape) for v in air], "points", [keys[i] for i in air[0].tolist()], "counts", air[2].tolist())
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location="cpu")
ck["model"].setdefault("bend", torch.zeros(3)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); m.load_state_dict(ck["model"]); m.eval()
base = torch.stack([cps[:, 0], cps[:, 1] + T.bend_y(m, cps[:, 0]), cps[:, 2]], -1).detach()
for p in sorted(want, key=int):
    a1 = [v for v in air]
    sel = [j for j, i in enumerate(air[0].tolist()) if keys[i].split()[-1] == p]
    if not sel: continue
    j = sel[0]; one = (air[0][j:j+1], torch.zeros(1, dtype=torch.long), air[2][j:j+1], air[3][air[1][j]:air[1][j] + air[2][j]])
    L = T.cp_air_loss(m, base, C, one, 4096, 0.03, 0.4, 0.2)
    print(f"  point {p}: loss {L.item() * 100:.2f} cm (mean shortfall of the field below 0.2 * t)")
L = T.cp_air_loss(m, base, C, air, 256, 0.03, 0.4, 0.2)
m.zero_grad(); L.backward(); g = sum(float(q.grad.abs().sum()) for q in m.parameters() if q.grad is not None)
print(f"all listed, 256 samples: loss {L.item() * 100:.2f} cm, gradient reaches the model: {g > 0}")
