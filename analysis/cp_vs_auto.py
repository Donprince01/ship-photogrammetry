"""Do the user CPs that moved away from run17's surface disagree with nearby automatic points?
For each CP: SDF at the CP in run16/run17, and a plane fitted through automatic points within R m
(distance of the CP from that plane, along its normal)."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.06)
cps = sys.argv[1].split(","); R = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
def load(run):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval(); return m
M = {r: load(r) for r in ("run16", "run17")}
def f(m, P):
    with torch.no_grad():
        return (m.sdf((torch.tensor(np.atleast_2d(P), dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE * 100).cpu().numpy().ravel()
bp = T.read_ba_points("work-rs-data2/control-mesh-ba12")
A = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all17.csv", encoding="utf-8")))
AX = np.array([[float(r[k]) for k in "xyz"] for r in A]); held = np.array([i % 5 == 0 for i in range(len(A))])
for k, X in bp.items():
    if k.split()[-1] not in cps: continue
    X = np.array(X); s16, s17 = f(M["run16"], X)[0], f(M["run17"], X)[0]
    d = np.linalg.norm(AX - X, axis=1); near = np.where(d < R)[0]
    line = f"{k:9s} ({X[0]:6.2f} {X[1]:6.2f} {X[2]:5.2f})  sdf run16 {s16:+5.1f}  run17 {s17:+5.1f} cm | auto within {R} m: {len(near)}"
    if len(near) >= 3:
        P = AX[near]; c = P.mean(0); u, sv, vt = np.linalg.svd(P - c); n = vt[2]
        g = np.array([f(M['run17'], X + 0.05 * e)[0] - f(M['run17'], X - 0.05 * e)[0] for e in np.eye(3)])
        if n @ g < 0: n = -n                      # orient like the run17 outward normal
        res = (P - c) @ n
        line += f", plane rms {np.sqrt((res**2).mean())*100:.1f} cm, CP is {((X - c) @ n)*100:+.1f} cm outward of it; normal {np.round(n, 2)}"
        line += f"; auto sdf run16 med {np.median(f(M['run16'], P)):+.1f} run17 med {np.median(f(M['run17'], P)):+.1f} (held {held[near].sum()})"
    print(line)
