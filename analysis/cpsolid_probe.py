"""CPU probe (no GPU, safe next to training): the --cp-solid segment of points (CP -> nearest prior solid) in a run's
saved model.pt: field (union with the prior) and the network's own field along it, cm."""
import sys, numpy as np, torch
import tools_shipsdf as T
T.DEV = "cpu"; dev = "cpu"; torch.set_num_threads(4)
runs, pts = sys.argv[1].split(","), sys.argv[2].split(",")
bp = T.read_ba_points("work-rs-data2/control-mesh-ba12")
ts = np.array([0.0, 0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.7, 0.85, 1.0])
for run in runs:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    print(f"{run} (saved at step {ck['iteration']}):")
    g1 = torch.arange(-15, 16, dtype=torch.float32) * 0.1
    offs = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    for k, X in bp.items():
        if k.split()[-1] not in pts: continue
        X = torch.tensor(np.array(X), dtype=torch.float32)
        with torch.no_grad():
            sol = (m.prior_sdf((X + offs - T.CENTER) / T.SCALE) * T.SCALE) < 0
            d = offs[sol].norm(dim=1); j = int(d.argmin()); u = offs[sol][j] / d[j]; L = float(d[j])
            b = X.clone(); b[1] = b[1] + T.bend_y(m, b[0:1])[0]
            P = b[None] + u[None] * torch.tensor(ts * L, dtype=torch.float32)[:, None]
            f = (m.sdf((P - T.CENTER) / T.SCALE) * T.SCALE * 100).numpy()
            n = (m.net_sdf((P - T.CENTER) / T.SCALE) * T.SCALE * 100).numpy()
        print(f"  point {k.split()[-1]}: segment {L:.2f} m along ({u[0]:+.2f},{u[1]:+.2f},{u[2]:+.2f}), bend {float(T.bend_y(m, b[0:1])[0])*100:+.1f} cm")
        print("    t m   " + " ".join(f"{t * L:5.2f}" for t in ts))
        print("    field " + " ".join(f"{v:+5.0f}" for v in f))
        print("    net   " + " ".join(f"{v:+5.0f}" for v in n))
