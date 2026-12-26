"""ASCII y-z occupancy of a run's field at given x. usage: probe_map.py run side x1,x2,..  ('#' solid, '.' air, 'p' prior-solid only)"""
import sys, numpy as np, torch
torch.cuda.set_per_process_memory_fraction(0.05)
import tools_shipsdf as T
run, side, xs = sys.argv[1], float(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")]
dev = T.DEV
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", map_location=dev, weights_only=False)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
C, S = torch.tensor(T.CENTER, dtype=torch.float32, device=dev), T.SCALE
ys = np.arange(float(sys.argv[4]) if len(sys.argv) > 4 else 3.0, 9.85, 0.1); zs = np.arange(float(sys.argv[5]) if len(sys.argv) > 5 else 17.6, float(sys.argv[6]) if len(sys.argv) > 6 else 11.9, -0.2)
with torch.no_grad():
    for x in xs:
        Y, Z = np.meshgrid(ys, zs); P = torch.tensor(np.c_[np.full(Y.size, x), side * Y.ravel(), Z.ravel()], dtype=torch.float32, device=dev)
        d = (m.sdf((P - C) / S) * S).view(Z.shape).cpu().numpy()
        print(f"x {x}  (y {side * ys[0]:.1f} left .. {side * ys[-1]:.1f} right, every 0.1 m; '|' marks y 5,6,7,8,9)")
        for i, z in enumerate(zs):
            row = "".join(("#" if d[i, j] < 0 else ".") + ("|" if abs(ys[j] * 10 % 10 - 9) < 0.01 and False else "") for j in range(len(ys)))
            row = "".join(ch if not (abs((ys[j] - round(ys[j])) ) < 0.01 and round(ys[j]) in (5, 6, 7, 8, 9)) else ("+" if ch == "#" else "|") for j, ch in enumerate(row))
            print(f"  z {z:5.1f} {row}")
