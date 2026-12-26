"""Top-surface height across the centreline (y -1..1 m) at deck stations, from each run's network (union) field,
in the straightened frame (bend removed). usage: crease.py run11 run13 run14"""
import sys, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.3)
C, S = T.CENTER.to(dev), T.SCALE
st = [(12.5, 7.4), (16.0, 7.4), (20.0, 7.4), (24.0, 7.4), (75.0, 16.7), (80.0, 16.8), (85.0, 16.8), (90.0, 16.9), (63.0, 22.9), (65.0, 22.9)]
ys = np.r_[-1.0, -0.5, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
for run in sys.argv[1:]:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    print(f"{run}: top height minus height at y=+-1 m (cm), y = " + " ".join(f"{y:+.2f}" for y in ys))
    for x, z0 in st:
        xs = torch.tensor([x], device=dev)
        with torch.no_grad():
            yc = float(T.bend_y(m, xs)) if hasattr(T, "bend_y") else 0.0
        zs = torch.arange(z0 + 1.0, z0 - 1.0, -0.002, device=dev)
        P = torch.stack(torch.meshgrid(torch.tensor([x], device=dev), torch.tensor(ys, dtype=torch.float32, device=dev) + yc, zs, indexing="ij"), -1).reshape(-1, 3)
        with torch.no_grad():
            d = (m.sdf((P - C) / S) * S).view(len(ys), len(zs))
        hit = (d[:, :-1] > 0) & (d[:, 1:] <= 0)
        top = []
        for i in range(len(ys)):
            j = int(hit[i].int().argmax()) if hit[i].any() else -1
            top.append(np.nan if j < 0 else float(zs[j] - 0.002 * d[i, j] / (d[i, j] - d[i, j + 1] + 1e-9)))
        top = np.array(top); ref = 0.5 * (top[0] + top[-1])
        print(f"  x {x:5.1f} (top at y=0: {top[6]:6.2f}) " + " ".join(f"{(t - ref) * 100:+5.1f}" for t in top))
    del m; torch.cuda.empty_cache()
