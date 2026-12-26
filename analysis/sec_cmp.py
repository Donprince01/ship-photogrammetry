"""Cross-sections of runs (network+prior union, network alone, prior) as images.
usage: sec_cmp.py out.jpg "x=11.53" "y=-5.29" ... --runs run13,run14 --win y0,y1,z0,z1"""
import sys, numpy as np, torch, cv2, argparse
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.3)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("cuts", nargs="+")
ap.add_argument("--runs", default="run13,run14"); ap.add_argument("--win", default="-10,10,4.5,12")
ap.add_argument("--px", type=float, default=0.02); ap.add_argument("--mesh", action="store_true")
o = ap.parse_args()
C, S = T.CENTER.to(dev), T.SCALE
def load(run):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval(); return m
w0, w1, z0, z1 = map(float, o.win.split(","))
us = torch.arange(w0, w1, o.px, device=dev); zs = torch.arange(z1, z0, -o.px, device=dev)
tiles = []
for run in o.runs.split(","):
    m = load(run); row = []
    for cut in o.cuts:
        ax, v = cut.split("="); v = float(v)
        U, Z = torch.meshgrid(us, zs, indexing="xy")
        if ax == "x": P = torch.stack([torch.full_like(U, v), U, Z], -1)
        else: P = torch.stack([U, torch.full_like(U, v), Z], -1)
        q = (P.reshape(-1, 3) - C) / S
        with torch.no_grad():
            du = torch.cat([m.sdf(q[k:k + 400000]) for k in range(0, len(q), 400000)]).view(U.shape) * S
            dn = torch.cat([m.net_sdf(q[k:k + 400000]) for k in range(0, len(q), 400000)]).view(U.shape) * S if hasattr(m, "net_sdf") else du
            dp = torch.cat([m.prior_sdf(q[k:k + 400000]) for k in range(0, len(q), 400000)]).view(U.shape) * S if hasattr(m, "prior_grid") else None
            air = torch.cat([m.air_at(P.reshape(-1, 3)[k:k + 400000]) for k in range(0, len(q), 400000)]).view(U.shape) if hasattr(m, "prior_air") else None
        img = np.full((*U.shape, 3), 255, np.uint8)
        img[(du < 0).cpu().numpy()] = (150, 150, 150)                     # union solid grey
        img[((dn < 0) & (du < 0)).cpu().numpy()] = (110, 110, 110)        # network solid darker
        if air is not None: img[(air & (du >= 0)).cpu().numpy()] = (255, 235, 200)   # deck air (light blue)
        if dp is not None:
            e = (dp.abs() < o.px * 0.7).cpu().numpy(); img[e] = (0, 0, 255)   # prior surface red
        e = (dn.abs() < o.px * 0.7).cpu().numpy(); img[e] = (0, 160, 0)        # network surface green
        # 1 m grid
        for g in np.arange(np.ceil(w0), w1, 1.0):
            c = min(int((g - w0) / o.px), img.shape[1] - 1); img[:, c] = (img[:, c] * 0.7).astype(np.uint8)
        for g in np.arange(np.ceil(z0), z1, 1.0):
            r = min(int((z1 - g) / o.px), img.shape[0] - 1); img[r] = (img[r] * 0.7).astype(np.uint8)
        cv2.putText(img, f"{run} {cut}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        row.append(img)
    tiles.append(np.concatenate(row, 1))
    del m; torch.cuda.empty_cache()
out = np.concatenate(tiles, 0)
cv2.imwrite(o.out, out, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", o.out, out.shape)
