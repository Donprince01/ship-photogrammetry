"""y-z sections (BA) through the bays / anchor pockets for one run: final field (grey solid), network zero (red), prior zero (orange),
deck air (blue), plane-direction label (green = y-facing wall label). usage: recess_fields.py out.jpg run x1,x2,... zlo,zhi ylo,yhi"""
import sys, numpy as np, torch, cv2
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
out, run = sys.argv[1], sys.argv[2]; xs = [float(v) for v in sys.argv[3].split(",")]
zr = [float(v) for v in sys.argv[4].split(",")]; yr = [float(v) for v in sys.argv[5].split(",")]
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev)
pz = np.load("work-rs-data2/usermodel/prior_run13.npz"); m.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"])
m.load_state_dict(ck["model"], strict=False); m.eval()
az = np.load("work-rs-data2/usermodel/axes_run15.npz"); lab = az["lab"]; aorg = az["org"]; astep = float(az["step"])
px = 40; panels = []
for x in xs:
    ys = np.arange(yr[0], yr[1], 1 / px); zs = np.arange(zr[1], zr[0], -1 / px)
    Y, Z = np.meshgrid(ys, zs); P = np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1)
    vals = []
    with torch.no_grad():
        for fn in (m.sdf, m.net_sdf, m.prior_sdf):
            v = []
            for i in range(0, len(P), 32768):
                p = (torch.tensor(P[i:i + 32768], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE
                v.append((fn(p) * T.SCALE).float().cpu().numpy())
            vals.append(np.concatenate(v).reshape(Y.shape))
        air = m.air_at(torch.tensor(P, dtype=torch.float32, device=dev)).cpu().numpy().reshape(Y.shape)
    fin, net, pri = vals
    ii = np.round((P - aorg) / astep).astype(int); ok = ((ii >= 0) & (ii < np.array(lab.shape))).all(1)
    L = np.full(len(P), -1); L[ok] = lab[ii[ok, 0], ii[ok, 1], ii[ok, 2]]; L = L.reshape(Y.shape)
    im = np.full(Y.shape + (3,), 235, np.uint8); im[fin < 0] = (120, 120, 120)
    im[air] = (im[air] * 0.5 + np.array([255, 160, 60]) * 0.5).astype(np.uint8)
    g = (L == 1) & (np.arange(Y.shape[1])[None, :] % 6 == 0); im[g] = (60, 170, 60)
    gx = ((L == 0) & (np.arange(Y.shape[0])[:, None] % 6 == 0)); im[gx] = (170, 60, 170)
    gz = ((L == 2) & ((np.arange(Y.shape[0])[:, None] + np.arange(Y.shape[1])[None, :]) % 8 == 0)); im[gz] = (60, 60, 200)
    for fld, col in ((net, (0, 0, 255)), (pri, (0, 140, 255))):
        s = np.sign(fld); e = (s[:-1, :-1] != s[1:, :-1]) | (s[:-1, :-1] != s[:-1, 1:])
        im[:-1, :-1][e] = col
    for gy in np.arange(np.ceil(yr[0]), yr[1], 1.0): im[:, int((gy - yr[0]) * px)] = im[:, int((gy - yr[0]) * px)] // 2 + 60
    for gzv in np.arange(np.ceil(zr[0]), zr[1], 1.0): im[int((zr[1] - gzv) * px)] = im[int((zr[1] - gzv) * px)] // 2 + 60
    cv2.putText(im, f"{run} BA x {x:.1f}  y {yr[0]:g}..{yr[1]:g}  z {zr[0]:g}..{zr[1]:g} (grid 1 m)", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    panels.append(cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
rows = [np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)]
w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
