"""Where do BA12 ties sit INSIDE a run's solid (closed recesses)? Side elevations (port / stbd), dots coloured by the
field value at the tie (red = more than 0.4 m inside). Only ties with sigma < 0.2 m, |y| > 2.5, seen by >= 3 photos.
usage: tie_inside_map.py run out.jpg"""
import sys, numpy as np, torch, cv2
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
run, out = sys.argv[1], sys.argv[2]
ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev)
pz = np.load("work-rs-data2/usermodel/prior_run13.npz"); m.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"])
m.load_state_dict(ck["model"], strict=False); m.eval()
ba = "work-rs-data2/control-mesh-ba12"; names = [c["name"] for c in T.read_cameras(ba)]
P, sig, op, oc = T.load_ties(ba, names, [-5, -15, 0], [105, 15, 30], drop_scenes=("g4bAEaRdmnA_s001",)); P = np.asarray(P); sig = np.asarray(sig)
nobs = np.bincount(np.asarray(op), minlength=len(P))
with torch.no_grad():
    d = np.concatenate([(m.sdf((torch.tensor(P[i:i + 65536], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).cpu().numpy() for i in range(0, len(P), 65536)])
np.save(out.replace(".jpg", ".npy"), np.c_[P, sig, d, nobs])
px = 14; W, H = int(104 * px), int(22 * px)
rows = []
for side, sgn in (("PORT (y > 2.5), bow right", 1), ("STBD (y < -2.5), bow right", -1)):
    im = np.full((H, W, 3), 250, np.uint8)
    for gx in range(0, 105, 5): cv2.line(im, (gx * px, 0), (gx * px, H), (215, 215, 215), 1); cv2.putText(im, str(gx), (gx * px + 2, H - 3), 0, 0.33, (120, 120, 120), 1)
    for gz in range(6, 28, 2): y_ = int((28 - gz) * px); cv2.line(im, (0, y_), (W, y_), (215, 215, 215), 1); cv2.putText(im, f"z{gz}", (2, y_ - 2), 0, 0.33, (120, 120, 120), 1)
    s = (sgn * P[:, 1] > 2.5) & (sig < 0.2) & (nobs >= 3) & (P[:, 2] > 6) & (P[:, 2] < 28)
    order = np.argsort(-d[s])
    for q, v in zip(P[s][order], d[s][order]):
        c = (200, 200, 200) if v > -0.15 else (0, 200, 255) if v > -0.4 else (0, 0, 230) if v > -1.0 else (120, 0, 120)
        cv2.circle(im, (int(q[0] * px), int((28 - q[2]) * px)), 2 if v > -0.15 else 3, c, -1)
    cv2.putText(im, f"{run} {side}: ties inside the solid: orange 0.15-0.4 m, red 0.4-1 m, purple > 1 m (grey = on/outside)", (6, 16), 0, 0.45, (0, 0, 0), 1)
    rows.append(im)
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
