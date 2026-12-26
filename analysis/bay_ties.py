"""BA12 tie points in the side bays: x-y top view and y-z side cuts, against run26's surface (y of the outermost solid per x,z)."""
import numpy as np, cv2, torch
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
ba = "work-rs-data2/control-mesh-ba12"
names = [c["name"] for c in T.read_cameras(ba)]
P, sig, op, oc = T.load_ties(ba, names, [-5, -15, 0], [105, 15, 30], drop_scenes=("g4bAEaRdmnA_s001",))
P = np.asarray(P); sig = np.asarray(sig)
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
ck = torch.load("work-rs-data2/shipsdf/run26/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev)
pz = np.load("work-rs-data2/usermodel/prior_run13.npz"); m.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"])
m.load_state_dict(ck["model"], strict=False); m.eval()
def f(X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 32768):
            p = (torch.tensor(X[i:i + 32768], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE
            out.append((m.sdf(p) * T.SCALE).cpu().numpy())
    return np.concatenate(out)
for side, sgn in (("port", 1), ("stbd", -1)):
    sel = (P[:, 0] > 26) & (P[:, 0] < 46) & (sgn * P[:, 1] > 4) & (sgn * P[:, 1] < 11) & (P[:, 2] > 11) & (P[:, 2] < 18)
    Q = P[sel]; s = sig[sel]; d = f(Q)
    print(f"{side}: {sel.sum()} ties in the bay box; sdf at ties median {np.median(d)*100:.0f} cm; inside (<-10 cm) {int((d < -0.1).sum())}")
    # side elevation x-z, colour = |y| (how far inboard); and the run26 outer surface |y| at each x,z
    px = 30; W, H = int(20 * px), int(7 * px)
    xs = 26 + (np.arange(W) + 0.5) / px; zs = 18 - (np.arange(H) + 0.5) / px
    Xg, Zg = np.meshgrid(xs, zs)
    ys = np.arange(11, 4, -0.05)
    outer = np.full(Xg.shape, np.nan)
    G = np.stack([np.repeat(Xg.ravel()[:, None], len(ys), 1), sgn * np.repeat(ys[None], Xg.size, 0), np.repeat(Zg.ravel()[:, None], len(ys), 1)], -1).reshape(-1, 3)
    v = f(G).reshape(Xg.size, len(ys)); first = np.argmax(v < 0, 1); has = (v < 0).any(1)
    outer.ravel()[has] = ys[first[has]]
    im = np.zeros((H, W, 3), np.uint8)
    nv = np.clip((outer - 6.0) / 3.5, 0, 1); col = cv2.applyColorMap((nv * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); col[np.isnan(outer)] = 0
    im = col
    for q, sq in zip(Q, s):
        u, w = int((q[0] - 26) * px), int((18 - q[2]) * px)
        c = cv2.applyColorMap(np.array([[int(np.clip((abs(q[1]) - 6.0) / 3.5, 0, 1) * 255)]], np.uint8), cv2.COLORMAP_VIRIDIS)[0, 0].tolist()
        cv2.circle(im, (u, w), 3, c, -1); cv2.circle(im, (u, w), 3, (255, 255, 255), 1)
    for gx in range(27, 46): cv2.line(im, (int((gx - 26) * px), 0), (int((gx - 26) * px), H), (90, 90, 90), 1); cv2.putText(im, str(gx), (int((gx - 26) * px) + 2, H - 4), 0, 0.35, (255, 255, 255), 1)
    for gz in range(12, 18): cv2.line(im, (0, int((18 - gz) * px)), (W, int((18 - gz) * px)), (90, 90, 90), 1); cv2.putText(im, f"z{gz}", (2, int((18 - gz) * px) - 2), 0, 0.35, (255, 255, 255), 1)
    cv2.putText(im, f"{side}: colour = |y| of run26 outer surface / of ties (dark 6.0 m .. yellow 9.5 m), BA x 26-46, z 11-18", (4, 14), 0, 0.42, (255, 255, 255), 1)
    if sgn < 0: im = im[:, ::-1].copy()
    cv2.imwrite(f"{S}/bay_ties_{side}.jpg", cv2.resize(im, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
    np.save(f"{S}/bay_ties_{side}.npy", np.c_[Q, s, d])
