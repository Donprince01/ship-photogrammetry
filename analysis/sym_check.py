"""Where is the ship's own mirror plane in the BA frame? (1) from the automatic points alone: fit y = side * f(x, z) + c
with a smooth f shared by port and starboard; (2) the runs' own hull crossings port/stbd at fixed x, z."""
import sys, csv, numpy as np, torch
import tools_shipsdf as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
rows = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all.csv", encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows]); reg = np.array([r["region"] for r in rows])
def fit(mask, deg=2, label=""):
    X = P[mask]; s = np.sign(X[:, 1]); x = (X[:, 0] - 45) / 30; z = (X[:, 2] - 9) / 4
    cols = [np.ones_like(x)]
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            if i or j: cols.append(x ** i * z ** j)
    B = np.stack(cols, 1)
    A = np.concatenate([s[:, None] * B, np.ones((len(x), 1))], 1)
    w = np.ones(len(x))
    for _ in range(10):
        c, *_ = np.linalg.lstsq(A * w[:, None], X[:, 1] * w, rcond=None)
        r = X[:, 1] - A @ c; sc = 1.4826 * np.median(np.abs(r)) + 1e-4
        w = 1 / np.maximum(1, np.abs(r) / (2 * sc))
    # bootstrap the centre
    rng = np.random.default_rng(0); cs = []
    for _ in range(300):
        k = rng.integers(0, len(x), len(x))
        cc, *_ = np.linalg.lstsq(A[k] * w[k, None], X[k, 1] * w[k], rcond=None); cs.append(cc[-1])
    print(f"{label:34s} n {mask.sum():3d} (port {int((s[...]>0).sum()):3d} stbd {int((s<0).sum()):3d})  centre y {c[-1]*100:+6.1f} cm  (bootstrap 5-95%: {np.percentile(cs,5)*100:+.1f} .. {np.percentile(cs,95)*100:+.1f})  resid MAD {sc*100:.1f} cm")
hull = np.array([g.startswith("hull_") for g in reg])
fit(hull, 2, "hull points, quadratic f(x,z)")
fit(hull, 3, "hull points, cubic f(x,z)")
mid = hull & (P[:, 0] > 20) & (P[:, 0] < 70)
fit(mid, 2, "hull x 20-70, quadratic")
side = np.isin(reg, ["port_side", "stbd_side"])
fit(side, 2, "superstructure sides, quadratic")
fit(side | hull, 3, "hull + superstructure sides, cubic")
print("user control-point mirror pairs in the BA frame (centre y, cm):")
bp = T.read_ba_points("work-rs-data2/control-mesh-ba12")
byn = {k.split()[-1]: np.array(v) for k, v in bp.items()}
pairs = [(0,5),(1,6),(3,7),(4,8),(13,14),(12,11),(9,10),(19,22),(21,20),(39,40),(16,15),(44,46),(36,37),(38,41),(17,18),(48,47),(24,32)]
print("   " + "  ".join(f"{a}/{b}: {(byn[str(a)][1]+byn[str(b)][1])/2*100:+.1f}" for a, b in pairs if str(a) in byn and str(b) in byn))
print("runs: hull crossings (first air going out from the centreline) at x, z: centre y cm / half-breadth m")
for run in sys.argv[1:]:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    ys = torch.arange(0, 11, 0.005, device=dev)
    out = []
    for x in (20, 30, 40, 50, 60):
        for z in (6, 8, 10):
            res = []
            for sg in (1, -1):
                Q = torch.stack([torch.full_like(ys, x), sg * ys, torch.full_like(ys, z)], -1)
                with torch.no_grad():
                    s = (m.net_sdf((Q - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).cpu().numpy()
                i = np.argmax(s > 0) if (s > 0).any() else -1
                res.append(float(ys[i]) * sg if i > 0 else np.nan)
            out.append((x, z, (res[0] + res[1]) / 2 * 100, (res[0] - res[1]) / 2))
    print(f"  {run}: " + "  ".join(f"x{x} z{z}: {c:+.1f}/{h:.2f}" for x, z, c, h in out))
