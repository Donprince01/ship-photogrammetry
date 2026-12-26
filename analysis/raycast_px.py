"""Cast pixel rays of one photo (seed SIMPLE_RADIAL camera) onto a run's SDF (BA frame, bend included).
usage: raycast_px.py run photo u1,v1 u2,v2 ...  -> BA hit point per pixel"""
import sys, numpy as np, torch
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
def load(run):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev)
    pz = np.load("work-rs-data2/usermodel/prior_run13.npz"); m.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"])
    m.load_state_dict(ck["model"], strict=False); m.eval(); return m
def rays(photo, uv):
    R, t, (f, cx, cy, kk) = seed[photo.casefold()]
    uv = np.atleast_2d(np.asarray(uv, float)); a = (uv[:, 0] - cx) / f; b = (uv[:, 1] - cy) / f; a0, b0 = a.copy(), b.copy()
    for _ in range(20):
        d = 1 + kk * (a * a + b * b); a, b = a0 / d, b0 / d
    D = np.stack([a, b, np.ones_like(a)], 1) @ R; D /= np.linalg.norm(D, axis=1, keepdims=True)
    return -R.T @ t, D
def cast(m, C, D, t0=5.0, t1=400.0):
    C = torch.tensor(C, dtype=torch.float32, device=dev); D = torch.tensor(D, dtype=torch.float32, device=dev)
    t = torch.full((len(D),), t0, device=dev)
    with torch.no_grad():
        for _ in range(400):
            X = C + t[:, None] * D; s = m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE
            s = torch.where(torch.isfinite(s), s, torch.full_like(s, 1.0))
            t = t + torch.clamp(s, min=-0.5, max=2.0) * 0.8
        X = C + t[:, None] * D; s = m.sdf((X - T.CENTER.to(dev)) / T.SCALE) * T.SCALE
    out = X.cpu().numpy(); out[(s.abs() > 0.05).cpu().numpy() | (t > t1).cpu().numpy()] = np.nan
    return out
if __name__ == "__main__":
    m = load(sys.argv[1]); uv = [[float(v) for v in a.split(",")] for a in sys.argv[3:]]
    C, D = rays(sys.argv[2], uv); X = cast(m, C, D)
    for p, x in zip(uv, X): print(f"px ({p[0]:.0f},{p[1]:.0f}) -> BA {np.round(x, 2)}")
