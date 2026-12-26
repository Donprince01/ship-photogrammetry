"""Where does a ShipSDF run put each exposed deck of the user's model?  Vertical rays down through each deck region:
first air->solid crossing = top surface.  Reports median / mode / spread in Rhino metres.
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_deck_heights.py <run-dir>"""
import sys, json, numpy as np, torch
import tools_shipsdf as T
run = sys.argv[1]
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
to_ba = lambda X: ((X - t0) / s0) @ R0                     # Rhino m -> BA m
to_rh = lambda X: s0 * X @ R0.T + t0
# name, user deck z (Rhino m), x0, x1, |y| max (or y0,y1 band)
REG = [("aft working deck 7.85", 7.85, 5.0, 28.0, 0, 8.0),
       ("deck 10.7 aft pieces", 10.7, 29.5, 35.0, 5.0, 8.6),
       ("deck 13.35 exposed", 13.35, 33.5, 37.5, 0, 8.0),
       ("deck 16.1 superstructure aft", 16.1, 38.3, 44.8, 0, 7.7),
       ("deck 18.75 aft of wheelhouse", 18.75, 45.7, 46.8, 0, 7.6),
       ("deck 18.75 bridge wings", 18.75, 48.0, 64.0, 7.75, 8.1),
       ("deck 18.75 front of wheelhouse", 18.75, 65.2, 68.4, 0, 7.6),
       ("compass deck 22.956", 22.956, 47.6, 64.2, 0, 7.1),
       ("forecastle 16.1 behind helideck", 16.1, 70.0, 76.4, 0, 7.6),
       ("helideck top (user 16.3)", 16.3, 78.0, 96.0, 0, 6.8),
       ("forecastle 16.1 beside helideck", 16.1, 78.0, 95.0, 7.45, 8.0)]
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
print(f"{'region':34s} {'found':>6s} {'median':>7s} {'mode':>7s} {'p25':>7s} {'p75':>7s}   user   (Rhino m; mode-user)")
for nm, zu, x0, x1, ya, yb in REG:
    xs = np.arange(x0, x1, 0.25); ys = np.arange(ya, yb, 0.2)
    ys = np.concatenate([ys, -ys[ys > 0]]) if ya == 0 else np.concatenate([ys, -ys])
    X, Y = np.meshgrid(xs, ys); top = np.c_[X.ravel(), Y.ravel(), np.full(X.size, zu + 2.0)]
    zs = np.arange(0, 3.5, 0.02)                                       # down from zu + 2.0 to zu - 1.5
    P = top[:, None, :] - np.array([0, 0, 1.0])[None, None] * zs[None, :, None]
    Pb = to_ba(P.reshape(-1, 3))
    with torch.no_grad():
        d = torch.cat([(m.sdf((torch.tensor(Pb[k:k + 400_000], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE)
                       for k in range(0, len(Pb), 400_000)]).view(len(top), len(zs)).cpu().numpy()
    hit = (d[:, :-1] > 0) & (d[:, 1:] <= 0)
    j = np.where(hit.any(1), hit.argmax(1), -1)
    ok = j >= 0
    zc = zu + 2.0 - (zs[j[ok]] + 0.02 * d[ok, j[ok]] / (d[ok, j[ok]] - d[ok, j[ok] + 1] + 1e-9))
    if not ok.any(): print(f"{nm:34s} none"); continue
    h, e = np.histogram(zc, bins=np.arange(zu - 1.5, zu + 2.0, 0.05)); mode = e[h.argmax()] + 0.025
    print(f"{nm:34s} {ok.mean():6.0%} {np.median(zc):7.2f} {mode:7.2f} {np.percentile(zc, 25):7.2f} {np.percentile(zc, 75):7.2f}  {zu:6.2f}   {mode - zu:+.2f}")
