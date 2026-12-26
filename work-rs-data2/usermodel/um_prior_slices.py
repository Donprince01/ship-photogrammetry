"""Slices of the solid prior (blue) against a ShipSDF run (orange); both = dark grey.  BA frame, metres.
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_prior_slices.py <prior.npz> <run-dir> <out.jpg>"""
import sys, numpy as np, torch, cv2
import torch.nn.functional as Fn
import tools_shipsdf as T
pr, run, outp = sys.argv[1:4]
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
z = np.load(pr); G = torch.tensor(z["grid"].astype(np.float32), device=dev); org = z["org"]; st = float(z["step"])
n = np.array(G.shape)
AIR = z["air"] if "air" in z.files else None
def air_at(P):
    if AIR is None:
        return np.zeros(len(P), bool)
    i = np.round((P - org) / st).astype(int); ok = ((i >= 0) & (i < n)).all(1)
    v = np.zeros(len(P), bool); v[ok] = AIR[i[ok, 0], i[ok, 1], i[ok, 2]]
    return v
def prior_at(P):
    g = (torch.tensor(P, dtype=torch.float32, device=dev) - torch.tensor(org, device=dev)) / (torch.tensor(n - 1, device=dev) * st) * 2 - 1
    v = Fn.grid_sample(G.permute(2, 1, 0)[None, None], g[None, :, None, None, :], align_corners=True, padding_mode="border")
    return v.view(-1).cpu().numpy()
ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
def run_at(P):
    with torch.no_grad():
        return np.concatenate([(m.sdf((torch.tensor(P[k:k + 500_000], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).cpu().numpy()
                               for k in range(0, len(P), 500_000)])
def panel(P, shape, title, scale):
    a = prior_at(P) < 0; b = run_at(P) < 0
    img = np.full(shape + (3,), 255, np.uint8)
    img[(b & ~a).reshape(shape)] = (60, 160, 250)      # BGR orange: run only
    img[(a & ~b).reshape(shape)] = (220, 120, 40)      # blue: prior only
    img[(a & b).reshape(shape)] = (90, 90, 90)
    c = air_at(P)
    img[(c & b).reshape(shape)] = (40, 40, 230)        # red: deck air where the run has solid (to be cleared)
    img[(c & ~b).reshape(shape)] = (200, 170, 255)     # pink: deck air, already air in the run
    img = cv2.resize(img[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return img
res = 0.05
zs = np.arange(4.6, 26.0, res)
rows = []
for y0 in (0.0, 5.0):
    xs = np.arange(0, 104, res)
    X, Z = np.meshgrid(xs, zs); P = np.c_[X.ravel(), np.full(X.size, y0), Z.ravel()]
    im = panel(P, X.shape, f"profile y = {y0:g} m (BA)   blue: prior only, orange: run only, grey: both, red/pink: deck air (run solid/air)   grid 10 m", 0.5)
    for gx in range(0, 104, 10): cv2.line(im, (int(gx / res * 0.5), 0), (int(gx / res * 0.5), im.shape[0]), (200, 200, 200), 1)
    rows.append(im)
cross = []
for x0 in (12, 20, 35, 40, 46, 50, 56, 62, 66, 70, 74, 85):
    ys = np.arange(-11, 11, res)
    Y, Z = np.meshgrid(ys, zs); P = np.c_[np.full(Y.size, x0), Y.ravel(), Z.ravel()]
    cross.append(panel(P, Y.shape, f"x {x0}", 0.5))
W = rows[0].shape[1]
line = []
for k in range(0, len(cross), 6):
    r = np.hstack([np.pad(c, ((0, 0), (0, 4), (0, 0)), constant_values=255) for c in cross[k:k + 6]])
    line.append(np.pad(r, ((0, 4), (0, max(0, W - r.shape[1])), (0, 0)), constant_values=255)[:, :W])
out = np.vstack(rows + line)
cv2.imwrite(outp, out, [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", outp, out.shape)
