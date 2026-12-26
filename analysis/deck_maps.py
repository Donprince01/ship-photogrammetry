"""Top-down height maps of the three remark decks (bow / rear / top) for ShipSDF runs, side by side.
Vertical rays down through each deck box (deck_zones_ba12.json, BA m): first air->solid crossing = deck top.
Colour = height relative to the deck's control points (same scale for all runs), with hill shading so bumps show.
Prints per deck: share of columns with a surface, median height, roughness (median |height - its 0.5 m Gaussian average|).
usage: PYTHONPATH=. python deck_maps.py <out.jpg> <run-dir> [<run-dir> ...]"""
import json, sys
import cv2, numpy as np, torch
import tools_shipsdf as T

out, runs = sys.argv[1], sys.argv[2:]
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.12)
zones = {k: v for k, v in json.load(open("work-rs-data2/shipsdf/deck_zones_ba12.json")).items() if not k.startswith("_")}
pts = T.read_ba_points("work-rs-data2/control-mesh-ba12")
ref = {"bow": [2, 23, 44, 45, 46, 47, 48, 49, 50, 52], "rear": [62, 63, 64, 65, 66, 75, 76], "top": [38, 39, 40, 41]}
STEP = 0.1
rng = {"bow": 1.2, "rear": 1.2, "top": 1.5}       # colour range +- (m) around the reference height


def load(run):
    ck = torch.load(run + "/model.pt", weights_only=False, map_location=dev)
    ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return m


def height_map(m, z):
    x0, x1, ym, z0, z1 = zones[z]
    xs = np.arange(x0, x1, STEP); ys = np.arange(-ym, ym, STEP)
    X, Y = np.meshgrid(xs, ys)
    zz = np.arange(z1 + 0.5, z0 - 1.0, -0.02)
    P = np.stack([np.repeat(X.ravel(), len(zz)), np.repeat(Y.ravel(), len(zz)), np.tile(zz, X.size)], 1)
    with torch.no_grad():
        d = torch.cat([(m.sdf((torch.tensor(P[k:k + 100_000], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE) * T.SCALE)
                       for k in range(0, len(P), 100_000)]).view(X.size, len(zz)).cpu().numpy()
    hit = (d[:, :-1] > 0) & (d[:, 1:] <= 0)
    j = np.where(hit.any(1), hit.argmax(1), -1)
    H = np.full(X.size, np.nan)
    ok = j >= 0
    jj = j[ok]
    H[ok] = zz[jj] - 0.02 * d[ok, jj] / (d[ok, jj] - d[ok, jj + 1] + 1e-9)
    tall = (~ok) & (d[:, 0] <= 0)                 # solid already at the top of the box: mast, radar, crane (not a hole)
    return H.reshape(X.shape), tall.reshape(X.shape), xs, ys


def render(H, tall, zref, r):
    hn = np.clip((np.nan_to_num(H, nan=zref - r) - (zref - r)) / (2 * r), 0, 1)
    col = cv2.applyColorMap((hn * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    Hf = np.nan_to_num(H, nan=np.nanmedian(H))
    gy, gx = np.gradient(Hf, STEP)
    shade = np.clip(0.75 + 0.6 * (-gx * 0.6 - gy * 0.4) / np.sqrt(1 + gx ** 2 + gy ** 2), 0.35, 1.25)
    img = np.clip(col * shade[..., None], 0, 255).astype(np.uint8)
    img[np.isnan(H)] = (255, 0, 255)               # magenta: no surface in the box (hole or drop)
    img[tall] = (90, 90, 90)                       # grey: something taller than the box
    return img[::-1, ::-1]           # port (+y) up, bow (+x) to the left -> flip so the bow is right and port is up


rows = {z: [] for z in zones}
for run in runs:
    m = load(run)
    for z in zones:
        H, tall, xs, ys = height_map(m, z)
        zref = float(np.median([pts[f"point {p}"][2] for p in ref[z] if f"point {p}" in pts]))
        loc = cv2.GaussianBlur(np.nan_to_num(H, nan=zref).astype(np.float32), (0, 0), 5)
        rough = np.nanmedian(np.abs(H - loc)) * 100
        print(f"{run.split('/')[-1]:6s} {z:4s}: surface found {np.isfinite(H).mean():5.0%}  holes {(np.isnan(H) & ~tall).mean():4.0%}  median {np.nanmedian(H) - zref:+.2f} m vs points  "
              f"p10/p90 {np.nanpercentile(H, 10) - zref:+.2f}/{np.nanpercentile(H, 90) - zref:+.2f}  roughness {rough:.1f} cm")
        img = render(H, tall, zref, rng[z])[:, ::-1]      # bow to the right
        s = 6
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, f"{run.split('/')[-1]} {z} deck (colour +-{rng[z]:g} m)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, f"{run.split('/')[-1]} {z} deck (colour +-{rng[z]:g} m)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        rows[z].append(img)
    del m; torch.cuda.empty_cache()
W = max(sum(i.shape[1] for i in r) + 10 * (len(r) - 1) for r in rows.values())
blocks = []
for z, r in rows.items():
    line = np.full((max(i.shape[0] for i in r), W, 3), 30, np.uint8)
    x = 0
    for i in r:
        line[:i.shape[0], x:x + i.shape[1]] = i; x += i.shape[1] + 10
    blocks += [line, np.full((10, W, 3), 30, np.uint8)]
sheet = np.vstack(blocks)
sc = min(1.0, 2400 / sheet.shape[1])
cv2.imwrite(out, cv2.resize(sheet, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", out)
