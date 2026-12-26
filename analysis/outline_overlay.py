"""The ship's outline drawn over the photo, much enlarged (26 Dec 2026): red = the ship mask as made, green = the mask as the training uses it (shrunk), blue = the model.
usage: python analysis/outline_overlay.py <out.jpg> <mesh.npz> --at=98,0,13 --size 7 --photos name,name,... [--w 620] [--cols 3]"""
import argparse, sys, time

import cv2, numpy as np, torch

sys.path[:0] = [".", "analysis"]
import tools_ship_points as SP

p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("mesh"); p.add_argument("--at", required=True); p.add_argument("--size", type=float, default=7, help="metres across the picture"); p.add_argument("--photos", required=True); p.add_argument("--w", type=int, default=620); p.add_argument("--cols", type=int, default=3); p.add_argument("--tight", default="", help="folder of the tightened masks (drawn green instead of the shrunk mask)"); p.add_argument("--erode-file", default="work-rs-data2/shipsdf/run32_inputs/mask_growth_ba13.tsv"); o = p.parse_args(); t0 = time.time(); torch.set_num_threads(3)
z = np.load(o.mesh); V, F = torch.tensor(np.asarray(z["V"], np.float32)), torch.tensor(np.asarray(z["F"], np.int64)); at = np.array([float(v) for v in o.at.split(",")]); grow = {l.split("\t")[0]: -float(l.split("\t")[1]) for l in open(o.erode_file, encoding="utf-8") if "\t" in l and not l.startswith("#")}; tiles = []


def cover(c, u0, v0, s, W, H):
    q = V @ torch.tensor(np.asarray(c["R"], np.float32)).T + torch.tensor(np.asarray(c["t"], np.float32)).reshape(3); zc = q[:, 2].clamp(min=1e-3); u, v = (c["fx"] * q[:, 0] / zc + c["cx"] - u0) * s, (c["fy"] * q[:, 1] / zc + c["cy"] - v0) * s; T = torch.stack([u[F], v[F]], -1); ok = (q[:, 2][F] > .3).all(1) & (T[..., 0].amax(1) > 0) & (T[..., 0].amin(1) < W) & (T[..., 1].amax(1) > 0) & (T[..., 1].amin(1) < H); T = T[ok]
    ar = .5 * ((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])).abs(); n = (ar * 3).ceil().long().clamp(max=20000) + 1; j = torch.repeat_interleave(torch.arange(len(T)), n); r = torch.rand(len(j), 2); f = r.sum(1) > 1; r[f] = 1 - r[f]; P = T[j, 0] * (1 - r.sum(1, keepdim=True)) + T[j, 1] * r[:, :1] + T[j, 2] * r[:, 1:]; x, y = P[:, 0].long(), P[:, 1].long(); k = (x >= 0) & (x < W) & (y >= 0) & (y < H); m = np.zeros((H, W), np.uint8); m[y[k].numpy(), x[k].numpy()] = 1; return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


for c in SP.cameras():
    if not any(c["name"].startswith(n) for n in o.photos.split(",")): continue
    R, t = np.asarray(c["R"], float), np.asarray(c["t"], float).reshape(3); q = R @ at + t; pm = c["fx"] / q[2]; u, v = q[0] / q[2] * c["fx"] + c["cx"], q[1] / q[2] * c["fy"] + c["cy"]; half = o.size * pm / 2; W = o.w; H = int(W * .72); s = W / (2 * half); u0, v0 = u - half, v - half * .72; im = cv2.imdecode(np.fromfile(str(SP.BA / "dense/images" / c["name"]), np.uint8), 1); m = cv2.imread(str(SP.BA / "fusion-masks-orig" / (c["name"] + ".png")), 0)
    A = np.array([[s, 0, -u0 * s], [0, s, -v0 * s]], np.float32); pic = cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_CUBIC, borderValue=(90, 90, 90)); g = grow.get(c["name"], 3.5); m = (m > 127).astype(np.uint8)
    m2 = cv2.imread(str(SP.BA / o.tight / (c['name'] + '.png')), 0) if o.tight else None; d2 = cv2.distanceTransform((m2 > 127).astype(np.uint8), cv2.DIST_L2, 5) if m2 is not None else None
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5); a = cv2.warpAffine(d, A, (W, H), flags=cv2.INTER_LINEAR); rows = {(60, 60, 255): (a > .5).astype(np.uint8), (60, 255, 60): (a > g + .5).astype(np.uint8) if d2 is None else (cv2.warpAffine(d2, A, (W, H), flags=cv2.INTER_LINEAR) > .5).astype(np.uint8), (255, 120, 0): cover(c, u0, v0, s, W, H)}
    for col, b in rows.items(): cs, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cs = [k for k in cs if len(k) > 40]; cv2.drawContours(pic, cs, -1, col, 1, cv2.LINE_AA)
    pic[:1] = pic[-1:] = pic[:, :1] = pic[:, -1:] = 255; tx = f"{c['name'][:26]} {pm:.0f} px/m, mask -{g:.1f} px"; cv2.putText(pic, tx, (8, 18), 0, .48, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(pic, tx, (8, 18), 0, .48, (0, 255, 255), 1, cv2.LINE_AA); cv2.rectangle(pic, (W - 20 - int(.5 * pm * s), H - 16), (W - 20, H - 12), (0, 255, 255), -1); tiles.append(pic)
while len(tiles) % o.cols: tiles.append(np.full_like(tiles[0], 60))
cv2.imencode(".jpg", np.vstack([np.hstack(tiles[i:i + o.cols]) for i in range(0, len(tiles), o.cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(o.out); print(f"wrote {o.out}: {len(tiles)} photos; the yellow bar is 0.5 m ({time.time() - t0:.0f} s)")
