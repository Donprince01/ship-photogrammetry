"""Mesh outline and depth edges drawn over photos, seen from each photo's BA12 camera (or the on-deck override): shows
whether a camera fits the model. Left: photo with the mesh's depth edges (red); right: 50/50 blend with the shaded mesh.
usage: PYTHONPATH=".;<scratchpad>" photo_overlay.py <out.jpg> <mesh.obj> <photo> [photo ...] [--width 900]"""
import os, sys, json, numpy as np, torch, cv2
from pathlib import Path
from tools_sil_eval import read_cameras, read_obj
import tools_mesh_shade as S

DEV = "cuda"; S.DEV = DEV
torch.cuda.set_per_process_memory_fraction(0.2)
BA = Path("work-rs-data2/control-mesh-ba12")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
W0 = int(sys.argv[sys.argv.index("--width") + 1]) if "--width" in sys.argv else 900
if "--width" in sys.argv:
    args.remove(str(W0))
out, mesh, photos = args[0], args[1], args[2:]
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
V, F = read_obj(mesh, False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
P, N = S.samples(V, F, 16_000_000)
P, N = P.to(DEV), N.to(DEV)
rows = []
for nm in photos:
    hits = [k for k in cams if k.casefold().startswith(nm.casefold())]
    if not hits:
        print("no camera:", nm); continue
    c = cams[hits[0]]
    img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    s = W0 / c["w"]; W, H = W0, int(round(c["h"] * s))
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    R = torch.tensor(c["R"], dtype=torch.float32, device=DEV); t = torch.tensor(c["t"], dtype=torch.float32, device=DEV)
    X = P @ R.T + t; z = X[:, 2]; ok = z > 0.3
    u = (c["fx"] * s * X[:, 0] / z.clamp(min=1e-3) + c["cx"] * s).long(); v = (c["fy"] * s * X[:, 1] / z.clamp(min=1e-3) + c["cy"] * s).long()
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = (v * W + u)[ok]; zz = z[ok]; nn_ = N[ok]
    depth = torch.full((H * W,), float("inf"), device=DEV); depth.scatter_reduce_(0, idx, zz, reduce="amin")
    front = zz <= depth[idx] + 0.02
    nimg = torch.zeros(H * W, 3, device=DEV); nimg.index_put_((idx[front],), nn_[front])
    light = R.T @ torch.tensor([-0.55, -0.6, -0.58], device=DEV); light = light / light.norm()
    sh = (0.3 + 0.7 * (nimg @ light).abs()).view(H, W)
    d = depth.view(H, W)
    hit = torch.isfinite(d)
    dd = torch.where(hit, d, torch.full_like(d, 1e4))
    dd = -torch.nn.functional.max_pool2d(-dd[None, None], 3, 1, 1)[0, 0]          # close 1-px gaps
    lg = torch.log(dd)
    gx = (lg[:, 2:] - lg[:, :-2]).abs(); gy = (lg[2:, :] - lg[:-2, :]).abs()
    edge = torch.zeros_like(lg, dtype=torch.bool)
    edge[:, 1:-1] |= gx > 0.08; edge[1:-1, :] |= gy > 0.08
    e = edge.cpu().numpy()
    a = img.copy(); a[e] = (0, 0, 255)
    shade = (sh.clamp(0, 1) * 255).byte().cpu().numpy(); hm = hit.cpu().numpy()
    b = img.copy(); b[hm] = (0.5 * img[hm] + 0.5 * shade[hm][:, None]).astype(np.uint8)
    cv2.putText(a, c["name"][:48], (8, 24), 0, 0.7, (0, 255, 255), 2)
    rows.append(np.hstack([a, b]))
    print(c["name"], f"{W}x{H}", flush=True)
w = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 8, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out)
