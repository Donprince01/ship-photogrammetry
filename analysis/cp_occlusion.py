"""Per photo: are the photo's own clicked control points hidden behind the mesh, seen from the photo's BA camera?
A camera placed wrongly (e.g. too far away along its view direction) looks through the mesh at the points it clicked.
usage: cp_occlusion.py run [mesh]"""
import sys, csv, os, numpy as np, torch, torch.nn.functional as Fn
from pathlib import Path
from collections import defaultdict
from tools_sil_eval import read_cameras, read_obj
torch.cuda.set_per_process_memory_fraction(0.15); dev = "cuda"
run = Path(sys.argv[1]); mesh = sys.argv[2] if len(sys.argv) > 2 else "sdf_recess"
ba = Path("work-rs-data2/control-mesh-ba12")
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(ba / "ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
clicks = defaultdict(set)
for f in ["work-rs-data2/points_tool/clicks_manual.csv"]:
    for row in csv.reader(open(f, encoding="utf-8")):
        if len(row) >= 4 and row[1].startswith("point"):
            clicks[os.path.basename(row[0])].add(row[1])
ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
drop = {n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d}
cams = [c for c in read_cameras(ba) if c["name"] in set(ck["names"]) - drop]
V, F = read_obj(run / f"{mesh}.obj")
Vt = torch.as_tensor(V, dtype=torch.float32, device=dev); Ft = torch.as_tensor(F, device=dev)
splat = torch.cat([Vt, Vt[Ft].mean(1)])
out = []
for c in cams:
    ks = [k for k in clicks.get(c["name"], ()) if k in pts]
    if len(ks) < 2: continue
    R = torch.as_tensor(c["R"], dtype=torch.float32, device=dev); t = torch.as_tensor(c["t"], dtype=torch.float32, device=dev)
    C = -R.T @ t
    def proj(X):
        q = X @ R.T + t; z = q[:, 2].clamp(min=1e-6)
        return c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"], q[:, 2], (X - C).norm(dim=1)
    W, H = c["w"], c["h"]
    u, v, z, d = proj(splat); ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.sum() < 100: continue
    sc = min(1.0, (1 / 0.08) / (c["fx"] / float(d[ok].median())))
    Ws, Hs = max(8, int(W * sc)), max(8, int(H * sc))
    zb = torch.full((Hs * Ws,), 1e9, device=dev)
    zb.scatter_reduce_(0, (v[ok] * sc).long().clamp(0, Hs - 1) * Ws + (u[ok] * sc).long().clamp(0, Ws - 1), d[ok], reduce="amin")
    zb = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 3, 1, 1).view(-1)
    X = torch.tensor([pts[k] for k in ks], dtype=torch.float32, device=dev)
    pu, pv, pz, pd = proj(X)
    inf = (pz > 0.1) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    if inf.sum() < 2: continue
    # nearest mesh depth in a small window around the projected point (the point itself sits on the surface)
    zz = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 5, 1, 2).view(-1)
    zi = (pv * sc).long().clamp(0, Hs - 1) * Ws + (pu * sc).long().clamp(0, Ws - 1)
    gap = pd - zz[zi]
    hid = inf & (gap > torch.clamp(0.03 * pd, min=0.6))
    out.append((float(hid.sum()) / float(inf.sum()), int(hid.sum()), int(inf.sum()), c["name"], [k.split()[1] for k, h in zip(ks, hid.tolist()) if h],
                float(gap[inf].median()), C.cpu().numpy()))
out.sort(key=lambda r: -r[0])
print(f"{len(out)} photos with >=2 clicked points in frame")
for fr, nh, ni, n, hk, g, C in out[:40]:
    if nh == 0: break
    print(f"  {n[:62]:62s} hidden {nh:2d}/{ni:2d} ({fr * 100:3.0f} %)  median gap {g:5.1f} m  C {np.round(C, 1)}  hidden pts {','.join(sorted(hk, key=int))}")
