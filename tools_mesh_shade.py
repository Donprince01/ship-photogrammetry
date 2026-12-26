"""Shaded renders of ship meshes from fixed viewpoints, side by side (judge smoothness by eye).

    python tools_mesh_shade.py <out.jpg> <label=mesh.obj[:yup]> [<label=mesh.obj[:yup]> ...] [--zmin 4.7] [--views sternq,heli,side,aft]

Meshes in the BA frame (metres, X to the bow, Y to port, Z up); ":yup" for RealityScan Y-up OBJs.
Each mesh is drawn as ~25 M surface samples (point splatting with a z-buffer), grey, lit by a raking light,
so bumps and dents show up. Rows: views; columns: meshes.
"""
import argparse

import cv2
import numpy as np
import torch

from tools_sil_eval import read_obj

DEV = "cuda"
VIEWS = {   # name: camera position, target (BA metres), lens (35 mm equivalent)
    "sternq": ((-25.0, 38.0, 28.0), (32.0, 0.0, 12.0), 35),
    "heli": ((108.0, -30.0, 38.0), (80.0, 0.0, 17.0), 35),
    "side": ((45.0, -95.0, 9.0), (45.0, 0.0, 11.0), 50),
    "aft": ((-12.0, -14.0, 30.0), (14.0, 0.0, 12.0), 28),
    "top": ((50.0, 0.0, 140.0), (50.0, 0.0, 10.0), 50),
}


def samples(V, F, n):
    V = torch.as_tensor(V, dtype=torch.float32, device=DEV); F = torch.as_tensor(F, device=DEV)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = torch.cross(b - a, c - a, dim=1)
    area = 0.5 * cr.norm(dim=1)
    cdf = torch.cumsum(area.double(), 0); cdf = (cdf / cdf[-1]).float()
    out_p, out_n = [], []
    for k in range(0, n, 5_000_000):
        m = min(5_000_000, n - k)
        pick = torch.searchsorted(cdf, torch.rand(m, device=DEV)).clamp(max=len(F) - 1)
        u, v = torch.rand(m, device=DEV), torch.rand(m, device=DEV)
        flip = u + v > 1
        u, v = torch.where(flip, 1 - u, u), torch.where(flip, 1 - v, v)
        out_p.append(a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick]))
        out_n.append(cr[pick] / (cr[pick].norm(dim=1, keepdim=True) + 1e-12))
    return torch.cat(out_p), torch.cat(out_n)


def look_at(pos, tgt):
    pos, tgt = np.array(pos, float), np.array(tgt, float)
    f = tgt - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)                                   # image down
    return np.stack([r, d, f]), pos                      # world -> camera rows


def render(P, N, view, W=960, H=540):
    pos, tgt, lens = VIEWS[view]
    R, C = look_at(pos, tgt)
    R = torch.tensor(R, dtype=torch.float32, device=DEV); C = torch.tensor(C, dtype=torch.float32, device=DEV)
    f = lens / 36.0 * W
    X = (P - C) @ R.T
    z = X[:, 2]
    ok = z > 0.5
    u = (f * X[:, 0] / z.clamp(min=1e-3) + W / 2).long(); v = (f * X[:, 1] / z.clamp(min=1e-3) + H / 2).long()
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = (v * W + u)[ok]; zz = z[ok]; nn_ = N[ok]
    depth = torch.full((H * W,), float("inf"), device=DEV)
    depth.scatter_reduce_(0, idx, zz, reduce="amin")
    front = zz <= depth[idx] + 0.02
    nimg = torch.zeros(H * W, 3, device=DEV)
    nimg.index_put_((idx[front],), nn_[front])
    # both mesh sides: flip normals that face away from the camera
    vdir = (P[ok][front] - C); vdir = vdir / vdir.norm(dim=1, keepdim=True)
    nf = nimg[idx[front]]
    nimg[idx[front]] = torch.where(((nf * vdir).sum(1) > 0)[:, None], -nf, nf)
    light = torch.tensor(R.T.cpu().numpy() @ np.array([-0.55, -0.6, -0.58]), dtype=torch.float32, device=DEV)  # from upper left
    light = light / light.norm()
    shade = (0.25 + 0.75 * (nimg @ light).clamp(min=0))
    hit = torch.isfinite(depth)
    img = torch.where(hit, shade, torch.full_like(shade, 1.0)).view(H, W)
    # close 1-pixel holes from the splatting
    img = torch.nn.functional.max_pool2d(-img[None, None], 3, 1, 1)[0, 0].neg() * (~hit.view(H, W)) + img * hit.view(H, W)
    return (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("meshes", nargs="+")
    ap.add_argument("--zmin", type=float, default=4.7); ap.add_argument("--views", default="sternq,heli,side,aft")
    ap.add_argument("--samples", type=int, default=25_000_000)
    o = ap.parse_args()
    views = o.views.split(",")
    cols = []
    for spec in o.meshes:
        label, path = spec.split("=", 1)
        yup = path.endswith(":yup")
        V, F = read_obj(path[:-4] if yup else path, yup)
        F = F[V[F].mean(1)[:, 2] >= o.zmin]
        P, N = samples(V, F, o.samples)
        tiles = []
        for vname in views:
            t = cv2.cvtColor(render(P, N, vname), cv2.COLOR_GRAY2BGR)
            cv2.putText(t, f"{label}  [{vname}]", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 200), 2)
            tiles.append(t)
        cols.append(np.vstack(tiles))
        del P, N
        torch.cuda.empty_cache()
    cv2.imwrite(o.out, np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", o.out)


if __name__ == "__main__":
    main()
