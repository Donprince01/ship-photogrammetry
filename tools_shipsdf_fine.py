"""Finer meshes from a trained run (25 Dec 2026): the network holds detail down to ~5 cm, the normal mesh step samples it every 12 cm (stair steps
along the edges of the openings). Nothing is closed, cut or built here: it is the same surface, read more finely.

  python tools_shipsdf_fine.py ship <run folder> [--base sdf_final] [--name sdf_fine] [--step .06] [--faces 4000000]
      1. the network on a fine grid, only near its surface, plus what the normal mesh step filled (dark insides that no photo sees; <base>_fill.npz)
      2. marching tetrahedra, loose pieces dropped
      3. RealityScan thins it out on the processor (small triangles stay at edges, large ones on plating)
      4. <name>.obj, <name>_straight.obj (bend of the camera solution taken out), vertex colours, <name>.npz
  python tools_shipsdf_fine.py box <run folder> <out.obj> --box x0 x1 y0 y1 z0 z1 [--step .04]      only a box, without the filling"""
import argparse, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

import tools_shipsdf as T

RS_EXE = os.environ.get("RS_EXE") or r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe"


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def load(run, dev, model="model.pt"):
    ck = torch.load(Path(run) / model, weights_only=False, map_location=dev); ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
    T.DEV = dev; m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval(); return m, ck


@torch.no_grad()
def values(m, P, dev, chunk=200_000):
    """signed distance in metres at the points P (metres)"""
    C = T.CENTER.to(dev); return torch.cat([m.sdf((P[i:i + chunk].to(dev) - C) / T.SCALE).reshape(-1) * T.SCALE for i in range(0, len(P), chunk)]) if len(P) else torch.zeros(0, device=dev)


@torch.no_grad()
def march(ijk, val, step, org, dims, dev):
    """marching tetrahedra on the cells whose lower corner is ijk (M, 3) with the values val (M, 8) at their corners; returns vertex keys (K, 3), positions (K, 3, 3)"""
    off = T.OFF8.to(dev); tv = torch.tensor(T.TETS, device=dev); tab = T.tet_table().to(dev); s = torch.tensor([dims[1] * dims[2], dims[2], 1], device=dev); k = (val.min(1).values < 0) & (val.max(1).values >= 0); ijk, val = ijk[k], val[k]
    if not len(ijk): return torch.zeros((0, 3), dtype=torch.long, device=dev), torch.zeros((0, 3, 3), dtype=torch.float32, device=dev)
    cv = ijk[:, None] + off[None]; vid = (cv * s).sum(-1); tvid, tval, tco = vid[:, tv].reshape(-1, 4), val[:, tv].reshape(-1, 4), cv[:, tv].reshape(-1, 4, 3); code = ((tval < 0).long() * torch.tensor([1, 2, 4, 8], device=dev)).sum(-1); k = (code > 0) & (code < 15); tvid, tval, tco, code = tvid[k], tval[k], tco[k], code[k]
    tri = tab[code]; idx = torch.nonzero(tri[:, :, 0, 0] >= 0); e = tri[idx[:, 0], idx[:, 1]]; t = idx[:, 0]; ga, gb = torch.gather(tvid[t], 1, e[..., 0]), torch.gather(tvid[t], 1, e[..., 1]); va, vb = torch.gather(tval[t], 1, e[..., 0]), torch.gather(tval[t], 1, e[..., 1]); r = torch.arange(len(t), device=dev)[:, None]
    ca, cb = tco[t][r, e[..., 0]].float(), tco[t][r, e[..., 1]].float(); pos = ca + (cb - ca) * (va / (va - vb)).clamp(0, 1)[..., None]; key = torch.minimum(ga, gb) * (dims[0] * dims[1] * dims[2]) + torch.maximum(ga, gb)
    ins = (tval[t] < 0).float(); c = tco[t].float(); cin, cout = (c * ins[..., None]).sum(1) / ins.sum(1, keepdim=True), (c * (1 - ins)[..., None]).sum(1) / (1 - ins).sum(1, keepdim=True); n = torch.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], dim=-1); f = (n * (cout - cin)).sum(-1) < 0
    key[f] = key[f][:, [0, 2, 1]]; pos[f] = pos[f][:, [0, 2, 1]]; return key, pos * step + torch.as_tensor(np.asarray(org, np.float32), device=dev)


@torch.no_grad()
def grid_mesh(m, org, coarse, dims, n, dev, D=None, near=.22, batch=1_000_000, post=None):
    """the network's surface at coarse / n metres on the grid with `dims` points from `org`; D = what was filled on that coarse grid (metres added to the distance)"""
    t0 = time.time(); org = np.asarray(org, np.float32); dims = [int(d) for d in dims]; step = coarse / n; ys, zs = [torch.arange(d, dtype=torch.float32, device=dev) * coarse + float(o) for d, o in zip(dims[1:], org[1:])]; S = torch.empty(*dims, device=dev)
    for i in range(dims[0]): S[i] = values(m, torch.stack(torch.meshgrid(torch.tensor([float(org[0]) + i * coarse], device=dev), ys, zs, indexing="ij"), -1).reshape(-1, 3), dev).reshape(dims[1], dims[2])
    if D is not None: S += D
    if post is not None:                                                   # the ship makes way for parts that had their own run (tools_shipsdf_parts.py)
        for i in range(dims[0]): S[i] = post(torch.stack(torch.meshgrid(torch.tensor([float(org[0]) + i * coarse], device=dev), ys, zs, indexing="ij"), -1).reshape(-1, 3), S[i].reshape(-1)).reshape(dims[1], dims[2])
    log(f"coarse grid {tuple(dims)} ({time.time() - t0:.0f} s)"); hot = []; off = T.OFF8.to(dev)
    for i in range(0, dims[0] - 1, 32):
        b = S[i:min(i + 33, dims[0])]; lo = hi = None
        for a, c, d in T.OFF8.tolist():
            q = b[a:a + len(b) - 1, c:c + dims[1] - 1, d:d + dims[2] - 1]; lo = q.clone() if lo is None else torch.minimum(lo, q); hi = q.clone() if hi is None else torch.maximum(hi, q)
        h = torch.nonzero(((lo < 0) & (hi >= 0)) | ((lo > 0) & (lo < near)) | ((hi < 0) & (hi > -near))); h[:, 0] += i; hot.append(h)
    hot = torch.cat(hot); fd = [(d - 1) * n + 1 for d in dims]; log(f"{len(hot)} coarse cells near the surface"); sub = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3).to(dev); s = torch.tensor([fd[1] * fd[2], fd[2], 1], device=dev); K, X = [], []; nb = max(1, batch // n ** 3)
    for i in range(0, len(hot), nb):
        cells = (hot[i:i + nb][:, None] * n + sub[None]).reshape(-1, 3); vid = ((cells[:, None] + off[None]) * s).sum(-1); u, inv = torch.unique(vid, return_inverse=True); q = torch.stack([u // s[0], (u % s[0]) // s[1], u % s[1]], -1)
        v = values(m, q.float() * step + torch.tensor(org, device=dev), dev)
        if D is not None:
            c0 = torch.minimum(q // n, torch.tensor(dims, device=dev) - 2); w = (q - c0 * n).float() / n
            for a in T.OFF8.tolist():
                o = torch.tensor(a, device=dev); c = c0 + o; v += torch.where(o.bool(), w, 1 - w).prod(1) * D[c[:, 0], c[:, 1], c[:, 2]]
        if post is not None: v = post(q.float() * step + torch.tensor(org, device=dev), v)
        k, x = march(cells, v[inv], step, org, fd, dev); K.append(k); X.append(x)
    del S; K, X = torch.cat(K), torch.cat(X); u, inv = torch.unique(K.reshape(-1), return_inverse=True); del K; V = torch.zeros((len(u), 3), device=dev).index_copy_(0, inv, X.reshape(-1, 3)); F = inv.reshape(-1, 3); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    log(f"step {step:.3f} m: {len(V)} vertices, {len(F)} faces ({time.time() - t0:.0f} s)"); return V.cpu().numpy(), F.cpu().numpy()


def write_ply(path, V, F):
    r = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)]); r["n"] = 3; r["i"] = F
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode()); f.write(np.asarray(V, "<f4").tobytes()); f.write(r.tobytes())


def read_ply(path):
    b = open(path, "rb").read(); e = b.index(b"end_header\n") + 11; H = b[:e].decode("ascii").split("\n"); assert "format binary_little_endian 1.0" in H, H[:3]; ty = dict(float="<f4", float32="<f4", double="<f8", float64="<f8", uchar="u1", uint8="u1", char="i1", int="<i4", int32="<i4", uint="<u4", uint32="<u4", short="<i2", ushort="<u2"); el = []
    for l in H:
        f = l.split()
        if f[:1] == ["element"]: el.append((f[1], int(f[2]), []))
        elif f[:1] == ["property"]: el[-1][2].append(f[1:])
    out = {}
    for name, n, pr in el:
        d = [(p[-1], ty[p[0]]) if p[0] != "list" else None for p in pr]
        if None in d: assert len(pr) == 1; p = pr[0]; d = np.dtype([("n", ty[p[1]]), ("i", ty[p[2]], 3)]); a = np.frombuffer(b, d, n, e); assert (a["n"] == 3).all(); out[name] = a["i"].astype(np.int64)
        else: d = np.dtype(d); a = np.frombuffer(b, d, n, e); out[name] = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32)
        e += n * d.itemsize
    return out["vertex"], out["face"]


def thin(V, F, faces, work, limit=1500, images="work-rs-data2/ship-rs/rs1/input/images.txt"):
    """RealityScan's simplify, graphics card hidden, nothing saved; the camera set is only loaded because a model needs one to be imported"""
    work = Path(work).resolve(); work.mkdir(parents=True, exist_ok=True); a, b = work / "fine.ply", work / "thin.ply"; b.unlink(missing_ok=True); write_ply(a, V, F); env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1"); t0 = time.time()
    cmd = [RS_EXE, "-headless", "-silent", str(work / "crash"), "-stdConsole", "-loadColmap", str(Path(images).resolve()), "-importModel", str(a), "-simplify", str(int(faces)), "-exportSelectedModel", str(b), "-quit"]
    with open(work / "thin.log", "w", encoding="utf-8") as f: r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=limit, creationflags=0x4000 | 0x08000000).returncode
    if r or not b.is_file(): raise SystemExit(f"RealityScan did not thin the mesh, see {work / 'thin.log'}")
    P, Q = read_ply(b); d = max(np.abs(P.min(0) - V.min(0)).max(), np.abs(P.max(0) - V.max(0)).max()); log(f"thinned from {len(F)} to {len(Q)} faces ({time.time() - t0:.0f} s); outer corners differ by {100 * d:.1f} cm"); assert d < .3, "the mesh came back in another place"; a.unlink(); b.unlink(); return P, Q


def ship(o):
    run = Path(o.run); m, ck = load(run, o.dev, o.model); z = np.load(run / f"{o.base}_fill.npz"); c, dims = float(z["step"]), [int(d) for d in z["dims"]]; D = torch.zeros(int(np.prod(dims)), device=o.dev); D[torch.as_tensor(z["idx"].astype(np.int64), device=o.dev)] = torch.as_tensor(z["val"].astype(np.float32), device=o.dev); D = D.reshape(*dims)
    post = None
    if o.parts: import tools_shipsdf_parts as TP; T.DEV = o.dev; post = TP.Room(o.parts.split(","), o.part_r, o.dev)
    V, F = grid_mesh(m, z["org"], c, dims, max(1, int(round(c / o.step))), o.dev, D, batch=o.batch, post=post); del D, post
    V, F, info = T.drop_loose(V, F, o.min_piece, T.keep_points(o.keep_points)); log(info)
    if o.dev != "cpu": torch.cuda.empty_cache()
    if o.faces and len(F) > o.faces: V, F = thin(V, F, o.faces, run / (o.name + "_work"))
    V, F = np.asarray(V, np.float32), np.asarray(F); rgb = T.vertex_colors(m, V); T.write_obj(run / f"{o.name}.obj", V, F); np.save(run / f"{o.name}_colors.npy", rgb); V2 = np.array(V, np.float64)
    with torch.no_grad(): V2[:, 1] -= T.bend_y(m, torch.tensor(V2[:, 0], dtype=torch.float32, device=o.dev)).cpu().numpy()
    T.write_obj(run / f"{o.name}_straight.obj", V2, F); np.save(run / f"{o.name}_straight_colors.npy", rgb); np.savez(run / f"{o.name}.npz", V=V, F=F.astype(np.int32)); log(f"wrote {run / (o.name + '.obj')}: {len(V)} vertices, {len(F)} faces")


def box(o):
    m, ck = load(o.run, o.dev, o.model); post = None
    if o.parts: import tools_shipsdf_parts as TP; T.DEV = o.dev; post = TP.Room(o.parts.split(","), o.part_r, o.dev)
    b = np.array(o.box).reshape(3, 2); n = max(1, int(round(.12 / o.step))); c = n * o.step; V, F = grid_mesh(m, b[:, 0], c, np.ceil((b[:, 1] - b[:, 0]) / c).astype(int) + 1, n, o.dev, batch=o.batch, post=post); T.write_obj(o.out, V, F); np.savez(str(o.out).replace(".obj", ".npz"), V=V, F=F.astype(np.int32)); log(f"wrote {o.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("ship", "box")); p.add_argument("run"); p.add_argument("out", nargs="?"); p.add_argument("--box", type=float, nargs=6); p.add_argument("--step", type=float, default=.06); p.add_argument("--base", default="sdf_final"); p.add_argument("--name", default="sdf_fine")
    p.add_argument("--parts", default="", help="object:tag,...: the ship's rough copy of these parts makes way (tools_shipsdf_parts.py prepare first, join --no-cut after)"); p.add_argument("--part-r", type=float, default=.15); p.add_argument("--model", default="model.pt"); p.add_argument("--faces", type=int, default=4_000_000); p.add_argument("--min-piece", type=float, default=.02); p.add_argument("--keep-points", default="auto", help="loose pieces that these checked points lie on are kept too; none = only by size"); p.add_argument("--batch", type=int, default=1_000_000); p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--threads", type=int, default=4); p.add_argument("--gpu-frac", type=float, default=.5); o = p.parse_args()
    if o.dev == "cpu": torch.set_num_threads(o.threads)
    else: torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    dict(ship=ship, box=box)[o.what](o)
