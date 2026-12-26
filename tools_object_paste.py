"""Paste an object run (tools_shipsdf_object.py) into a ShipSDF run's mesh: the network's blob of the object is cut away
at meshing time (cut volumes appended to the carve file of tools_shipsdf_carve.py) and the object's own mesh goes in as a
part, the same way stowed_objects.py adds its parts (2026-12-21).

usage (PYTHONPATH=.):
  python tools_object_paste.py carve <name> <in.npz> <out.npz> [--floor 7.52]
        append the object's "own" shapes (object.json) to a carve file as cut volumes (kind 0); a shape that starts at
        the deck starts at --floor instead, so the deck under the blob stays
  python tools_object_paste.py add <name>[:tag] [<name>[:tag] ...] --run run31 --mesh sdf_recess8_obj --out sdf_recess8_objx
        append the objects' meshes (<name>/<tag>/object_mesh.obj, BA frame, with object_mesh_colors.npy; tag default v1)
        to <mesh>.obj, its _straight.obj (the run's bend taken out, as stowed_objects.py does) and colours; writes
        <out>.obj, <out>_straight.obj, <out>_colors.npy, <out>_straight_colors.npy, <out>_parts.json
        [--drop-parts dreggen_crane]   leave out parametric parts that the object meshes replace
  python tools_object_paste.py blob <name> --run run31 --mesh sdf_recess7_obj
        the run mesh's faces in the object's own volume -> <name>/blob_<mesh>.obj (to compare with the object mesh)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import tools_shipsdf as T
import tools_object_masks as M
from tools_sil_eval import read_obj

ROOT = Path("work-rs-data2/objects")


def shape_sdf(X, Y, Z, s, floor=None):
    """signed distance (negative inside, max-of-planes for boxes) of an own shape on a grid"""
    if "box" in s:
        x0, x1, y0, y1, z0, z1 = s["box"]
        if floor is not None and z0 <= floor:
            z0 = floor
        return np.maximum.reduce([x0 - X, X - x1, y0 - Y, Y - y1, z0 - Z, Z - z1])
    cx, cy, r, z0, z1 = s["cyl"]
    if floor is not None and z0 <= floor:
        z0 = floor
    d = [np.hypot(X - cx, Y - cy) - r, z0 - Z, Z - z1]
    if "ymax" in s:
        d.append(Y - s["ymax"])
    if "ymin" in s:
        d.append(s["ymin"] - Y)
    return np.maximum.reduce(d)


def shape_bounds(s):
    if "box" in s:
        b = s["box"]
        return np.array(b[0::2], float), np.array(b[1::2], float)
    cx, cy, r, z0, z1 = s["cyl"]
    lo, hi = np.array([cx - r, cy - r, z0]), np.array([cx + r, cy + r, z1])
    if "ymax" in s:
        hi[1] = min(hi[1], s["ymax"])
    if "ymin" in s:
        lo[1] = max(lo[1], s["ymin"])
    return lo, hi


def carve(o):
    d, ob = M.load_object(o.name)
    z = dict(np.load(o.inp, allow_pickle=True)); n = int(z["n"]); step = 0.04
    for s in ob["own"]:
        lo, hi = shape_bounds(s)
        lo_g = lo - 0.2; dims = np.ceil((hi + 0.2 - lo_g) / step).astype(int) + 1
        ax = [lo_g[i] + step * np.arange(dims[i]) for i in range(3)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        g = shape_sdf(X, Y, Z, s, o.floor)
        z[f"grid_{n}"] = g.astype(np.float16); z[f"org_{n}"] = lo_g.astype(np.float32); z[f"step_{n}"] = np.float32(step)
        z[f"kind_{n}"] = np.int32(0); n += 1
        print(f"cut {s}: grid {dims.tolist()}, {float((g < 0).sum()) * step ** 3:.2f} m3")
    z["n"] = np.int32(n)
    z["info"] = np.array(str(z.get("info", "")) + f"; object {o.name} cut (its own mesh pasted in by tools_object_paste.py)")
    np.savez_compressed(o.out, **z)
    print("wrote", o.out, "with", n, "volumes")


def add(o):
    torch.cuda.set_per_process_memory_fraction(0.08)
    run = Path("work-rs-data2/shipsdf") / o.run
    V, F = read_obj(str(run / f"{o.mesh}.obj"))
    V2, F2 = read_obj(str(run / f"{o.mesh}_straight.obj"))
    rgb = np.load(run / f"{o.mesh}_colors.npy")
    assert len(V) == len(V2) and len(F) == len(F2) and len(rgb) == len(V)
    pj = run / f"{o.mesh}_parts.json"
    info = json.load(open(pj, encoding="utf-8")) if pj.is_file() else dict(run=o.run, mesh=o.mesh, parts=[], walls={})
    ck = torch.load(run / "model.pt", map_location=T.DEV, weights_only=False)
    ck["model"].setdefault("bend", torch.zeros(3, device=T.DEV)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=T.DEV))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(T.DEV); m.load_state_dict(ck["model"]); m.eval()
    if o.drop_parts:                       # parametric parts the object runs replace (e.g. dreggen_crane)
        drop = set(o.drop_parts.split(","))
        keepf = np.ones(len(F), bool)
        k = len(F) - sum(p_["faces"] for p_ in info["parts"])
        parts = []
        for p_ in info["parts"]:
            if p_["name"] in drop:
                keepf[k:k + p_["faces"]] = False
                drop.discard(p_["name"])
            else:
                parts.append(p_)
            k += p_["faces"]
        if drop:
            sys.exit(f"--drop-parts: not in {o.mesh}_parts.json: {sorted(drop)}")
        F = F[keepf]
        used = np.zeros(len(V), bool); used[F.reshape(-1)] = True
        remap = np.cumsum(used) - 1
        V, V2, rgb, F = V[used], V2[used], rgb[used], remap[F]
        info["parts"] = parts
        info["dropped_parts"] = o.drop_parts.split(",")
        print(f"dropped parts {o.drop_parts}: {int((~keepf).sum())} faces")
    Va, Fa, Ca, Sa = [V], [F], [rgb], [V2]
    nv = len(V)
    for spec in o.objects:
        name, tag = (spec.split(":") + ["v1"])[:2]
        f = ROOT / name / tag / "object_mesh.obj"
        pv, pf = read_obj(str(f))
        pc = np.load(ROOT / name / tag / "object_mesh_colors.npy")
        if o.cluster:
            n0 = len(pf)
            pv, pf, pc = cluster(np.asarray(pv, np.float64), np.asarray(pf, np.int64), pc, o.cluster)
            print(f"{name}:{tag}: clustered at {o.cluster * 100:.1f} cm: {n0} -> {len(pf)} faces")
        if o.strip_near:
            # the object run is free to put skin on the rest of the ship (deck, walls): rays stop there, so nothing
            # forbids it. Remove object faces within about strip_near of the rest of the ship, then loose bits.
            hit = near_surface(pv[pf].mean(1), V, F, o.strip_near)
            pf = pf[~hit]
            pvc, pf, inf = T.drop_loose(np.concatenate([pv, pc.astype(np.float64)], 1), pf, o.min_piece)
            pv, pc = pvc[:, :3], np.round(pvc[:, 3:]).astype(np.uint8)
            print(f"{name}:{tag}: {int(hit.sum())} faces within ~{o.strip_near * 100:.0f} cm of the rest of the ship removed; {inf}")
            T.write_obj(ROOT / name / tag / "object_mesh_pasted.obj", pv, pf)    # what goes in, for sections
        with torch.no_grad():
            ps = pv.copy()
            ps[:, 1] -= T.bend_y(m, torch.tensor(ps[:, 0], dtype=torch.float32, device=T.DEV)).cpu().numpy()
        Va.append(pv); Sa.append(ps); Fa.append(pf + nv); Ca.append(pc.astype(rgb.dtype)); nv += len(pv)
        lo, hi = pv.min(0), pv.max(0)
        info["parts"].append(dict(name=f"{name} ({tag}, object run)", vertices=len(pv), faces=len(pf), box_lo=lo.round(3).tolist(),
                                  box_hi=hi.round(3).tolist(), source=str(f)))
        print(f"{name}:{tag}: {len(pv)} vertices, {len(pf)} faces, x {lo[0]:.2f}-{hi[0]:.2f} y {lo[1]:.2f}-{hi[1]:.2f} z {lo[2]:.2f}-{hi[2]:.2f}")
    Vn, Fn, Cn, Vs = np.concatenate(Va), np.concatenate(Fa), np.concatenate(Ca), np.concatenate(Sa)
    T.write_obj(run / f"{o.out}.obj", Vn, Fn); T.write_obj(run / f"{o.out}_straight.obj", Vs, Fn)
    np.save(run / f"{o.out}_colors.npy", Cn); np.save(run / f"{o.out}_straight_colors.npy", Cn)
    info["mesh"] = o.mesh
    json.dump(info, open(run / f"{o.out}_parts.json", "w", encoding="utf-8"), indent=1)
    print(f"wrote {run / o.out}.obj (+ _straight, colours): {len(Vn) - len(V)} vertices added")


def near_surface(P, V, F, d):
    """True for points P within about d of the triangle mesh (V, F): triangles near P are sampled at <= d/4 spacing
    into cells of d/2, that cell set is grown by a 2-cell ball, and each point looks up its own cell (reach d +- d/2)."""
    c = d / 2
    lo, hi = P.min(0) - 2 * d, P.max(0) + 2 * d
    tri = np.asarray(V, np.float64)[F]
    tri = tri[np.all((tri.max(1) >= lo) & (tri.min(1) <= hi), 1)]
    e = np.stack([np.linalg.norm(tri[:, i] - tri[:, j], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], 1).max(1)
    ns = np.clip(np.ceil(e / (c / 2)), 1, 160).astype(int)
    B = 1 << 20

    def pack(k):
        return ((k[:, 0] + B) << 42) | ((k[:, 1] + B) << 21) | (k[:, 2] + B)

    keys = []
    for n in np.unique(ns):
        t = tri[ns == n]
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        sel = (a + b) <= n
        u, v = (a[sel] / n)[None, :, None], (b[sel] / n)[None, :, None]
        step = max(1, 2_000_000 // int(sel.sum()))
        for s in range(0, len(t), step):
            tt = t[s:s + step]
            pts = tt[:, None, 0] + u * (tt[:, None, 1] - tt[:, None, 0]) + v * (tt[:, None, 2] - tt[:, None, 0])
            keys.append(np.unique(pack(np.floor(pts.reshape(-1, 3) / c).astype(np.int64))))
    S = np.unique(np.concatenate(keys))
    S = np.stack([(S >> 42) - B, ((S >> 21) & ((1 << 21) - 1)) - B, (S & ((1 << 21) - 1)) - B], 1)
    off = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if i * i + j * j + k * k <= 4])
    G = np.unique(pack((S[:, None, :] + off[None]).reshape(-1, 3)))
    return np.isin(pack(np.floor(P / c).astype(np.int64)), G)


def cluster(V, F, C, h):
    """vertex clustering on an h grid (marching tetrahedra makes many small triangles): positions and colours averaged per
    cell, collapsed and repeated faces dropped"""
    cell = np.floor(V / h).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    Vc = np.stack([np.bincount(inv, V[:, a], n) for a in range(3)], 1) / cnt[:, None]
    Cc = np.stack([np.bincount(inv, C[:, a].astype(np.float64), n) for a in range(3)], 1) / cnt[:, None]
    Fc = inv[F]
    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])]
    _, first = np.unique(np.sort(Fc, axis=1), axis=0, return_index=True)
    Fc = Fc[np.sort(first)]
    used = np.zeros(n, bool); used[Fc.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    return Vc[used], remap[Fc], np.round(Cc[used]).astype(np.uint8)


def blob(o):
    d, ob = M.load_object(o.name)
    V, F = M.load_mesh(Path("work-rs-data2/shipsdf") / o.run, o.mesh)
    own = M.in_shapes(V[F].mean(1), ob["own"])
    Fo = F[own]
    used = np.unique(Fo)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    out = d / f"blob_{o.mesh}.obj"
    T.write_obj(out, V[used], remap[Fo])
    print(f"wrote {out}: {len(Fo)} faces of {o.mesh} in the own volume of {o.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["carve", "add", "blob"])
    ap.add_argument("name", help="object name (add: name[:tag], more than one allowed)")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--floor", type=float, default=7.52)
    ap.add_argument("--run", default="run31"); ap.add_argument("--mesh", default="sdf_recess7_obj"); ap.add_argument("--out")
    ap.add_argument("--cluster", type=float, default=0.0, help="add: vertex-cluster the object meshes on this grid (m) first")
    ap.add_argument("--strip-near", type=float, default=0.0,
                    help="add: remove object faces within about this distance (m) of the rest of the ship, e.g. 0.10")
    ap.add_argument("--min-piece", type=float, default=0.01, help="add (with --strip-near): drop loose pieces below this share")
    ap.add_argument("--drop-parts", help="add: comma list of parts of <mesh> to leave out (the parametric stand-ins being replaced)")
    o = ap.parse_args()
    if o.cmd == "carve":
        if len(o.rest) != 2:
            sys.exit("carve <name> <in.npz> <out.npz>")
        o.inp, o.out = o.rest
        carve(o)
    elif o.cmd == "add":
        o.objects = [o.name] + o.rest
        if not o.out:
            sys.exit("add: --out is required")
        add(o)
    else:
        blob(o)


if __name__ == "__main__":
    main()
