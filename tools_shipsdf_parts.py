"""Parts of the ship that had their own photogrammetry run (tools_shipsdf_object_next.py: lifeboat, cranes, davits) put into the ship's mesh
(21 Dec).  Nothing is closed or built by hand.

  python tools_shipsdf_parts.py prepare <object>:<tag> [...] [--faces 160000]
      objects/<object>/<tag>/part.npz (V, F, rgb): the run's mesh without what cannot be seen from outside (its hollow inside), without crumbs, thinned
  python tools_shipsdf_parts.py join <run folder> <object>:<tag> [...] --mesh sdf_open_fine [--out sdf_parts]
      the ship's mesh without its own rough copy of those parts (faces inside the part's shapes in object.json "own", see room()), plus the parts;
      writes <out>.obj, <out>_straight.obj, colours, <out>.npz and <out>_parts.json (which faces belong to which part, for the texture)"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

import tools_shipsdf as T

OBJ = Path("work-rs-data2/objects")


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def shapes(name):
    return json.load(open(OBJ / name / "object.json", encoding="utf-8"))["own"]


def room(P, own, slack=0.0, floor=None):
    """signed distance (metres, negative inside) of points P (n, 3) torch to the union of the part's shapes; `slack` makes them larger, `floor`: nothing below that height"""
    out = torch.full((len(P),), 1e3, device=P.device, dtype=P.dtype)
    for s in own:
        g = s.get("grow", 0.0) + slack
        if "box" in s: b = s["box"]; d = torch.stack([b[0] - P[:, 0], P[:, 0] - b[1], b[2] - P[:, 1], P[:, 1] - b[3], b[4] - P[:, 2], P[:, 2] - b[5]], 1).max(1).values
        elif "prism" in s:
            import cv2
            h = cv2.convexHull(np.array(s["prism"], np.float32))[:, 0].astype(np.float64); a, b = h, np.roll(h, -1, 0); e = b - a; n = np.stack([e[:, 1], -e[:, 0]], 1); n *= np.sign(((a - h.mean(0)) * n).sum(1))[:, None]; n /= np.linalg.norm(n, axis=1, keepdims=True)
            a, n = torch.as_tensor(a, dtype=P.dtype, device=P.device), torch.as_tensor(n, dtype=P.dtype, device=P.device); d = torch.maximum((P[:, [0, 2]] @ n.T - (a * n).sum(1)).max(1).values, torch.maximum(s["y"][0] - P[:, 1], P[:, 1] - s["y"][1]))
        else: raise SystemExit(f"shape not known here: {s}")
        out = torch.minimum(out, d - g)
    return out if floor is None else torch.maximum(out, floor - P[:, 2])


@torch.no_grad()
def cut_grid(spec, r=.15, step=.04, dev="cpu"):
    """where the ship's own rough copy of a part makes way for the part: inside the part's shapes, within r of the part's own surface, above the deck ("floor" in
    object.json; "clear": more room next to the part where only filler of the ship's run stands, no measured point). Returns grid (signed distance, negative = cut), its corner and step; everything further than r from the part stays as the ship has it"""
    name, tag = spec.split(":"); own = shapes(name) + json.load(open(OBJ / name / "object.json", encoding="utf-8")).get("clear", []); J = json.load(open(OBJ / name / "object.json", encoding="utf-8")); r = J.get("room", r); z = np.load(OBJ / name / tag / "part.npz"); V, F = torch.as_tensor(z["V"], dtype=torch.float32, device=dev), torch.as_tensor(z["F"].astype(np.int64), device=dev)
    lo, hi = V.min(0).values - r - 3 * step, V.max(0).values + r + 3 * step; n = ((hi - lo) / step).ceil().long() + 1; g = torch.Generator(device=dev).manual_seed(0); T_ = V[F]; A = torch.linalg.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0]).norm(dim=1) / 2; k = (A / (step / 2) ** 2).ceil().long().clamp(1, 400); i = torch.repeat_interleave(torch.arange(len(F), device=dev), k); a, b = torch.rand(len(i), 1, device=dev, generator=g), torch.rand(len(i), 1, device=dev, generator=g); f = a + b > 1; a, b = torch.where(f, 1 - a, a), torch.where(f, 1 - b, b)
    Q = T_[i, 0] * (1 - a - b) + T_[i, 1] * a + T_[i, 2] * b; c = ((Q - lo) / step).round().long(); occ = torch.zeros(*n.tolist(), dtype=torch.bool, device=dev); occ[c[:, 0], c[:, 1], c[:, 2]] = True; m = int(np.ceil(r / step)) + 1; D = torch.where(occ, 0.0, 1e6)
    for ax in range(3):                                                    # exact distance to the nearest filled cell, one axis after the other
        E = D.clone()
        for k in range(1, min(m, D.shape[ax] - 1) + 1): a, b = D.narrow(ax, 0, D.shape[ax] - k) + (k * step) ** 2, D.narrow(ax, k, D.shape[ax] - k) + (k * step) ** 2; q = E.narrow(ax, k, D.shape[ax] - k); q.copy_(torch.minimum(q, a)); q = E.narrow(ax, 0, D.shape[ax] - k); q.copy_(torch.minimum(q, b))
        D = E
    D = D.sqrt().clamp(max=r + step)
    G = torch.stack(torch.meshgrid(*[torch.arange(int(v), device=dev) * step for v in n], indexing="ij"), -1).reshape(-1, 3) + lo; out = torch.cat([torch.maximum(room(G[j:j + 2_000_000], own, floor=J.get("floor")), D.reshape(-1)[j:j + 2_000_000] - r) for j in range(0, len(G), 2_000_000)]).reshape(D.shape); log(f"{spec}: room of {float((out < 0).sum()) * step ** 3:.1f} m3 within {r * 100:.0f} cm of the part"); return out, lo, step


def is_piece(spec): return "blend" in json.load(open(OBJ / spec.split(":")[0] / "object.json", encoding="utf-8"))


class Blend:
    """a piece of the hull that had its own run (the stern): inside its box the piece's distance field, outside it the ship's, and in a strip inside the cuts a gradual
    change from one to the other, so there is no seam. object.json "blend": box, and per face the width of the strip (0 = a free side with only air beyond it)"""

    def __init__(self, spec, dev):
        import tools_shipsdf_object_next as ON, tools_object_masks as M
        ON.DEV = dev; name, tag = spec.split(":"); d, ob = M.load_object(name); self.m, ck = ON.load_model(argparse.Namespace(tag=tag, init_shrink=.12, finest=512, log2T=19), d, ob); self.m.to(dev); B = ob["blend"]; self.b, self.w = B["box"], B["width"]; log(f"{spec}: its own surface goes over into the ship's within {B['width']} m of its sides (x0 x1 y0 y1 z0 z1)")

    @torch.no_grad()
    def __call__(self, P, v):
        b = self.b; t = torch.ones(len(P), device=P.device)
        for i, w in enumerate(self.w): d = (P[:, i // 2] - b[i]) * (1 if i % 2 == 0 else -1); t = t * ((d > 0).float() if w == 0 else (lambda q: q * q * (3 - 2 * q))((d / w).clamp(0, 1)))
        k = t > 0
        if k.any(): q = P[k]; f = torch.cat([self.m.sdf(q[j:j + 200_000]) for j in range(0, len(q), 200_000)]).to(v.dtype); v = v.clone(); v[k] = t[k] * f + (1 - t[k]) * v[k]
        return v


class Room:
    """for tools_shipsdf_fine.py: makes the ship's distance field give way to the parts (first the pieces of the hull itself, then the things that stand on it)"""

    def __init__(self, specs, r, dev): self.b = [Blend(s, dev) for s in specs if is_piece(s)]; self.g = [cut_grid(s, r, dev=dev) for s in specs if not is_piece(s)]

    def __call__(self, P, v):
        for b in self.b: v = b(P, v)
        for G, lo, step in self.g:
            n = torch.tensor(G.shape, device=P.device); q = (P - lo) / step; ok = ((q >= 0) & (q < n - 1)).all(1)
            if not ok.any(): continue
            q = q[ok]; c = q.floor().long(); w = q - c; c = torch.minimum(c, n - 2); t = torch.zeros(len(q), device=P.device)
            for a in T.OFF8.tolist(): o = torch.tensor(a, device=P.device); j = c + o; t += torch.where(o.bool(), w, 1 - w).prod(1) * G[j[:, 0], j[:, 1], j[:, 2]]
            v = v.clone(); v[ok] = torch.maximum(v[ok], -t)
        return v


def seen_outside(V, F, n=160, cell=.02, tol=.035):
    """vertices of a closed-off or hollow mesh that some direction sees from outside: (n,) how many of n directions see each vertex"""
    k = np.arange(n) + .5; z = 1 - 2 * k / n; a = np.pi * (1 + 5 ** .5) * k; D = np.stack([np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z], 1); P = torch.as_tensor(V, dtype=torch.float32); C = P[torch.as_tensor(F)].mean(1); Q = torch.cat([P, C]); cnt = torch.zeros(len(V), dtype=torch.int32)
    for d in D:
        u = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); u /= np.linalg.norm(u); v = np.cross(d, u); M = torch.as_tensor(np.stack([u, v, d]), dtype=torch.float32); q = Q @ M.T; i = ((q[:, :2] - q[:, :2].min(0).values) / cell).long(); w = int(i[:, 1].max()) + 1; key = i[:, 0] * w + i[:, 1]; top = torch.full((int(key.max()) + 1,), -1e9).scatter_reduce_(0, key, q[:, 2], "amax"); cnt += (q[:len(V), 2] >= top[key[:len(V)]] - tol)
    return cnt.numpy()


def pieces(V, F, least_share, least_faces):
    T.DEV = "cpu"; F2 = torch.as_tensor(F).long(); lab = torch.arange(len(V))
    for _ in range(100000):
        m = lab[F2].min(1).values; new = lab.clone(); [new.scatter_reduce_(0, F2[:, i], m, "amin") for i in range(3)]; new = new[new]
        if torch.equal(new, lab): break
        lab = new
    l = lab[F2[:, 0]]; u, inv, c = torch.unique(l, return_inverse=True, return_counts=True); ok = (c >= max(least_faces, int(least_share * int(c.max()))))[inv].numpy(); return ok, int((c >= max(least_faces, int(least_share * int(c.max())))).sum()), len(u)


def tidy(V, F, C):
    used = np.zeros(len(V), bool); used[F.reshape(-1)] = True; r = np.cumsum(used) - 1; return V[used], r[F], C[used]


def prepare(o):
    from tools_sil_eval import read_obj
    from tools_object_paste import cluster
    for spec in o.parts:
        name, tag = spec.split(":"); d = OBJ / name / tag; V, F = read_obj(str(d / "object_mesh.obj")); V, F = np.asarray(V, np.float64), np.asarray(F, np.int64); C = np.load(d / "object_mesh_colors.npy"); n0 = len(F); keep = json.load(open(OBJ / name / "object.json", encoding="utf-8")).get("keep")
        if keep: c = V[F].mean(1); F = F[((c > np.array(keep[0::2])) & (c < np.array(keep[1::2]))).all(1)]                  # a piece cut from the ship (the stern): without the lids at its cuts
        V, F, C = cluster(V, F, C, o.cell); n1 = len(F); c = seen_outside(V, F); F = F[(c[F] >= o.seen).any(1)]; n2 = len(F); ok, kept, all_ = pieces(V, F, o.share, 200); V, F, C = tidy(V, F[ok], C); np.savez(d / "part.npz", V=V.astype(np.float32), F=F.astype(np.int32), rgb=C)
        T.write_obj(d / "part.obj", V, F); log(f"{name}:{tag}: {n0} faces, {n1} at {o.cell * 100:.1f} cm, {n2} of them can be seen from outside, {kept} of {all_} pieces kept: {len(F)} faces")


def blob(o):
    """the ship's own copy of each part as a mesh of its own (objects/<object>/ship_<run>.obj), to compare it with the part's run"""
    run = Path(o.run); z = np.load(run / f"{o.mesh}.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64); X = torch.as_tensor(V[F].mean(1), dtype=torch.float32); C = np.zeros((len(V), 3), np.uint8)
    for n in o.parts: n = n.split(":")[0]; k = (room(X, shapes(n)) < 0).numpy(); v, f, _ = tidy(V, F[k], C); T.write_obj(OBJ / n / f"ship_{run.name}.obj", v, f); log(f"{n}: {len(f)} faces of {run.name}")


def join(o):
    from ship_views import Net
    run = Path(o.run); z = np.load(run / f"{o.mesh}.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64); C = np.load(run / f"{o.mesh}_colors.npy"); n0 = len(F); T.DEV = "cpu"; cut = np.zeros(len(F), bool); X = torch.as_tensor(V[F].mean(1), dtype=torch.float32)
    if not o.no_cut:                                                       # (a mesh made with tools_shipsdf_fine.py --parts has room already: --no-cut)
        for spec in o.parts: own = shapes(spec.split(":")[0]); k = (room(X, own, o.slack) < 0).numpy(); cut |= k; log(f"{spec}: {int(k.sum())} faces of the ship's own rough copy taken out")
    V, F, C = tidy(V, F[~cut], C); info = dict(run=str(run), mesh=o.mesh, ship_faces=len(F), parts=[]); Va, Fa, Ca = [V], [F], [C]; nv = len(V)
    for spec in [x for x in o.parts if not is_piece(x)]: name, tag = spec.split(":"); q = np.load(OBJ / name / tag / "part.npz"); Va.append(q["V"].astype(np.float64)); Fa.append(q["F"].astype(np.int64) + nv); Ca.append(q["rgb"]); nv += len(q["V"]); info["parts"].append(dict(name=name, tag=tag, faces=len(q["F"])))
    V, F, C = np.concatenate(Va), np.concatenate(Fa), np.concatenate(Ca).astype(np.uint8); m = Net(str(run), "cpu", .2).n; V2 = V.copy()
    with torch.no_grad(): V2[:, 1] -= T.bend_y(m, torch.tensor(V2[:, 0], dtype=torch.float32)).numpy()
    T.write_obj(run / f"{o.out}.obj", V, F); T.write_obj(run / f"{o.out}_straight.obj", V2, F); np.save(run / f"{o.out}_colors.npy", C); np.save(run / f"{o.out}_straight_colors.npy", C); np.savez(run / f"{o.out}.npz", V=V.astype(np.float32), F=F.astype(np.int32)); json.dump(info, open(run / f"{o.out}_parts.json", "w"), indent=1); log(f"wrote {run / o.out}.obj: {n0} faces before, {len(F)} now, " + ", ".join(f"{p['name']} {p['faces']}" for p in info["parts"]))


if __name__ == "__main__":
    sys.path.insert(0, "analysis"); p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True); a = s.add_parser("prepare"); a.add_argument("parts", nargs="+"); a.add_argument("--cell", type=float, default=.022); a.add_argument("--seen", type=int, default=2); a.add_argument("--share", type=float, default=.01)
    a = s.add_parser("join"); a.add_argument("run"); a.add_argument("parts", nargs="+"); a.add_argument("--mesh", default="sdf_open_fine"); a.add_argument("--out", default="sdf_parts"); a.add_argument("--slack", type=float, default=0.0); a.add_argument("--no-cut", action="store_true"); a = s.add_parser("blob"); a.add_argument("run"); a.add_argument("parts", nargs="+"); a.add_argument("--mesh", default="sdf_open_fine"); o = p.parse_args(); torch.set_num_threads(4); dict(prepare=prepare, join=join, blob=blob)[o.cmd](o)
