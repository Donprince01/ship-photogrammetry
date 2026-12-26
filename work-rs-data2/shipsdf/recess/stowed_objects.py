"""Stowed objects put back into the cut recesses (2026-12-20).

The recess cuts (build_recess.py) open the paravane recesses and the gangway notch down to their back walls, so the
MOBIMAR oil-recovery arms (port and starboard) and the stowed gangway went with the lid the network had put there. They are
added back here as separate closed parts (boxes and plates, ~4 cm facets), not through the SDF: the gangway's stringers
and treads are 0.1-0.3 m, below what the 0.12 m marching grid can hold. The parts are appended to the run's recess mesh
(bent BA frame and the straight copy for Rhino), so texturing and Rhino treat them like the rest of the mesh.

Sizes (BA12 frame, metres) were read on rectified side views (each photo resampled onto the wall plane, 1-1.5 cm grid):
  arm, port: ep_vartiolaiva-turva (0.7 photo px per cm); starboard: commons_Ulkovartiolaiva_Turva and
  commons_14-08-12-helsinki-RalfR-N3S_0550 agree within ~5 cm (mirror image of port).
    main beam: straight box from the forward hinge (x 40.35) to the joint (x 28.95); top edge z = 9.20 - 0.1158 (x - 29.0)
      (edges at every 0.5 m from x 29 to 38.5 fit this line within ~3 cm), 0.46 m high; aft section x 26.35-28.95,
      z 8.92-9.40 (nearly level); end bracket under its aft end x 26.30-26.95, z 8.50-8.92; rest post at x 28.95-29.10
      down to the deck (z 7.40); forward hinge housing x 39.60-40.55, z 7.40-7.95, with two triangular lugs (apexes at
      z 8.34) at x 39.75-40.20 and 38.90-39.62.
    depth: the outer face is flush with the superstructure wall right above the recess (the run's own mesh, z 9.8-10.4; tie
      points on the arm sit at the same depth, median 0.06 m behind the fitted wall on port), 0.40 m deep (assumed: the
      section looks square-ish, 0.46 m high).
  gangway (port only, in the notch aft of the lifeboat bay): ep_vartiolaiva-turva and commons_UVL_Turva.
    stringers x 29.72-36.72 at z 13.50-13.62 and 14.34-14.46; 15 treads (vertical bars as stowed) 0.14 m wide at
    x 29.99 + 0.33 k (UVL peaks 29.95 ... 34.58, spacing 0.33); end posts; the dark platform box x 35.12-35.78,
    z 13.62-14.32. Outer face flush with the walls above and below the notch (mesh t 8.50 / 8.58; the run's old lid 8.52;
    tie medians on stringers and treads 8.51-8.67); stringers 0.30 m deep, treads 0.25 m, platform 0.50 m (assumed).

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/stowed_objects.py <run> [--mesh sdf_recess] [--out sdf_recess_obj] [--rope-guides] [--compass-frame] [--aft-bay]
writes <run>/<out>.obj, <out>_straight.obj, <out>_colors.npy, <out>_straight_colors.npy and <out>_parts.json."""
import argparse, json
import numpy as np
import torch
import tools_shipsdf as T
from tools_sil_eval import read_obj

H = 0.04                     # facet size (m): the texture tool's depth map needs points every few cm


def grid_quad(p00, p10, p01, p11, h=H):
    """bilinear quad as a triangle grid; returns V (n,3), F (m,3) wound p00 -> p10 -> p11"""
    n = max(1, int(np.ceil(max(np.linalg.norm(p10 - p00), np.linalg.norm(p11 - p01)) / h)))
    m = max(1, int(np.ceil(max(np.linalg.norm(p01 - p00), np.linalg.norm(p11 - p10)) / h)))
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    V = (1 - u) * (1 - v) * p00 + u * (1 - v) * p10 + (1 - u) * v * p01 + u * v * p11
    idx = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return V, np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def grid_tri(a, b, c, h=H):
    n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / h)))
    P, ids = [], {}
    for i in range(n + 1):
        for j in range(n + 1 - i):
            ids[i, j] = len(P); P.append(a + (b - a) * i / n + (c - a) * j / n)
    F = []
    for i in range(n):
        for j in range(n - i):
            F.append((ids[i, j], ids[i + 1, j], ids[i, j + 1]))
            if j < n - i - 1:
                F.append((ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]))
    return np.array(P), np.array(F)


class Part:
    def __init__(self, name, rgb):
        self.name, self.rgb, self.V, self.F, self.nv = name, rgb, [], [], 0

    def add(self, V, F, centre):
        """add a face grid, flipped if needed so its normal points away from the solid's centre"""
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]).sum(0)
        if n @ (V.mean(0) - centre) < 0:
            F = F[:, ::-1]
        self.V.append(V); self.F.append(F + self.nv); self.nv += len(V)

    def hexa(self, c):
        """closed hexahedron from 8 corners c[i, j, k] (i: x end, j: z low/high, k: outer/inner)"""
        c = np.asarray(c, float); ctr = c.reshape(-1, 3).mean(0)
        faces = [(c[0, 0, 0], c[1, 0, 0], c[0, 1, 0], c[1, 1, 0]), (c[0, 0, 1], c[1, 0, 1], c[0, 1, 1], c[1, 1, 1]),
                 (c[0, 0, 0], c[1, 0, 0], c[0, 0, 1], c[1, 0, 1]), (c[0, 1, 0], c[1, 1, 0], c[0, 1, 1], c[1, 1, 1]),
                 (c[0, 0, 0], c[0, 1, 0], c[0, 0, 1], c[0, 1, 1]), (c[1, 0, 0], c[1, 1, 0], c[1, 0, 1], c[1, 1, 1])]
        for f in faces:
            self.add(*grid_quad(*f), ctr)

    def prism(self, tri, t_out, t_in, side):
        """triangle in (x, z) extruded between t_out and t_in (t = side * y)"""
        P = lambda q, t: np.array([q[0], side * t, q[1]], float)
        A = [P(q, t_out) for q in tri]; B = [P(q, t_in) for q in tri]
        ctr = np.mean(A + B, 0)
        self.add(*grid_tri(*A), ctr); self.add(*grid_tri(*B), ctr)
        for i in range(3):
            j = (i + 1) % 3
            self.add(*grid_quad(A[i], A[j], B[i], B[j]), ctr)

    def mesh(self):
        return np.concatenate(self.V), np.concatenate(self.F)


def box_xz(part, side, xa, xb, zlo, zhi, tout, depth):
    """box with vertical end faces at x = xa, xb; zlo/zhi/tout are functions of x (or numbers); t_in = t_out - depth"""
    f = lambda g: g if callable(g) else (lambda x, g=g: g)
    zlo, zhi, tout = f(zlo), f(zhi), f(tout)
    c = np.zeros((2, 2, 2, 3))
    for i, x in enumerate((xa, xb)):
        for j, z in enumerate((zlo(x), zhi(x))):
            for k, t in enumerate((tout(x), tout(x) - depth)):
                c[i, j, k] = (x, side * t, z)
    part.hexa(c)


def outer_wall(V, side, x0, x1, z0, z1, deg=1):
    """outermost mesh surface t = side * y over a band, per 0.25 m in x, fitted with a polynomial in x"""
    s = (V[:, 0] > x0) & (V[:, 0] < x1) & (V[:, 2] > z0) & (V[:, 2] < z1) & (side * V[:, 1] > 6)
    xb = np.floor((V[s, 0] - x0) / 0.25).astype(int); t = side * V[s, 1]
    best = {}
    for b, tt in zip(xb, t):
        best[b] = max(best.get(b, -9.0), tt)
    xs = np.array([x0 + 0.25 * (b + 0.5) for b in best]); ts = np.array(list(best.values()))
    keep = np.abs(ts - np.median(ts)) < 0.15
    c = np.polyfit(xs[keep], ts[keep], deg)
    return (lambda x, c=c: float(np.polyval(c, x))), dict(n=int(keep.sum()), median=round(float(np.median(ts)), 3),
                                                            coef=[round(float(v), 5) for v in c])


def build(V):
    parts, info = [], {}
    arm_top = lambda x: 9.20 - 0.1158 * (x - 29.0)
    arm_bot = lambda x: arm_top(x) - 0.46
    for side, nm in ((1, "port"), (-1, "stbd")):
        wall, wi = outer_wall(V, side, 27.0, 41.0, 9.8, 10.4)
        info[f"{nm}_arm_wall"] = wi
        p = Part(f"{nm}_mobimar_arm", (236, 236, 232))
        D = 0.40
        box_xz(p, side, 28.95, 40.35, arm_bot, arm_top, wall, D)                       # main beam
        box_xz(p, side, 26.35, 28.95, 8.92, 9.40, wall, D)                             # aft section
        box_xz(p, side, 26.30, 26.95, 8.50, 8.92, lambda x: wall(x) - 0.08, 0.25)      # end bracket
        box_xz(p, side, 28.95, 29.10, 7.40, arm_bot(29.0), lambda x: wall(x) - 0.14, 0.12)   # rest post
        box_xz(p, side, 39.60, 40.55, 7.40, 7.95, wall, D)                             # hinge housing
        for tri in (((39.75, 7.85), (40.20, 7.85), (39.92, 8.34)), ((38.90, 7.92), (39.62, 7.92), (39.30, 8.34))):
            p.prism(tri, wall(39.5) - 0.02, wall(39.5) - 0.12, side)                    # hinge lugs
        parts.append(p)
    # gangway (port): outer face flush with the walls above and below the notch
    wa, ia = outer_wall(V, 1, 30.0, 36.6, 14.85, 15.4, deg=0)
    wb, ib = outer_wall(V, 1, 30.0, 36.6, 13.0, 13.35, deg=0)
    tg = 0.5 * (wa(33.0) + wb(33.0))
    info["gangway_wall"] = dict(above=ia, below=ib, t_outer=round(tg, 3))
    g = Part("port_gangway", (200, 202, 204))
    for zl, zh in ((13.50, 13.62), (14.34, 14.46)):
        box_xz(g, 1, 29.72, 36.72, zl, zh, tg, 0.30)                                   # stringers
    for xa in (29.72, 36.62):
        box_xz(g, 1, xa, xa + 0.10, 13.62, 14.34, tg - 0.01, 0.28)                     # end posts
    for k in range(15):
        xc = 29.99 + 0.33 * k
        box_xz(g, 1, xc - 0.07, xc + 0.07, 13.62, 14.34, tg - 0.02, 0.25)              # treads
    parts.append(g)
    pf = Part("port_gangway_platform", (88, 90, 92))
    box_xz(pf, 1, 35.12, 35.78, 13.62, 14.32, tg + 0.01, 0.50)
    parts.append(pf)
    return parts, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--mesh", default="sdf_recess"); ap.add_argument("--out", default="sdf_recess_obj")
    ap.add_argument("--rope-guides", action="store_true", help="also add the towrope guides (rope_guides.py; cut their sheet first)")
    ap.add_argument("--compass-frame", action="store_true", help="also add the box-iron frame in front of the compass-deck house (compass_frame.py)")
    ap.add_argument("--aft-bay", action="store_true", help="also add the DREGGEN crane, work boat BSL-269 and its cradle (aft_deck_objects.py; cut their blob first)")
    o = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.08)
    run = f"work-rs-data2/shipsdf/{o.run}"
    V, F = read_obj(f"{run}/{o.mesh}.obj")
    V2, F2 = read_obj(f"{run}/{o.mesh}_straight.obj")
    rgb = np.load(f"{run}/{o.mesh}_colors.npy")
    assert len(V) == len(V2) and len(F) == len(F2)
    parts, info = build(V)
    if o.rope_guides:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        import rope_guides
        parts += rope_guides.parts()
        info["rope_guides"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in rope_guides.G.items()}
    if o.compass_frame:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        import compass_frame
        parts += compass_frame.parts()
        info["compass_frame"] = compass_frame.G
    if o.aft_bay:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        import aft_deck_objects
        parts += aft_deck_objects.parts()
        info["aft_bay"] = aft_deck_objects.G
    ck = torch.load(f"{run}/model.pt", map_location=T.DEV, weights_only=False)
    ck["model"].setdefault("bend", torch.zeros(3, device=T.DEV)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=T.DEV))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(T.DEV); m.load_state_dict(ck["model"]); m.eval()
    Va, Fa, Ca, meta = [V], [F], [rgb], []
    nv = len(V)
    for p in parts:
        pv, pf = p.mesh()
        Va.append(pv); Fa.append(pf + nv); Ca.append(np.tile(np.array(p.rgb, rgb.dtype), (len(pv), 1))); nv += len(pv)
        lo, hi = pv.min(0), pv.max(0)
        meta.append(dict(name=p.name, vertices=len(pv), faces=len(pf), box_lo=lo.round(3).tolist(), box_hi=hi.round(3).tolist()))
        print(f"{p.name}: {len(pv)} vertices, {len(pf)} faces, x {lo[0]:.2f}-{hi[0]:.2f} y {lo[1]:.2f}-{hi[1]:.2f} z {lo[2]:.2f}-{hi[2]:.2f}")
    Vn, Fn, Cn = np.concatenate(Va), np.concatenate(Fa), np.concatenate(Ca)
    Vs = Vn.copy()
    with torch.no_grad():
        Vs[len(V):, 1] -= T.bend_y(m, torch.tensor(Vs[len(V):, 0], dtype=torch.float32, device=T.DEV)).cpu().numpy()
    Vs[:len(V)] = V2                                                   # the run's own straight mesh, unchanged
    T.write_obj(f"{run}/{o.out}.obj", Vn, Fn); T.write_obj(f"{run}/{o.out}_straight.obj", Vs, Fn)
    np.save(f"{run}/{o.out}_colors.npy", Cn); np.save(f"{run}/{o.out}_straight_colors.npy", Cn)
    json.dump(dict(run=o.run, mesh=o.mesh, parts=meta, walls=info), open(f"{run}/{o.out}_parts.json", "w"), indent=1)
    print(f"wrote {run}/{o.out}.obj (+ _straight, colours): {len(Vn) - len(V)} vertices added; walls {info}")


if __name__ == "__main__":
    main()
