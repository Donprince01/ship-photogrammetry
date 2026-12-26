"""Recess volumes for tools_shipsdf_carve.py (2026-12-19: open the lifeboat hole and the anchor recesses again).

Each recess = a 2D outline in (x, z) on one side (side +1 = port, y > 0; -1 = starboard) x a slab behind the wall:
from `out` m outside the wall surface to `depth` m behind it, measured along the side's horizontal normal (t = side * y).
The wall surface t_wall(x, z) is fitted to the run's own outer surface on a ring just outside the outline (plane for the
bay side, quadratic for the curved bow), so the depth is measured from the wall as it continues across the opening, not
from the network's lid. Sources of every number are in DEFS (BA12 frame, metres).

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/build_recess.py <run> <out.npz> [--step 0.04]
writes <out.npz> (n, grid_i, org_i, step_i, info) and <out>.json (definitions, wall fits, tie depths)."""
import sys, json, argparse, numpy as np, torch
import tools_shipsdf as T

DEFS = [
    # Port lifeboat bay. Outline: corners of the rounded opening clicked in 2wvUV9YMxco_s005_0054 (abeam, camera 2.7 px)
    # and cast onto run26: px (905,657)->(44.98, 15.45), (1105,657)->(37.59, 15.19), (905,795)->(44.98, 10.41),
    # (1105,795)->(37.73, 10.21). Lifeboat (orange) px x 922-1092, y 680-750 -> x 38.07-44.35, z 12.04-14.60.
    # Depth (v2, 2026-12-20): the RealityScan BA12 mesh has the bay open with its floor at z ~10.3-10.4 and the back wall
    # at y 5.0-6.2 (x 41 / 38.5), the user's model (prior) has solid only inboard of |y| ~5; ties under the boat sit
    # 1.2-2.1 m behind the wall (winch, chain), a few 3-4 m -> 3.0 m deep. The lifeboat's side is AT the wall plane
    # (ties median 0.1-0.2 m outside it, RealityScan bulges 0.4 m out at z 13.7) -> no cut in the zone: the run's wall
    # there stands for the boat. v1 had depth 1.5 and a 0.15 m cut in the zone.
    dict(name="port_lifeboat_bay", side=1, shape="rrect", x=(37.62, 44.98), z=(10.25, 15.40), r=0.45,
         fit="plane", ring=(0.3, 1.0), ring_skip=dict(x_max=37.4, z_min=13.0), out=0.4, depth=3.0,
         # the deep cut stops 0.35 m under the opening's top (above it only top_depth): behind the aft-top corner the
         # model has open air (stairs 88/89), and a deep cut there punched a slit to the sky (preview 2026-12-20);
         # past top_depth the cut is 0.12 m inside the outline, so thin walls (the aft one is 0.2 m) stay closed
         deep_zmax=15.05, top_depth=0.35, deep_inset=0.12,
         zone=dict(shape="rrect", x=(38.07, 44.35), z=(12.04, 14.60), r=0.6, depth=0.0)),
    # Port gangway notch aft of the bay (2026-12-20: the grey box truss stowed there is the GANGWAY): an opening in the side above the lower wall (top z 13.37 from 0054), from the bay's aft post (px 1122 -> x 36.98)
    # aft to x ~29.4, see-through in every photo. RealityScan has it empty (deck at z ~13.5, open to y ~3); run13 had it
    # open in front of the gangway; run20-28 fill it with a solid block flush with the wall (y 7.2-8.5, z 13.4-14.4 at
    # x 33; up to z 15.6 at x 36). Cut: the gangway block, deck level to the rim under the sloped edge (z 14.75; the rim
    # and slope above x 34.85-37 are solid in the photos and RealityScan), 1.75 m deep (to y ~6.85, past the block's
    # inner face). Wall = the bay's plane (no wall above the notch to fit to).
    dict(name="port_gangway_notch", side=1, shape="rrect", x=(29.6, 36.9), z=(13.45, 14.75), r=0.15,
         fit="ref", ref="port_lifeboat_bay", out=0.4, depth=1.75),
    # Oil boom recovery paravane recess, port and starboard (2026-12-20): a side opening at
    # main-deck level under the white wall panel aft of the lifeboat bay, stepping down to a lower slot forward with a
    # rounded nose; the white MOBIMAR arm lies diagonally across it. Edges cast onto run26 from 2wvUV9YMxco_s005_0054 (abeam)
    # and the ep 5.4.2026 photo: tall part top (27.37, 9.50)-(36.68, 9.65) / (26.56, 9.34)-(36.26, 9.63), its forward edge
    # x 36.24-36.72 down to the step at z 8.72-8.77; low part top z 8.62-8.72 forward to the nose (top 40.34, 8.71; front
    # 40.28-40.86, 7.81-7.88; bottom 40.17-40.75, 7.16-7.29); bottom edge z 7.16-7.29 -> 7.35 (main deck, Rhino 7.85).
    # Tall part: run26 has a 0.6-1 m lid at the wall plane with its own air cavity behind (y 6.0-8.2), inner solid from y ~5.9;
    # port ties at z 8.6-9.5 see y 1.6-4.5; the user's model is empty there -> 3.0 m. Low part: ties median 0.85 m behind the
    # wall, a few 2-2.5 m; RealityScan 0.5 m at x 37.5 (the arm in front further forward) -> 1.5 m. The two overlap 0.2 m.
    # stbd = same outline with the port wall (the Dreggen crane in front of the stbd wall makes its own fit noisy, rms 12 cm).
    dict(name="port_paravane_tall", side=1, shape="poly", pts=[(27.4, 9.45), (36.5, 9.65), (36.5, 7.35), (27.4, 7.35)],
         r=[0.15, 0.35, 0.0, 0.15], fit="plane", ring=(0.3, 1.0), ring_skip=dict(x_max=27.3, z_min=-99.0), out=0.4, depth=3.0),
    dict(name="port_paravane_low", side=1, shape="poly", pts=[(36.3, 8.70), (40.6, 8.70), (40.6, 7.35), (36.3, 7.35)],
         r=[0.0, 0.65, 0.55, 0.0], fit="ref", ref="port_paravane_tall", out=0.4, depth=1.5),
    dict(name="stbd_paravane_tall", side=-1, shape="poly", pts=[(27.4, 9.45), (36.5, 9.65), (36.5, 7.35), (27.4, 7.35)],
         r=[0.15, 0.35, 0.0, 0.15], fit="ref", ref="port_paravane_tall", out=0.4, depth=3.0),
    dict(name="stbd_paravane_low", side=-1, shape="poly", pts=[(36.3, 8.70), (40.6, 8.70), (40.6, 7.35), (36.3, 7.35)],
         r=[0.0, 0.65, 0.55, 0.0], fit="ref", ref="port_paravane_tall", out=0.4, depth=1.5),
    # Forward side walkway ("cutaway"), port and starboard (2026-12-20;
    # 17/18 = top corner where the blue band turns down, 0/5 = deck edge below it): the open walkway under the bridge-deck
    # overhang, aft of the diagonal blue leg, closed by run26 (solid out to the side wall). Traced on the wall plane from
    # near-broadside photos (ep_vartiolaiva-turva az -7 deg, NTjiioT9WhO_s001_0010 az -1 deg) and cast onto run26:
    # top = band underside z 18.3 (casts 18.31-18.38); leg inner edge (68.54, 18.38)-(69.77, 17.23)-(70.83, 16.07) from
    # commons_Ulkovartiolaiva_Turva; bottom = fascia top under the railings z 16.15-16.23 (casts 16.23); aft end = the
    # white curved plate that rises from the fascia to the band: (67.0, 16.2), (66.0, 16.27), (65.0, 16.52), (64.0, 17.03)
    # (casts 64.65/16.79 and 63.01/17.09 stbd; 64.13/17.0 port), then up to x 62.82 at z 17.55 and vertical to the band
    # (both sides). Behind that plate it stays solid (no view shows whether the walkway deck runs on behind it).
    # Depth 1.45 m: back wall at |y| ~6.8 (RealityScan 6.5-6.9 at x 63.5-67.5; ties 6.5-7.5).
    dict(name="port_fwd_cutaway", side=1, shape="poly",
         pts=[(62.82, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (67.0, 16.15), (66.0, 16.27), (65.0, 16.52),
              (64.0, 17.03), (63.45, 17.22), (62.82, 17.55)],
         r=[0.1, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], fit="plane", ring=(0.3, 1.0), out=0.4, depth=1.45),
    dict(name="stbd_fwd_cutaway", side=-1, shape="poly",
         pts=[(62.82, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (67.0, 16.15), (66.0, 16.27), (65.0, 16.52),
              (64.0, 17.03), (63.45, 17.22), (62.82, 17.55)],
         r=[0.1, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], fit="plane", ring=(0.3, 1.0), out=0.4, depth=1.45),
    # Anchor pockets: corners from 2wvUV9YMxco_s005_0033 (port, camera 1.9 px) cast onto run26; the top corners agree
    # with CPs 58 (89.37, 4.37, 9.38) / 59 (87.16, 5.45, 9.34) within 12 cm. Starboard = mirror (60/61 are mirrored
    # 58/59; C-kt0kA8Kuw_s000_0121 gives the same top corners within 0.25 m in z). Depth: well-measured ties
    # (sigma <= 7 cm) inside the port pocket sit 0.47-0.63 m behind the run26 hull along y.
    dict(name="port_anchor_pocket", side=1, shape="poly", pts=[(89.37, 9.47), (87.23, 9.41), (86.23, 6.88), (88.37, 6.92)],
         r=0.15, fit="quad", ring=(0.2, 0.7), out=0.4, depth=0.5),
    dict(name="stbd_anchor_pocket", side=-1, shape="poly", pts=[(89.37, 9.47), (87.23, 9.41), (86.23, 6.88), (88.37, 6.92)],
         r=0.15, fit="quad", ring=(0.2, 0.7), out=0.4, depth=0.5),
]

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--step", type=float, default=0.04)
o = ap.parse_args()
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
ck = torch.load(f"work-rs-data2/shipsdf/{o.run}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()


def sdf(P):
    out = []
    with torch.no_grad():
        for i in range(0, len(P), 65536):
            p = (torch.as_tensor(P[i:i + 65536], dtype=torch.float32, device=dev) - T.CENTER.to(dev)) / T.SCALE
            out.append((m.sdf(p) * T.SCALE).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def outer_t(xz, side, t0=11.5, t1=0.5, dt=0.02):
    """outermost solid along t = side*y (from t0 inward) at each (x, z); nan if none"""
    ts = np.arange(t0, t1, -dt)
    P = np.zeros((len(xz), len(ts), 3)); P[:, :, 0] = xz[:, None, 0]; P[:, :, 1] = side * ts[None]; P[:, :, 2] = xz[:, None, 1]
    v = sdf(P.reshape(-1, 3)).reshape(len(xz), len(ts))
    hit = (v < 0).any(1); k = np.argmax(v < 0, 1)
    k1 = np.clip(k - 1, 0, None); a, b = v[np.arange(len(xz)), k1], v[np.arange(len(xz)), k]
    t = ts[k1] - dt * np.clip(a / np.maximum(a - b, 1e-9), 0, 1)
    return np.where(hit, t, np.nan)


def rounded_outline(d, n_arc=12):
    """dense closed polyline (x, z) of the outline with rounded corners"""
    if d["shape"] == "rrect":
        (x0, x1), (z0, z1) = d["x"], d["z"]; pts = [(x1, z1), (x0, z1), (x0, z0), (x1, z0)]
    else:
        pts = d["pts"]
    P = np.array(pts, float); n = len(P)
    rr = list(d["r"]) if isinstance(d["r"], (list, tuple)) else [d["r"]] * n     # per-vertex radius, 0 = sharp corner
    area2 = sum(P[i - 1][0] * P[i][1] - P[i][0] * P[i - 1][1] for i in range(n))
    if area2 < 0: P = P[::-1]; rr = rr[::-1]                        # counter-clockwise (shoelace, works for concave too)
    out = []
    for i in range(n):                                              # inset corner = centre of the corner arc
        r = rr[i]
        if r <= 0:
            out.append(P[i].copy()); continue
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        e1 = (b - a) / np.linalg.norm(b - a); e2 = (c - b) / np.linalg.norm(c - b)
        n1 = np.array([-e1[1], e1[0]]); n2 = np.array([-e2[1], e2[0]])  # inward normals (ccw)
        A = np.array([e1, -e2]).T; s = np.linalg.solve(A, (b + n2 * r) - (b + n1 * r))
        ctr = b + n1 * r + e1 * s[0]
        a0, a1 = np.arctan2(-n1[1], -n1[0]), np.arctan2(-n2[1], -n2[0])
        if a1 < a0: a1 += 2 * np.pi
        for t in np.linspace(a0, a1, n_arc): out.append(ctr + r * np.array([np.cos(t), np.sin(t)]))
    return np.array(out)


def sd2(Q, poly):
    """signed distance (negative inside) of points Q (N x 2) to the closed polyline poly (M x 2)"""
    Qt = torch.as_tensor(Q, dtype=torch.float32, device=dev); A = torch.as_tensor(poly, dtype=torch.float32, device=dev)
    B = torch.roll(A, -1, 0); out = []
    for i in range(0, len(Qt), 200_000):
        q = Qt[i:i + 200_000, None, :]
        ab = (B - A)[None]; t = (((q - A[None]) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
        d = (q - (A[None] + t[..., None] * ab)).norm(dim=-1).min(1).values
        cond = ((A[None, :, 1] > q[..., 1]) != (B[None, :, 1] > q[..., 1])) & \
               (q[..., 0] < (B[None, :, 0] - A[None, :, 0]) * (q[..., 1] - A[None, :, 1]) / (B[None, :, 1] - A[None, :, 1] + 1e-12) + A[None, :, 0])
        inside = (cond.sum(1) % 2) == 1
        out.append(torch.where(inside, -d, d).cpu().numpy())
    return np.concatenate(out)


def wall_fit(d, poly):
    lo, hi = poly.min(0) - d["ring"][1], poly.max(0) + d["ring"][1]
    gx, gz = np.meshgrid(np.arange(lo[0], hi[0], 0.1), np.arange(lo[1], hi[1], 0.1)); Q = np.c_[gx.ravel(), gz.ravel()]
    dd = sd2(Q, poly); Q = Q[(dd > d["ring"][0]) & (dd < d["ring"][1])]
    sk = d.get("ring_skip")
    if sk: Q = Q[~((Q[:, 0] < sk["x_max"]) & (Q[:, 1] > sk["z_min"]))]
    t = outer_t(Q, d["side"]); ok = np.isfinite(t); Q, t = Q[ok], t[ok]
    feats = (lambda q: np.c_[np.ones(len(q)), q]) if d["fit"] == "plane" else \
            (lambda q: np.c_[np.ones(len(q)), q, q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2])
    keep = np.ones(len(Q), bool)
    for _ in range(5):                                              # trimmed least squares (drop > 2.5 x median residual)
        c, *_ = np.linalg.lstsq(feats(Q[keep]), t[keep], rcond=None)
        res = np.abs(feats(Q) @ c - t); keep = res < max(0.03, 2.5 * np.median(res[keep]))
    return c, feats, dict(n=int(len(Q)), kept=int(keep.sum()), rms_cm=round(float(np.sqrt(np.mean(res[keep] ** 2))) * 100, 1),
                          coef=[round(float(v), 5) for v in c])


ba = "work-rs-data2/control-mesh-ba12"
TP, TS, _, _ = T.load_ties(ba, [c["name"] for c in T.read_cameras(ba)], [-5, -15, 0], [105, 15, 30], drop_scenes=("g4bAEaRdmnA_s001",))
TP, TS = np.asarray(TP), np.asarray(TS)
res = {"n": 0}; meta = []; fits = {}
for d in DEFS:
    poly = rounded_outline(d)
    if d["fit"] == "ref":
        c, feats, finfo = fits[d["ref"]]; finfo = dict(finfo, ref=d["ref"])
    else:
        c, feats, finfo = wall_fit(d, poly)
    fits[d["name"]] = (c, feats, finfo)
    wall = lambda q: feats(q) @ c
    # tie depths behind the fitted wall, inside the outline (shrunk 0.25 m: not the frame) and inside the zone
    sel = (d["side"] * TP[:, 1] > 0.5) & (TS < 0.15)
    q2 = TP[sel][:, [0, 2]]; dd = sd2(q2, poly); inn = dd < -0.25
    tdep = d["side"] * TP[sel][:, 1] - wall(q2)
    tinfo = dict(n_inside=int(inn.sum()), depth_quartiles_m=[round(float(v), 2) for v in np.percentile(tdep[inn], [10, 25, 50, 75, 90])] if inn.sum() else [])
    zpoly = None
    if d.get("zone"):
        zpoly = rounded_outline(d["zone"]); zin = sd2(q2, zpoly) < -0.3
        zd = tdep[zin & (tdep < 0.15) & (tdep > -1.5)]
        tinfo["zone_n"] = int(len(zd)); tinfo["zone_depth_quartiles_m"] = [round(float(v), 2) for v in np.percentile(zd, [10, 25, 50, 75, 90])] if len(zd) else []
        if d["zone"].get("depth") is None:          # shallow cut in front of the lifeboat: 5 cm short of the ties' 25 % quantile
            d["zone"]["depth"] = round(max(0.15, -float(np.percentile(zd, 75)) - 0.05), 2) if len(zd) >= 5 else 0.3
    # carve grid around the recess
    s = d["side"]; tw = wall(poly)
    tlo, thi = float(np.min(tw)) - d["depth"] - 0.2, float(np.max(tw)) + d["out"] + 0.2
    lo = np.array([poly[:, 0].min() - 0.2, (tlo if s > 0 else -thi), poly[:, 1].min() - 0.2])
    hi = np.array([poly[:, 0].max() + 0.2, (thi if s > 0 else -tlo), poly[:, 1].max() + 0.2])
    st = o.step
    xs, ys, zs = [np.arange(lo[k], hi[k] + 1e-9, st) for k in range(3)]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    q = np.c_[X.ravel(), Z.ravel()]; t = s * Y.ravel(); w = wall(q)
    d2 = sd2(q, poly)
    def slab(depth): return np.maximum((w - depth) - t, t - (w + d["out"]))
    if zpoly is not None:          # zone (lifeboat): zone depth; rest of the outline: depth up to deep_zmax, top_depth above
        dz = sd2(q, zpoly); rest = np.maximum(d2, -dz); rest_deep = np.maximum(d2 + d.get("deep_inset", 0.0), -dz)
        zmax = d.get("deep_zmax", np.inf); ztop = q[:, 1] - zmax
        g = np.minimum.reduce([np.maximum(d2, slab(d["zone"]["depth"])),
                               np.maximum(rest, slab(d.get("top_depth", d["depth"]))),
                               np.maximum(np.maximum(rest_deep, ztop), slab(d["depth"]))])
    else:
        g = np.maximum(d2, slab(d["depth"]))
    i = res["n"]; res[f"grid_{i}"] = g.reshape(X.shape).astype(np.float16); res[f"org_{i}"] = lo.astype(np.float32); res[f"step_{i}"] = np.float32(st)
    res["n"] += 1
    vol = float((g < 0).sum()) * st ** 3
    meta.append(dict(d, wall_fit=finfo, ties=tinfo, box_lo=lo.round(3).tolist(), box_hi=hi.round(3).tolist(), volume_m3=round(vol, 2),
                     wall_t_range=[round(float(tw.min()), 3), round(float(tw.max()), 3)]))
    print(f"{d['name']}: wall fit {finfo}; ties {tinfo}; cut volume {vol:.1f} m3; grid {X.shape}", flush=True)
res["info"] = np.array("; ".join(f"{d['name']} depth {d['depth']}" + (f"/{d['zone']['depth']} (lifeboat)" if d.get('zone') else "") for d in DEFS))
np.savez_compressed(o.out, **res)
json.dump(dict(run=o.run, step=o.step, recesses=meta), open(o.out.replace(".npz", ".json"), "w"), indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
print("wrote", o.out)
