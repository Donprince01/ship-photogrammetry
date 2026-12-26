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
    dict(name='stbd_cutA', side=-1, shape='poly', pts=[(62.0, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (66.9, 16.15), (64.65, 16.79), (63.0, 17.09), (62.0, 17.27)], r=0.1, fit='plane', ring=(0.3, 1.0), out=0.4, depth=1.45),
    dict(name='port_cutA', side=1, shape='poly', pts=[(62.0, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (66.9, 16.15), (64.65, 16.79), (63.0, 17.09), (62.0, 17.27)], r=0.1, fit='plane', ring=(0.3, 1.0), out=0.4, depth=1.45),
    dict(name='stbd_cutB', side=-1, shape='poly', pts=[(62.86, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (66.9, 16.15), (64.65, 16.79), (64.25, 16.87)], r=0.1, fit='plane', ring=(0.3, 1.0), out=0.4, depth=1.45),
    dict(name='port_cutB', side=1, shape='poly', pts=[(62.86, 18.3), (68.55, 18.3), (69.75, 17.2), (70.85, 16.15), (66.9, 16.15), (64.65, 16.79), (64.25, 16.87)], r=0.1, fit='plane', ring=(0.3, 1.0), out=0.4, depth=1.45),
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
