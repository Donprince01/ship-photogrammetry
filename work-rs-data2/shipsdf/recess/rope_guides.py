"""Towrope guides ("rope catchers") on the aft deck as separate tube parts (2026-12-20).

What the photos show (BA12 frame, metres; starboard given, port is its mirror image y -> -y):
  side pipe ("run"): a white pipe ~0.32 m thick along each side of the towing deck, inboard of the bulwark, sloping gently
    down aft. 3D line from 2D lines in JSCI0015_b + user_stern_quarter + user_aftdeck_heli (tri_tool.py line):
    through (16.0, -5.337, 9.886), direction (0.9983, 0.0507, 0.0291) -> x 6: (6.0, -5.84, 9.60).
  stern bend + down pipe: at the stern corner the pipe turns inboard and slopes down to the edge of the stern opening,
    on top of the white inner face of the blue stern block: rays of 5_Turva_TM_TeroTuominen (stern gate down) cast on x 5.5
    give (y, z) (-5.87, 9.29) ... (-2.54, 7.51); commons_Finnish (gate up, lower part hidden) (-5.78, 9.30), (-4.60, 8.71).
  hook post: a thick pipe (~0.42 m) leaning ~15-20 deg aft from the deck at x ~17.5 up to a hook that bends over aft;
    control point 24 (32 on port) is the inside of the hook's top bend, (16.149, -5.624, 11.029).
    Post line: user_aftdeck_fwd + user_aftdeck_heli + user_sterndeck_aft (spread 0.5 m at the foot, the photos look along it).
  support posts under the run at x ~6.9, 8.4, 10.9 (JSCI0015_b rays on y -5.5) and ~13.4.
Under the run the photos see through (deck, sea, the far side); the SDF network had a solid sheet there. `carve` writes box
cuts for that sheet (merged with the run's recess file for tools_shipsdf_carve.py); `parts()` gives the closed tube meshes
(~4 cm facets) that stowed_objects.py appends.

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/rope_guides.py carve <recess.npz> <out.npz>
       PYTHONPATH=. python work-rs-data2/shipsdf/recess/rope_guides.py draw <out.jpg> <photo,photo,...> [--h 420] [--cols 3]
       PYTHONPATH=. python work-rs-data2/shipsdf/recess/rope_guides.py stats"""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from stowed_objects import Part, H

DECK = 7.47                              # towing deck (CPs 26/62-66: 7.32-7.58)
RUN_P = np.array([16.0, -5.337, 9.886])  # side pipe line (starboard)
RUN_D = np.array([0.9983, 0.0507, 0.0291])
G = dict(
    run_x0=19.0,             # forward end of the side pipe (it passes the hook post; ends at the A-frame tower)
    corner_x=5.40,           # virtual corner where the side pipe meets the down pipe
    corner_r=0.60,           # bend radius at the corner (centreline)
    foot=(5.30, -2.55, 7.55),  # end of the down pipe at the stern opening (on the deck)
    r_run=0.16,
    hook=[(17.55, -6.05, DECK), (16.40, -5.70, 11.27), (15.82, -5.62, 11.27), (15.82, -5.62, 10.80)],
    hook_bend=0.30, r_hook=0.21,
    posts_x=(6.9, 8.4, 10.9, 13.4), r_post=0.07,
    carve=dict(x=(6.3, 17.4), t=(4.95, 6.35), z=(DECK + 0.05, 11.7)),   # t = |y| range of the cut box, per side
)


def run_at(x):
    return RUN_P + (x - RUN_P[0]) / RUN_D[0] * RUN_D


def fillet_path(C, R, h=H / 2):
    """dense centreline through control points C with circular fillets of radius R[k] at the interior points"""
    C = [np.asarray(c, float) for c in C]
    out = [C[0]]
    for k in range(1, len(C) - 1):
        a, b, c = out[-1], C[k], C[k + 1]
        d1 = (b - a) / np.linalg.norm(b - a); d2 = (c - b) / np.linalg.norm(c - b)
        th = np.arccos(np.clip(d1 @ d2, -1, 1))
        if th < 1e-3 or R[k - 1] <= 0:
            out.append(b); continue
        t = min(R[k - 1] * np.tan(th / 2), 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        r = t / np.tan(th / 2)
        p1, p2 = b - d1 * t, b + d2 * t
        nrm = d2 - d1; nrm /= np.linalg.norm(nrm)
        ctr = p1 + nrm * r
        u1 = p1 - ctr; u2 = p2 - ctr
        ax = np.cross(u1, u2); ax /= np.linalg.norm(ax)
        ang = np.arccos(np.clip(u1 @ u2 / (np.linalg.norm(u1) * np.linalg.norm(u2)), -1, 1))
        n = max(2, int(np.ceil(r * ang / h)))
        out.append(p1)
        for s in np.linspace(0, ang, n + 1)[1:]:
            v = u1 * np.cos(s) + np.cross(ax, u1) * np.sin(s) + ax * (ax @ u1) * (1 - np.cos(s))
            out.append(ctr + v)
    out.append(C[-1])
    P = [out[0]]                                   # resample straight parts to <= h
    for q in out[1:]:
        L = np.linalg.norm(q - P[-1]); n = max(1, int(np.ceil(L / h)))
        P += [P[-1] + (q - P[-1]) * i / n for i in range(1, n + 1)]
    P = np.array(P)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    return P[keep]


def tube(part, P, r, h=H, caps=True):
    """closed tube of radius r along the dense centreline P (parallel-transport frames), capped with polar grids"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    ss = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / h)) + 1))
    Pr = np.c_[[np.interp(ss, s, P[:, k]) for k in range(3)]].T
    Tr = np.gradient(Pr, axis=0); Tr /= np.linalg.norm(Tr, axis=1, keepdims=True)
    a = np.array([0, 0, 1.0]) if abs(Tr[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    N = [np.cross(Tr[0], a) / np.linalg.norm(np.cross(Tr[0], a))]
    for t in Tr[1:]:
        n = N[-1] - (N[-1] @ t) * t; N.append(n / np.linalg.norm(n))
    N = np.array(N); B = np.cross(Tr, N)
    m = max(8, int(np.ceil(2 * np.pi * r / h)))
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    V = (Pr[:, None, :] + r * (np.cos(th)[None, :, None] * N[:, None, :] + np.sin(th)[None, :, None] * B[:, None, :])).reshape(-1, 3)
    i = np.arange(len(Pr) - 1)[:, None] * m; j = np.arange(m)[None, :]; j1 = (j + 1) % m
    a0, a1, b0, b1 = (i + j).ravel(), (i + j1).ravel(), (i + m + j).ravel(), (i + m + j1).ravel()
    F = np.r_[np.c_[a0, b0, b1], np.c_[a0, b1, a1]]
    fn = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])
    if fn @ (V[F[0, 0]] - Pr[0]) < 0:              # outward normals
        F = F[:, ::-1]
    part.V.append(V); part.F.append(F + part.nv); part.nv += len(V)
    if caps:
        for end, sgn in ((0, -1), (len(Pr) - 1, 1)):
            nr = max(1, int(np.ceil(r / h)))
            ring = [Pr[end]]
            for k in range(1, nr + 1):
                rr = r * k / nr
                ring += list(Pr[end] + rr * (np.cos(th)[:, None] * N[end] + np.sin(th)[:, None] * B[end]))
            ring = np.array(ring); Fc = [(0, 1 + k, 1 + (k + 1) % m) for k in range(m)]
            for q in range(1, nr):
                o0, o1 = 1 + (q - 1) * m, 1 + q * m
                for k in range(m):
                    k1 = (k + 1) % m
                    Fc += [(o0 + k, o1 + k, o1 + k1), (o0 + k, o1 + k1, o0 + k1)]
            Fc = np.array(Fc)
            fn = np.cross(ring[Fc[0, 1]] - ring[Fc[0, 0]], ring[Fc[0, 2]] - ring[Fc[0, 0]])
            if fn @ (sgn * Tr[end]) < 0:
                Fc = Fc[:, ::-1]
            part.V.append(ring); part.F.append(Fc + part.nv); part.nv += len(ring)


def paths(side):
    """centrelines (name, dense path, radius) of one side; side -1 = starboard (as measured), +1 = port (mirror)"""
    m = np.array([1.0, 1.0, 1.0]) if side < 0 else np.array([1.0, -1.0, 1.0])
    g = G
    K = run_at(g["corner_x"]); S = run_at(g["run_x0"])
    out = [("run", fillet_path([S, K, np.array(g["foot"])], [g["corner_r"]]), g["r_run"]),
           ("hook", fillet_path(g["hook"], [g["hook_bend"], g["hook_bend"]]), g["r_hook"])]
    for x in g["posts_x"]:
        top = run_at(x)
        out.append((f"post{x:g}", fillet_path([np.array([x, top[1], DECK]), top], []), g["r_post"]))
    return [(n, P * m, r) for n, P, r in out]


def parts():
    res = []
    for side, nm in ((-1, "stbd"), (1, "port")):
        p = Part(f"{nm}_towrope_guide", (238, 238, 236))
        for n, P, r in paths(side):
            tube(p, P, r, caps=not n.startswith("post"))
        res.append(p)
    return res


def carve(src, out, step=0.04):
    z = dict(np.load(src)) if src != "-" else {"n": np.array(0)}
    n = int(z["n"])
    c = G["carve"]
    for side in (-1, 1):
        blo = np.array([c["x"][0], min(side * c["t"][0], side * c["t"][1]), c["z"][0]])
        bhi = np.array([c["x"][1], max(side * c["t"][0], side * c["t"][1]), c["z"][1]])
        lo, hi = blo - 0.2, bhi + 0.2
        xs, ys, zs = [np.arange(lo[k], hi[k] + 1e-9, step) for k in range(3)]
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        ctr, hh = (blo + bhi) / 2, (bhi - blo) / 2
        q = np.abs(np.stack([X, Y, Z], -1) - ctr) - hh
        d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
        z[f"grid_{n}"] = d.astype(np.float16); z[f"org_{n}"] = lo.astype(np.float32); z[f"step_{n}"] = np.float32(step)
        print(f"towrope guide carve side {side}: box {blo.round(2)} - {bhi.round(2)}, grid {X.shape}")
        n += 1
    z["n"] = np.array(n)
    z["info"] = np.array(str(z.get("info", "")) + "; towrope guide sheets (2 boxes)")
    np.savez_compressed(out, **z)
    print("wrote", out, "with", n, "cut volumes")


def draw(out, names, Hh=420, cols=3):
    import cv2
    sys.path.insert(0, ".")
    from tools_sil_eval import read_cameras
    BA = Path("work-rs-data2/control-mesh-ba12")
    ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
    cams = {c["name"]: c for c in read_cameras(BA)}
    for n, e in ov.items():
        if n in cams:
            cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
    meshes = [p.mesh() for p in parts()]
    tiles = []
    for nm in names:
        hits = [k for k in cams if k.casefold().startswith(nm.casefold())]
        if not hits:
            print("no camera", nm); continue
        c = cams[hits[0]]; img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
        mask = np.zeros(img.shape[:2], np.uint8)
        allp = []
        for V, F in meshes:
            q = V @ c["R"].T + c["t"]
            ok = q[:, 2] > 0.3
            uv = np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
            Fo = F[ok[F].all(1)]
            tri = np.round(uv[Fo] * 4).astype(np.int32)
            cv2.fillPoly(mask, list(tri), 255, lineType=cv2.LINE_8, shift=2)
            allp.append(uv[ok])
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        ov_img = img.copy()
        cv2.drawContours(ov_img, cnts, -1, (0, 0, 255), 1, cv2.LINE_AA)
        a = np.concatenate(allp)
        a = a[(a[:, 0] > -100) & (a[:, 0] < img.shape[1] + 100) & (a[:, 1] > -100) & (a[:, 1] < img.shape[0] + 100)]
        if len(a) == 0:
            continue
        u0, v0 = np.maximum(a.min(0) - 40, 0).astype(int); u1, v1 = np.minimum(a.max(0) + 40, (img.shape[1], img.shape[0])).astype(int)
        crop = ov_img[v0:v1, u0:u1]; s = Hh / max(crop.shape[0], 1)
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        cv2.putText(crop, c["name"][:36], (5, 15), 0, 0.45, (0, 255, 0), 1)
        tiles.append(crop)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(k, d):
        if k in a:
            i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    if a[0] == "carve":
        carve(a[1], a[2])
    elif a[0] == "draw":
        Hh = int(opt("--h", 420)); cols = int(opt("--cols", 3))
        draw(a[1], a[2].split(","), Hh, cols)
    elif a[0] == "stats":
        for p in parts():
            V, F = p.mesh(); print(p.name, len(V), "vertices", len(F), "faces", V.min(0).round(2), V.max(0).round(2))
