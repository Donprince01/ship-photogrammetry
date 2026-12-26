"""The matched points as "laser scans" for RealityScan: one small scan per photo (25 Dec 2026).

RealityScan uses the points of a camera set only to choose neighbour photos, and depth pictures replace its own photo matching (both tested, see
run32_inputs/NOTES.md). A laser scan is different: it is used NEXT to the photos, every scan point adds a line of sight from its scanner to the surface.
So every chosen photo gets a scan standing at its own camera, holding only the points this photo really sees; each point is a small disc facing the camera.
Nothing is modelled: a place without points stays empty in the scan.

  python tools_ship_rs_scan.py make --out s1 [--project m1] [--photos 60] [--disc 4] [--cell 2] [--box x0 x1 y0 y1 z0 z1]     -> ship-rs/<out>/scans/*.ptx, scans.json
  python tools_ship_rs_scan.py join --out s1 --project m1 [--cores F000]      -> ship-rs/<out>/<out>.rsproj: photos and scans in one camera set (on the processor)
  python tools_ship_rs_depth.py run --tag <tag> --project <out> --plain [--box ...] [--set k=v]     -> the model (graphics card)
Every 10th point of p3 (the test points) and its likes stay out."""
import argparse, ctypes, json, os, subprocess, time
from pathlib import Path

import numpy as np

import tools_ship_points as SP

OUT = Path("work-rs-data2/ship-rs"); PTS = Path("work-rs-data2/ship-points"); Q = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)            # ship -> RealityScan's scene


def points(sets, sd_max):
    """points of the sets (p3 without its test points), and which photo sees which: X (n, 3), colour (n, 3), sd (n,), {photo: point numbers}"""
    X, C, S, see, off = [], [], [], {}, 0
    for s in sets:
        z = np.load(PTS / s / "points.npz", allow_pickle=True); x, sd, col, op, oc, names = (z[k] for k in ("X", "sd", "col", "op", "oc", "names")); sd = np.linalg.norm(sd, axis=1) if sd.ndim == 2 else sd; ok = sd < sd_max
        if s == "p3": ok[::10] = False
        new = np.where(ok, np.cumsum(ok) - 1 + off, -1); k = new[op] >= 0; p, c = new[op[k]], oc[k]; o = np.argsort(c, kind="stable"); p, c = p[o], c[o]; cut = np.searchsorted(c, np.arange(len(names) + 1))
        for i, n in enumerate(names):
            if cut[i + 1] > cut[i]: see.setdefault(str(n), []).append(p[cut[i]:cut[i + 1]])
        X.append(x[ok]); C.append(col[ok]); S.append(sd[ok]); off += int(ok.sum()); print(f"{s}: {int(ok.sum())} of {len(x)} points used")
    return np.concatenate(X), np.concatenate(C), np.concatenate(S), {n: np.unique(np.concatenate(v)) for n, v in see.items()}


def wrong(mesh, X, sd, least):
    """only the points where a finished model is clearly wrong: farther from its surface than `least` and than twice the point's own uncertainty.
    A matched point is good to some 7 cm, but a laser scan counts as exact: where the photos already give a good surface the points only make it lumpy."""
    import sys; sys.path.insert(0, "analysis"); from ship_points_check import nearest, samples; from tools_sil_eval import read_obj
    d = nearest(samples(*read_obj(mesh)), X.astype(np.float32)); k = (d > least) & (d > 2 * sd); print(f"{int(k.sum())} of {len(X)} points lie more than {100 * least:.0f} cm (and twice their own uncertainty) from {mesh}"); return k


def choose(see, cams, n, X, most=3):
    """photos that together show every point about `most` times, from as different places as possible"""
    left = np.full(len(X), most, np.int32); C = {c["name"]: -np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in cams}; names = [m for m in see if m in C]; took = []
    while len(took) < n and names:
        g = np.array([(left[see[m]] > 0).sum() * min(1.0, .3 + min([np.linalg.norm(C[m] - C[t]) for t in took], default=99) / 10) for m in names]); i = int(g.argmax())
        if g[i] < 40: break
        m = names.pop(i); left[see[m]] -= 1; took.append(m)
    return took, left


def scan(X, col, C, cell, disc, limit=4e6):
    """structured scan from C (ship axes): azimuth x height angle; every point a disc of `disc` m; returns range (rows, cols) with 0 = nothing, colour, angles"""
    d = X - C; r = np.linalg.norm(d, axis=1); az0 = np.arctan2(d[:, 1].mean(), d[:, 0].mean()); az = (np.arctan2(d[:, 1], d[:, 0]) - az0 + np.pi) % (2 * np.pi) - np.pi; el = np.arcsin(d[:, 2] / r); da = cell / np.median(r); pad = 4 * disc / r.min()
    a0, a1, e0, e1 = az.min() - pad, az.max() + pad, el.min() - pad, el.max() + pad; W, H = int((a1 - a0) / da) + 1, int((e1 - e0) / da) + 1
    if W * H > limit: f = (W * H / limit) ** .5; da *= f; W, H = int((a1 - a0) / da) + 1, int((e1 - e0) / da) + 1
    D = np.full(W * H, np.inf, np.float32); I = np.full(W * H, -1, np.int64); o = np.argsort(-r); m = int(np.ceil((disc / r / da / np.cos(el)).max())); u, v = (az - a0) / da, (el - e0) / da
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            uu, vv = np.round(u + i), np.round(v + j); k = ((uu - u) * np.cos(el)) ** 2 + (vv - v) ** 2 <= (np.maximum(disc / r / da, .71)) ** 2; q = o[k[o]]; c = (vv[q] * W + uu[q]).astype(np.int64)
            near = r[q] < D[c]; c, q = c[near], q[near]; D[c] = r[q]; I[c] = q                                       # far ones first, so the nearest point of a cell wins
    D[I < 0] = 0; return D.reshape(H, W), np.where(I[:, None] >= 0, col[I], 0).reshape(H, W, 3).astype(np.uint8), az0 + a0 + da * np.arange(W), e0 + da * np.arange(H), da


def write_ptx(path, C, D, rgb, az, el):
    """one PTX scan: scanner at C (ship axes), its axes parallel to the ship's; columns = azimuth, rows from bottom to top"""
    H, W = D.shape; c = Q @ C; ax = Q.T                                                                              # rows of ax: the scanner's x, y, z axes in RealityScan's scene
    head = f"{W}\n{H}\n" + " ".join(f"{v:.6f}" for v in c) + "\n" + "".join(" ".join(f"{v:.6f}" for v in a) + "\n" for a in ax) + "".join(" ".join(f"{v:.6f}" for v in a) + " 0\n" for a in ax) + " ".join(f"{v:.6f}" for v in c) + " 1\n"
    A, E = np.meshgrid(az, el, indexing="ij"); d = D.T; x, y, z = d * np.cos(E) * np.cos(A), d * np.cos(E) * np.sin(A), d * np.sin(E); g = rgb.transpose(1, 0, 2).reshape(-1, 3); L = np.full(W * H, "0 0 0 0.5 0 0 0", dtype=object); k = np.nonzero(d.reshape(-1) > 0)[0]
    x, y, z = x.reshape(-1)[k], y.reshape(-1)[k], z.reshape(-1)[k]; L[k] = [f"{a:.4f} {b:.4f} {e:.4f} 0.8 {p} {q} {r}" for a, b, e, (p, q, r) in zip(x.tolist(), y.tolist(), z.tolist(), g[k].tolist())]
    with open(path, "w", encoding="ascii", newline="\n") as f: f.write(head); f.write("\n".join(L.tolist())); f.write("\n")
    return len(k)


def make(o):
    X, col, sd, see = points(o.sets.split(","), o.sd / 100)
    if o.wrong: use = wrong(o.wrong, X, sd, o.least / 100); see = {n: v[use[v]] for n, v in see.items()}
    out = OUT / o.out / "scans"; out.mkdir(parents=True, exist_ok=True); cams = SP.cameras()
    if o.project: P = set(json.loads((OUT / o.project / "photos.json").read_text(encoding="utf-8"))); cams = [c for c in cams if c["name"] in P]
    if o.box: b = np.array(o.box, float).reshape(3, 2); k = np.all((X > b[:, 0]) & (X < b[:, 1]), 1); see = {n: v[k[v]] for n, v in see.items()}; print(f"{int(k.sum())} points in the box")
    C = {c["name"]: -np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in cams}; L = []; see = {n: v for n, v in see.items() if n in C and len(v) and np.median(np.linalg.norm(X[v] - C[n], axis=1)) < o.far}          # a scan becomes a picture of 4096 pixels per 90 degrees: 1.5 cm a pixel per 40 m
    took, left = choose(see, cams, o.photos, X)
    for i, n in enumerate(took):
        v = see[n]; r = np.linalg.norm(X[v] - C[n], axis=1); v = v[(r > .3 * np.median(r)) & (r < 3 * np.median(r))]; D, rgb, az, el, da = scan(X[v], col[v], C[n], o.cell / 100, o.disc / 100); f = out / f"scan_{i:03d}.ptx"; m = write_ptx(f, C[n], D, rgb, az, el)
        L.append(dict(file=f.name, photo=n, points=int(len(v)), cells=m, shape=list(D.shape), step_deg=round(float(np.degrees(da)), 5), distance=round(float(np.median(r)), 1), centre=[round(float(c), 4) for c in C[n]]))
        if i < 5 or i % 20 == 0: print(f"{f.name}: {len(v)} points, {D.shape[1]} x {D.shape[0]} cells, {m} filled, distance {np.median(r):.0f} m, {f.stat().st_size / 1e6:.0f} MB", flush=True)
    used = np.unique(np.concatenate([see[n] for n in took])); (OUT / o.out / "scans.json").write_text(json.dumps(L, indent=1), encoding="utf-8"); print(f"{len(took)} scans with {len(used)} different points in {out}")


IMPORT = """<Configuration id="{00000000-0000-0000-0000-000000000000}">
  <entry key="lasPointcloudType" value="1"/>
  <entry key="lasForcePointcloudType" value="1"/>
  <entry key="lasRegistration" value="1"/>
  <entry key="lasGeoreferenced" value="true"/>
</Configuration>
"""                                             # found by trying: type 1 = scans with their own positions (0 = aerial, takes the photos as scanners); registration 0 = unregistered


def rot(q): w, x, y, z = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def join(o):
    """photos of <project> (tools_ship_rs_metric.py) and the scans of <out> in one camera set, <out>/<out>.rsproj; then every place is compared with ours"""
    import tools_ship_rs as RS
    out = (OUT / o.out).resolve(); (out / "import.xml").write_text(IMPORT, encoding="utf-8"); L = json.loads((out / "scans.json").read_text(encoding="utf-8")); [f.unlink() for f in (out / "scans").glob("*.lsp")]; keep = out / "user_settings.rsconfig"
    cmd = [str(RS.RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true", "-load", str((OUT / o.project / (o.project + ".rsproj")).resolve()), "-importLaserScanFolder", str(out / "scans"), str(out / "import.xml"), "-set", "sfmMergeGeoreferencedComponents=true", "-align", "-selectMaximalComponent",
           "-save", str(out / (o.out + ".rsproj")), "-exportRegistration", str(out / "cameras.txt"), str((OUT / "depth_test/metric/colmap_export.xml").resolve()), "-quit"]
    RS.settings("export", keep, out); t0 = time.time()
    try:
        with open(out / "join.log", "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | 0x4000); k = ctypes.WinDLL("kernel32"); k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; k.SetProcessAffinityMask(int(p._handle), int(o.cores, 16)); r = p.wait()
    finally: RS.settings("import", keep, out)
    print(f"RealityScan exit {r} after {time.time() - t0:.0f} s"); cams = {c["name"]: -np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in SP.cameras()}; at = {Path(s["file"]).stem: s["photo"] for s in L}; P, S = [], []
    for l in (out / "sparse/0/images.txt").read_text(encoding="utf-8").splitlines():
        a = l.split()
        if len(a) >= 10 and a[-1].endswith((".jpg", ".lsp")):
            c = -rot([float(x) for x in a[1:5]]).T @ np.array([float(x) for x in a[5:8]])
            if a[-1].endswith(".jpg"): P.append(c - cams[a[-1]])
            else: S.append((at[a[-1].rsplit("_", 1)[0]], c))
    s = np.mean(P, 0); e = np.array([c - cams[n] - s for n, c in S]); print(f"{len(P)} photos and {len(S)} scan pictures of {len({n for n, _ in S})} scans ({len(L)} made) in one set; common shift {s.round(3).tolist()}; photos moved at most {1000 * np.abs(np.array(P) - s).max():.3f} mm, scans {1000 * np.abs(e).max():.3f} mm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("make", "join")); p.add_argument("--out", required=True); p.add_argument("--project", default=""); p.add_argument("--sets", default="p3,p4x,p6x"); p.add_argument("--sd", type=float, default=10, help="only points known better than this (cm)")
    p.add_argument("--wrong", default="", help="only points where this mesh (ship frame) is wrong"); p.add_argument("--least", type=float, default=12, help="with --wrong: at least this far from it (cm)"); p.add_argument("--photos", type=int, default=60); p.add_argument("--disc", type=float, default=4, help="radius of the disc drawn for a point (cm)"); p.add_argument("--cell", type=float, default=2, help="cell of the scan at the surface (cm)"); p.add_argument("--far", type=float, default=200, help="photos farther away than this (m) get no scan"); p.add_argument("--box", type=float, nargs=6)
    p.add_argument("--cores", default="F000", help="processor cores RealityScan may use, as a bit mask"); o = p.parse_args(); {"make": make, "join": join}[o.step](o)
