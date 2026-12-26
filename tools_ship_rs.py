"""The whole ship in RealityScan, with the solved cameras and many matched points in the detailed areas (25 Dec 2026).

as asked, chambers = the
recesses: "so no forcing models into shape, I want that to happen by controllpoints". So nothing is cut, closed or modelled here:
the photos, the ship masks and the points go in, RealityScan makes the surface.

stage   the trusted photos of control-mesh-ba13 as a COLMAP model (cameras as solved, ship masks as mask layers) with as points
          - the solve's matched details (ship-ba/r3/sol3_points.npz) and the user's control points with their clicks,
          - the extra points of tools_ship_points.py (--extra <folder>/points.npz, may be given more than once),
          - measured corner points (--corners csv: name,x,y,z,photo,u,v ...; optional)
run     RealityScan headless: loadColmap, masks, region from the points, model (and texture with --texture), export
open    takes away the skins stretched across space that the points prove to be open (tools_ship_air.py) -> ship_rs_open.obj
take    the RealityScan OBJ (Y up) -> <out>/<tag>/ship_rs.obj in ship-frame metres (control-mesh-ba13), loose bits dropped

usage (PYTHONPATH=.):
  python tools_ship_rs.py stage --tag rs1 --extra work-rs-data2/ship-points/p1
  python tools_ship_rs.py run --tag rs1 [--texture] [--quality high]
  python tools_ship_rs.py take --tag rs1"""
import argparse, csv, json, os, shutil, subprocess, time
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

import tools_ship_points as SP
from tools_sil_eval import qvec2rot, read_obj

BA = SP.BA; OUT = Path("work-rs-data2/ship-rs"); INP = Path("work-rs-data2/shipsdf/run32_inputs")
RS_EXE = Path(os.environ.get("RS_EXE") or r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def rotmat2qvec(R):
    """COLMAP's rotmat2qvec: (w, x, y, z) of a rotation matrix"""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R).flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0], [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0], [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0], [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    w, V = np.linalg.eigh(K); q = V[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def solve_tracks(names, max_sd):
    """the solve's own details and the user's control points: X, err (px), op, oc (index into names), ouv"""
    ix = {n: i for i, n in enumerate(names)}; z = np.load("work-rs-data2/ship-ba/r3/sol3_points.npz"); nm = [str(n) for n in z["names"]]; m = np.array([ix.get(n, -1) for n in nm]); X, sd, er = z["X"], z["sd"], z["err"]; op, oc, uv = z["op"], m[z["oc"]], z["ouv"].astype(np.float64)
    ok = np.isfinite(X).all(1) & (sd.max(1) < max_sd); k = ok[op] & (oc >= 0); A = dict(X=X, err=er, op=op[k], oc=oc[k], ouv=uv[k])
    s = np.load("work-rs-data2/ship-ba/r3/sol3.npz", allow_pickle=True); nt = int(s["ntracks"]); m = np.array([ix.get(str(n), -1) for n in s["names"]]); oc, pt, uv = m[s["ph"]], s["pt"].astype(int), s["uv"].astype(np.float64); k = (s["kind"] == 1) & (oc >= 0) & (pt >= nt); X = s["X"][nt:]
    return A, dict(X=X, err=np.full(len(X), 1.0), op=pt[k] - nt, oc=oc[k], ouv=uv[k]), [str(c) for c in s["cp"]]


def extra_tracks(folder, names, skip=0):
    z = np.load(Path(folder) / "points.npz"); ix = {n: i for i, n in enumerate(names)}; m = np.array([ix.get(str(n), -1) for n in z["names"]]); oc = m[z["oc"]]; k = (oc >= 0) & ((z["op"] % skip != 0) if skip else True)
    return dict(X=z["X"], err=z["err"], op=z["op"][k], oc=oc[k], ouv=z["ouv"][k].astype(np.float64), col=z["col"])


def corner_tracks(path, names):
    """csv point,x,y,z,photo,u,v: one line per photo that shows the corner"""
    ix = {n: i for i, n in enumerate(names)}; P, op, oc, uv = {}, [], [], []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["photo"] not in ix: continue
        j = P.setdefault(r["point"], (len(P), [float(r[a]) for a in "xyz"]))[0]; op.append(j); oc.append(ix[r["photo"]]); uv.append((float(r["u"]), float(r["v"])))
    return dict(X=np.array([v[1] for v in P.values()]).reshape(-1, 3), err=np.full(len(P), 1.0), op=np.array(op, int), oc=np.array(oc, int), ouv=np.array(uv, float).reshape(-1, 2))


def clean(T, cams, px=6.0, cm=8.0):
    """keep the observations that really look at their point (in front, inside the photo, within px or cm of it) and points in 2 photos or more"""
    X, op, oc, uv = T["X"], T["op"], T["oc"], T["ouv"]; R = np.array([c["R"] for c in cams]); t = np.array([c["t"] for c in cams]); f = np.array([[c["fx"], c["fy"]] for c in cams]); cc = np.array([[c["cx"], c["cy"]] for c in cams]); wh = np.array([[c["w"], c["h"]] for c in cams])
    q = np.einsum("nij,nj->ni", R[oc], X[op]) + t[oc]; z = np.maximum(q[:, 2], 1e-6); p = f[oc] * q[:, :2] / z[:, None] + cc[oc]; e = np.linalg.norm(p - uv, axis=1); lim = np.maximum(px, cm / 100 * f[oc, 0] / z)
    k = (q[:, 2] > .3) & (uv >= 0).all(1) & (uv < wh[oc]).all(1) & (e < lim); key = op.astype(np.int64) * len(cams) + oc; o = np.lexsort((e, key)); first = np.r_[True, np.diff(key[o]) != 0]; u = np.zeros(len(op), bool); u[o[first]] = True; k &= u; n = np.bincount(op[k], minlength=len(X)); k &= (n >= 2)[op]; return {**T, "op": op[k], "oc": oc[k], "ouv": uv[k]}, float((~k).mean()) if len(k) else 0.


def write_colmap(out, cams, X, E, K, op, oc, uv, texture):
    """cameras.txt, images.txt, points3D.txt in <out>/input, the mask script and the export settings; returns points per photo and photos per point"""
    inp, names = out / "input", [c["name"] for c in cams]
    o_ = np.lexsort((op, oc)); op, oc, uv = op[o_], oc[o_], uv[o_]; st = np.searchsorted(oc, np.arange(len(cams) + 1)); pos = np.arange(len(op)) - st[oc]                    # position of each observation in its photo's list
    with open(inp / "cameras.txt", "w", encoding="utf-8") as fc, open(inp / "images.txt", "w", encoding="utf-8") as fi:
        fc.write(f"# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: {len(cams)}\n"); fi.write(f"# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: {len(cams)}, mean observations per image: {len(op) / len(cams):.2f}\n")
        for i, c in enumerate(cams, 1):
            q = rotmat2qvec(c["R"]); assert np.allclose(qvec2rot(q), c["R"], atol=1e-6); a, b = st[i - 1], st[i]
            fc.write(f"{i} PINHOLE {c['w']} {c['h']} {float(c['fx'])!r} {float(c['fy'])!r} {float(c['cx'])!r} {float(c['cy'])!r}\n"); fi.write(f"{i} {' '.join(repr(float(x)) for x in q)} {' '.join(repr(float(x)) for x in c['t'])} {i} {c['name']}\n"); fi.write(" ".join(f"{u:.3f} {v:.3f} {j + 1}" for (u, v), j in zip(uv[a:b].tolist(), op[a:b].tolist())) + "\n")
    p_ = np.argsort(op, kind="stable"); s2 = np.searchsorted(op[p_], np.arange(len(X) + 1)); im, ps = (oc[p_] + 1).tolist(), pos[p_].tolist(); tl = np.diff(s2)
    with open(inp / "points3D.txt", "w", encoding="utf-8") as fp:
        fp.write(f"# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n# Number of points: {len(X)}, mean track length: {tl.mean():.2f}\n")
        for j, ((x, y, z), e, (r, g, b)) in enumerate(zip(X.tolist(), E.tolist(), K.tolist())): fp.write(f"{j + 1} {x!r} {y!r} {z!r} {r} {g} {b} {e:.3f} " + " ".join(f"{im[q]} {ps[q]}" for q in range(s2[j], s2[j + 1])) + "\n")
    (out / "masks.rscmd").write_text("".join(f'-setImageLayer {i} "{(inp / (n + ".mask.png")).resolve()}" mask\n' for i, n in enumerate(names)), encoding="utf-8")
    x = ElementTree.parse("rs_export_absolute.xml")
    if not texture:                                                                                        # texture layers on an untextured model crash the export
        r = x.getroot(); [r.remove(c) for c in [c for c in r if c.tag.startswith("Layer")]]; r.set("exportModelByParts", "0"); r.set("exportMaterials", "0"); r.set("exportedLayerCount", "0")
    x.write(out / "export.xml", encoding="utf-8"); return np.diff(st), tl


def stage(o):
    out = OUT / o.tag; inp = out / "input"
    if inp.exists() and not o.restage: raise SystemExit(f"{inp} exists already; use a new --tag or --restage")
    inp.mkdir(parents=True, exist_ok=True); cams = SP.cameras(); names = [c["name"] for c in cams]; t0 = time.time()
    ov = json.load(open(INP / "cam_overrides_ba13.json", encoding="utf-8")); er = {}
    for l in open(INP / "mask_growth_ba13.tsv", encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2 and not l.startswith("#"): er[f[0]] = float(np.clip(-float(f[1]), 0, 6))
    for c in cams:                                                                                           # photos and ship masks (the masks are a few px bigger than the ship: shrunk back as measured)
        n = c["name"]; dst = inp / n; mf = inp / (n + ".mask.png")
        if not dst.exists():
            try: os.link(BA / "dense/images" / n, dst)
            except OSError: shutil.copyfile(BA / "dense/images" / n, dst)
        if mf.is_file() and not o.masks_again: continue
        mk = cv2.imread(str(BA / "fusion-masks-orig" / (n + ".png")), 0)
        if mk is None or mk.shape != (c["h"], c["w"]): raise SystemExit(f"mask of {n} missing or not {c['w']} x {c['h']}")
        e = max(er.get(n, 3.5) - 1.0, 0); mk = (mk >= 128).astype(np.uint8)
        if e > 0: mk = (cv2.distanceTransform(mk, cv2.DIST_L2, 5) > e).astype(np.uint8)
        for p in (ov.get(n) or {}).get("tex_exclude") or []: cv2.fillPoly(mk, [np.round(np.array(p, float)).astype(np.int32)], 0)          # near railings, people: not the ship behind them
        cv2.imwrite(str(mf), mk * 255)
    log(f"{len(cams)} photos and masks ({time.time() - t0:.0f} s)")
    A, B, cps = solve_tracks(names, o.max_sd); T = [("matched details of the solve", A), ("control points", B)] + [(f"extra points {e}", extra_tracks(e, names, o.skip_every)) for e in (o.extra or [])] + ([("corner points", corner_tracks(o.corners, names))] if o.corners else [])
    XX, EE, CC, OP, OC, UV, base = [], [], [], [], [], [], 0
    for lab, t in T:
        n0 = len(np.unique(t["op"])); t, lost = clean(t, cams); used = np.unique(t["op"]); new = np.full(len(t["X"]), -1); new[used] = np.arange(len(used)) + base; XX.append(t["X"][used]); EE.append(np.asarray(t["err"], float)[used]); CC.append(t["col"][used][:, ::-1] if "col" in t else np.full((len(used), 3), 128)); OP.append(new[t["op"]]); OC.append(t["oc"]); UV.append(t["ouv"]); base += len(used)
        log(f"{lab}: {len(used)} of {n0} points, {len(t['op'])} observations ({100 * lost:.1f}% left out)")
    X, E, K, op, oc, uv = np.concatenate(XX), np.concatenate(EE), np.concatenate(CC).astype(int), np.concatenate(OP), np.concatenate(OC), np.concatenate(UV)
    per, tl = write_colmap(out, cams, X, E, K, op, oc, uv, o.texture)
    ar = [f"{n} {int(((X >= b[:, 0]) & (X <= b[:, 1])).all(1).sum())}" for n, b in zip(SP.AREAS, SP.BOX)]
    (out / "stage.json").write_text(json.dumps(dict(photos=len(cams), points=len(X), observations=len(op), extra=o.extra, skip_every=o.skip_every, corners=o.corners, texture=o.texture, areas=ar), indent=1), encoding="utf-8")
    log(f"staged in {inp}: {len(X)} points, {len(op)} observations, photos per point median {int(np.median(tl))}, points per photo {per.min()}-{per.max()} (median {int(np.median(per))}); points per area: {', '.join(ar)}")


def rcbox(path, box, metric=False):
    """a reconstruction region file for a box in ship metres (x0, x1, y0, y1, z0, z1); RealityScan's axes are (x, z, -y).
    metric: for the projects of tools_ship_rs_metric.py, which keep an origin of their own: there a box without a coordinate system lands ~46 m away"""
    cs = ('"+proj=geocent +ellps=WGS84 +no_defs"', '""', '"Local:1 - Euclidean"', 1) if metric else ('"NONE"', '"NONE"', '"NONE"', 0)
    b = np.array(box, float).reshape(3, 2); c, d = b.mean(1), b[:, 1] - b[:, 0]
    Path(path).write_text(f"""<ReconstructionRegion globalCoordinateSystem={cs[0]} globalCoordinateSystemWkt={cs[1]} globalCoordinateSystemName={cs[2]}
   isGeoreferenced="{cs[3]}" isLatLon="0" yawPitchRoll="0 -0 -0" widthHeightDepth="{d[0]} {d[2]} {d[1]}">
  <Header magic="5395016" version="2"/>
  <CentreEuclid>
    <centre>{c[0]} {c[2]} {-c[1]}</centre>
  </CentreEuclid>
  <Residual R="1 0 0 0 1 0 0 0 1" t="0 0 0" s="1"/>
</ReconstructionRegion>
""", encoding="utf-8")


def part(o):
    """one part of the ship on its own: the photos with a mask of it, cameras corrected at the part (tools_part_align.py), the part's matched points"""
    import tools_part_masks as PM
    d = Path("work-rs-data2/objects") / o.object; ob = json.load(open(d / "object.json", encoding="utf-8")); A = json.load(open(d / f"{o.align}.json"))["cams"]; out = d / o.tag; inp = out / "input"
    if inp.exists() and not o.restage: raise SystemExit(f"{inp} exists already; use a new --tag or --restage")
    inp.mkdir(parents=True, exist_ok=True); drop = set(ob.get("drop", [])); cams, used = [], []; ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * o.dilate + 1,) * 2)
    for c in SP.cameras():
        n, mf = c["name"], d / o.masks / (c["name"] + ".png")
        if n not in A or n in drop or not mf.is_file(): continue
        m = (cv2.imread(str(mf), 0) >= 200).astype(np.uint8)
        if m.sum() < o.min_mask: continue
        a = A[n]; c["R"], C = np.array(a["R"]), np.array(a["C"]); c["t"] = -c["R"] @ C; c["fx"] *= a["zoom"]; c["fy"] *= a["zoom"]; cams.append(c)
        if o.dilate: m = cv2.dilate(m, ker)
        cv2.imwrite(str(inp / (n + ".mask.png")), m * 255)
        if not (inp / n).exists():
            try: os.link(BA / "dense/images" / n, inp / n)
            except OSError: shutil.copyfile(BA / "dense/images" / n, inp / n)
    names = [c["name"] for c in cams]; ix = {n: i for i, n in enumerate(names)}; z = np.load(d / f"{o.align}_points.npz"); X = z["X"]; m = np.array([ix.get(str(n), -1) for n in z["names"]]); oc = m[z["oc"]]; ok = PM.in_env(X, ob, .1); k = (oc >= 0) & ok[z["op"]]; T, lost = clean(dict(X=X, op=z["op"][k], oc=oc[k], ouv=z["ouv"][k].astype(float)), cams); u, op = np.unique(T["op"], return_inverse=True)
    per, tl = write_colmap(out, cams, X[u], np.ones(len(u)), z["rgb"][u].astype(int), op, T["oc"], T["ouv"], False); rcbox(out / "region.rcbox", ob["box"]); (out / "stage.json").write_text(json.dumps(dict(object=o.object, photos=len(cams), points=len(u), observations=len(op), texture=False, region="region.rcbox")), encoding="utf-8")
    log(f"{o.object}: {len(cams)} photos of {len(set(SP.scene_of(n) for n in names))} shots, {len(u)} points, {len(op)} observations ({100 * lost:.1f}% left out), photos per point median {int(np.median(tl))}, points per photo median {int(np.median(per))}")


def settings(what, path, out):
    """save ('export') or put back ('import') the user's own RealityScan settings: what -set changes stays in the program after a run"""
    r = subprocess.run([str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", f"-{what}GlobalSettings", str(path), "-quit"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
    if r or not Path(path).is_file(): raise SystemExit(f"could not {what} RealityScan's settings (code {r})")


def run(o):
    out = ((Path("work-rs-data2/objects") / o.object / o.tag) if o.object else (OUT / o.tag)).resolve(); src = (OUT / o.input).resolve() if o.input else out; exp = out / "export"; exp.mkdir(parents=True, exist_ok=True); model, proj = exp / "ship-rs.obj", out / "ship-rs.rsproj"
    if model.exists(): raise SystemExit(f"{model} exists already")
    q = {"preview": "-calculatePreviewModel", "normal": "-calculateNormalModel", "high": "-calculateHighModel"}[o.quality]; st_ = json.load(open(src / "stage.json", encoding="utf-8")); tex = st_.get("texture"); reg = ["-setReconstructionRegion", str(src / st_["region"])] if st_.get("region") else ["-setReconstructionRegionAuto"]
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-writeProgress", str(out / "progress.txt"), "10", "-set", "appQuitOnError=true"] + [a for s in (o.set or []) for a in ("-set", s)] + ["-loadColmap", str(src / "input/images.txt"), "-execRSCMD", str(src / "masks.rscmd"), "-selectMaximalComponent"] + reg + ["-save", str(proj), q, "-save", str(proj)] + (["-unwrap", "-calculateTexture", "-save", str(proj)] if tex else []) + ["-exportSelectedModel", str(model), str(src / "export.xml"), "-quit"]
    (out / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8"); t0 = time.time(); log(f"RealityScan {o.quality} model of {out}")
    keep = out / "user_settings.rsconfig"; settings("export", keep, out)
    try:
        with open(out / "rs_console.log", "w", encoding="utf-8") as f: p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally: settings("import", keep, out)
    log(f"exit code {p.returncode} after {(time.time() - t0) / 60:.1f} min; model {'written' if model.is_file() else 'MISSING'}")
    if p.returncode or not model.is_file(): raise SystemExit(f"see {out / 'rs_console.log'}")


def take(o):
    out = (Path("work-rs-data2/objects") / o.object / o.tag) if o.object else (OUT / o.tag); V, F = read_obj(str(out / "export/ship-rs.obj"), yup=True); V, F = np.asarray(V, np.float64), np.asarray(F, np.int64); log(f"RealityScan mesh: {len(V)} vertices, {len(F)} faces; x {V[:, 0].min():.1f}-{V[:, 0].max():.1f}, y {V[:, 1].min():.1f}-{V[:, 1].max():.1f}, z {V[:, 2].min():.1f}-{V[:, 2].max():.1f}")
    lab = np.arange(len(V))                                                                                  # connected pieces, on the processor
    while True:
        m = lab[F].min(1); new = lab.copy(); np.minimum.at(new, F.reshape(-1), np.repeat(m, 3)); new = new[new]
        if (new == lab).all(): break
        lab = new
    fl = lab[F[:, 0]]; u, inv, n = np.unique(fl, return_inverse=True, return_counts=True); keep = n[inv] >= o.min_faces; F2 = F[keep]; used = np.zeros(len(V), bool); used[F2.reshape(-1)] = True; new = np.cumsum(used) - 1; V2, F2 = V[used], new[F2]; log(f"{len(u)} pieces; kept {int((n >= o.min_faces).sum())} of {o.min_faces} faces or more (largest {int(n.max())}), dropped {int((~keep).sum())} faces")
    np.savez(out / "ship_rs.npz", V=V2.astype(np.float32), F=F2.astype(np.int32))
    with open(out / "ship_rs.obj", "w", encoding="utf-8") as f: f.write("".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in V2.tolist())); f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F2.tolist()))
    log(f"wrote {out / 'ship_rs.obj'}: {len(V2)} vertices, {len(F2)} faces")
    e = np.stack([np.linalg.norm(V2[F2[:, (k + 1) % 3]] - V2[F2[:, k]], axis=1) for k in range(3)], 1).max(1); med = float(np.median(e)); k = e < max(o.small, 1.5 * med); c = V2[F2[k]].mean(1); vx = max(.03, med / 2); cr = np.cross(V2[F2[k, 1]] - V2[F2[k, 0]], V2[F2[k, 2]] - V2[F2[k, 0]]); cr /= np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12); _, i = np.unique(np.floor(c / vx).astype(np.int64), axis=0, return_index=True); c, cr = c[i], cr[i]     # where the program really measured: small triangles; the big ones are its bridges across gaps
    np.savez(out / "surface_points.npz", X=c, n=cr.astype(np.float32), sd=np.full((len(c), 3), .03), inliers=np.full(len(c), 5), views=np.full(len(c), 5)); a = .5 * np.linalg.norm(np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]]), axis=1); log(f"triangle edges median {100 * med:.1f} cm; {100 * a[k].sum() / a.sum():.0f}% of {a.sum():.0f} m2 is measured surface (small triangles) -> surface_points.npz, {len(c)} points")


def nolid(o):
    """<mesh>_nolid.obj/.npz: without the lid RealityScan puts at the bottom of its box and the long triangles that hang from the hull to it (no ship surface);
    with --object: <mesh>_measured.obj, only the small, really measured triangles of a part"""
    out = (Path("work-rs-data2/objects") / o.object / o.tag) if o.object else (OUT / o.tag); z = np.load(out / f"{o.mesh}.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
    e = np.stack([np.linalg.norm(V[F[:, (k + 1) % 3]] - V[F[:, k]], axis=1) for k in range(3)], 1).max(1); c = V[F].mean(1)[:, 2]; lo = V[:, 2].min(); keep = (e < 4 * np.median(e)) if o.object else ~((c < lo + .05) | ((e > .35) & (V[F][:, :, 2].min(1) < lo + .5)))
    F2 = F[keep]; lab = np.arange(len(V))
    while True:
        m = lab[F2].min(1); new = lab.copy(); np.minimum.at(new, F2.reshape(-1), np.repeat(m, 3)); new = new[new]
        if (new == lab).all(): break
        lab = new
    _, inv, n = np.unique(lab[F2[:, 0]], return_inverse=True, return_counts=True); F2 = F2[n[inv] >= o.min_faces]; used = np.zeros(len(V), bool); used[F2.reshape(-1)] = True; new = np.cumsum(used) - 1; V2, F2 = V[used], new[F2]; name = o.mesh + ("_measured" if o.object else "_nolid")
    np.savez(out / f"{name}.npz", V=V2.astype(np.float32), F=F2.astype(np.int32))
    with open(out / f"{name}.obj", "w", encoding="utf-8") as f: f.write("".join(f"v {a:.4f} {b:.4f} {d:.4f}\n" for a, b, d in V2.tolist())); f.write("".join(f"f {a + 1} {b + 1} {d + 1}\n" for a, b, d in F2.tolist()))
    log(f"{name}: {len(F2)} of {len(F)} faces left, {len(V2)} vertices")


def split_long(V, F, most):
    """triangles with an edge longer than `most` are halved at that edge until none is left; also returns the face each one came from"""
    V, F, src = V.copy(), F.copy(), np.arange(len(F))
    for _ in range(40):
        e = np.stack([np.linalg.norm(V[F[:, (k + 1) % 3]] - V[F[:, k]], axis=1) for k in range(3)], 1); k = e.argmax(1); big = np.flatnonzero(e.max(1) > most)
        if not len(big): break
        a, b, c = F[big, k[big]], F[big, (k[big] + 1) % 3], F[big, (k[big] + 2) % 3]; key = np.sort(np.c_[a, b], 1); u, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1); m = len(V) + inv; V = np.concatenate([V, (V[u[:, 0]] + V[u[:, 1]]) / 2]); F[big] = np.c_[a, m, c]; F = np.concatenate([F, np.c_[m, b, c]]); src = np.concatenate([src, src[big]])
    return V, F, src


def clean_skins(o):
    """takes away the skin that the program stretched where the points prove open space (their lines of sight pass through it); nothing is added or moved"""
    out = OUT / o.tag; z = np.load(out / "ship_rs.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64); a = np.load(o.air); op, org, st = a["open"], a["org"].astype(float), float(a["step"]); sh = np.array(op.shape); area = lambda V, F: .5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    A0 = area(V, F).sum(); V2, F2, src = split_long(V, F, .15); c = V2[F2].mean(1); i = np.rint((c - org) / st).astype(int); ok = ((i >= 0) & (i < sh)).all(1); i = np.where(ok[:, None], i, 0); hit = ok & op[i[:, 0], i[:, 1], i[:, 2]]; n = np.bincount(src, minlength=len(F)); h = np.bincount(src, hit, minlength=len(F)); whole = h == 0                                                          # untouched triangles stay as they are
    part = ~whole[src] & ~hit; F3 = np.concatenate([F[whole], F2[part]]); log(f"{hit.sum()} small triangles ({area(V2, F2)[hit].sum():.1f} of {A0:.0f} m2) lie in proven open space and go")
    lab = np.arange(len(V2))
    while True:
        m = lab[F3].min(1); new = lab.copy(); np.minimum.at(new, F3.reshape(-1), np.repeat(m, 3)); new = new[new]
        if (new == lab).all(): break
        lab = new
    u, inv, n = np.unique(lab[F3[:, 0]], return_inverse=True, return_counts=True); ar = np.bincount(inv, area(V2, F3)); F3 = F3[ar[inv] > .3]; used = np.zeros(len(V2), bool); used[F3.reshape(-1)] = True; new = np.cumsum(used) - 1; V3, F3 = V2[used], new[F3]; np.savez(out / "ship_rs_open.npz", V=V3.astype(np.float32), F=F3.astype(np.int32))
    with open(out / "ship_rs_open.obj", "w", encoding="utf-8") as f: f.write("".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in V3.tolist())); f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F3.tolist()))
    log(f"wrote {out / 'ship_rs_open.obj'}: {len(F3)} faces, {area(V3, F3).sum():.0f} m2 (scraps under 0.3 m2 left out)")


def dense(o):
    """RealityScan's measured surface (small triangles) inside the detailed areas as extra surface points for our own run: only where it agrees with the matched
    points around it and does not lie in space that the points prove open -> <run33_inputs>/<out>: the --base file plus these points"""
    z = np.load(OUT / o.tag / "surface_points.npz"); X, N = z["X"].astype(np.float64), z["n"].astype(np.float64); import tools_ship_points as SP_
    boxes = [np.array(b, float).reshape(3, 2) for b in (json.load(open(o.boxes, encoding="utf-8")).values() if o.boxes else list(SP_.RECESS.values()) + list(json.load(open("work-rs-data2/ship-points/areas_objects.json", encoding="utf-8")).values()))]
    k = np.zeros(len(X), bool)
    for b in boxes: k |= ((X >= b[:, 0]) & (X <= b[:, 1])).all(1)
    X, N = X[k], N[k]; _, i = np.unique(np.floor(X / o.cell).astype(np.int64), axis=0, return_index=True); X, N = X[i], N[i]; n0 = len(X)
    a = np.load(o.air); g = np.floor((X - a["org"]) / float(a["step"]) + .5).astype(int); ok = ((g >= 0) & (g < a["open"].shape)).all(1); op = a["open"]; lone = np.zeros(len(X), bool); q = g[ok]; lone[ok] = op[q[:, 0], q[:, 1], q[:, 2]]
    Y = []                                                                                                      # the matched points, without every 10th of p3 (they test the finished models)
    for f, skip in [("p3", 10)] + [(f_, 0) for f_ in o.near.split(",")]:
        P = np.load(f"work-rs-data2/ship-points/{f}/points.npz"); k = (P["sd"].max(1) < .07) & (P["n_sc"] >= 2)
        if skip: k &= np.arange(len(k)) % skip != 0
        Y.append(P["X"][k].astype(np.float64))
    Y = np.concatenate(Y)
    r = .3; key = lambda c: (c[:, 0] + 4000) * 10 ** 10 + (c[:, 1] + 4000) * 10 ** 5 + c[:, 2] + 4000; kk = key(np.floor(Y / r).astype(np.int64)); o_ = np.argsort(kk, kind="stable"); ks = kk[o_]; c = np.floor(X / r).astype(np.int64); I, E = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = key(c + (dx, dy, dz)); s0, s1 = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = s1 - s0; ii = np.repeat(np.arange(len(X)), m); jj = o_[np.repeat(s0 - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; d = Y[jj] - X[ii]; w = np.einsum("ij,ij->i", d, d) < r * r; I.append(ii[w]); E.append(np.abs(np.einsum("ij,ij->i", d[w], N[ii[w]])))
    I, E = np.concatenate(I), np.concatenate(E); n = np.bincount(I, minlength=len(X)); near = np.bincount(I, E < .08, len(X)); share = near / np.maximum(n, 1); good = (n >= 4) & (share >= .5) & ~lone; eff = np.where(good, .05, .3)
    B = np.load(o.base); D = {f: B[f] for f in B.files}; D["X"], D["eff"] = np.concatenate([D["X"], X[good].astype(np.float32)]), np.concatenate([D["eff"], eff[good].astype(np.float32)]); D["n"], D["k"] = np.concatenate([D["n"], N[good].astype(np.float32)]), np.concatenate([D["k"], n[good].astype(D["k"].dtype)])
    np.savez_compressed(o.out, **D); log(f"RealityScan's surface in the detailed areas: {n0} points {100 * o.cell:.0f} cm apart; {int(lone.sum())} in space proven open, {int(((n < 4) & ~lone).sum())} without matched points around them, {int(((n >= 4) & (share < .5) & ~lone).sum())} that disagree with them: left out; {int(good.sum())} kept -> {o.out}: {len(D['X'])} surface points")


def dress(o):
    """what the texture step needs next to a mesh: <name>_straight.obj (the camera solution's bend taken out, as for the runs in Rhino) and <name>_colors.npy
    (the run's network colour, only used where no photo sees the surface)"""
    import torch, tools_shipsdf as T
    out = OUT / o.tag; z = np.load(out / f"{o.mesh}.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64); (torch.cuda.set_per_process_memory_fraction(o.gpu_frac) if torch.cuda.is_available() else setattr(T, "DEV", "cpu")); ck = torch.load(Path(o.run) / "model.pt", map_location=T.DEV, weights_only=False)
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(T.DEV); ck["model"].setdefault("bend", torch.zeros(3, device=T.DEV)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=T.DEV)); m.load_state_dict(ck["model"]); m.eval()
    rgb = T.vertex_colors(m, V); S = V.copy()
    with torch.no_grad(): off = T.bend_y(m, torch.tensor(V[:, 0], dtype=torch.float32, device=T.DEV)).cpu().numpy()
    S[:, 1] -= off; T.write_obj(out / f"{o.mesh}_straight.obj", S, F); np.save(out / f"{o.mesh}_colors.npy", rgb); np.save(out / f"{o.mesh}_straight_colors.npy", rgb); log(f"{o.mesh}: {len(V)} vertices, {len(F)} faces; bend taken out ({100 * off.min():.1f} to {100 * off.max():.1f} cm), colours of {o.run}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mesh", default="ship_rs", help="dress: ship_rs or ship_rs_open"); ap.add_argument("--run", default="work-rs-data2/shipsdf/run32"); ap.add_argument("--gpu-frac", type=float, default=.4); ap.add_argument("step", choices=("stage", "part", "run", "take", "open", "dress", "dense", "nolid")); ap.add_argument("--cell", type=float, default=.06); ap.add_argument("--boxes", help="dense: json with other areas"); ap.add_argument("--near", default="p4x", help="dense: point sets next to p3"); ap.add_argument("--base", default="work-rs-data2/shipsdf/run33_inputs/ties_run33.npz"); ap.add_argument("--out", default="work-rs-data2/shipsdf/run33_inputs/ties_run33_rs.npz"); ap.add_argument("--object", help="part / run / take: a folder of work-rs-data2/objects"); ap.add_argument("--align", default="align_p"); ap.add_argument("--masks", default="masks_auto"); ap.add_argument("--dilate", type=int, default=2); ap.add_argument("--small", type=float, default=.08, help="take: triangles with edges under this (m) count as measured"); ap.add_argument("--min-mask", type=int, default=400); ap.add_argument("--tag", required=True); ap.add_argument("--input", help="run: use the staged input of this other tag (variants of one run, e.g. --tag rs1/smooth --input rs1)"); ap.add_argument("--extra", action="append", help="folder of tools_ship_points.py with points.npz"); ap.add_argument("--corners"); ap.add_argument("--air", default="work-rs-data2/shipsdf/run33_inputs/prior_run33.npz", help="open: grid of tools_ship_air.py"); ap.add_argument("--skip-every", type=int, default=0, help="leave out every n-th extra point, to test the finished model with"); ap.add_argument("--max-sd", type=float, default=.35, help="m: uncertainty limit of the solve's own details"); ap.add_argument("--texture", action="store_true", help="stage: also make a texture"); ap.add_argument("--restage", action="store_true"); ap.add_argument("--masks-again", action="store_true"); ap.add_argument("--quality", choices=("preview", "normal", "high"), default="high"); ap.add_argument("--set", action="append", help="RealityScan setting key=value"); ap.add_argument("--min-faces", type=int, default=2000)
    o = ap.parse_args(); dict(stage=stage, part=part, run=run, take=take, open=clean_skins, dress=dress, dense=dense, nolid=nolid)[o.step](o)


if __name__ == "__main__": main()
