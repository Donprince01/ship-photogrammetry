"""RealityScan on the photos of an object run (2026-12-21).

stage: the photos the object run trained on (<from>/iou.csv, trained = 1) are written as a COLMAP model:
  - camera model: the run's (BA12 PINHOLE on the rectified photos, run31's camera overrides, and its learned small
    per-photo rotations folded into each pose);
  - masks: the object's SAM masks (dilated a little) as RealityScan mask layers;
  - tie points: area samples of the earlier object mesh, kept in every photo where they land inside the mask.
    RealityScan takes its reconstruction region and depth ranges from them.
  RealityScan meshes with the cameras as they are: there is no alignment step.
run:   RealityScan headless (loadColmap, masks, reconstruction region from the tie points, model, export).
take:  the RealityScan OBJ (Y up) -> <tag>/object_mesh.obj in BA metres, cut to the object box, loose bits dropped,
       plus grey colours; tools_object_paste.py add <name>:<tag> pastes it like an object run.

usage (PYTHONPATH=.):
  python tools_object_rs.py stage dreggen --tag rs1 --from v2
  python tools_object_rs.py run dreggen --tag rs1 [--quality high]
  python tools_object_rs.py take dreggen --tag rs1
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import torch

import tools_object_masks as M
import tools_shipsdf as T
from tools_sil_eval import qvec2rot, read_obj

RS_EXE = Path(os.environ.get("RS_EXE") or r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")
RUN = Path(os.environ.get("TURVA_RUN", "work-rs-data2/shipsdf/run31"))


def rotmat2qvec(R):
    """COLMAP's rotmat2qvec: (w, x, y, z) of a rotation matrix"""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0], [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0], [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def sample_surface(V, F, n, seed=0):
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    f = rng.choice(len(F), n, p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return (1 - r1)[:, None] * V[F[f, 0]] + (r1 * (1 - r2))[:, None] * V[F[f, 1]] + (r1 * r2)[:, None] * V[F[f, 2]]


def stage(o):
    d, ob = M.load_object(o.name)
    out = d / o.tag
    inp = out / "input"
    if inp.exists() and not o.restage:
        raise SystemExit(f"{inp} exists already; use a new --tag or --restage")
    inp.mkdir(parents=True, exist_ok=True)
    cams = {c["name"]: c for c in M.cameras(RUN, align=o.align)[0]}
    if o.tracks:                                    # every corrected photo with a mask
        drop = {l.split("#")[0].strip() for l in open(d / o.drop, encoding="utf-8")} if o.drop else set()
        use = [n for n in sorted(cams) if n not in drop and (d / o.masks / (n + ".png")).is_file()]
    else:
        use = [r["photo"] for r in csv.DictReader(open(d / o.src / "iou.csv", encoding="utf-8")) if r["trained"] == "1"]
    if o.align:                                     # only photos whose camera is corrected at the object
        use = [n for n in use if n in cams]
    miss = [n for n in use if n not in cams]
    if miss:
        raise SystemExit(f"{len(miss)} photos of {o.src} have no run31 camera, e.g. {miss[:3]}")
    if o.tracks:                                    # the real matched details of tools_object_tracks.py
        zm, tz = np.load(d / "tracks_matches.npz"), np.load(d / o.tracks); P = tz["X"].astype(np.float64); mesh = Path(o.tracks)
        f_ph = np.array([str(n) for n in zm["names"]])[np.searchsorted(zm["start"], tz["feature"], side="right") - 1]
    else:
        mesh = d / o.src / "object_mesh_pasted.obj"
        if not mesh.is_file():
            mesh = d / o.src / "object_mesh.obj"
        V, F = read_obj(str(mesh))
        P = sample_surface(np.asarray(V, np.float64), np.asarray(F, np.int64), o.ties)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * o.dilate + 1, 2 * o.dilate + 1)) if o.dilate else None
    poses, obs = [], []
    for i, n in enumerate(use):
        c = cams[n]
        Rc = c["R"] @ cv2.Rodrigues(-np.asarray(c["rot"], np.float64))[0]    # the run's small rotation folded in
        C = np.asarray(c["C"], np.float64)
        q = rotmat2qvec(Rc)
        assert np.allclose(qvec2rot(q), Rc, atol=1e-9)
        X = P - C
        Q = X @ Rc.T
        z = Q[:, 2]
        u = c["fx"] * Q[:, 0] / np.maximum(z, 1e-9) + c["cx"]
        v = c["fy"] * Q[:, 1] / np.maximum(z, 1e-9) + c["cy"]
        if i < 5:                                   # same projection as the object run's camera model
            f = np.flatnonzero(z > 0.1)[:200]
            uu, vv, _, _ = M.project(torch.as_tensor(P[f], dtype=torch.float32), c)
            err = max(np.abs(uu.numpy() - u[f]).max(), np.abs(vv.numpy() - v[f]).max())
            assert err < 0.05 * max(1.0, c["fx"] / 1000), f"{n}: pose folding differs by {err:.3f} px"
        src = M.BA / "dense/images" / n
        dst = inp / n
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        mk = cv2.imread(str(d / o.masks / (n + ".png")), cv2.IMREAD_GRAYSCALE)
        if mk is None or mk.shape != (c["h"], c["w"]):
            raise SystemExit(f"mask of {n} missing or not {c['w']} x {c['h']}")
        mk = np.where(mk >= 128, 255, 0).astype(np.uint8)
        if kern is not None:
            mk = cv2.dilate(mk, kern)
        cv2.imwrite(str(inp / (n + ".mask.png")), mk)
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ok = (z > 0.1) & (iu >= 0) & (iv >= 0) & (iu < c["w"]) & (iv < c["h"])
        k = np.flatnonzero(ok)
        k = k[mk[iv[k], iu[k]] > 0]
        poses.append((q, -Rc @ C, c))
        obs.append((k, u[k], v[k]))
    # tracks like feature matches: a tie point links only photos within --track-angle viewing direction and --track-scale
    # pixels per metre of each other (RealityScan picks its depth-map neighbours from shared tie points); one sample can
    # give several tracks
    rng = np.random.default_rng(1)
    im = np.concatenate([np.full(len(k), i) for i, (k, _, _) in enumerate(obs)])
    pt = np.concatenate([k for k, _, _ in obs])
    uu = np.concatenate([u for _, u, _ in obs]); vv = np.concatenate([v for _, _, v in obs])
    order = np.argsort(pt, kind="stable")
    im, pt, uu, vv = im[order], pt[order], uu[order], vv[order]
    starts = np.searchsorted(pt, np.arange(len(P) + 1))
    Cs = np.array([np.asarray(t_[2]["C"], np.float64) for t_ in poses]); fxs = np.array([t_[2]["fx"] for t_ in poses])
    cmin = math.cos(math.radians(o.track_angle))
    tracks = []                                     # (sample index, observation indices)
    if o.tracks:
        idx = {n: i for i, n in enumerate(use)}; k = np.array([n in idx for n in f_ph]); im = np.array([idx[n] for n in f_ph[k]]); pt = tz["point"][k]; uu, vv = zm["uv"][tz["feature"][k]].astype(np.float64).T
        q_ = np.argsort(pt * len(use) + im, kind="stable"); im, pt, uu, vv = im[q_], pt[q_], uu[q_], vv[q_]; one = np.r_[True, (np.diff(pt) != 0) | (np.diff(im) != 0)]; im, pt, uu, vv = im[one], pt[one], uu[one], vv[one]
        starts = np.searchsorted(pt, np.arange(len(P) + 1)); tracks = [(j, np.arange(starts[j], starts[j + 1])) for j in range(len(P)) if starts[j + 1] - starts[j] >= 2]
    for j in range(len(P) if not o.tracks else 0):
        idx = np.arange(starts[j], starts[j + 1])
        if len(idx) < 2:
            continue
        D = P[j] - Cs[im[idx]]
        dist = np.linalg.norm(D, axis=1)
        D /= dist[:, None]
        sc = fxs[im[idx]] / dist
        free = np.ones(len(idx), bool)
        for s0 in rng.permutation(len(idx)):
            if not free[s0]:
                continue
            mi = np.flatnonzero(free & (D @ D[s0] >= cmin) & (sc < sc[s0] * o.track_scale) & (sc * o.track_scale > sc[s0]))
            if len(mi) > o.track:
                mi = np.concatenate([[s0], rng.choice(mi[mi != s0], o.track - 1, replace=False)])
            free[mi] = False
            if len(mi) >= 2:
                tracks.append((j, idx[mi]))
    per_img = [[] for _ in use]                     # (u, v, track id) per photo
    refs = []
    for t_, (j, q_) in enumerate(tracks, 1):
        r_ = []
        for q in q_:
            r_.append((int(im[q]) + 1, len(per_img[im[q]])))
            per_img[im[q]].append((uu[q], vv[q], t_))
        refs.append(r_)
    nobs = np.array([len(l) for l in per_img])
    with open(inp / "cameras.txt", "w", encoding="utf-8") as fc, open(inp / "images.txt", "w", encoding="utf-8") as fi:
        fc.write(f"# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: {len(use)}\n")
        fi.write(f"# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                 f"#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: {len(use)}, mean observations per image: "
                 f"{float(nobs.mean())!r}\n")
        for i, (n, (q, t, c)) in enumerate(zip(use, poses), 1):
            fc.write(f"{i} PINHOLE {c['w']} {c['h']} {float(c['fx'])!r} {float(c['fy'])!r} {float(c['cx'])!r} {float(c['cy'])!r}\n")
            fi.write(f"{i} {' '.join(repr(float(x)) for x in q)} {' '.join(repr(float(x)) for x in t)} {i} {n}\n")
            fi.write(" ".join(f"{a:.3f} {b:.3f} {t_}" for a, b, t_ in per_img[i - 1]) + "\n")
    tl = np.array([len(r_) for r_ in refs])
    with open(inp / "points3D.txt", "w", encoding="utf-8") as fp:      # plain floats: numpy 2 repr writes np.float64(...)
        fp.write(f"# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                 f"# Number of points: {len(tracks)}, mean track length: {float(tl.mean())!r}\n")
        for t_, ((j, _), r_) in enumerate(zip(tracks, refs), 1):
            x, y, zz = (float(v_) for v_ in P[j])
            fp.write(f"{t_} {x!r} {y!r} {zz!r} 128 128 128 0.5 " + " ".join(f"{a} {b}" for a, b in r_) + "\n")
    (out / "masks.rscmd").write_text("".join(f'-setImageLayer {i} "{(inp / (n + ".mask.png")).resolve()}" mask\n'
                                             for i, n in enumerate(use)), encoding="utf-8")
    x = ElementTree.parse("rs_export_absolute.xml")
    r = x.getroot()
    for c in [c for c in r if c.tag.startswith("Layer")]:
        r.remove(c)                                  # texture layers on an untextured model crash the export
    r.set("exportModelByParts", "0"); r.set("exportMaterials", "0"); r.set("exportedLayerCount", "0")
    x.write(out / "export.xml", encoding="utf-8")
    print(f"staged {len(use)} photos{'' if o.tracks else ' of ' + o.src} in {inp} (masks dilated {o.dilate} px); {len(tracks)} tracks from {len(P)} points "
          f"of {mesh.name}, length {tl.min()}-{tl.max()} (mean {tl.mean():.1f}); per photo {nobs.min()}-{nobs.max()} (median {int(np.median(nobs))}); "
          f"{int((nobs < 20).sum())} photos with fewer than 20")


def run(o):
    d, _ = M.load_object(o.name)
    out = (d / o.tag).resolve()
    exp = out / "export"
    exp.mkdir(exist_ok=True)
    model, proj = exp / f"{o.name}-rs.obj", out / f"{o.name}-rs.rsproj"
    if model.exists():
        raise SystemExit(f"{model} exists already")
    q = {"preview": "-calculatePreviewModel", "normal": "-calculateNormalModel", "high": "-calculateHighModel"}[o.quality]
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-writeProgress", str(out / "progress.txt"), "10",
           "-set", "appQuitOnError=true", "-loadColmap", str(out / "input/images.txt"), "-execRSCMD", str(out / "masks.rscmd"),
           "-selectMaximalComponent", "-setReconstructionRegionAuto", "-save", str(proj), q, "-save", str(proj),
           "-exportSelectedModel", str(model), str(out / "export.xml"), "-quit"]
    (out / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} RealityScan {o.quality} model of {out}", flush=True)
    with open(out / "rs_console.log", "w", encoding="utf-8") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(f"{time.strftime('%H:%M:%S')} exit code {p.returncode} after {(time.time() - t0) / 60:.1f} min; "
          f"model {'written' if model.is_file() else 'MISSING'}", flush=True)
    if p.returncode or not model.is_file():
        raise SystemExit(f"see {out / 'rs_console.log'}")


def take(o):
    d, ob = M.load_object(o.name)
    out = d / o.tag
    V, F = read_obj(str(out / "export" / f"{o.name}-rs.obj"), yup=True)
    lo, hi = np.array(ob["box"][0::2]), np.array(ob["box"][1::2])
    print(f"RealityScan mesh: {len(V)} vertices, {len(F)} faces; x {V[:, 0].min():.2f}-{V[:, 0].max():.2f} "
          f"y {V[:, 1].min():.2f}-{V[:, 1].max():.2f} z {V[:, 2].min():.2f}-{V[:, 2].max():.2f}")
    c = V[F].mean(1)
    F = F[((c >= lo) & (c <= hi)).all(1)]
    used = np.zeros(len(V), bool); used[F.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    V, F = V[used], remap[F]
    print(f"in the object box: {len(F)} faces")
    V, F, inf = T.drop_loose(V, F, o.min_piece)
    print(f"loose bits: {inf}")
    T.write_obj(out / "object_mesh.obj", V, F)
    np.save(out / "object_mesh_colors.npy", np.full((len(V), 3), 160, np.uint8))
    print(f"wrote {out / 'object_mesh.obj'}: {len(V)} vertices, {len(F)} faces, x {V[:, 0].min():.2f}-{V[:, 0].max():.2f} "
          f"y {V[:, 1].min():.2f}-{V[:, 1].max():.2f} z {V[:, 2].min():.2f}-{V[:, 2].max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("stage", "run", "take"))
    ap.add_argument("name")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--from", dest="src", default="v2", help="object run whose trained photos and mesh (tie points) are used")
    ap.add_argument("--align", help="align.json of tools_object_align.py: use its corrected cameras (and only its photos)")
    ap.add_argument("--masks", default="masks", help="mask folder (masks_parts: tools_object_masks.py parts; its unknown pixels are left out)")
    ap.add_argument("--tracks", help="<align>_tracks.npz of tools_object_tracks.py: its matched details are the tie points, all its photos with a mask are used")
    ap.add_argument("--drop", default=""); ap.add_argument("--ties", type=int, default=20000)
    ap.add_argument("--track", type=int, default=40, help="most photos per track")
    ap.add_argument("--track-angle", type=float, default=25.0, help="degrees between the viewing directions of a track's photos")
    ap.add_argument("--track-scale", type=float, default=2.0, help="ratio of pixels per metre within a track")
    ap.add_argument("--restage", action="store_true", help="write the model files again into an existing input folder")
    ap.add_argument("--dilate", type=int, default=2, help="mask dilation, px")
    ap.add_argument("--quality", choices=("preview", "normal", "high"), default="high")
    ap.add_argument("--min-piece", type=float, default=0.01)
    o = ap.parse_args()
    {"stage": stage, "run": run, "take": take}[o.step](o)


if __name__ == "__main__":
    main()
