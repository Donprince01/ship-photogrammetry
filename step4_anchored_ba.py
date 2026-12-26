"""Click-anchored bundle adjustment for a prepared step4_control_mesh work folder.

    python step4_anchored_ba.py <prepared work> <new work> [--ties 25000] [--prior 0.5]

Refines all cameras, the control points and a sample of COLMAP tie points together:
  * every control click is an observation of its point (robust loss, sigma 3 px at 1920 px, or per click
    from --click-sigma, e.g. looser for estimates nobody has checked yet),
  * tie points (track >= 3) tie the cameras to each other (sigma 2 px at 1920 px),
  * the Rhino coordinates are only loose priors on the control points (--prior metres, default 0.5),
    because the Rhino model is traced from the fire plan.
Intrinsics stay fixed unless --refine-focal is given (then f per camera, with a prior). The new work folder gets hard links to the images and masks, a copy of the
feature database, the adjusted cameras (seed), a re-triangulated sparse model and the dense
workspace, so `step4_control_mesh.py reconstruct --work <new work>` runs on it directly.
Writes ba-report.json (click errors before/after, camera moves, control point shifts) and
ba-points.csv (photo-solved control points next to the Rhino ones).
"""
import argparse, collections, json, os, shutil, sys
from pathlib import Path

import numpy as np
import config
from step4_colmap import executable, run
from step4_control_mesh import read_observations
from step4_hybrid import add_rectified_masks, openmvs_compatible_model
from work_rs_points import load_tool
from ba_numpy import Problem, quat_to_R, R_to_quat


def ascii_name(n):
    return n.encode("ascii", "replace").decode("ascii").replace("?", "_")


def read_model(d):
    cams = {}
    for l in open(d / "cameras.txt", encoding="utf-8"):
        if l.startswith("#") or not l.strip(): continue
        q = l.split(); cams[int(q[0])] = (q[1], int(q[2]), int(q[3]), [float(v) for v in q[4:]])
    images, pts2d = {}, {}
    lines = [l.rstrip("\n") for l in open(d / "images.txt", encoding="utf-8") if not l.startswith("#")]
    for a, b in zip(lines[0::2], lines[1::2]):
        q = a.split(maxsplit=9)
        iid = int(q[0]); images[iid] = (np.array(q[1:5], float), np.array(q[5:8], float), int(q[8]), q[9])
        v = b.split(); pts2d[iid] = np.array(v, float).reshape(-1, 3) if v else np.zeros((0, 3))
    pts = {}
    if (d / "points3D.txt").exists():
        for l in open(d / "points3D.txt", encoding="utf-8"):
            if l.startswith("#") or not l.strip(): continue
            q = l.split()
            pts[int(q[0])] = (np.array(q[1:4], float), float(q[7]), np.array(q[8:], int).reshape(-1, 2))
    return cams, images, pts2d, pts


def write_seed(d, cams, images, poses):
    d.mkdir(parents=True)
    with open(d / "cameras.txt", "w", encoding="utf-8") as f:
        for cid, (m, w, h, p) in sorted(cams.items()):
            f.write(f"{cid} {m} {w} {h} " + " ".join(repr(v) for v in p) + "\n")
    with open(d / "images.txt", "w", encoding="utf-8") as f:
        for iid, (_, _, cid, name) in sorted(images.items()):
            R, t = poses[iid]
            w, x, y, z = R_to_quat(R)
            v = " ".join(repr(float(a)) for a in (w, x, y, z, *t))
            f.write(f"{iid} {v} {cid} {name}\n\n")
    (d / "points3D.txt").write_text("", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path)
    ap.add_argument("--ties", type=int, default=25000)
    ap.add_argument("--prior", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--side-like", action="append", default=[], metavar="'point A=point B'",
                    help="soft prior: point A keeps the same sideways (Y) position as point B (e.g. 71 at the hull side like 69)")
    ap.add_argument("--mirror", action="append", default=[], metavar="'A/B'",
                    help="mirror pair (point numbers, e.g. '0/5'): A and B are held as mirror images across Y = 0 "
                         "(same x and z, opposite y); where the pair ends up is left to the photos")
    ap.add_argument("--centreline", default="", metavar="'29,45'", help="points held on Y = 0")
    ap.add_argument("--mirror-sigma", type=float, default=0.02, help="m")
    ap.add_argument("--mirror-rounds", type=int, default=6)
    ap.add_argument("--refine-focal", type=float, default=0.0,
                    help="also refine each camera's focal length, prior sigma as a fraction of f (e.g. 0.05); 0 = fixed")
    ap.add_argument("--dry", action="store_true", help="adjust and report only, no new workspace")
    ap.add_argument("--drop-px", type=float, default=15.0,
                    help="leave cameras out of the new workspace when their median click error after the "
                         "adjustment is above this (px at 1920); 0 keeps all")
    ap.add_argument("--exclude", type=Path,
                    help="text file, one image name per line: cameras left out of the adjustment and the new workspace "
                         "(the user judged them wrong); their clicks and tie observations are not used")
    ap.add_argument("--start-cams", nargs=3, metavar=("GUESS_DIR", "GUESS_FRAME_BA_DIR", "NAMES_FILE"),
                    help="start the listed images from the cameras in GUESS_DIR/seed (pose + focal, e.g. from "
                         "tools_guess_cameras.py); GUESS_FRAME_BA_DIR is the BA run whose frame those cameras are in")
    ap.add_argument("--clicks", type=Path, default=config.ROOT / "work-rs-data2/points_tool/clicks_manual.csv")
    ap.add_argument("--click-sigma", type=Path,
                    help="csv of image name, point label, sigma (px at 1920) per click; clicks not listed keep 3 px")
    o = ap.parse_args()
    src, dst = o.src.absolute(), o.dst.absolute()
    if dst.exists(): sys.exit(f"{dst} exists; use a fresh folder")
    colmap = executable("colmap", config.ROOT / "tools" / "colmap-4.2.1/bin")

    # --- inputs ---------------------------------------------------------------------------
    txt = dst / "sparse-v1-text"; txt.mkdir(parents=True)
    run(colmap, "model_converter", "--input_path", src / "sparse", "--output_path", txt, "--output_type", "TXT")
    cams, images, pts2d, pts = read_model(txt)
    tool = load_tool(); photos, blocked = tool.catalog(); rhino = tool.read_points()
    clicks = read_observations(o.clicks, blocked, rhino)
    by_name = {ascii_name(k).casefold(): v for k, v in clicks.items()}
    labels = sorted(rhino, key=lambda s: int(s.split()[-1]))
    lid = {l: i for i, l in enumerate(labels)}
    iids = sorted(images)
    if o.exclude:
        ex = {ascii_name(l.strip()).casefold() for l in o.exclude.read_text(encoding="utf-8").splitlines() if l.strip()}
        gone = [i for i in iids if images[i][3].casefold() in ex]
        iids = [i for i in iids if i not in gone]
        print(f"excluded {len(gone)} of {len(ex)} listed images:", sorted(images[i][3] for i in gone), flush=True)
    cidx = {iid: i for i, iid in enumerate(iids)}
    K = {}
    for iid in iids:
        m, w, h, p = cams[images[iid][2]]
        K[iid] = (p[0], p[1], p[2], p[3] if m == "SIMPLE_RADIAL" else 0.0, 1920 / max(w, h))

    # click observations
    co = [(cidx[iid], lid[l], u, v) for iid in iids for l, (u, v) in by_name.get(images[iid][3].casefold(), {}).items()]
    csig = np.full(len(co), 3.0)                        # per-click sigma (px at 1920), see --click-sigma
    if o.click_sigma:
        import csv as _csv
        with o.click_sigma.open(encoding="utf-8") as f:
            sg = {(ascii_name(r[0]).casefold(), r[1].strip()): float(r[2]) for r in _csv.reader(f)}
        names = [(images[iids[int(c)]][3].casefold(), labels[int(l)]) for c, l, _, _ in co]
        csig = np.array([sg.get(k, 3.0) for k in names])
        print("click sigmas (px at 1920):", dict(collections.Counter(csig.round(1).tolist())), flush=True)
    co = np.array(co, float)
    # tie observations: track >= 3, low error, sampled
    rng = np.random.default_rng(0)
    good = [pid for pid, (X, e, tr) in pts.items() if len(tr) >= 3 and e < 2.0]
    good = list(rng.choice(good, min(o.ties, len(good)), replace=False))
    tid = {pid: i for i, pid in enumerate(good)}
    to = []
    for pid in good:
        for iid, k in pts[pid][2]:
            if iid in cidx:
                u, v = pts2d[iid][k][:2]; to.append((cidx[iid], tid[pid], u, v))
    to = np.array(to, float)
    nC, nL, nT = len(iids), len(labels), len(good)
    print(f"{nC} cameras, {len(co)} clicks on {nL} points, {nT} tie points with {len(to)} observations", flush=True)

    F = np.array([K[i][0] for i in iids]); CX = np.array([K[i][1] for i in iids]); CY = np.array([K[i][2] for i in iids])
    KK = np.array([K[i][3] for i in iids]); SC = np.array([K[i][4] for i in iids])
    R0 = np.array([quat_to_R(images[i][0]) for i in iids]); t0 = np.array([images[i][1] for i in iids])
    if o.start_cams:
        import tools_ba_cams as BC
        from tools_mesh_to_ba_frame import umeyama
        gdir, fdir, nfile = o.start_cams
        _, gposes = BC.load(gdir); _, fposes = BC.load(fdir)
        want = {ascii_name(l.strip()).casefold() for l in Path(nfile).read_text(encoding="utf-8").splitlines() if l.strip()}
        # similarity from the guess frame (that BA run) to this run's start frame, on shared camera centres
        cen = lambda R, t: -R.T @ t
        src_c = {images[i][3].casefold(): cen(R0[k], t0[k]) for k, i in enumerate(iids)}
        common = [n for n in fposes if n in src_c and n not in want]
        A = np.array([cen(*fposes[n][:2]) for n in common]); Bc = np.array([src_c[n] for n in common])
        keep = np.ones(len(A), bool)
        for _ in range(3):
            s_, Rs, ts = umeyama(A[keep], Bc[keep]); r = np.linalg.norm(A @ Rs.T * s_ + ts - Bc, axis=1)
            keep = r < max(3 * np.median(r), 0.5)
        print(f"start-cams frame: {keep.sum()} cameras, scale {s_:.4f}, residual median {np.median(r[keep]):.2f} m", flush=True)
        for k, i in enumerate(iids):
            n = images[i][3].casefold()
            if n not in want or n not in gposes: continue
            Rg, tg, (gw, gh, gf, gcx, gcy, gk) = gposes[n]
            sc = (cams[images[i][2]][1]) / gw                      # guess resolution -> this model's resolution
            R0[k] = Rg @ Rs.T; t0[k] = -R0[k] @ (s_ * Rs @ cen(Rg, tg) + ts)
            F[k], CX[k], CY[k], KK[k] = gf * sc, gcx * sc, gcy * sc, gk
            K[i] = (F[k], CX[k], CY[k], KK[k], K[i][4])
            print(f"  start camera from guess: {images[i][3]} f {gf * sc:.0f}", flush=True)
    L0 = np.array([rhino[l] for l in labels], float)
    free = ~np.all(np.isfinite(L0), axis=1)            # new points from the tool: no position yet (nan)
    for j in np.flatnonzero(free):                     # start them at the clicks' ray intersection, no prior
        A, b = np.zeros((3, 3)), np.zeros(3)
        for c, _, u, v in co[co[:, 1] == j]:
            c = int(c); n = np.array([(u - CX[c]) / F[c], (v - CY[c]) / F[c], 1.0])
            R = quat_to_R(images[iids[c]][0]); d = R.T @ n; d /= np.linalg.norm(d)
            M = np.eye(3) - np.outer(d, d); A += M; b += M @ (-R.T @ np.asarray(images[iids[c]][1]))
        L0[j] = np.linalg.solve(A, b) if np.sum(co[:, 1] == j) >= 2 and np.linalg.cond(A) < 1e8 else np.nan
    drop = ~np.all(np.isfinite(L0), axis=1)
    if drop.any():                                     # fewer than 2 usable clicks: leave the point out
        print("points without a position, left out:", [labels[j] for j in np.flatnonzero(drop)], flush=True)
        keep = ~drop[co[:, 1].astype(int)]
        co, csig = co[keep], csig[keep]
        new_id = np.cumsum(~drop) - 1
        co[:, 1] = new_id[co[:, 1].astype(int)]
        labels = [l for j, l in enumerate(labels) if not drop[j]]; L0 = L0[~drop]; free = free[~drop]
    if free.any():
        print("points solved from clicks only:", [labels[j] for j in np.flatnonzero(free)], flush=True)
    T0 =np.array([pts[p][0] for p in good]).reshape(-1, 3)
    X0 = np.r_[L0, T0]
    SIG_C, SIG_T = 3.0, 2.0
    cam = np.r_[co[:, 0], to[:, 0]].astype(int); pt = np.r_[co[:, 1], nL + to[:, 1]].astype(int)
    uv = np.r_[co[:, 2:], to[:, 2:]]
    scale = SC[cam] / np.r_[csig, np.full(len(to), SIG_T)]
    shared = len({images[i][2] for i in iids}) < len(iids)
    if o.refine_focal and shared:
        sys.exit("--refine-focal needs one COLMAP camera per image")
    prob = Problem(F, CX, CY, KK, cam, pt, uv, scale, prior_idx=np.arange(nL), prior_X=L0,
                   prior_sigma=np.where(free[:, None], 1e6, np.full((nL, 3), o.prior)), f_sigma=F * o.refine_focal if o.refine_focal else None)
    nclk = len(co)

    def click_err(R, t, X):
        q, _ = prob.project(R, t, X)
        return np.hypot(*(q[:nclk] - uv[:nclk]).T) * SC[cam[:nclk]]

    # control points start at their photo (click) position rather than the Rhino one:
    # a few Gauss-Newton steps on the points alone, cameras fixed
    fs = prob.f_sigma; prob.f_sigma = None; prob.cd = 6        # points only: cameras and focal lengths fixed
    R1, t1, X1 = prob.solve(R0, t0, X0, iters=5, fixed_cams=range(nC))
    prob.f_sigma = fs; prob.cd = 6 if fs is None else 7
    if o.side_like:                                    # Y of point A held to Y of point B (start positions), sigma 0.1 m
        prob.prior_X = prob.prior_X.copy(); prob.prior_sigma = np.array(prob.prior_sigma, float)
        for spec in o.side_like:
            a, b = (x.strip() for x in spec.split("="))
            if a in labels and b in labels:
                ia, ib = labels.index(a), labels.index(b)
                prob.prior_X[ia] = [X1[ia][0], X1[ib][1], X1[ia][2]]; prob.prior_sigma[ia] = [1e6, 0.1, 1e6]
                print(f"{a}: Y held to {b} ({X1[ib][1]:.2f}, was {X1[ia][1]:.2f})", flush=True)
    e0 = click_err(R0, t0, X1)
    print("click error with v1 cameras (px at 1920): median %.1f p90 %.1f" % (np.median(e0), np.percentile(e0, 90)), flush=True)
    pairs = []
    for spec in o.mirror:
        a, b = (f"point {x.strip()}" for x in spec.split("/"))
        if a in labels and b in labels: pairs.append((labels.index(a), labels.index(b)))
        else: print(f"mirror {spec}: point missing, skipped", flush=True)
    cl = [labels.index(f"point {x.strip()}") for x in o.centreline.split(",") if x.strip() and f"point {x.strip()}" in labels]
    if pairs or cl:
        # pair constraints couple two points, which the solver's per-point blocks cannot hold directly; instead each
        # round sets every pair member's prior to the symmetric average of the pair's current positions (tight sigma)
        # and re-solves, so the pairs settle as mirror images wherever the photos put them
        prob.prior_X = prob.prior_X.copy(); prob.prior_sigma = np.array(prob.prior_sigma, float)
        base_X, base_sig = prob.prior_X.copy(), prob.prior_sigma.copy()
        Rc, tc, Xc = R0, t0, X1
        for rnd in range(o.mirror_rounds):
            prob.prior_X, prob.prior_sigma = base_X.copy(), base_sig.copy()
            for ia, ib in pairs:
                m = np.array([(Xc[ia][0] + Xc[ib][0]) / 2, (Xc[ia][1] - Xc[ib][1]) / 2, (Xc[ia][2] + Xc[ib][2]) / 2])
                prob.prior_X[ia] = m; prob.prior_X[ib] = m * [1, -1, 1]
                prob.prior_sigma[ia] = prob.prior_sigma[ib] = o.mirror_sigma
            for i in cl:
                prob.prior_X[i] = [Xc[i][0], 0.0, Xc[i][2]]; prob.prior_sigma[i] = [1e6, o.mirror_sigma, 1e6]
            Rc, tc, Xc = prob.solve(Rc, tc, Xc, iters=max(3, o.iters // o.mirror_rounds))
            asym = [np.linalg.norm(Xc[ia] - Xc[ib] * [1, 1, 1] * [1, -1, 1]) for ia, ib in pairs]
            print(f"mirror round {rnd + 1}: pair asymmetry median {np.median(asym)*1000:.0f} mm, max {np.max(asym)*1000:.0f} mm"
                  if asym else f"mirror round {rnd + 1}", flush=True)
        R1, t1, X1 = Rc, tc, Xc
    else:
        R1, t1, X1 = prob.solve(R0, t0, X1, iters=o.iters)
    e1 = click_err(R1, t1, X1)
    L1 = X1[:nL]
    C0 = np.einsum("nji,nj->ni", R0, -t0); C1 = np.einsum("nji,nj->ni", R1, -t1)
    mv = np.linalg.norm(C1 - C0, axis=1)
    per_cam = collections.defaultdict(list)
    for ci, e in zip(cam[:nclk], e1): per_cam[ci].append(e)
    cci, cli = cam[:nclk], pt[:nclk]
    rep = {
        "cameras": nC, "clicks": int(nclk), "tie_points": nT, "prior_m": o.prior,
        "click_error_px_1920": {"before_median": float(np.median(e0)), "before_p90": float(np.percentile(e0, 90)),
                                "after_median": float(np.median(e1)), "after_p90": float(np.percentile(e1, 90))},
        "camera_move_m": {"median": float(np.median(mv)), "p90": float(np.percentile(mv, 90)), "max": float(mv.max()),
                          "largest": [(images[iids[i]][3], round(float(mv[i]), 2)) for i in np.argsort(-mv)[:15]]},
        "focal_change_pct": None if not o.refine_focal else {
            "median_abs": float(np.median(np.abs(prob.f / F - 1)) * 100), "p90_abs": float(np.percentile(np.abs(prob.f / F - 1), 90) * 100),
            "largest": [(images[iids[i]][3], round(float((prob.f[i] / F[i] - 1) * 100), 2)) for i in np.argsort(-np.abs(prob.f / F - 1))[:15]]},
        "tie_error_px_1920_after_median": float(np.median(np.hypot(*(prob.project(R1, t1, X1)[0][nclk:] - uv[nclk:]).T) * SC[cam[nclk:]])),
        "worst_cameras_by_click_error": sorted(((images[iids[ci]][3], round(float(np.median(v)), 1)) for ci, v in per_cam.items()),
                                               key=lambda t: -t[1])[:15],
    }
    with open(dst / "ba-points.csv", "w", encoding="utf-8") as f:
        f.write("point,x,y,z,rhino_x,rhino_y,rhino_z,shift_mm,clicks\n")
        n = collections.Counter(cli)
        for i, l in enumerate(labels):
            f.write(f"{l},{L1[i][0]:.4f},{L1[i][1]:.4f},{L1[i][2]:.4f},{L0[i][0]:.4f},{L0[i][1]:.4f},{L0[i][2]:.4f},"
                    f"{1000 * np.linalg.norm(L1[i] - L0[i]):.0f},{n[i]}\n")
    # per-camera quality: clicks, click error before/after, move, rotation change
    ang = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R0, R1) - 1) / 2, -1, 1)))
    before = collections.defaultdict(list)
    for ci, e in zip(cam[:nclk], e0): before[ci].append(e)
    dropped = set()
    with open(dst / "ba-cameras.csv", "w", encoding="utf-8") as f:
        te = np.hypot(*(prob.project(R1, t1, X1)[0][nclk:] - uv[nclk:]).T) * SC[cam[nclk:]]
        tie_cam = collections.defaultdict(list)
        for ci, e in zip(cam[nclk:], te): tie_cam[ci].append(e)
        f.write("image,clicks,err_before,err_after,move_m,rot_deg,status,ties,tie_med,tie_p90\n")
        for ci in range(nC):
            b = np.median(before[ci]) if before[ci] else np.nan; a = np.median(per_cam[ci]) if per_cam[ci] else np.nan
            bad = o.drop_px > 0 and a > o.drop_px
            if bad: dropped.add(iids[ci])
            tc = tie_cam.get(ci, [])
            f.write(f"{images[iids[ci]][3]},{len(per_cam[ci])},{b:.1f},{a:.1f},{mv[ci]:.2f},{ang[ci]:.2f},{'dropped' if bad else 'ok'},"
                    f"{len(tc)},{np.median(tc) if tc else np.nan:.2f},{np.percentile(tc, 90) if tc else np.nan:.2f}\n")
    rep["dropped_cameras"] = sorted(images[i][3] for i in dropped)
    print(f"dropping {len(dropped)} cameras with median click error > {o.drop_px} px", flush=True)
    (dst / "ba-report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["click_error_px_1920"]), json.dumps({k: v for k, v in rep["camera_move_m"].items() if k != "largest"}), flush=True)
    if o.dry:
        return

    # --- new workspace ---------------------------------------------------------------------
    for sub in ("images", "masks"):
        (dst / sub).mkdir()
        for p in (src / sub).iterdir(): os.link(p, dst / sub / p.name)
    import sqlite3                                   # backup API includes a pending -wal journal
    with sqlite3.connect(src / "features.db") as a, sqlite3.connect(dst / "features.db") as b:
        a.backup(b)
    seed = dst / "seed"
    keep = {iid: images[iid] for iid in iids if iid not in dropped}
    if o.refine_focal or o.start_cams:                   # refined focal lengths (and guessed intrinsics) into the camera table
        cams = dict(cams)
        for iid in iids:
            cid = images[iid][2]; m, w, h, prm = cams[cid]; c = cidx[iid]
            if m == "SIMPLE_RADIAL":
                cams[cid] = (m, w, h, [float(prob.f[c]), float(CX[c]), float(CY[c]), float(KK[c])])
            else:
                cams[cid] = (m, w, h, [float(prob.f[c])] + list(prm[1:]))
    write_seed(seed, cams, keep, {iid: (R1[cidx[iid]], t1[cidx[iid]]) for iid in keep})
    sparse = dst / "sparse"; sparse.mkdir()
    run(colmap, "point_triangulator", "--database_path", dst / "features.db", "--image_path", dst / "images",
        "--input_path", seed, "--output_path", sparse, "--refine_intrinsics", 0)
    export = dst / "export"; export.mkdir()
    ply = export / "turva_sparse_rhino.ply"
    run(colmap, "model_converter", "--input_path", sparse, "--output_path", ply, "--output_type", "PLY")
    with ply.open("rb") as f:
        head = f.read(4096).split(b"end_header", 1)[0].splitlines()
    vertex = next((int(l.split()[-1]) for l in head if l.startswith(b"element vertex ")), 0)
    dense = dst / "dense"
    run(colmap, "image_undistorter", "--image_path", dst / "images", "--input_path", sparse,
        "--output_path", dense, "--output_type", "COLMAP")
    add_rectified_masks(dst, dense, seed, colmap)
    openmvs_compatible_model(dense, colmap)
    report = {"scale": 1, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0],
              "coordinates": "Rhino metres, X bow, Y port, Z up", "cameras": len(keep), "sparse_points": vertex,
              "camera_source": "step4_anchored_ba"}
    (export / f"{config.SHIP_NAME}_report.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
