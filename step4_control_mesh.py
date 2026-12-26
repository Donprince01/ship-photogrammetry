"""Reconstruct Turva from saved control clicks in the fixed Rhino coordinate frame."""
import argparse
from collections import Counter
import csv
import json
import re
from pathlib import Path
import shutil
import sqlite3

import cv2
import numpy as np
from PIL import Image

import config
from step4_colmap import executable, run
from step4_hybrid import add_rectified_masks, openmvs_compatible_model, reconstruct
from work_rs_points import load_tool
from control_mesh_realityscan import realityscan


def read_observations(path, blocked, points):
    clicks = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for image, label, u, v in csv.reader(file, skipinitialspace=True):
            key = image.replace("\\", "/").rsplit("/", 1)[-1].casefold()
            label = label.strip()
            if key not in blocked and label in points:
                clicks.setdefault(key, {})[label] = (float(u), float(v))
    return clicks


def error_at(xyz, uv, rotation, shift, calibration):
    f, cx, cy, k1 = calibration
    camera = xyz @ rotation.T + shift
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = camera[:, :2] / camera[:, 2, None]
        radial = 1 + k1*np.sum(xy**2, axis=1)
        error = np.linalg.norm(xy*radial[:, None]*f + [cx, cy] - uv, axis=1)
    return np.where((camera[:, 2] > 0) & np.isfinite(error), error, np.inf)


def pnp(xyz, uv, calibration, threshold):
    f, cx, cy, k1 = calibration
    intrinsic = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    distortion = np.array([k1, 0., 0., 0., 0.])
    ok, rvec, tvec, inlier = cv2.solvePnPRansac(
        xyz, uv, intrinsic, distortion, iterationsCount=200, reprojectionError=threshold)
    if not ok or inlier is None or len(inlier) < 6:
        return None
    ids = inlier[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], uv[ids], intrinsic, distortion, rvec, tvec)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def pnp_all(xyz, uv, calibration):
    """Pose from all clicks (no RANSAC), for photos with only 4-7 clicks."""
    f, cx, cy, k1 = calibration
    intrinsic = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    distortion = np.array([k1, 0., 0., 0., 0.])
    xyz, uv = np.ascontiguousarray(xyz, np.float64), np.ascontiguousarray(uv, np.float64)
    ok, rvec, tvec = cv2.solvePnP(xyz, uv, intrinsic, distortion, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(xyz, uv, intrinsic, distortion, rvec, tvec)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def few_click_pose(xyz, uv, width, height, focals, threshold):
    """4-7 clicks: fit with all clicks, check each click by leaving it out (needs 5+; with 4 clicks the
    focal length must be known and the fit residual is the only check)."""
    candidates = []
    for focal in focals:
        calibration = (focal, width/2, height/2, 0.)
        fit = pnp_all(xyz, uv, calibration)
        if fit is None:
            continue
        err = error_at(xyz, uv, *fit, calibration)
        if len(xyz) >= 5:
            loo = []
            for i in range(len(xyz)):
                keep = np.arange(len(xyz)) != i
                f_i = pnp_all(xyz[keep], uv[keep], calibration)
                loo.append(error_at(xyz[i:i+1], uv[i:i+1], *f_i, calibration)[0] if f_i else np.inf)
            score = np.median(np.minimum(loo, 3*threshold))
        else:
            score = np.median(err)
        candidates.append((score, calibration, fit, err))
    if not candidates:
        return None, "no stable control-point pose"
    score, calibration, fit, err = min(candidates, key=lambda row: row[0])
    if len(focals) > 1 and calibration[0] in (focals[0], focals[-1]):
        return None, "focal length at the search limit (few clicks)"
    if score > 1.5*threshold or (err <= threshold).mean() < .75:
        return None, "pose failed control-point validation (few clicks)"
    return (calibration, *fit, "new (few clicks)"), None


def choose_pose(camera, xyz, uv, width, height, known_f=None):
    threshold = max(4., width*.005)
    if camera:
        if (width, height) != (camera["w"], camera["h"]):
            return None, "dimensions differ from calibration"
        calibration = tuple(camera[key] for key in ("f", "cx", "cy", "k1"))
        rotation = np.asarray(camera["R_world_to_cam"])
        center = np.asarray(camera["C"])
        shift = -rotation @ center
        result = (calibration, rotation, shift, "prior")
        if len(xyz) >= 8:
            baseline = error_at(xyz, uv, rotation, shift, calibration)
            # Check every fourth click independently before accepting a fitted correction.
            check = np.arange(len(xyz)) % 4 == 0
            fit = pnp(xyz[~check], uv[~check], calibration, threshold)
            if fit is not None:
                refined_r, refined_t = fit
                changed_center = -refined_r.T @ refined_t
                delta = np.linalg.norm(changed_center - center)
                angle = np.degrees(np.arccos(np.clip((np.trace(refined_r @ rotation.T)-1)/2, -1, 1)))
                refined = error_at(xyz, uv, refined_r, refined_t, calibration)
                if delta < max(3, .12*np.linalg.norm(center-xyz.mean(axis=0))) and angle < 12:
                    old = np.minimum(baseline, 3*threshold)
                    new = np.minimum(refined, 3*threshold)
                    if new[check].mean() < .85*old[check].mean() and new.mean() < .85*old.mean():
                        result = (calibration, refined_r, refined_t, "refined")
        if len(xyz) >= 6 and np.median(error_at(xyz, uv, result[1], result[2], calibration)) > 2*threshold:
            # the prior was solved on other point positions (e.g. Rhino instead of photo-solved): re-solve
            # the pose from the clicks, keeping the prior's focal length
            pose, reason = choose_pose(None, xyz, uv, width, height, known_f=calibration[0])
            if pose is None:            # keep the prior; the anchored BA drops it if the clicks stay far off
                return (*result[:3], "prior (disagrees with clicks, kept)"), None
            return (pose[0], pose[1], pose[2], "re-solved (prior disagreed)"), None
        return result, None
    minimum = 4 if known_f else 5
    if len(xyz) < minimum:
        return None, f"needs at least {minimum} control clicks"
    spread = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    # all clicks on one plane (e.g. only helideck points): an oblique view still fixes focal and pose,
    # like a calibration board, so allow it from 6 clicks; a line of points never
    planar = spread[-1] < .20
    if spread[1] < .20 or np.ptp(uv, axis=0).min() < .06*min(width, height) or (planar and len(xyz) < 6):
        return None, "control clicks are insufficiently spread"
    focals = [known_f] if known_f else np.geomspace(.55*width, 5*width, 14)
    if len(xyz) < 8 or planar:
        if not known_f:
            focals = np.geomspace(.55*width, 5*width, 29)
        return few_click_pose(xyz, uv, width, height, focals, threshold)
    candidates = []
    check = np.arange(len(xyz)) % 4 == 0
    for focal in focals:
        calibration = (focal, width/2, height/2, 0.)
        fit = pnp(xyz[~check], uv[~check], calibration, threshold)
        if fit is not None:
            err = error_at(xyz, uv, *fit, calibration)
            candidates.append((np.minimum(err[check], 3*threshold).mean(), calibration, fit))
    if not candidates:
        return None, "no stable control-point pose"
    validation, calibration, fit = min(candidates, key=lambda row: row[0])
    errors = error_at(xyz, uv, *fit, calibration)
    if validation > threshold or (errors <= threshold).mean() < .75:
        return None, "pose failed control-point validation"
    return (calibration, *fit, "new"), None


def quaternion(rotation):
    # Rodrigues' axis-angle form gives COLMAP's scalar-first quaternion.
    vector = cv2.Rodrigues(rotation)[0].ravel()
    angle = np.linalg.norm(vector)
    return np.r_[np.cos(angle/2), vector*np.sin(angle/2)/angle] if angle > 1e-12 else [1, 0, 0, 0]


def name_map(items, convert):
    out = {}
    for item in items:
        name, value = item.split("=", 1)
        out[name.strip().casefold()] = convert(value.strip())
    return out


def shot_of(name):
    m = re.match(r"(.+_s\d{3})_\d+\.[a-z]+$", name, re.I)
    return m[1].casefold() if m else None


def stage(work, photos, clicks, points, pattern, limit, exclude=(), swap=None, focal=None, guess=None):
    report, poses = [], {}
    images, masks = work / "images", work / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    exclude = {n.casefold() for n in exclude}
    swap, focal, guess = swap or {}, focal or {}, guess or {}
    # video frames: a frame without a camera borrows the focal length of a calibrated frame of the same shot
    by_shot = {}
    for photo in photos.values():
        s = shot_of(photo.path.name)
        if s and photo.camera:
            by_shot.setdefault(s, []).append((photo.camera["f"], photo.camera["w"]))
    shot_focal = {s: (float(np.median([f for f, _ in v])), v[0][1]) for s, v in by_shot.items()
                  if len({w for _, w in v}) == 1}
    found = {}                                      # shot -> (f, width) of frames solved in this run

    def handle(key, photo, borrowed=None):
        if pattern and pattern.casefold() not in str(photo.path).casefold():
            return
        if photo.path.name.casefold() in exclude:
            report.append({"image": key, "status": "excluded (--exclude)"})
            return
        if photo.camera is None and key not in clicks:
            return
        mask_path = photo.path.with_name(photo.path.name + ".mask.png")
        if not mask_path.is_file():
            report.append({"image": key, "status": "no foreground mask"})
            return
        source = swap.get(photo.path.name.casefold(), photo.path)
        with Image.open(photo.path) as original, Image.open(source) as image, Image.open(mask_path) as source_mask:
            if source_mask.size != original.size:
                report.append({"image": key, "status": "mask dimensions differ"})
                return
            width, height = image.size
            s = width / original.size[0]                   # 1 unless swapped for another size
            if abs(height / original.size[1] - s) > 0.002 * s:
                report.append({"image": key, "status": "swap has another aspect ratio"})
                return
            camera = photo.camera
            if s != 1:
                source_mask = source_mask.resize(image.size, Image.NEAREST)
                if camera:
                    camera = dict(camera, w=width, h=height, f=camera["f"]*s,
                                  cx=(camera["cx"]+.5)*s-.5, cy=(camera["cy"]+.5)*s-.5)
            # clicks must already be in the pixels of the photo used (see tools_clicks_derive.py)
            marks = [(points[label], uv) for label, uv in sorted(clicks.get(key, {}).items())
                     if 0 <= uv[0] < width and 0 <= uv[1] < height]
            xyz = np.asarray([row[0] for row in marks])
            uv = np.asarray([row[1] for row in marks])
            known = focal.get(photo.path.name.casefold())
            guessed = guess.get(photo.path.name.casefold())
            if guessed and (guessed["w"], guessed["h"]) == (width, height):
                # pose guessed outside (robust fit on user-vetted clicks); the anchored BA refines or drops it
                calibration = (guessed["f"], width/2, height/2, 0.)
                pose, reason = (calibration, np.asarray(guessed["R"]), np.asarray(guessed["t"]), "guessed"), None
            elif known:
                k1 = camera["k1"] if camera else 0.
                calibration = (known, width/2, height/2, k1)
                fit = pnp(xyz, uv, calibration, max(4., width*.005)) if len(xyz) >= 6 else None
                pose, reason = ((calibration, *fit, "focal override"), None) if fit else (None, "focal override: no pose from clicks")
            else:
                sf = borrowed or shot_focal.get(shot_of(photo.path.name))
                pose, reason = choose_pose(camera, xyz, uv, width, height,
                                           known_f=sf[0] * width / sf[1] if sf and not camera else None)
            if pose is None:
                report.append({"image": key, "status": reason, "clicks": len(marks)})
                return
            calibration, rotation, shift, kind = pose
            if borrowed: kind += ", focal from same shot"
            if not camera and shot_of(photo.path.name):
                found.setdefault(shot_of(photo.path.name), (calibration[0], width))
            errors = error_at(xyz, uv, rotation, shift, calibration) if marks else []
            finite = [float(err) for err in errors if np.isfinite(err)]
            report.append({"image": key, "status": kind, "clicks": len(marks),
                           "median_error_px": float(np.median(finite)) if finite else None})
            # COLMAP stores names in the local code page; keep the working copies ASCII
            name = photo.path.name.encode("ascii", "replace").decode("ascii").replace("?", "_")
            poses[name] = (width, height, calibration, rotation, shift)
            shutil.copyfile(source, images / name)
            source_mask.convert("L").point(lambda value: 255 if value >= 128 else 0).save(
                masks / (name + ".png"))

    for key, photo in photos.items():
        handle(key, photo)
        if limit and len(poses) >= limit:
            break
    # second chance: frames that failed while another frame of their shot was solved in this run
    failed = {row["image"] for row in report if row["status"].startswith(("needs", "pose failed", "no stable", "focal length"))}
    for key, photo in photos.items():
        s = shot_of(photo.path.name)
        if key in failed and photo.camera is None and s in found and s not in shot_focal:
            before = len(report)
            handle(key, photo, borrowed=found[s])
            if len(report) > before and report[-1].get("status", "").startswith("new"):
                report[:] = [r for r in report[:-1] if r["image"] != key] + [report[-1]]
            else:
                del report[before:]
    (work / "camera-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Camera outcomes: {dict(Counter(row['status'] for row in report))}", flush=True)
    if len(poses) < 3:
        raise ValueError("Fewer than three usable cameras. See camera-report.json.")
    return poses


def seed_model(database, seed, poses):
    cameras, images = [], []
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT image_id,name,camera_id FROM images ORDER BY image_id").fetchall()
        for image_id, name, camera_id in rows:
            width, height, calibration, rotation, shift = poses[name]
            f, cx, cy, k = calibration
            # COLMAP uses half-integer pixel centers.
            params = np.asarray([f, cx+.5, cy+.5, k], dtype="<f8")
            db.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?",
                       (params.tobytes(), camera_id))
            cameras.append(f"{camera_id} SIMPLE_RADIAL {width} {height} "
                           + " ".join(map(str, params)))
            values = [image_id, *quaternion(rotation), *shift, camera_id, name]
            images.append(" ".join(map(str, values)) + "\n")
    if len(rows) != len(poses):
        raise RuntimeError("Feature extraction did not register every staged image in the database")
    seed.mkdir()
    (seed / "cameras.txt").write_text("\n".join(cameras)+"\n", encoding="utf-8")
    (seed / "images.txt").write_text("\n".join(images)+"\n", encoding="utf-8")
    (seed / "points3D.txt").touch()


def prepare(work, colmap, options, align=None):
    tool = load_tool()
    photos, blocked = tool.catalog()
    points = tool.read_points()
    if getattr(options, "points_csv", None):           # photo-solved positions (ba-points.csv) instead of Rhino
        with options.points_csv.open(encoding="utf-8") as file:
            solved = {r["point"]: (float(r["x"]), float(r["y"]), float(r["z"])) for r in csv.DictReader(file)}
        points = {label: solved.get(label, xyz) for label, xyz in points.items()}
        print(f"{sum(label in solved for label in points)} of {len(points)} points from {options.points_csv}", flush=True)
    unknown = sorted(label for label, xyz in points.items() if not np.all(np.isfinite(xyz)))
    if unknown:                                        # new points from the tool have no position yet
        print(f"skipping points without a position: {', '.join(unknown)}", flush=True)
        points = {label: xyz for label, xyz in points.items() if label not in unknown}
    clicks =read_observations(options.clicks, blocked, points)
    work.mkdir(parents=True)
    poses = stage(work, photos, clicks, points, options.name, options.limit, getattr(options, "exclude", ()),
                  name_map(getattr(options, "swap", []), Path), name_map(getattr(options, "focal", []), float),
                  {k.casefold(): v for k, v in json.loads(options.guess.read_text(encoding="utf-8")).items()}
                  if getattr(options, "guess", None) else None)
    database = work / "features.db"
    run(colmap, "feature_extractor", "--database_path", database, "--image_path", work / "images",
        "--ImageReader.mask_path", work / "masks", "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--ImageReader.single_camera_per_image", 1, "--FeatureExtraction.use_gpu", int(not options.cpu),
        "--FeatureExtraction.max_image_size", options.feature_size)
    seed = work / "seed"
    seed_model(database, seed, poses)
    run(colmap, "exhaustive_matcher", "--database_path", database,
        "--FeatureMatching.use_gpu", int(not options.cpu), "--FeatureMatching.guided_matching", 1)
    sparse = work / "sparse"
    sparse.mkdir()
    run(colmap, "point_triangulator", "--database_path", database, "--image_path", work / "images",
        "--input_path", seed, "--output_path", sparse, "--refine_intrinsics", 0)
    if align is not None:
        sparse = align(work, colmap, sparse, poses, clicks, points)
    export = work / "export"
    export.mkdir()
    sparse_ply = export / "turva_sparse_rhino.ply"
    run(colmap, "model_converter", "--input_path", sparse, "--output_path", sparse_ply, "--output_type", "PLY")
    with sparse_ply.open("rb") as file:
        header = file.read(4096).split(b"end_header", 1)[0].splitlines()
    vertex = next((int(line.split()[-1]) for line in header if line.startswith(b"element vertex ")), 0)
    if vertex < 10:
        raise ValueError(f"Only {vertex} triangulated points; choose more overlapping photos.")
    dense = work / "dense"
    run(colmap, "image_undistorter", "--image_path", work / "images", "--input_path", sparse,
        "--output_path", dense, "--output_type", "COLMAP")
    add_rectified_masks(work, dense, seed, colmap)
    openmvs_compatible_model(dense, colmap)
    report = {"scale": 1, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0],
              "coordinates": "Rhino metres, X bow, Y port, Z up",
              "cameras": len(poses), "sparse_points": vertex}
    (export / f"{config.SHIP_NAME}_report.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def main(align=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "reconstruct", "all"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--clicks", type=Path, default=config.ROOT /
                        "work-rs-data2/points_tool/clicks_manual.csv")
    parser.add_argument("--name", help="Limit to photos whose name or folder contains this text")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--exclude", action="append", default=[], metavar="NAME",
                        help="leave this photo (file name) out, e.g. a crop of another photo; repeatable")
    parser.add_argument("--swap", action="append", default=[], metavar="NAME=PATH",
                        help="use PATH (same picture, other size) instead of the catalog photo NAME; camera and "
                             "mask are scaled to it, the --clicks file must already be in its pixels; repeatable")
    parser.add_argument("--guess", type=Path, metavar="JSON",
                        help="guessed poses {name: {f, R, t, w, h}} (world->camera) used as-is for those photos")
    parser.add_argument("--focal", action="append", default=[], metavar="NAME=PX",
                        help="known focal length in px at the photo's own size (e.g. from EXIF); the pose is "
                             "re-solved from the clicks with it; repeatable")
    parser.add_argument("--points-csv", type=Path,
                        help="ba-points.csv of an earlier anchored BA: pose the photos on those photo-solved "
                             "point positions instead of the Rhino ones (the Rhino model is only a weak prior)")
    parser.add_argument("--feature-size", type=int, default=-1)
    parser.add_argument("--cpu", action="store_true", help="Use CPU for feature extraction and matching")
    parser.add_argument("--depth-size", type=int, default=-1)
    parser.add_argument("--texture-size", type=int, choices=(4096, 8192, 16384), default=8192)
    parser.add_argument("--dense-engine", choices=("colmap", "openmvs-cpu"), default="colmap")
    parser.add_argument("--mesh-backend", choices=("openmvs", "realityscan"), default="openmvs")
    parser.add_argument("--rs-exe", type=Path, default=config.ROOT.parent / "RealityScan_2.2/RealityScan.exe")
    parser.add_argument("--rs-quality", choices=("preview", "normal", "high"), default="high")
    parser.add_argument("--rs-stage-only", action="store_true", help="Stage inputs and command without starting RealityScan")
    options = parser.parse_args()
    if options.rs_stage_only and (options.mesh_backend != "realityscan" or options.stage == "prepare"):
        parser.error("--rs-stage-only requires the RealityScan reconstruction backend")
    work = options.work.absolute()
    if options.stage in ("reconstruct", "all") and options.mesh_backend == "openmvs" and work.drive.startswith("\\\\"):
        parser.error("Use a drive-letter --work path for OpenMVS")
    tools = config.ROOT / "tools"
    colmap = executable("colmap", tools / "colmap-4.2.1/bin")
    if options.stage in ("prepare", "all"):
        prepare(work, colmap, options, align)
    if options.stage in ("reconstruct", "all"):
        if options.mesh_backend == "realityscan":
            realityscan(work, options.rs_exe.absolute(), options.rs_quality, options.rs_stage_only)
            return
        names = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "TextureMesh")
        mvs = {name: executable(name, tools / "openmvs-2.4.0-cpu/vc17/x64/Release") for name in names}
        reconstruct(work, colmap, mvs, options.depth_size, options.texture_size, options.dense_engine)
        cloud = work / ("dense/fused.ply" if options.dense_engine == "colmap" else "mvs/dense.ply")
        if not cloud.is_file():
            raise FileNotFoundError(f"Dense reconstruction did not write {cloud}")
        shutil.copyfile(cloud, work / "export/turva_dense_rhino.ply")


if __name__ == "__main__":
    main()
