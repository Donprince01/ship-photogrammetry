"""Turva control-point reconstruction with guarded camera-network refinement."""
import json
import re
import subprocess

import cv2
import numpy as np

from step4_colmap import run
from step4_control_mesh import error_at, main, seed_model


def read_poses(model):
    poses = {}
    lines = [line for line in (model / "images.txt").read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    for line in lines[::2]:
        fields = line.split(maxsplit=9)
        w, x, y, z = np.asarray(fields[1:5], dtype=float)
        vector = np.array([x, y, z])
        magnitude = np.linalg.norm(vector)
        rotation = cv2.Rodrigues(vector * (2*np.arctan2(magnitude, w)/magnitude)
                                 if magnitude else vector)[0]
        shift = np.asarray(fields[5:8], dtype=float)
        poses[fields[9]] = (rotation, -rotation.T @ shift)
    return poses


def similarity(source, target):
    """Fit target = scale * rotation @ source + translation."""
    center_source, center_target = source.mean(0), target.mean(0)
    x, y = source-center_source, target-center_target
    if np.linalg.svd(x, compute_uv=False)[1] < .05 or np.linalg.svd(y, compute_uv=False)[1] < .05:
        raise ValueError("Camera centers have too little lateral baseline to anchor refinement")
    u, singular, vt = np.linalg.svd(y.T @ x)
    signs = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = (u*signs) @ vt
    scale = float(singular @ signs / np.sum(x*x))
    return scale, rotation, center_target - scale*rotation @ center_source


def measure(poses, clicks, points):
    scores = {}
    for image, (_, _, calibration, rotation, shift) in poses.items():
        marks = clicks.get(image.casefold(), {})
        if len(marks) < 4:
            continue
        coords = np.asarray([points[label] for label in marks])
        pixels = np.asarray(list(marks.values()))
        scores[image] = float(np.median(np.minimum(
            error_at(coords, pixels, rotation, shift, calibration), 50)))
    return scores


def point_count(colmap, work, model, name):
    ply = work / name
    run(colmap, "model_converter", "--input_path", model, "--output_path", ply, "--output_type", "PLY")
    with ply.open("rb") as file:
        match = re.search(rb"element vertex (\d+)", file.read(4096))
    return int(match.group(1)) if match else 0


def refine(work, colmap, sparse, poses, clicks, points):
    report = {"accepted": False}
    selected = sparse
    before = measure(poses, clicks, points)
    try:
        if len(before) < 3:
            raise ValueError("Need control observations on at least three cameras")
        adjusted = work / "network-adjusted"
        adjusted.mkdir()
        run(colmap, "bundle_adjuster", "--input_path", sparse, "--output_path", adjusted,
            "--BundleAdjustment.refine_focal_length", 0,
            "--BundleAdjustment.refine_principal_point", 0,
            "--BundleAdjustment.refine_extra_params", 0,
            "--BundleAdjustment.refine_sensor_from_rig", 0,
            "--BundleAdjustmentCeres.max_num_iterations", 50)
        model = work / "network-text"
        model.mkdir()
        run(colmap, "model_converter", "--input_path", adjusted, "--output_path", model, "--output_type", "TXT")
        proposed = read_poses(model)
        if set(proposed) != set(poses):
            raise ValueError("Network adjustment changed the camera set")
        old_centers = np.asarray([-poses[name][3].T @ poses[name][4] for name in poses])
        new_centers = np.asarray([proposed[name][1] for name in poses])
        scale, anchor, offset = similarity(new_centers, old_centers)
        moves = np.linalg.norm((new_centers @ anchor.T)*scale + offset-old_centers, axis=1)
        report.update(anchor_scale=scale, max_camera_move_m=float(np.max(moves)))
        if not .8 <= scale <= 1.25 or np.max(moves) > 10:
            raise ValueError("Network adjustment moved too far from the Rhino camera frame")
        candidate = {}
        for name, (width, height, calibration, old_rotation, _) in poses.items():
            rotation, center = proposed[name]
            rotation = rotation @ anchor.T
            angle = np.degrees(np.arccos(np.clip((np.trace(rotation @ old_rotation.T)-1)/2, -1, 1)))
            if angle > 8:
                raise ValueError(f"{name} rotated by more than eight degrees")
            candidate[name] = (width, height, calibration, rotation, -rotation @ (scale*anchor@center+offset))
        after = measure(candidate, clicks, points)
        report.update(cameras_checked=len(before), median_px_before=float(np.median(list(before.values()))),
                      median_px_after=float(np.median(list(after.values()))))
        if np.mean(list(after.values())) >= np.mean(list(before.values())) - .15:
            raise ValueError("Network adjustment did not improve mean per-camera control error by 0.15 px")
        if max(after[name]-error for name, error in before.items()) > 2.5:
            raise ValueError("A camera's median control error worsened by more than 2.5 px")
        seed = work / "network-seed"
        database = work / "features.db"
        seed_model(database, seed, candidate)
        refined = work / "sparse-network"
        refined.mkdir()
        run(colmap, "point_triangulator", "--database_path", database, "--image_path", work / "images",
            "--input_path", seed, "--output_path", refined, "--refine_intrinsics", 0)
        baseline = point_count(colmap, work, sparse, "fixed-preview.ply")
        final = point_count(colmap, work, refined, "network-preview.ply")
        if final < max(10, .75*baseline):
            raise ValueError("Network camera solution lost too many triangulated points")
        report.update(accepted=True, sparse_points_before=baseline, sparse_points_after=final)
        selected = refined
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        report["reason"] = str(error)
    (work / "network-alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Network refinement: {report}", flush=True)
    return selected


if __name__ == "__main__":
    main(refine)
