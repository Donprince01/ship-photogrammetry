"""Diagnostic: align every shot on its own and measure whether it reconstructs a hull.

  metashape.exe -r step4_pershot.py        (run_in_vm.ps1 style: TURVA_WORK, TURVA_QUIT)

Each shot gets its own chunk in <work>/pershot.psx with a restricted lens model
(f, cx, cy, k1 only), so short video shots cannot "explain away" depth with
distortion terms. Results:
  <work>/pershot.log        one line per shot
  <work>/pershot.json       per shot: aligned frames, points, PCA extents, points (sampled)
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent / "ms_pylib"))
import numpy as np  # noqa: E402

import config  # noqa: E402

os.environ.setdefault("agisoft_LICENSE", config.METASHAPE_LICENSE_DIR)
import Metashape  # noqa: E402

FIXED = ["K2", "K3", "K4", "P1", "P2", "B1", "B2"]   # only f, cx, cy, k1 are fitted


def log(*a):
    print(*a, flush=True)


def shot_chunk(doc, shot, frames):
    ch = doc.addChunk()
    ch.label = shot
    ch.addPhotos([str(config.FRAME_DIR / shot / f) for f in frames], load_reference=False)
    s = ch.cameras[0].sensor
    for c in ch.cameras:
        c.sensor = s
    s.label = shot
    s.fixed_params = FIXED
    ch.generateMasks(path=str(config.MASK_DIR / shot / "{filename}_mask.png"),
                     masking_mode=Metashape.MaskingModeFile, cameras=ch.cameras)
    ch.matchPhotos(downscale=1, generic_preselection=True, reference_preselection=False,
                   filter_mask=True, mask_tiepoints=False, filter_stationary_points=True,
                   keypoint_limit=config.KEYPOINT_LIMIT, tiepoint_limit=config.TIEPOINT_LIMIT,
                   keep_keypoints=False, guided_matching=True)
    ch.alignCameras(adaptive_fitting=False)
    if any(c.transform is not None for c in ch.cameras):
        ch.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_k1=True, fit_k2=False,
                           fit_k3=False, fit_k4=False, fit_p1=False, fit_p2=False,
                           fit_b1=False, fit_b2=False)
    return ch


def measure(ch):
    cams = [c for c in ch.cameras if c.transform is not None]
    res = {"frames": len(ch.cameras), "aligned": len(cams)}
    if not cams or ch.tie_points is None:
        return res
    P = np.array([[p.coord[0] / p.coord[3], p.coord[1] / p.coord[3], p.coord[2] / p.coord[3]]
                  for p in ch.tie_points.points if p.valid])
    res["points"] = len(P)
    if len(P) < 50:
        return res
    c = np.median(P, 0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    L = (P - c) @ vt.T
    lo, hi = np.percentile(L, 1, 0), np.percentile(L, 99, 0)
    e = hi - lo
    # camera distance to the point cloud, relative to object size: degenerate shots
    # often put all points at nearly the same depth
    C = np.array([list(cm.center) for cm in cams])
    dist = np.median(np.linalg.norm(C - c, axis=1))
    # depth spread of points seen from the median camera direction
    res.update({
        "extent": e.round(4).tolist(),
        "L_B": float(e[0] / e[1]), "L_H": float(e[0] / e[2]), "B_H": float(e[1] / e[2]),
        "cam_dist_over_L": float(dist / e[0]),
        "cam_path_over_L": float(np.ptp(C @ vt[0]) / e[0]),
        "f": float(cams[0].sensor.calibration.f),
        "pts_pca": L[np.random.default_rng(0).choice(len(L), min(4000, len(L)), replace=False)]
                   .round(4).tolist(),
    })
    return res


def main():
    work = config.WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "pershot.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = logf
    results = {}
    try:
        log(f"[pershot] started {time.strftime('%H:%M:%S')}, fixed lens params {FIXED}")
        manifest = json.loads(config.MANIFEST.read_text())
        doc = Metashape.Document()
        doc.save(str(work / "pershot.psx"))
        for shot, frames in manifest.items():
            if shot in config.REJECT_SHOTS or len(frames) < 3:
                continue
            t = time.time()
            try:
                ch = shot_chunk(doc, shot, frames)
                r = measure(ch)
            except Exception as e:
                r = {"frames": len(frames), "aligned": 0, "error": str(e)}
            r["seconds"] = round(time.time() - t)
            results[shot] = r
            summary = {k: (round(v, 2) if isinstance(v, float) else v)
                       for k, v in r.items() if k != "pts_pca"}
            log(f"[pershot] {shot}: {summary}")
            doc.save()
            (work / "pershot.json").write_text(json.dumps(results))
        log(f"[pershot] finished {time.strftime('%H:%M:%S')}")
    except BaseException:
        traceback.print_exc()
        log("[pershot] FAILED")
    finally:
        logf.flush()
        if os.environ.get("TURVA_QUIT") == "1":
            Metashape.app.quit()


main()
