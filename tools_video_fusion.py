"""Fuse each source video separately and compare their hull geometry.

    python tools_video_fusion.py <dense-work>   (e.g. work-dense-full3, after patch_match)

For every video: fuse only its depth maps, put the points in ship coordinates
and report the yaw of its main horizontal direction, its median offset in Y
(across the ship) and Z, and its beam per 10 m slice. A video that is rotated
or shifted against the others is what doubles the hull outline.
"""
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
from tools_dense_check import read_ply


def main(work):
    work = Path(work).absolute()
    dense = work / "dense"
    stereo = dense / "stereo"
    report = json.loads((work / "export" / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    R, t, s = np.asarray(report["rotation"]), np.asarray(report["translation"]), report["scale"]
    cfg = stereo / "fusion.cfg"
    backup = stereo / "fusion.all.cfg"
    if not backup.exists():
        shutil.copy2(cfg, backup)
    names = backup.read_text(encoding="utf-8").split()
    by_video = defaultdict(list)
    for n in names:
        by_video[re.sub(r"_s\d+$", "", n.split("/")[0])].append(n)
    colmap = config.TOOLS_DIR / "colmap-4.2.1" / "bin" / "colmap.exe"
    out_dir = dense / "per_video"
    out_dir.mkdir(exist_ok=True)
    rows = []
    try:
        for video, imgs in sorted(by_video.items()):
            ply = out_dir / f"{video}.ply"
            if not ply.exists():
                cfg.write_text("\n".join(imgs) + "\n", encoding="ascii")
                subprocess.run([str(colmap), "stereo_fusion", "--workspace_path", str(dense),
                                "--input_type", "geometric", "--output_path", str(ply),
                                "--StereoFusion.max_image_size", "1920",
                                "--StereoFusion.min_num_pixels", "2",
                                "--StereoFusion.mask_path", str(work / "fusion-masks")],
                               check=True, capture_output=True)
            p = (read_ply(ply) @ R.T) * s + t
            if len(p) < 1000:
                rows.append((video, len(imgs), len(p), None))
                continue
            xy = p[:, :2] - np.median(p[:, :2], axis=0)
            vals, vecs = np.linalg.eigh(np.cov(xy.T))
            major = vecs[:, np.argmax(vals)]
            yaw = (np.degrees(np.arctan2(major[1], major[0])) + 90) % 180 - 90
            widths = []
            for start in np.arange(-50, 50, 10.0):
                sel = (p[:, 0] >= start) & (p[:, 0] < start + 10)
                if sel.sum() > 300:
                    a, b = np.percentile(p[sel, 1], [2, 98])
                    widths.append(f"{b - a:4.1f}")
                else:
                    widths.append("  - ")
            rows.append((video, len(imgs), len(p),
                         (yaw, float(np.median(p[:, 1])), float(np.median(p[:, 2])),
                          float(np.ptp(np.percentile(p[:, 0], [1, 99]))), widths)))
    finally:
        shutil.copy2(backup, cfg)
    print(f"{'video':20s} {'imgs':>4s} {'points':>8s} {'yaw':>6s} {'medY':>6s} {'medZ':>6s} {'lenX':>6s}  beam per 10 m slice (x=-50..50)")
    for video, n, npts, d in rows:
        if d is None:
            print(f"{video:20s} {n:4d} {npts:8d}  (too few points)")
            continue
        yaw, my, mz, lx, widths = d
        print(f"{video:20s} {n:4d} {npts:8d} {yaw:6.1f} {my:6.1f} {mz:6.1f} {lx:6.1f}  {' '.join(widths)}")


if __name__ == "__main__":
    main(sys.argv[1])
