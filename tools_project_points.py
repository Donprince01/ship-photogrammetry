"""Suggest missing control points on photos that have a BA camera, by projecting the photo-solved points.

    python tools_project_points.py --folder port --labels 0 6 15 --out clicks_auto_port.csv
                                   [--ba work-rs-data2/control-mesh-ba3] [--side port|stbd]

A point is only suggested when
  * the photo's camera reproduces the photo's own clicks well (>= 6 clicks, median <= max(4 px, 0.5% of width)),
  * the point is not clicked on that photo yet, lands inside the frame and on the ship mask,
  * the camera is on the asked side of the ship (Rhino Y > 0 is port).
clicks_manual.csv is only read. Check images go to <out>_check/.
"""
import argparse, csv, ntpath
from pathlib import Path
import cv2
import numpy as np
import config


def quat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ba", type=Path, default=config.ROOT / "work-rs-data2/control-mesh-ba3")
    ap.add_argument("--side", choices=["port", "stbd"], default="port")
    ap.add_argument("--front", nargs="*", default=[], help="points on a forward-facing face: only when the camera sees that face (camera ahead of the point by > 50%% of the distance, and the front points at least 2%% of the width apart)")
    o = ap.parse_args()
    labels = [f"point {l}" for l in o.labels]
    front = {f"point {l}" for l in o.front}
    with (o.ba / "ba-points.csv").open(encoding="utf-8") as f:
        X = {r["point"]: np.array([float(r["x"]), float(r["y"]), float(r["z"])]) for r in csv.DictReader(f)}
    cams = {}
    for l in (o.ba / "seed/cameras.txt").read_text(encoding="utf-8").splitlines():
        p = l.split()
        if p and p[0] != "#": cams[p[0]] = (int(p[2]), int(p[3]), *map(float, p[4:8]))
    poses = {}
    for l in (o.ba / "seed/images.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        p = l.split()
        if len(p) >= 10 and p[0] != "#":
            poses[p[9].casefold()] = (quat(list(map(float, p[1:5]))), np.array(list(map(float, p[5:8]))), cams[p[8]])
    clicks = {}
    with (config.ROOT / "work-rs-data2/points_tool/clicks_manual.csv").open(encoding="utf-8-sig", newline="") as f:
        for path, label, u, v in csv.reader(f, skipinitialspace=True):
            clicks.setdefault(ntpath.basename(path).casefold(), {})[label.strip()] = (path, float(u), float(v))

    def project(pose, P):
        R, t, (w, h, f, cx, cy, k) = pose
        c = R @ P + t
        if c[2] <= 0: return None
        a, b = c[0] / c[2], c[1] / c[2]; r = 1 + k * (a * a + b * b)
        return np.array([f * a * r + cx - .5, f * b * r + cy - .5])     # COLMAP pixel centres -> click pixels

    check = o.out.with_name(o.out.stem + "_check"); check.mkdir(exist_ok=True)
    rows, n_photo, skipped = [], 0, {"no camera": 0, "few clicks": 0, "camera fits clicks badly": 0, "other side": 0}
    by_angle = config.ROOT / "work-rs-data2/by_angle"
    for folder in o.folder:
        for img in sorted((by_angle / folder).iterdir()):
            if img.suffix.casefold() not in {".jpg", ".jpeg", ".png"} or ".mask." in img.name: continue
            key = img.name.casefold(); pose = poses.get(key)
            if pose is None: skipped["no camera"] += 1; continue
            have = clicks.get(key, {})
            res = [np.hypot(*(project(pose, X[l]) - (u, v))) for l, (_, u, v) in have.items()
                   if l in X and project(pose, X[l]) is not None]
            w, h = pose[2][:2]
            if len(res) < 6: skipped["few clicks"] += 1; continue
            if np.median(res) > max(4., .005 * w): skipped["camera fits clicks badly"] += 1; continue
            C = -pose[0].T @ pose[1]
            if (C[1] > 0) != (o.side == "port"): skipped["other side"] += 1; continue
            mp = img.with_name(img.name + ".mask.png")
            m = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
            path = next(iter(have.values()))[0]
            added = []
            for l in labels:
                if l in have or l not in X: continue
                if l in front:
                    d = C - X[l]
                    if d[0] < .5 * np.linalg.norm(d): continue
                q = project(pose, X[l])
                if q is None or not (.01 * w <= q[0] < .99 * w and .01 * h <= q[1] < .99 * h): continue
                if m is not None and m[int(q[1]), int(q[0])] == 0: continue
                rows.append((path, l, f"{q[0]:.2f}", f"{q[1]:.2f}")); added.append((l, q))
            fq = [q for l, q in added if l in front]
            if len(fq) >= 2 and min(np.hypot(*(a - b)) for i, a in enumerate(fq) for b in fq[i+1:]) < .02 * w:
                drop = {l for l, q in added if l in front}
                rows = [r for r in rows if not (r[0] == path and r[1] in drop)]; added = [a for a in added if a[0] not in drop]
            if added:
                n_photo += 1
                im = cv2.imdecode(np.fromfile(str(img), np.uint8), cv2.IMREAD_COLOR)
                for l, (_, u, v) in have.items():
                    cv2.drawMarker(im, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
                for l, q in added:
                    cv2.drawMarker(im, (int(q[0]), int(q[1])), (0, 165, 255), cv2.MARKER_CROSS, 20, 2)
                    cv2.putText(im, l[6:], (int(q[0]) + 6, int(q[1]) - 6), 0, .7, (0, 165, 255), 2)
                cv2.imencode(".jpg", im)[1].tofile(str(check / f"{img.stem}_{folder}.jpg"))
    with o.out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    from collections import Counter
    print(f"{len(rows)} suggestions on {n_photo} photos -> {o.out}")
    print("per point:", dict(sorted(Counter(r[1] for r in rows).items(), key=lambda x: int(x[0][6:]))))
    print("photos skipped:", skipped)


if __name__ == "__main__":
    main()
