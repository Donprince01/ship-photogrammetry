"""Control points for RealityScan from COLMAP cross-shot tracks.

    python tools_colmap_cps.py <colmap-text-model> <out.csv> [n_points]

RealityScan's own alignment leaves Turva in many components; COLMAP (ALIKED +
LightGlue) links the same frames into one model. Every COLMAP 3D point is seen
in several images with exact pixel positions, so a point seen across many
different shots is a ready-made control point. This picks n_points well-spread,
low-error points observed in as many different shots as possible and writes
their image measurements as CSV: image_file_name,point_name,x,y (pixels,
original images; COLMAP's 0,0 is the corner of the top-left pixel).
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def targeted(model, out, main_list, target_regex, n_points=12, min_main=2):
    """Control points only between one RealityScan component and selected images.

    main_list: text file with the images of the component to extend
    (shot/frame per line, e.g. from -exportXMPForSelectedComponent).
    target_regex: images to attach (e.g. aerial photos, helideck shots).
    Only measurements in those images are written, so the other components
    are left alone (forcing all components together warps the model).
    """
    import re

    model, n_points = Path(model), int(n_points)
    main = {Path(l.strip()).stem for l in Path(main_list).read_text(encoding="utf-8-sig").splitlines() if l.strip()}
    target = re.compile(target_regex)
    names, obs_xy = {}, {}
    lines = [l for l in (model / "images.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        f = lines[i].split(maxsplit=9)
        names[f[0]] = f[9].strip().replace("\\", "/")
        pts = lines[i + 1].split()
        obs_xy[f[0]] = [(float(pts[k]), float(pts[k + 1])) for k in range(0, len(pts), 3)]
    cands = []
    for l in (model / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        f = l.split()
        if float(f[7]) > 1.0:
            continue
        track = [(f[k], int(f[k + 1])) for k in range(8, len(f), 2)]
        keep = [(iid, p) for iid, p in track
                if Path(names[iid]).stem in main or target.search(names[iid])]
        n_main = sum(1 for iid, _ in keep if Path(names[iid]).stem in main)
        tgt = {names[iid].split("/")[0] for iid, _ in keep if target.search(names[iid])}
        if n_main >= min_main and tgt:
            cands.append((len(tgt), n_main, -float(f[7]), np.array(list(map(float, f[1:4]))), keep, tgt))
    cands.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    chosen = []
    span = np.ptp(np.array([c[3] for c in cands]), axis=0).max() if cands else 1
    for c in cands:   # spread in space: at least 5% of the extent apart
        if all(np.linalg.norm(c[3] - p[3]) > 0.05 * span for p in chosen):
            chosen.append(c)
        if len(chosen) == n_points:
            break
    rows, covered = [], Counter()
    for k, c in enumerate(chosen):
        for s in c[5]:
            covered[s] += 1
        for iid, p2d in c[4]:
            x, y = obs_xy[iid][p2d]
            rows.append(f"{Path(names[iid]).name},tcp{k + 1:02d},{x:.2f},{y:.2f}\n")
    Path(out).write_text("".join(rows), encoding="utf-8")
    print(f"{len(cands)} candidate points; chose {len(chosen)}, {len(rows)} measurements")
    print("target shots covered (points each):", dict(covered))


def main(model, out, n_points=40):
    model, n_points = Path(model), int(n_points)
    names, pose = {}, True
    lines = [l for l in (model / "images.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    obs_xy = {}
    for i in range(0, len(lines) - 1, 2):
        f = lines[i].split(maxsplit=9)
        iid, name = f[0], f[9].strip().replace("\\", "/")
        names[iid] = name
        pts = lines[i + 1].split()
        obs_xy[iid] = [(float(pts[k]), float(pts[k + 1]), pts[k + 2]) for k in range(0, len(pts), 3)]
    cands = []
    for l in (model / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        f = l.split()
        pid, xyz, err = f[0], np.array(list(map(float, f[1:4]))), float(f[7])
        track = [(f[k], int(f[k + 1])) for k in range(8, len(f), 2)]
        shots = Counter(names[iid].split("/")[0] for iid, _ in track)
        if err > 1.0 or len(shots) < 4:
            continue
        cands.append((len(shots), -err, pid, xyz, track))
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    # greedy: prefer points that add shots not yet covered, spread in space
    chosen, covered = [], Counter()
    pool = cands[:5000]
    span = np.ptp(np.array([c[3] for c in pool]), axis=0).max() if pool else 1
    while pool and len(chosen) < n_points:
        def score(c):
            shots = {names[iid].split("/")[0] for iid, _ in c[4]}
            new = sum(1 for s in shots if covered[s] < 3)
            near = min((np.linalg.norm(c[3] - p[3]) for p in chosen), default=span) / span
            return new * 2 + len(shots) + 5 * min(near, 0.2)
        best = max(pool, key=score)
        pool.remove(best)
        chosen.append(best)
        for s in {names[iid].split("/")[0] for iid, _ in best[4]}:
            covered[s] += 1
    rows = []
    for k, (nshots, _, pid, _, track) in enumerate(chosen):
        cp = f"cp{k + 1:02d}"
        for iid, p2d in track:
            x, y, _ = obs_xy[iid][p2d]
            rows.append(f"{Path(names[iid]).name},{cp},{x:.2f},{y:.2f}\n")
    Path(out).write_text("".join(rows), encoding="utf-8")
    shots_cov = len(covered)
    print(f"{len(chosen)} control points, {len(rows)} measurements, covering {shots_cov} shots")
    print("shots per point:", [c[0] for c in chosen])


if __name__ == "__main__":
    if sys.argv[1] == "targeted":   # targeted <model> <out.csv> <main_list.txt> <target_regex> [n]
        targeted(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
