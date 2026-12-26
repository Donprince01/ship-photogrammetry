"""Find shots whose geometry disagrees with the rest of an alignment.

    python tools_shot_consistency.py <align-work> [<model-dir>]

For every shot, takes the tie points that shot observes (>= 3 of its own
frames), puts them in ship coordinates (export/<ship>_report.json) and reports:
  - yaw: angle of the shot's main horizontal direction vs. the ship's X axis
    (a correctly placed side view lies along X; a rotated shot shows an angle),
  - how far its points lie from the points the other shots see (median distance
    to the nearest point of the other shots, in metres).
Shots with a large yaw or distance are candidates for REJECT_SHOTS.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config


def main(work, model=None):
    work = Path(work).absolute()
    model = Path(model) if model else work / "source" / "sparse" / "0"
    report = json.loads((work / "export" / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    R, t, s = np.asarray(report["rotation"]), np.asarray(report["translation"]), report["scale"]

    shot_of = {}
    pose = True
    for line in (model / "images.txt").open(encoding="utf-8"):
        if line.startswith("#"):
            continue
        if pose and line.strip():
            row = line.split(maxsplit=9)
            shot_of[int(row[0])] = row[9].strip().replace("\\", "/").split("/")[0]
        pose = not pose

    xyz, owners = [], []
    for line in (model / "points3D.txt").open(encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        row = line.split()
        if float(row[7]) > 2:
            continue
        counts = Counter(shot_of[int(i)] for i in row[8::2])
        xyz.append([float(v) for v in row[1:4]])
        owners.append({k for k, v in counts.items() if v >= 3})
    p = (np.asarray(xyz) @ R.T) * s + t

    by_shot = defaultdict(list)
    for i, own in enumerate(owners):
        for shot in own:
            by_shot[shot].append(i)

    voxel = 1.0
    keys = np.floor(p / voxel).astype(np.int64)
    offsets = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])

    def outside_fraction(idx):
        """Share of a shot's points with no other-shot point within ~1 voxel."""
        mask = np.ones(len(p), dtype=bool)
        mask[idx] = False
        occupied = set(map(tuple, keys[mask]))
        own = keys[idx]
        hit = np.zeros(len(own), dtype=bool)
        for o in offsets:
            hit |= np.fromiter((tuple(k) in occupied for k in own + o), bool, len(own))
        return float(1 - hit.mean())

    rows = []
    for shot, idx in sorted(by_shot.items()):
        idx = np.asarray(idx)
        if len(idx) < 50:
            continue
        q = p[idx]
        xy = q[:, :2] - np.median(q[:, :2], axis=0)
        vals, vecs = np.linalg.eigh(np.cov(xy.T))
        major = vecs[:, np.argmax(vals)]
        yaw = np.degrees(np.arctan2(major[1], major[0]))
        yaw = (yaw + 90) % 180 - 90
        elong = float(np.sqrt(vals.max() / max(vals.min(), 1e-12)))
        rows.append((shot, len(idx), yaw, elong, outside_fraction(idx)))
    print(f"{'shot':28s} {'points':>7s} {'yaw':>6s} {'elong':>6s} {'outside':>8s}")
    for shot, n, yaw, elong, out in sorted(rows, key=lambda r: -r[4]):
        flag = "  <-- check" if (abs(yaw) > 8 and elong > 2) or out > 0.3 else ""
        print(f"{shot:28s} {n:7d} {yaw:6.1f} {elong:6.1f} {out:8.0%}{flag}")


if __name__ == "__main__":
    main(*sys.argv[1:])
