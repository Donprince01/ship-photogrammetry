"""Add clicks to frames that don't have them yet, by tracking existing clicks within a video shot.

    python tools_cp_propagate.py <project.rsproj> <in.csv> <out.csv> [points comma list | all] [reach]

For every click in a video frame <shot>_NNNN.jpg, the project's other frames of the same shot
within <reach> frame numbers (default 6) that have no click for that point get one when:
  - the frames are first lined up by a global shift (phase correlation, 960 px),
  - the 41x41 patch around the click (local contrast, 1920 px) is found within +-24 px of the
    shifted position with NCC > 0.85 and a clear peak,
  - tracking that position back lands within 1.5 px of the original click (forward-backward check),
  - several source clicks that propose a position for the same frame agree within 2 px (their
    median is used); a single source is accepted only with NCC > 0.92.
Images switched off as duplicates (aerial_reardeck_all / onboard_bow_all copies of input/ files)
are skipped. Writes out.csv (all old clicks + new ones) and out.csv.log.
"""
import collections
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_auto_cp import imread_u
import tools_cp_refine as R

R_P, R_S = 20, 24


def small(path, cache):
    k = ("s", path)
    if k not in cache:
        g = cv2.cvtColor(imread_u(path), cv2.COLOR_BGR2GRAY).astype(np.float32)
        s = 960 / g.shape[1]
        cache[k] = (cv2.resize(g, (960, int(round(g.shape[0] * s)))), s)
    return cache[k]


def shift(pa, pb, cache):
    """Global (dx, dy) in original pixels of pb relative to pa."""
    a, sa = small(pa, cache)
    b, sb = small(pb, cache)
    if a.shape != b.shape:
        return None
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    if resp < 0.05:
        return None
    return dx / sb, dy / sb


def track(src, u, v, dst, u0, v0):
    old = R.R_P, R.R_S
    R.R_P, R.R_S = R_P, R_S
    try:
        m = R.match(src, u, v, dst, u0, v0)
    finally:
        R.R_P, R.R_S = old
    return m


def ncc_at(src, u, v, dst, ud, vd):
    a, b = src[0], dst[0]
    ui, vi = int(round(u * src[1])), int(round(v * src[1]))
    ci, cj = int(round(ud * dst[1])), int(round(vd * dst[1]))
    pa = a[vi - R_P:vi + R_P + 1, ui - R_P:ui + R_P + 1]
    pb = b[cj - R_P:cj + R_P + 1, ci - R_P:ci + R_P + 1]
    if pa.shape != pb.shape or pa.size == 0:
        return 0.0
    return float(cv2.matchTemplate(pb, pa, cv2.TM_CCOEFF_NORMED)[0, 0])


def main(proj, inp, outp, points="all", reach=6):
    reach = int(reach)
    t = Path(proj).read_text(encoding="utf-8")
    base = Path(proj).parent
    files = [(base / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    names = collections.Counter(f.name for f in files)
    usable = [f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()]
    frames = collections.defaultdict(dict)            # shot -> {index: path}
    for f in usable:
        m = re.match(r"(.+)_(\d{4})$", f.stem)
        if m:
            frames[m.group(1)][int(m.group(2))] = f
    rows = []
    for l in Path(inp).read_text(encoding="utf-8").splitlines():
        p = [q.strip() for q in l.split(",")]
        if len(p) >= 4:
            rows.append([p[0], p[1], float(p[2]), float(p[3])])
    want = None if points == "all" else {f"point {x.strip()}" for x in points.split(",")}
    have = {(Path(r[0]).name.lower(), r[1]) for r in rows}
    props = collections.defaultdict(list)             # (point, target path) -> [(u, v, ncc, src)]
    cache, log = {}, []
    for path, pt, u, v in rows:
        if want and pt not in want:
            continue
        m = re.match(r"(.+)_(\d{4})$", Path(path).stem)
        if not m:
            continue
        shot, idx = m.group(1), int(m.group(2))
        sp = Path(path)
        for j, tp in frames.get(shot, {}).items():
            if j == idx or abs(j - idx) > reach or (tp.name.lower(), pt) in have:
                continue
            sh = shift(sp, tp, cache)
            if sh is None:
                continue
            src, dst = R.prep(sp, cache), R.prep(tp, cache)
            fw = track(src, u, v, dst, u + sh[0], v + sh[1])
            if fw is None:
                continue
            bw = track(dst, fw[0], fw[1], src, u, v)
            if bw is None or np.hypot(bw[0] - u, bw[1] - v) > 1.5 / src[1] * 1.0:
                continue
            props[(pt, tp)].append((fw[0], fw[1], ncc_at(src, u, v, dst, fw[0], fw[1]), sp.name))
    added = collections.Counter()
    for (pt, tp), P in sorted(props.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        A = np.array([[p[0], p[1]] for p in P])
        med = np.median(A, 0)
        agree = [p for p in P if np.hypot(p[0] - med[0], p[1] - med[1]) < 2.0]
        if len(agree) >= 2 or (len(P) == 1 and P[0][2] > 0.92):
            uv = np.median(np.array([[p[0], p[1]] for p in agree]), 0)
            rows.append([str(tp).replace("/", "\\"), pt, float(uv[0]), float(uv[1])])
            added[pt] += 1
            log.append(f"{pt}: + {tp.name} from {', '.join(p[3] for p in agree)}")
    with open(outp, "w", encoding="utf-8") as f:
        for path, pt, u, v in rows:
            f.write(f"{path}, {pt}, {u:.2f}, {v:.2f}\n")
    Path(str(outp) + ".log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"{sum(added.values())} clicks added:", dict(sorted(added.items(), key=lambda kv: int(kv[0].split()[-1]))))


if __name__ == "__main__":
    main(*sys.argv[1:])
