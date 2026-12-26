"""Fine-tune control point clicks by image matching between neighbouring frames of a shot.

    python tools_cp_refine.py <in.csv> <out.csv> [max_move_px]

For every click in a video frame (<shot>_NNNN.jpg), the clicks of the same point in up to
4 nearby frames of the same shot are used: a 41x41 patch (local contrast, at 1920 px width)
around their click is searched in this frame within +-14 px of the own click (normalised cross
correlation, sub-pixel peak). Each good match (NCC > 0.8, clear peak) says where that
neighbour's clicked feature is in this frame. The refined click is the median of the own click
and these positions, if at least 2 neighbours agree within 2 px of each other. Moves larger
than max_move_px (default 8) are not applied (then the click is left as is and reported).
Single photos are left as they are. Writes out.csv in the same format plus out.csv.log.
"""
import collections
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_auto_cp import imread_u

S = 1920            # work width
R_P, R_S = 20, 14   # patch radius, search radius


def prep(path, cache):
    if path not in cache:
        I = imread_u(path)
        s = S / I.shape[1]
        g = cv2.cvtColor(cv2.resize(I, (S, int(round(I.shape[0] * s))), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        cache[path] = (g - cv2.GaussianBlur(g, (0, 0), 6), s)
        if len(cache) > 200:
            cache.pop(next(iter(cache)))
    return cache[path]


def match(src, us, vs, dst, ud, vd):
    """Where the feature at (us, vs) in src is in dst, searching around (ud, vd). None if unsure."""
    a, b = src[0], dst[0]
    us, vs, ud, vd = us * src[1], vs * src[1], ud * dst[1], vd * dst[1]
    ui, vi, ci, cj = int(round(us)), int(round(vs)), int(round(ud)), int(round(vd))
    if not (R_P <= ui < a.shape[1] - R_P and R_P <= vi < a.shape[0] - R_P):
        return None
    if not (R_P + R_S <= ci < b.shape[1] - R_P - R_S and R_P + R_S <= cj < b.shape[0] - R_P - R_S):
        return None
    patch = a[vi - R_P:vi + R_P + 1, ui - R_P:ui + R_P + 1]
    if patch.std() < 3:
        return None
    area = b[cj - R_P - R_S:cj + R_P + R_S + 1, ci - R_P - R_S:ci + R_P + R_S + 1]
    r = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (px, py) = cv2.minMaxLoc(r)
    if best < 0.8:
        return None
    r2 = r.copy()
    r2[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = -1
    if r2.max() > best - 0.06:
        return None
    dx = dy = 0.0
    if 0 < px < r.shape[1] - 1:
        l, c, rr = r[py, px - 1], r[py, px], r[py, px + 1]
        dx = 0.5 * (l - rr) / (l - 2 * c + rr + 1e-9)
    if 0 < py < r.shape[0] - 1:
        l, c, rr = r[py - 1, px], r[py, px], r[py + 1, px]
        dy = 0.5 * (l - rr) / (l - 2 * c + rr + 1e-9)
    mu = ci - R_S + px + dx + (us - ui)
    mv = cj - R_S + py + dy + (vs - vi)
    return mu / dst[1], mv / dst[1]


def main(inp, outp, max_move=8):
    max_move = float(max_move)
    rows = []
    for l in Path(inp).read_text(encoding="utf-8").splitlines():
        p = [q.strip() for q in l.split(",")]
        if len(p) >= 4:
            rows.append([p[0], p[1], float(p[2]), float(p[3])])
    groups = collections.defaultdict(list)            # (point, shot) -> row indices
    for i, (path, pt, u, v) in enumerate(rows):
        m = re.match(r"(.+)_(\d{4})$", Path(path).stem)
        if m:
            groups[(pt, m.group(1))].append((int(m.group(2)), i))
    cache, log, moved, kept, big = {}, [], 0, 0, 0
    new = [r[:] for r in rows]
    for (pt, shot), members in sorted(groups.items()):
        members.sort()
        for k, (fi, i) in enumerate(members):
            near = sorted(members[:k] + members[k + 1:], key=lambda t: abs(t[0] - fi))[:4]
            near = [t for t in near if abs(t[0] - fi) <= 12]
            if len(near) < 2:
                continue
            path, _, u, v = rows[i]
            dst = prep(path, cache)
            pos = []
            for fj, j in near:
                src = prep(rows[j][0], cache)
                m = match(src, rows[j][2], rows[j][3], dst, u, v)
                if m is not None:
                    pos.append(m)
            if len(pos) < 2:
                kept += 1
                continue
            P = np.array(pos)
            med = np.median(P, 0)
            agree = P[np.linalg.norm(P - med, axis=1) < 2.0 * max(1, 1 / dst[1])]
            if len(agree) < 2:
                kept += 1
                continue
            tgt = np.median(np.vstack([agree, [[u, v]]]), 0)
            d = float(np.hypot(tgt[0] - u, tgt[1] - v))
            if d > max_move:
                big += 1
                log.append(f"{pt}: {Path(path).name} would move {d:.1f} px, NOT changed (check by hand)")
                continue
            new[i][2], new[i][3] = float(tgt[0]), float(tgt[1])
            moved += 1
            if d > 2:
                log.append(f"{pt}: {Path(path).name} moved {d:.1f} px")
    with open(outp, "w", encoding="utf-8") as f:
        for path, pt, u, v in new:
            f.write(f"{path}, {pt}, {u:.2f}, {v:.2f}\n")
    Path(str(outp) + ".log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"{len(rows)} clicks: {moved} refined, {kept} no reliable match, {big} would move > {max_move} px (left)")


if __name__ == "__main__":
    main(*sys.argv[1:])
