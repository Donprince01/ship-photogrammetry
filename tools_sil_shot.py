"""Camera poses for a whole shot from the ship masks alone (no start pose needed).

    python tools_sil_shot.py <out-dir> <shot> [<shot> ...]

For shots that share no tie points with the posed footage and have no control
points. Per shot:

1. Key frame: the frame whose mask is largest without touching the left/right image
   border (whole ship in view).
2. Global search on the key frame: camera looking at the ship from every azimuth
   (15 deg steps), elevations 2..45 deg and focal lengths f35 24..400; distance set so
   the hull's projected length matches the mask's, view turned so the centroids match.
   The best candidates (after a short refine) get the full refine
   (tools_silhouette_pose.refine); the best wins. The runner-up and its cost are
   printed: a close runner-up with a different azimuth is an ambiguous fit.
3. Tracking: from the key frame forwards and backwards, each frame refined from its
   neighbour's pose.

Writes out-dir/<shot>/<stem>.xmp (tools_pnp_priors format, absolute Rhino frame,
metres), out-dir/<shot>/fit.csv and out-dir/<shot>/check.jpg (hull outline in red on
six frames of the shot).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_icp import read_obj, sample_surface
from tools_pnp_priors import XMP
from tools_silhouette_pose import SCALE, cost, refine, silhouette

WORK = Path(__file__).parent / "work-rs-data2"
TARGET = np.array([48.0, 0.0, 9.0])


def look_at(C, T):
    z = (T - C) / np.linalg.norm(T - C)
    up = np.array([0.0, 0.0, 1.0])
    y = -(up - up.dot(z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.vstack([x, y, z])


def mask(img):
    M = cv2.imread(str(img) + ".mask.png", 0)
    h, w = M.shape
    return cv2.resize(M, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA) > 127, w, h


def project(P, R, C, f35, w, h):
    Xc = (R @ (P - C).T).T
    f = f35 / 36 * max(w, h)
    return np.c_[Xc[:, 0] / Xc[:, 2] * f + w / 2, Xc[:, 1] / Xc[:, 2] * f + h / 2], Xc[:, 2]


def key_frame(frames):
    best, score = frames[len(frames) // 2], -1
    for img in frames:
        M, _, _ = mask(img)
        cols = np.where(M.any(0))[0]
        if not len(cols):
            continue
        touches = cols[0] <= 1 or cols[-1] >= M.shape[1] - 2
        s = M.sum() * (0.2 if touches else 1.0)
        if s > score:
            best, score = img, s
    return best


def initial(P, M, w, h):
    ys, xs = np.nonzero(M)
    mw = (xs.max() - xs.min() + 1) * SCALE
    mc = np.array([xs.mean(), ys.mean()]) * SCALE + SCALE / 2
    cands = []
    for az in np.radians(np.arange(0, 360, 15)):
        for el in np.radians([2, 6, 12, 22, 35, 45]):
            d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            for f35 in (24, 40, 70, 120, 200, 400):
                C = TARGET + 200 * d
                R = look_at(C, TARGET)
                uv, z = project(P, R, C, f35, w, h)
                pw = np.ptp(uv[:, 0])
                dist = 200 * pw / mw
                C = TARGET + dist * d
                R = look_at(C, TARGET)
                uv, z = project(P, R, C, f35, w, h)
                if (z < 1).any():
                    continue
                R = fix_rot(R, C, mc, P, f35, w, h)
                S, o = silhouette(P, R, C, f35, w, h)
                cands.append((cost(S, M, o), np.degrees(az), np.degrees(el), R, C, f35))
    cands.sort(key=lambda c: c[0])
    return cands


def fix_rot(R, C, mc, P, f35, w, h):
    """Turn the camera so the projected hull centroid lands on the mask centroid."""
    f = f35 / 36 * max(w, h)
    off = lambda R: np.linalg.norm(mc - project(P, R, C, f35, w, h)[0].mean(0))
    for _ in range(3):
        du, dv = (mc - project(P, R, C, f35, w, h)[0].mean(0)) / f
        dR = cv2.Rodrigues(np.array([-np.arctan(dv), np.arctan(du), 0.0]))[0]
        R = min((dR @ R, dR.T @ R), key=off)
    return R


def key_pose(P, frames, name=""):
    """Global search on the shot's key frame -> (key frame, cost, R, C, f35)."""
    kf = key_frame(frames)
    M, w, h = mask(kf)
    ys, xs = np.nonzero(M)
    mc = np.array([xs.mean(), ys.mean()]) * SCALE + SCALE / 2
    cands = initial(P, M, w, h)
    # re-aim the top candidates properly, then short refine, then full refine of the best few
    short = []
    seen = []
    for c0, az, el, R, C, f35 in cands[:200]:
        if any(abs((az - a + 180) % 360 - 180) < 20 and abs(el - e) < 8 for a, e in seen):
            continue
        seen.append((az, el))
        R = fix_rot(R, C, mc, P, f35, w, h)
        S, o = silhouette(P, R, C, f35, w, h)
        short.append((cost(S, M, o), az, el, R, C, f35))
        if len(seen) >= 12:
            break
    short.sort(key=lambda c: c[0])
    full = []
    for c0, az, el, R, C, f35 in short[:6]:
        c1, R1, C1, f1 = refine(P, M, R, C, f35, w, h)
        c2, R2, C2, f2 = refine(P, M, R1, C1, f1, w, h)
        full.append((c2, az, el, R2, C2, f2))
    full.sort(key=lambda c: c[0])
    best = full[0]
    print(f"{name}: key frame {kf.stem}, best cost {best[0]:.3f} (az {best[1]:.0f} el {best[2]:.0f}, "
          f"f35 {best[5]:.0f}, C {best[4].round(1)}); runner-up {full[1][0]:.3f} (az {full[1][1]:.0f} "
          f"el {full[1][2]:.0f})", flush=True)
    return kf, best[0], best[3], best[4], best[5]


def check_sheet(P, poses, out_jpg):
    """Hull outline in red on up to six of the posed frames. poses: img -> (cost, R, C, f35)."""
    tiles = []
    posed = list(poses)
    for img in [posed[int(i)] for i in np.linspace(0, len(posed) - 1, min(6, len(posed)))]:
        c1, R, C, f = poses[img]
        I = cv2.imread(str(img))
        h, w = I.shape[:2]
        S, _ = silhouette(P, R, C, f, w, h)
        S = cv2.resize(S, (w, h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(S, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(I, cnts, -1, (0, 0, 255), max(2, w // 640))
        cv2.putText(I, f"{img.stem} {c1:.3f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, w / 1280, (0, 255, 255), 2)
        tiles.append(cv2.resize(I, (640, 360)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out_jpg), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


def solve_shot(P, frames, out):
    out.mkdir(parents=True, exist_ok=True)
    kf, c0, R0, C0, f0 = key_pose(P, frames, out.name)
    poses = {kf: (c0, R0, C0, f0)}
    k = frames.index(kf)
    for order in (frames[k + 1:], frames[:k][::-1]):
        prev = poses[kf][1:]
        for img in order:
            M, w, h = mask(img)
            if M.sum() < 50:
                continue
            c1, R, C, f = refine(P, M, *prev, w, h)
            poses[img] = (c1, R, C, f)
            prev = (R, C, f)
    rows = []
    for img in frames:
        if img not in poses:
            continue
        c1, R, C, f = poses[img]
        rows.append(f"{img.stem},{c1:.4f},{C[0]:.3f},{C[1]:.3f},{C[2]:.3f},{f:.2f}\n")
        (out / f"{img.stem}.xmp").write_text(XMP.format(
            f35=f"{f:.3f}", R=" ".join(f"{v:.12f}" for v in R.ravel()),
            C=" ".join(f"{v:.6f}" for v in C)), encoding="utf-8")
    (out / "fit.csv").write_text("stem,cost,x,y,z,f35\n" + "".join(rows), encoding="utf-8")
    check_sheet(P, {i: poses[i] for i in frames if i in poses}, out / "check.jpg")
    costs = [p[0] for p in poses.values()]
    print(f"{out.name}: {len(poses)}/{len(frames)} frames posed, median cost {np.median(costs):.3f}", flush=True)


def main(out_dir, *shots):
    V, F = read_obj(Path(__file__).parent / "cc" / "turva_hull_rhino.obj")
    P = sample_surface(V, F, 40000, np.random.default_rng(0))
    P = P[P[:, 2] > 4.5]
    for shot in shots:
        frames = sorted((WORK / "input" / shot).glob(f"{shot}_*.jpg"))
        solve_shot(P, frames, Path(out_dir) / shot)


if __name__ == "__main__":
    main(*sys.argv[1:])
