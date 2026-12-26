"""Control points on sharp ship details, measured by image matching (not by projection).

    python tools_feature_gcp.py <out-gcp-dir> <priors-dir> <shot> [<shot> ...]

Points: corners of high-contrast details on v7 (bridge windows, letters and text,
the towwire arrestor curves, helideck markings ...). v7 is drawn with ~16 of the
frames' cameras; strong corners in those renders are traced back onto the mesh, and
3D spots found in at least 3 renders (within 0.15 m) become the control points.

Measurements: for every frame with a prior camera, v7 is drawn with that camera (960
px wide), the whole frame is first shifted onto the render (ECC translation), then each
visible point's 21x21 patch in the render is searched in the frame within +-20 px
(normalised cross correlation, sub-pixel peak). A match counts when the correlation is
> MIN_NCC and clearly better than the next peak; then PnP RANSAC over the frame's
matches (3 px at 960) removes the rest. Frames with fewer than 8 good points get none.
Writes out-gcp-dir/gcp.csv (point,x,y,z) and measurements.csv (image,point,x,y at the
image's own size), the same format as tools_gcp_from_hull.py, plus check_<shot>.jpg.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_auto_cp import imread_u
from tools_deck_check import read_textured
from tools_gcp_from_hull import read_cam
from tools_render_match import render

ROOT = Path(__file__).parent
WORK = ROOT / "work-rs-data2"
V7 = WORK / "gcp_deckcam/run1/retex/turva_deckcam_v7_mm.obj"
W = 960
MIN_NCC = 0.75
R_PATCH, R_SEARCH = 10, 20


def ray_hit(V, F, tri, R, C, fpx, w, h, u, v):
    """3D point where the pixel ray (u, v) meets triangle tri (None if it misses)."""
    d = R.T @ np.array([(u - w / 2) / fpx, (v - h / 2) / fpx, 1.0])
    a, b, c = V[F[tri, :3]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = e1 @ p
    if abs(det) < 1e-12:
        return None
    s = C - a
    uu = (s @ p) / det
    q = np.cross(s, e1)
    vv = (d @ q) / det
    t = (e2 @ q) / det
    if t <= 0:
        return None
    return C + t * d


def grey(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 8)          # local contrast only (light differs)


def frame_render(V, T, F, tex, cam, I):
    h = int(round(I.shape[0] * W / I.shape[1]))
    fpx = cam["f"] * max(W, h)
    img, ids = render(V, T, F, tex, cam["R"], cam["C"], fpx, W, h)
    return img, ids, fpx, h


def project(cam, X, fpx, w, h):
    Xc = (cam["R"] @ (X - cam["C"]).T).T
    return np.c_[Xc[:, 0] / Xc[:, 2] * fpx + w / 2, Xc[:, 1] / Xc[:, 2] * fpx + h / 2], Xc[:, 2]


def pick_points(V, T, F, tex, frames):
    found = []
    for jpg, cam in frames:
        I = imread_u(jpg)
        img, ids, fpx, h = frame_render(V, T, F, tex, cam, I)
        m = (cv2.erode((ids >= 0).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(g, 400, 0.04, 12, mask=m, blockSize=5)
        for u, v in (pts.reshape(-1, 2) if pts is not None else []):
            X = ray_hit(V, F, ids[int(v), int(u)], cam["R"], cam["C"], fpx, W, h, u, v)
            if X is not None:
                found.append(X)
    P = np.array(found)
    keep, used = [], np.zeros(len(P), bool)
    order = np.random.default_rng(0).permutation(len(P))
    for i in order:
        if used[i]:
            continue
        near = np.linalg.norm(P - P[i], axis=1) < 0.15
        if near.sum() >= 3:
            keep.append(P[near].mean(0))
        used |= near
    return np.array(keep)


def measure(V, T, F, tex, cam, jpg, G):
    I = imread_u(jpg)
    H0, W0 = I.shape[:2]
    img, ids, fpx, h = frame_render(V, T, F, tex, cam, I)
    Is = cv2.resize(I, (W, h), interpolation=cv2.INTER_AREA)
    a, b = grey(Is), grey(img)
    m = (ids >= 0).astype(np.uint8)
    Wm = np.eye(2, 3, dtype=np.float32)
    try:
        _, Wm = cv2.findTransformECC(b, a, Wm, cv2.MOTION_TRANSLATION,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4), m, 5)
    except cv2.error:
        pass
    sh = Wm[:, 2]
    uv, z = project(cam, G, fpx, W, h)
    out = []
    for k, ((u, v), zz) in enumerate(zip(uv, z)):
        if zz <= 0 or not (R_PATCH + R_SEARCH + 2 < u < W - R_PATCH - R_SEARCH - 2 and
                           R_PATCH + R_SEARCH + 2 < v < h - R_PATCH - R_SEARCH - 2):
            continue
        t = ids[int(v), int(u)]
        if t < 0:
            continue
        X = ray_hit(V, F, t, cam["R"], cam["C"], fpx, W, h, u, v)
        if X is None or np.linalg.norm(X - G[k]) > 0.2:      # hidden behind something
            continue
        ui, vi = int(round(u)), int(round(v))
        patch = b[vi - R_PATCH:vi + R_PATCH + 1, ui - R_PATCH:ui + R_PATCH + 1]
        if patch.std() < 4:
            continue
        cu, cv_ = int(round(u + sh[0])), int(round(v + sh[1]))
        if not (R_PATCH + R_SEARCH < cu < W - R_PATCH - R_SEARCH and R_PATCH + R_SEARCH < cv_ < h - R_PATCH - R_SEARCH):
            continue
        area = a[cv_ - R_PATCH - R_SEARCH:cv_ + R_PATCH + R_SEARCH + 1, cu - R_PATCH - R_SEARCH:cu + R_PATCH + R_SEARCH + 1]
        r = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(r)
        if best < MIN_NCC:
            continue
        r2 = r.copy()
        r2[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = -1
        if r2.max() > best - 0.08:                  # repeated pattern: ambiguous
            continue
        dx = dy = 0.0
        if 0 < px < r.shape[1] - 1:
            l, c, rr = r[py, px - 1], r[py, px], r[py, px + 1]
            dx = 0.5 * (l - rr) / (l - 2 * c + rr + 1e-9)
        if 0 < py < r.shape[0] - 1:
            l, c, rr = r[py - 1, px], r[py, px], r[py + 1, px]
            dy = 0.5 * (l - rr) / (l - 2 * c + rr + 1e-9)
        mu = cu - R_SEARCH + px + dx + (u - ui)
        mv = cv_ - R_SEARCH + py + dy + (v - vi)
        out.append((k, mu, mv))
    if len(out) < 8:
        return [], img, Is
    K = np.array([[fpx, 0, W / 2], [0, fpx, h / 2], [0, 0, 1]])
    idx = np.array([o[0] for o in out])
    x = np.array([[o[1], o[2]] for o in out])
    ok, rv, tv, inl = cv2.solvePnPRansac(G[idx], x, K, None, reprojectionError=3.0, iterationsCount=2000,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return [], img, Is
    s = W0 / W
    return [(int(idx[i]), x[i, 0] * s, x[i, 1] * s) for i in inl.ravel()], img, Is


def main(out_dir, priors, *shots):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    V, T, F = read_textured(str(V7))
    V = V / 1000
    tex = cv2.imread(str(V7).replace("_mm.obj", "_diffuse.png"))
    frames = []
    for shot in shots:
        for jpg in sorted((WORK / "input" / shot).glob("*.jpg")):
            x = Path(priors) / f"{jpg.stem}.xmp"
            if x.exists():
                frames.append((shot, jpg, read_cam(x)))
    print(len(frames), "frames with a prior camera", flush=True)
    sample = [(j, c) for _, j, c in frames[::max(1, len(frames) // 16)]]
    G = pick_points(V, T, F, tex, sample)
    print(len(G), "control points on sharp details", flush=True)
    meas, sheets = [], {}
    for shot, jpg, cam in frames:
        m, img, Is = measure(V, T, F, tex, cam, jpg, G)
        meas += [(jpg.name, k, u, v) for k, u, v in m]
        print(f"  {jpg.stem}: {len(m)} points", flush=True)
        if m and len(sheets.setdefault(shot, [])) < 6:
            J = Is.copy()
            s = Is.shape[1] / imread_u(jpg).shape[1]
            for _, u, v in m:
                cv2.circle(J, (int(u * s), int(v * s)), 4, (0, 0, 255), 1)
            sheets[shot].append(J)
    used = {}
    for _, k, _, _ in meas:
        used[k] = used.get(k, 0) + 1
    good = {k for k, n in used.items() if n >= 3}
    with open(out / "gcp.csv", "w", encoding="utf-8") as f:
        for k in sorted(good):
            f.write(f"fp{k:03d},{G[k][0]:.4f},{G[k][1]:.4f},{G[k][2]:.4f}\n")
    with open(out / "measurements.csv", "w", encoding="utf-8") as f:
        for name, k, u, v in meas:
            if k in good:
                f.write(f"{name},fp{k:03d},{u:.2f},{v:.2f}\n")
    for shot, tiles in sheets.items():
        tiles = [cv2.resize(t, (640, int(640 * t.shape[0] / t.shape[1]))) for t in tiles]
        rows = [np.hstack(tiles[i:i + 2]) if len(tiles[i:i + 2]) == 2 else np.hstack([tiles[i], np.zeros_like(tiles[i])])
                for i in range(0, len(tiles), 2)]
        cv2.imwrite(str(out / f"check_{shot}.jpg"), np.vstack(rows))
    n_img = len({m[0] for m in meas})
    print(f"{len(good)} points used, {sum(1 for m in meas if m[1] in good)} measurements in {n_img} images -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
