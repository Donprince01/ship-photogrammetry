"""Refine camera poses by matching frames against a textured reference mesh.

    python tools_render_match.py <ref_mm.obj> <ref_diffuse.png> <prior-dir> <out-dir> <shot> [<shot> ...]

The reference is a textured photo mesh already in the Rhino frame (e.g. v7, mm).
For each frame of <shot> with a rough pose in prior-dir/<stem>.xmp (absolute,
metres, tools_pnp_priors format):

1. The reference mesh is rendered from the rough camera (painter's order, one affine
   texture warp per triangle) at half resolution, with a triangle-id buffer.
2. SIFT features of the render and of the frame (inside the ship mask) are matched
   (ratio test); each render feature gets its 3D point by intersecting its pixel ray
   with the triangle under it.
3. PnP + RANSAC on those 3D-2D pairs (focal length scanned around the prior's),
   repeated once from the new pose.

Frames with fewer than MIN_INL inliers keep no pose. If the frames belong to one
RealityScan component (prior-dir comes from tools_rs_shot_fit, which moves the shot
rigidly), the accepted frames' centres and rotations give one similarity that moves
every camera of the shot; otherwise the per-frame poses are written.
Writes out-dir/<shot>/priors/<stem>.xmp, match.csv and check.jpg (render | frame
with inliers).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_check import read_textured
from tools_gcp_from_hull import read_cam
from tools_pnp_priors import XMP

WORK = Path(__file__).parent / "work-rs-data2"
HALF = 2
MIN_INL = 25
STEP = int(__import__("os").environ.get("RM_STEP", 3))          # match every 3rd frame; the similarity moves the rest
MODE = "ecc"      # "ecc": dense homography alignment of render and frame; "sift": feature matches
MIN_CORR = 0.5


def render(V, T, F, tex, R, C, fpx, w, h):
    """Colour image and triangle-id buffer (-1 = empty) of the mesh seen by camera (R, C, fpx)."""
    Xc = (R @ (V - C).T).T
    z = Xc[:, 2]
    uv = np.c_[Xc[:, 0] / np.maximum(z, 1e-6) * fpx + w / 2, Xc[:, 1] / np.maximum(z, 1e-6) * fpx + h / 2]
    tri = uv[F[:, :3]]
    zt = z[F[:, :3]]
    lo, hi = tri.min(1), tri.max(1)
    keep = (zt > 1).all(1) & (hi[:, 0] >= 0) & (lo[:, 0] < w) & (hi[:, 1] >= 0) & (lo[:, 1] < h)
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    keep &= area > 0.05
    order = np.where(keep)[0]
    order = order[np.argsort(-zt[order].mean(1))]
    img = np.zeros((h, w, 3), np.uint8)
    ids = np.full((h, w), -1, np.int32)
    th, tw = tex.shape[:2]
    for i in order:
        dst = tri[i].astype(np.float32)
        x0, y0 = np.floor(dst.min(0)).astype(int)
        x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        loc = np.round(dst - [x0, y0]).astype(np.int32)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, loc, 1)
        if not m.any():
            continue
        f = F[i]
        src = np.c_[T[f[3:], 0] * tw, (1 - T[f[3:], 1]) * th].astype(np.float32)
        if area[i] < 1.0:
            col = tex[int(np.clip(src[:, 1].mean(), 0, th - 1)), int(np.clip(src[:, 0].mean(), 0, tw - 1))]
            img[y0:y1, x0:x1][m > 0] = col
        else:
            M = cv2.getAffineTransform(src, (dst - [x0, y0]).astype(np.float32))
            patch = cv2.warpAffine(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
            img[y0:y1, x0:x1][m > 0] = patch[m > 0]
        ids[y0:y1, x0:x1][m > 0] = i
    return img, ids


def backproject(pts, ids, V, F, R, C, fpx, w, h):
    """3D points under render pixels pts (Nx2): ray through the pixel meets the triangle's plane."""
    out = np.full((len(pts), 3), np.nan)
    for k, (u, v) in enumerate(pts):
        i = ids[int(round(v)) if v < h - 0.5 else h - 1, int(round(u)) if u < w - 0.5 else w - 1]
        if i < 0:
            continue
        A, B, D = V[F[i, :3]]
        n = np.cross(B - A, D - A)
        d = R.T @ np.array([(u - w / 2) / fpx, (v - h / 2) / fpx, 1.0])
        den = n @ d
        if abs(den) < 1e-9:
            continue
        t = n @ (A - C) / den
        if t > 0:
            out[k] = C + t * d
    return out


def pnp(X, x, f, w, h, fixed=False):
    """Best PnP over a focal scan around f (or f only, fixed). Returns (inliers, R, C, f, idx) or None."""
    best = None
    for s in ([1.0] if fixed else np.geomspace(0.8, 1.25, 9)):
        K = np.array([[f * s, 0, w / 2], [0, f * s, h / 2], [0, 0, 1]])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, x, K, None, reprojectionError=3.0, iterationsCount=2000,
                                             flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None:
            continue
        inl = inl.ravel()
        ok, rv, tv = cv2.solvePnP(X[inl], x[inl], K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
        Rm = cv2.Rodrigues(rv)[0]
        e = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0].reshape(-1, 2) - x, axis=1)
        n = int((e < 3.0).sum())
        if best is None or n > best[0]:
            best = (n, Rm, (-Rm.T @ tv).ravel(), f * s, np.where(e < 3.0)[0])
    return best


def ecc_pairs(Rimg, ids, I, Mk, scales=(0.25, 0.5, 1.0)):
    """Dense alignment (ECC homography, coarse to fine) of the render onto the frame.
    Returns render points, frame points (grid over the rendered ship) and correlation."""
    h, w = ids.shape
    fg = cv2.GaussianBlur(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    rg = cv2.GaussianBlur(cv2.cvtColor(Rimg, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    mask = (ids >= 0).astype(np.uint8)
    W = np.eye(3, dtype=np.float32)
    for s in scales:
        S = np.diag([s, s, 1]).astype(np.float32)
        try:
            _, Ws = cv2.findTransformECC(cv2.resize(fg, None, fx=s, fy=s), cv2.resize(rg, None, fx=s, fy=s),
                                         (S @ W @ np.linalg.inv(S)).astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                         cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), 5)
        except cv2.error:
            return None
        W = np.linalg.inv(S) @ Ws @ S
    m2 = cv2.warpPerspective(mask, W, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    r2 = cv2.warpPerspective(rg, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    sel = (m2 > 0) & (Mk > 0)
    if sel.sum() < 2000:
        return None
    corr = np.corrcoef(fg[sel], r2[sel])[0, 1]
    gy, gx = np.mgrid[4:h:12, 4:w:12]
    r = np.c_[gx.ravel(), gy.ravel()].astype(np.float64)
    r = r[ids[r[:, 1].astype(int), r[:, 0].astype(int)] >= 0]
    p = cv2.perspectiveTransform(r[None].astype(np.float32), np.linalg.inv(W))[0].astype(np.float64)
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    r, p = r[ok], p[ok]
    ok = Mk[p[:, 1].astype(int), p[:, 0].astype(int)] > 0
    return r[ok], p[ok], corr


def umeyama(A, B):
    """s, Q, t with B ~ s Q A + t."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Q = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, Q, mb - s * Q @ ma


def write_xmp(path, R, C, f35):
    path.write_text(XMP.format(f35=f"{f35:.3f}", R=" ".join(f"{q:.12f}" for q in R.ravel()),
                               C=" ".join(f"{q:.6f}" for q in C)), encoding="utf-8")


def match_shot(ref, prior_dir, out, shot):
    V, T, F, tex = ref
    out.mkdir(parents=True, exist_ok=True)
    pri = out / "priors"
    pri.mkdir(exist_ok=True)
    sift = cv2.SIFT_create(4000)
    bf = cv2.BFMatcher()
    xmps = sorted(Path(prior_dir).glob(f"{shot}_*.xmp"))
    rows, found, tiles = [], {}, []
    dR, dC = np.eye(3), np.zeros(3)          # correction found on the last matched frame
    for x in xmps[::STEP]:
        img = WORK / "input" / shot / f"{x.stem}.jpg"
        I = cv2.imread(str(img))
        Hf, Wf = I.shape[:2]
        w, h = Wf // HALF, Hf // HALF
        I = cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)
        Mk = cv2.imread(str(img) + ".mask.png", 0)
        Mk = cv2.dilate(cv2.resize(Mk, (w, h)), np.ones((15, 15), np.uint8))
        cam = read_cam(x)
        R, C, f = cam["R"] @ dR, cam["C"] + dC, cam["f"] * max(w, h)
        res = None
        for it in range(3):
            Rimg, ids = render(V, T, F, tex, R, C, f, w, h)
            e = ecc_pairs(Rimg, ids, I, Mk) if MODE == "ecc" else None
            if e is not None and e[2] > MIN_CORR:
                p1, p2, corr = e
                mm = p1
            elif MODE == "ecc":
                print(f"    {x.stem}: ECC failed" + (f" (corr {e[2]:.2f})" if e else ""), flush=True)
                break
            else:
                k1, d1 = sift.detectAndCompute(cv2.cvtColor(Rimg, cv2.COLOR_BGR2GRAY), (ids >= 0).astype(np.uint8))
                k2, d2 = sift.detectAndCompute(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), Mk)
                if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
                    break
                mm = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.8 * n.distance]
                p1 = np.array([k1[m.queryIdx].pt for m in mm])
                p2 = np.array([k2[m.trainIdx].pt for m in mm])
            if len(mm) < MIN_INL:
                break
            X = backproject(p1, ids, V, F, R, C, f, w, h)
            ok = ~np.isnan(X[:, 0])
            r = pnp(X[ok], p2[ok].astype(np.float64), f, w, h)
            if r is None or r[0] < MIN_INL:
                break
            res = (r, Rimg, p2[ok][r[4]], len(mm))
            R, C, f = r[1], r[2], r[3]
        if res is None:
            rows.append(f"{x.stem},0,,,,\n")
            print(f"  {x.stem}: no pose", flush=True)
            continue
        r, Rimg, pin, nm = res
        f35 = f / max(w, h) * 36
        found[x.stem] = (R, C, f35, r[0])
        dR, dC = cam["R"].T @ R, C - cam["C"]
        rows.append(f"{x.stem},{r[0]},{C[0]:.3f},{C[1]:.3f},{C[2]:.3f},{f35:.2f}\n")
        print(f"  {x.stem}: {r[0]} inliers of {nm} matches, C {C.round(1)}, moved "
              f"{np.linalg.norm(C - cam['C']):.1f} m, f35 {f35:.1f}", flush=True)
        if len(tiles) < 6 and (not tiles or len(found) % 4 == 1):
            J = I.copy()
            for p in pin:
                cv2.circle(J, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
            Rimg2, _ = render(V, T, F, tex, R, C, f, w, h)
            blend = cv2.addWeighted(J, 0.5, Rimg2, 0.5, 0)
            tiles.append(cv2.resize(np.hstack([blend, J]), (1280, 360)))
    (out / "match.csv").write_text("stem,inliers,x,y,z,f35\n" + "".join(rows), encoding="utf-8")
    if tiles:
        cv2.imwrite(str(out / "check.jpg"), np.vstack(tiles))
    if not found:
        print(f"{shot}: no frame matched", flush=True)
        return 0
    # one similarity for the whole shot when the priors are a rigidly moved RealityScan solve
    if len(found) >= 4:
        st = sorted(found)
        A = np.array([read_cam(Path(prior_dir) / f"{s}.xmp")["C"] for s in st])
        B = np.array([found[s][1] for s in st])
        s, Q, t = umeyama(A, B)
        res = np.linalg.norm((s * (Q @ A.T)).T + t - B, axis=1)
        good = res < max(1.0, 3 * np.median(res))
        s, Q, t = umeyama(A[good], B[good])
        res = np.linalg.norm((s * (Q @ A.T)).T + t - B, axis=1)
        k = np.median([found[x][2] / (read_cam(Path(prior_dir) / f"{x}.xmp")["f"] * 36) for x in st])
        print(f"{shot}: similarity from {good.sum()}/{len(st)} frames, scale {s:.3f}, "
              f"centre residual median {np.median(res):.2f} m, focal factor {k:.3f}", flush=True)
        for x in xmps:
            c = read_cam(x)
            write_xmp(pri / x.name, c["R"] @ Q.T, s * Q @ c["C"] + t, c["f"] * 36 * k)
    else:
        for stem, (R, C, f35, n) in found.items():
            write_xmp(pri / f"{stem}.xmp", R, C, f35)
    print(f"{shot}: {len(found)}/{len(xmps)} frames matched", flush=True)
    return len(found)


def refine_frame(ref, img, R, C, f35, fixed=False):
    """ECC render-and-match of one frame from a start pose (full-res f35; fixed: keep f35).
    Returns (inliers, corr, R, C, f35, overlay, median reprojection error px) or None."""
    V, T, F, tex = ref
    I = cv2.imread(str(img))
    Hf, Wf = I.shape[:2]
    w, h = Wf // HALF, Hf // HALF
    I = cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)
    Mk = cv2.imread(str(img) + ".mask.png", 0)
    Mk = cv2.dilate(cv2.resize(Mk, (w, h)), np.ones((15, 15), np.uint8))
    f = f35 / 36 * max(w, h)
    res = None
    for it in range(3):
        Rimg, ids = render(V, T, F, tex, R, C, f, w, h)
        e = ecc_pairs(Rimg, ids, I, Mk)
        if e is None or e[2] < MIN_CORR:
            break
        p1, p2, corr = e
        X = backproject(p1, ids, V, F, R, C, f, w, h)
        ok = ~np.isnan(X[:, 0])
        r = pnp(X[ok], p2[ok], f, w, h, fixed)
        if r is None or r[0] < 200:
            break
        R, C, f = r[1], r[2], r[3]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        rv, tv = cv2.Rodrigues(R)[0], -R @ C
        e = np.linalg.norm(cv2.projectPoints(X[ok][r[4]], rv, tv, K, None)[0].reshape(-1, 2) - p2[ok][r[4]], axis=1)
        res = [r[0], corr, R, C, f / max(w, h) * 36, None, float(np.median(e))]
    if res is None:
        return None
    Rimg, _ = render(V, T, F, tex, R, C, f, w, h)
    res[5] = cv2.addWeighted(I, 0.5, Rimg, 0.5, 0)
    return res


def track(ref_obj, ref_png, seed_xmp, out_dir, step="2", fix_f35=None):
    """Frame-to-frame tracking through the seed's shot: each frame starts from the last
    good neighbour's pose (no shot-wide similarity: in a shot of the ship sailing past,
    RealityScan's solve follows the shore, not the ship)."""
    V, T, F = read_textured(ref_obj)
    ref = (V / 1000.0, T, F, cv2.imread(ref_png))
    seed = Path(seed_xmp)
    shot = seed.stem.rsplit("_", 1)[0]
    frames = sorted((WORK / "input" / shot).glob(f"{shot}_*.jpg"))
    k = [f.stem for f in frames].index(seed.stem)
    step = int(step)
    out = Path(out_dir) / shot
    pri = out / "priors"
    pri.mkdir(parents=True, exist_ok=True)
    c = read_cam(seed)
    rows, tiles = [], []
    for order in (frames[k::step], frames[k::-step][1:]):
        R, C, f35 = c["R"], c["C"], (float(fix_f35) if fix_f35 else c["f"] * 36)
        misses = 0
        for img in order:
            r = refine_frame(ref, img, R, C, f35, fixed=bool(fix_f35))
            jump = np.linalg.norm(r[3] - C) if r else 0
            if r is None or (rows and jump > 15):
                print(f"  {img.stem}: lost" + (f" (jump {jump:.1f} m)" if r else ""), flush=True)
                misses += 1
                if misses >= 3:
                    break
                continue
            n, corr, R2, C2, f2, ov, err = r
            print(f"  {img.stem}: {n} inliers, corr {corr:.2f}, reproj {err:.2f} px, C {C2.round(1)}, "
                  f"f35 {f2:.1f}, step {jump:.1f} m", flush=True)
            misses = 0
            R, C, f35 = R2, C2, f2
            write_xmp(pri / f"{img.stem}.xmp", R, C, f35)
            rows.append(f"{img.stem},{n},{corr:.3f},{C[0]:.3f},{C[1]:.3f},{C[2]:.3f},{f35:.2f}\n")
            if len(rows) % 6 == 1 and len(tiles) < 6:
                tiles.append(cv2.resize(ov, (640, 360)))
    (out / "track.csv").write_text("stem,inliers,corr,x,y,z,f35\n" + "".join(sorted(rows)), encoding="utf-8")
    while tiles and len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        cv2.imwrite(str(out / "check.jpg"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print(f"{shot}: {len(rows)} frames tracked", flush=True)


def main(ref_obj, ref_png, prior_dir, out_dir, *shots):
    if prior_dir == "track":
        return track(ref_obj, ref_png, out_dir, *shots)
    V, T, F = read_textured(ref_obj)
    V = V / 1000.0
    tex = cv2.imread(ref_png)
    for shot in shots:
        match_shot((V, T, F, tex), Path(prior_dir) / shot / "priors" if (Path(prior_dir) / shot / "priors").exists()
                   else prior_dir, Path(out_dir) / shot, shot)


if __name__ == "__main__":
    main(*sys.argv[1:])
