"""Estimate control-point clicks on new photos from already clicked photos of the same view.

    python tools_transfer_clicks.py <photo> [<photo> ...] --out clicks_auto_X.csv [--points ba-points.csv]
                                    [--focal NAME=PX ...] [--no-copy]

1. Every clicked by_angle photo (>= 6 clicks in clicks_manual.csv, which is only read) is matched to each new
   photo with SIFT inside the ship masks; the best views (most epipolar inliers) are kept.
2. Each click of those views is carried over with a local homography of the matches around it; carried
   positions from several views are fused (median, outliers dropped).
3. A camera is fitted to the fused clicks and the photo-solved control points (PnP, focal from --focal or a
   search); clicks the camera disagrees with are dropped, and points the camera sees inside the mask but no
   view carried over are added from the projection.
Points 21, 22 and 46 (repeated bridge windows) are never added.

Each photo (and its mask, <photo>.mask.png or data2/masks/<shot>/<frame>_mask.png) is copied into the
by_angle folder most of its best views are in, unless it is already in by_angle or --no-copy is given; the
csv refers to that copy. Check images with the estimates go to <out>_check/.
"""
import argparse, csv, importlib.util, json, re, shutil
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import config

TOOL = config.ROOT / "work-rs-data2/points_tool"
NEVER = {"point 21", "point 22", "point 46"}
# user 2026-12-06: from low (near-level) views these are only visible from astern / only from ahead; high aerial
# shots looking down >= 10 deg can see them from the other side too (dropped when the fitted camera disagrees)
ASTERN_ONLY = {f"point {l}" for l in (9, 10, 11, 12, 13, 14, 33, 34, 53, 54)}   # 24 and 32 are exceptions
AHEAD_ONLY = {"point 15", "point 16", "point 36", "point 37"}


def wrong_side(label, X1, C):
    d = C - X1; n = np.linalg.norm(d); a = d[0] / n               # + : camera ahead of the point
    if d[2] / n >= np.sin(np.radians(10)): return False           # looking down from above: allowed
    return (label in ASTERN_ONLY and a > .05) or (label in AHEAD_ONLY and a < -.05)
SIDE = 1600


def load_tool():
    spec = importlib.util.spec_from_file_location("points_tool", TOOL / "points_tool.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def mask_for(p):
    for m in (p.with_name(p.name + ".mask.png"),
              config.ROOT / "data2/masks" / re.sub(r"_\d{4}$", "", p.stem) / f"{p.stem}_mask.png"):
        if m.is_file():
            return m
    return None


def features(path, sift, crop=False):
    """SIFT inside the ship mask. With crop the photo is first cut to the mask's box, so a small ship in a
    big photo is matched at full detail. Returns (xy in original pixels, descriptors, size, pixel scale)."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    mp = mask_for(path)
    m = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_GRAYSCALE) if mp else np.full((h, w), 255, np.uint8)
    x0, y0, x1, y1 = 0, 0, w, h
    if crop and (m > 0).any():
        ys, xs = np.nonzero(m); pad = int(.05 * max(np.ptp(xs), np.ptp(ys))) + 10
        x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad), min(h, ys.max() + pad)
    img, m = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    s = min(1., SIDE / max(img.shape))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    mask = cv2.dilate(cv2.resize(m, small.shape[::-1], interpolation=cv2.INTER_NEAREST), np.ones((15, 15), np.uint8))
    kp, des = sift.detectAndCompute(small, mask)
    xy = (np.float32([k.pt for k in kp]) / s + [x0, y0]).astype(np.float32) if kp else np.zeros((0, 2), np.float32)
    return xy, des, (w, h), 1 / s


def match(a, b, flann):
    (xa, da, sa, _), (xb, db, sb, _) = a, b
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return None
    m = [x for x, y in (p for p in flann.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < .75 * y.distance]
    if len(m) < 20:
        return None
    pa, pb = xa[[x.queryIdx for x in m]], xb[[x.trainIdx for x in m]]
    _, inl = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 2.5 * (b[3] or 1), .999, 5000)
    if inl is None:
        return None
    inl = inl.ravel() > 0
    return pa[inl], pb[inl]


def carry(uv, pr, pt, ref_size, tgt_scale):
    """Map one ref pixel to the target with the matches around it."""
    d = np.hypot(*(pr - uv).T)
    r = .06 * np.hypot(*ref_size)
    near = d < r
    if near.sum() < 8 or d.min() > r / 2:
        return None
    H, inl = cv2.findHomography(pr[near], pt[near], cv2.RANSAC, 4 * tgt_scale)
    if H is None or inl.sum() < 6:
        return None
    q = cv2.perspectiveTransform(np.float32([[uv]]), H)[0, 0]
    return q, int(inl.sum())


def fit_camera(xyz, uv, size, focal):
    w, h = size; thr = .01 * np.hypot(w, h); best = None
    for f in ([focal] if focal else np.geomspace(.5 * w, 6 * w, 30)):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])
        ok, rv, tv, inl = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=500, reprojectionError=thr,
                                             flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < 6:
            continue
        i = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(xyz[i], uv[i], K, None, rv, tv)
        err = np.hypot(*(cv2.projectPoints(xyz, rv, tv, K, None)[0][:, 0] - uv).T)
        score = (int((err < thr).sum()), -float(np.median(err[err < thr])))
        if best is None or score > best[0]:
            best = (score, K, rv, tv, err)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--points", type=Path, default=config.ROOT / "work-rs-data2/control-mesh-ba3/ba-points.csv")
    ap.add_argument("--focal", action="append", default=[])
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--skip-ref", action="append", default=["ep_"], help="file-name prefix of photos never used as a view (unchecked estimates)")
    o = ap.parse_args()
    focal = {k.casefold(): float(v) for k, v in (s.split("=", 1) for s in o.focal)}
    tool = load_tool()
    photos, blocked = tool.catalog()
    clicks = tool.read_clicks(tool.OUTPUT, blocked)
    with o.points.open(encoding="utf-8") as f:
        xyz3 = {r["point"]: np.array([float(r["x"]), float(r["y"]), float(r["z"])]) for r in csv.DictReader(f)}
    refs = [photos[k] for k in sorted(clicks) if k in photos and len(clicks[k]) >= 6
            and not any(k.startswith(x.casefold()) for x in o.skip_ref)]
    sift = cv2.SIFT_create(4000)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    cache = config.ROOT / "work-rs-data2/transfer_cache"; cache.mkdir(exist_ok=True)
    feats = {}
    for i, ph in enumerate(refs):
        c = cache / (ph.key + ".npz")
        if c.is_file():
            z = np.load(c); feats[ph.key] = (z["xy"], z["des"] if z["des"].size else None, tuple(z["size"]), 1.)
        else:
            xy, des, size, _ = features(ph.path, sift)
            np.savez(c, xy=xy, des=des if des is not None else np.zeros((0, 128), np.float32), size=size)
            feats[ph.key] = (xy, des, size, 1.)
        if i % 100 == 0: print(f"reference features {i}/{len(refs)}", flush=True)
    check = o.out.with_name(o.out.stem + "_check"); check.mkdir(exist_ok=True)
    rows, report, done = [], {}, []
    cv2.setRNGSeed(0)
    for p in (x.resolve() for x in o.photos):
        tgt = features(p, sift, crop=True); size = tgt[2]; diag = np.hypot(*size)
        scored = []
        for ph in refs:
            mt = match(feats[ph.key], tgt, flann)
            if mt is not None and len(mt[0]) >= 25:
                scored.append((len(mt[0]), ph, mt))
        scored.sort(key=lambda s: -s[0]); top = scored[:o.top]
        cand = {}
        for n, ph, (pr, pt) in top:
            for label, (_, u, v) in clicks[ph.key].items():
                if label in NEVER or label not in xyz3: continue
                r = carry(np.float32([u, v]), pr, pt, feats[ph.key][2], tgt[3])
                if r: cand.setdefault(label, []).append((r[0], r[1], ph.key))
        fused = {}
        for label, cs in cand.items():
            q = np.array([c[0] for c in cs]); med = np.median(q, axis=0)
            keep = np.hypot(*(q - med).T) < max(.01 * diag, 12 * tgt[3])
            if keep.sum() >= 2 or (len(cs) == 1 and cs[0][1] >= 15):
                fused[label] = (np.median(q[keep], axis=0) if keep.any() else q[0], int(keep.sum()))
        # camera check
        labels = sorted(fused); out = {}
        info = {"views": [(ph.key, n) for n, ph, _ in top], "carried": len(fused)}
        cam = None
        if len(labels) >= 6:
            X = np.array([xyz3[l] for l in labels]); U = np.float32([fused[l][0] for l in labels])
            cam = fit_camera(X, U, size, focal.get(p.name.casefold()))
        if cam:
            (_, _), K, rv, tv, err = cam
            thr = .015 * diag
            for l, e in zip(labels, err):
                if e < thr: out[l] = (fused[l][0], "carried", float(e))
            R = cv2.Rodrigues(rv)[0]; C = (-R.T @ tv).ravel()
            m = cv2.imdecode(np.fromfile(str(mask_for(p)), np.uint8), cv2.IMREAD_GRAYSCALE) if mask_for(p) else None
            good = int((err < thr).sum()) >= 8 and float(np.median(err[err < thr])) < .006 * diag
            for l, X1 in xyz3.items():
                if l in out or l in NEVER or not good: continue
                if abs(X1[1]) > 3 and np.sign(X1[1]) != np.sign(C[1]): continue      # far side of the hull
                q, _ = cv2.projectPoints(X1[None], rv, tv, K, None); q = q[0, 0]
                if (R @ X1 + tv.ravel())[2] <= 0 or not (0 <= q[0] < size[0] and 0 <= q[1] < size[1]): continue
                if m is not None and m[int(q[1]), int(q[0])] == 0: continue
                out[l] = (q, "projected", None)
            out = {l: v for l, v in out.items() if not wrong_side(l, xyz3[l], C)}
            info.update(focal_px=float(K[0, 0]), camera_C=[round(float(x), 2) for x in C],
                        inliers=int((err < thr).sum()), median_px=float(np.median(err[err < thr])), projection_used=bool(good))
        else:
            out = {l: (fused[l][0], "carried (no camera check)", None) for l in labels}
        print(f"{p.name}: {len(out)} estimates", flush=True)
        done.append((p, out, top, info, cam, size))
    # place the photos in by_angle: all frames of one video shot go to the folder most of its views are in
    shot = lambda p: re.sub(r"_\d{4}$", "", p.stem) if re.search(r"_s\d{3}_\d{4}$", p.stem) else p.stem
    votes = {}
    for p, out, top, info, cam, size in done:
        votes.setdefault(shot(p), Counter()).update(ph.path.parent for _, ph, _ in top[:5])
    for p, out, top, info, cam, size in done:
        dest = p
        if not o.no_copy and "by_angle" not in [x.casefold() for x in p.parts] and votes[shot(p)]:
            dest = votes[shot(p)].most_common(1)[0][0] / p.name
            if not dest.exists():
                shutil.copy2(p, dest)
                if mask_for(p): shutil.copy2(mask_for(p), dest.with_name(dest.name + ".mask.png"))
        host = tool.Photo(dest).host_path
        for l, (q, how, e) in sorted(out.items()):
            rows.append((host, l, f"{q[0]:.2f}", f"{q[1]:.2f}"))
        info.update(placed=str(dest.relative_to(config.ROOT)), points={l: [how, e] for l, (q, how, e) in out.items()})
        report[p.name] = info
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR); s = 2400 / max(size); img = cv2.resize(img, None, fx=s, fy=s)
        for l, (q, how, e) in out.items():
            col = (0, 255, 0) if how.startswith("carried") else (0, 165, 255)
            x, y = int(q[0] * s), int(q[1] * s)
            cv2.drawMarker(img, (x, y), col, cv2.MARKER_CROSS, 18, 2); cv2.putText(img, l[6:], (x + 6, y - 6), 0, .6, col, 2)
        cv2.imwrite(str(check / (p.stem + ".jpg")), img)
        print(f"{p.name}: {len(top)} views (best {top[0][0] if top else 0} inliers), "
              f"{sum(1 for v in out.values() if v[1].startswith('carried'))} carried, "
              f"{sum(1 for v in out.values() if v[1] == 'projected')} projected -> {dest.parent.name}"
              + (f", camera {info['inliers']} pts median {info['median_px']:.1f}px f={info['focal_px']:.0f}" if cam else ""), flush=True)
    with o.out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    o.out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(rows)} estimated clicks -> {o.out}")


if __name__ == "__main__":
    main()
