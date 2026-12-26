"""Add clicks by projecting well-triangulated points into well-fitting cameras (no image matching).

    python tools_cp_project.py <run-tag> <project.rsproj> <in.csv> <out_new.csv> [cam_err=2.5] [max_angle=45]

Cameras: gcp_curate3/<run-tag>_out/cams. A camera is trusted when its own clicks (>= 4) fit with median <= cam_err px
(1920 scale). A point is used when it triangulates with median <= 3 px (inliers < 4 px, >= 3).
A projection is added when it is in frame, in front, and the view is within max_angle of a clicked view.
Points 21, 22, 46 (repeated bridge windows) are never added. Writes only the NEW clicks (input paths) and
check sheets <run-tag>_out/proj/<point>.jpg (crop around each new click).
"""
import collections, re, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
import tools_save_analyse as T
import tools_cp_crossref as X_
from tools_auto_cp import imread_u

SKIP = {"point 21", "point 22", "point 46"}


def main(tag, proj_file, inp, outp, cam_err="2.5", max_angle="45"):
    cam_err, max_angle = float(cam_err), float(max_angle)
    out = T.G / f"{tag}_out"; sd = out / "proj"; sd.mkdir(exist_ok=True)
    t = Path(proj_file).read_text(encoding="utf-8"); base = Path(proj_file).parent
    files = [(base / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    names = collections.Counter(f.name for f in files)
    usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        c = X_.read_cam(x)
        k = (X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
        if c and c["f"] * 36 < 150 and k in usable: cams[k] = c
    size = {}
    def wh(k):
        if k not in size: size[k] = Image.open(usable[k]).size
        return size[k]
    clicks = collections.defaultdict(dict)
    for l in Path(inp).read_text(encoding="utf-8").splitlines():
        p = [q.strip() for q in l.split(",")]
        if len(p) >= 4: clicks[p[1]][Path(p[0]).resolve().as_posix().lower()] = (float(p[2]), float(p[3]))
    # triangulate points, collect per-camera errors
    Xs, dirs, cerr = {}, {}, collections.defaultdict(list)
    for pt, cl in clicks.items():
        obs = [(k, u, v, cams[k], *wh(k), T.Pmat(cams[k], *wh(k))) for k, (u, v) in cl.items() if k in cams]
        if len(obs) < 3: continue
        X, e = T.robust(obs, tol=4.0)
        sc = np.array([1920 / max(o[4], o[5]) for o in obs])
        for o, ee in zip(obs, e * sc): cerr[o[0]].append(ee)
        inl = [o for o, ee in zip(obs, e * sc) if ee < 4]
        if len(inl) < 3 or np.median(e * sc) > 3: continue
        X = T.triangulate(inl); Xs[pt] = X
        dirs[pt] = [(o[0], (o[3]["C"] - X) / np.linalg.norm(o[3]["C"] - X), o) for o in inl]
    good = {k for k, e in cerr.items() if len(e) >= 4 and np.median(e) <= cam_err}
    print(f"{len(Xs)} points usable, {len(good)} of {len(cams)} cameras trusted")
    new, stats = [], collections.Counter()
    for pt in sorted(Xs, key=lambda s: int(s.split()[-1])):
        if pt in SKIP: continue
        X, tiles = Xs[pt], []
        for k in sorted(good):
            if k in clicks[pt]: continue
            c = cams[k]; w, h = wh(k)
            (u, v), z = X_.proj(c, X_.K_of(c, w, h), X)
            m = 0.03 * max(w, h)
            if z <= 0 or not (m < u < w - m and m < v < h - m): continue
            d = (c["C"] - X) / np.linalg.norm(c["C"] - X)
            ang = sorted((np.degrees(np.arccos(np.clip(d @ dd, -1, 1))), kr, dd, o) for kr, dd, o in dirs[pt])
            if ang[0][0] > max_angle: continue
            # image check: the closest clicked views, warped into this view through a plane facing both cameras,
            # must match near the projection (catches occluded / off-feature projections)
            Kt = X_.K_of(c, w, h); sc = max(w, h) / 1920; r, R = int(20 * sc), int(8 * sc)
            ui, vi = int(round(u)), int(round(v))
            _, gt = X_.Img.get(usable[k])
            area = gt[vi - r - R:vi + r + R + 1, ui - r - R:ui + r + R + 1]
            hits = []
            for a, kr, dd, o in ang[:3]:
                n = d + dd; n /= np.linalg.norm(n)
                patch = X_.warp_ref(X_.Img.get(usable[kr])[1], o[3], X_.K_of(o[3], o[4], o[5]), c, Kt, X, n, ui, vi, r)
                if np.isnan(patch).any() or patch.std() < 3 or area.shape != (2 * (r + R) + 1,) * 2: continue
                res = cv2.matchTemplate(area, patch.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                _, b, _, (px, py) = cv2.minMaxLoc(res)
                hits.append((b, px - R, py - R))
            if not hits or max(h_[0] for h_ in hits) < 0.6:
                stats["no image support"] += 1; continue
            b, dx, dy = max(hits)
            if np.hypot(dx, dy) / sc > 5: stats["match far from projection"] += 1; continue
            stats["added"] += 1
            new.append((str(usable[k]).replace("/", "\\"), pt, u, v))
            I = imread_u(str(usable[k])); s = 1280 / max(w, h); I = cv2.resize(I, None, fx=s, fy=s)
            J = cv2.copyMakeBorder(I, 100, 100, 100, 100, cv2.BORDER_CONSTANT)
            cc = J[int(v * s):int(v * s) + 200, int(u * s):int(u * s) + 200].copy()
            cv2.circle(cc, (100, 100), 5, (0, 0, 255), 1)
            cv2.putText(cc, f"{len(tiles)}", (3, 15), 0, 0.5, (0, 255, 255), 1)
            tiles.append(cc)
        if tiles:
            while len(tiles) % 10: tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(sd / f"{pt.replace(' ', '_')}.jpg"), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
        print(pt, sum(1 for n in new if n[1] == pt))
    with open(outp, "w", encoding="utf-8") as f:
        for r in new: f.write(f"{r[0]}, {r[1]}, {r[2]:.2f}, {r[3]:.2f}\n")
    print(dict(stats)); print(len(new), "new clicks ->", outp)


if __name__ == "__main__":
    main(*sys.argv[1:])
