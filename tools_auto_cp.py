"""Automatic control points: match new frames against the placed v7 frames, photo to photo.

    python tools_auto_cp.py <out-dir> <ref-shot-prefix> <ref-step> <shot-or-photo> [...]

For every frame of the given shots (or single photo folders):
1. SIFT features inside the ship mask are matched (ratio test) against reference
   frames: every <ref-step>th frame of the placed cameras whose name starts with
   <ref-shot-prefix> (gcp_deckcam/priors_all, the v7 cameras).
2. Each reference feature gets its 3D point from its pixel ray through the v7 mesh
   (triangle-id buffer from the reference camera). Background features hit nothing.
3. All 3D-2D pairs of the frame go into PnP + RANSAC with a focal scan
   (tools_render_match.pnp). Accepted when at least MIN_INL pairs agree within 3 px
   and they come from 2 or more reference frames; else no camera.
Writes out-dir/priors/<stem>.xmp (absolute, metres), out-dir/auto_cp.csv and
out-dir/check_<shot>.jpg (frame blended with the v7 render from the new camera).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_check import read_textured
from tools_gcp_from_hull import read_cam
from tools_side_rule import side_of
from tools_render_match import WORK, backproject, pnp, render, write_xmp

REF = WORK / "gcp_deckcam" / "priors_all"
V7 = WORK / "gcp_deckcam" / "run1" / "retex" / "turva_deckcam_v7_mm.obj"
V7_TEX = WORK / "gcp_deckcam" / "run1" / "retex" / "turva_deckcam_v7_diffuse.png"
MIN_INL = 30

def imread_u(path, flag=cv2.IMREAD_COLOR):
    """cv2.imread that also opens paths with non-ASCII characters (Windows)."""
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    except (OSError, ValueError):
        return None



def ids_only(V, F, R, C, fpx, w, h):
    Xc = (R @ (V - C).T).T
    z = Xc[:, 2]
    uv = np.c_[Xc[:, 0] / np.maximum(z, 1e-6) * fpx + w / 2, Xc[:, 1] / np.maximum(z, 1e-6) * fpx + h / 2]
    tri, zt = uv[F[:, :3]], z[F[:, :3]]
    lo, hi = tri.min(1), tri.max(1)
    keep = (zt > 1).all(1) & (hi[:, 0] >= 0) & (lo[:, 0] < w) & (hi[:, 1] >= 0) & (lo[:, 1] < h)
    order = np.where(keep)[0]
    order = order[np.argsort(-zt[order].mean(1))]
    ids = np.full((h, w), -1, np.int32)
    for i in order:
        cv2.fillConvexPoly(ids, np.round(tri[i]).astype(np.int32), int(i))
    return ids


CENTRE = np.array([51.6, 0.0, 8.0])


def solve(X, x, f0, w, h):
    """PnP + RANSAC (AP3P, many iterations: most pooled matches can be wrong) with a focal
    scan around f0. Only cameras above the water, within 3 km, with every inlier in front
    count. Returns (inliers, R, C, f, idx) or None."""
    best = None
    for s in np.geomspace(0.8, 1.25, 5):
        f = f0 * s
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, x, K, None, reprojectionError=4.0, iterationsCount=20000,
                                             confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or len(inl) < 6:
            continue
        inl = inl.ravel()
        ok, rv, tv = cv2.solvePnP(X[inl], x[inl], K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
        R = cv2.Rodrigues(rv)[0]
        C = (-R.T @ tv).ravel()
        z = (R @ (X - C).T)[2]
        e = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0].reshape(-1, 2) - x, axis=1)
        good = np.where((e < 4.0) & (z > 1))[0]
        if C[2] < 0.5 or np.linalg.norm(C - CENTRE) > 3000:
            continue
        if best is None or len(good) > best[0]:
            best = (len(good), R, C, f, good)
    return best


def features(sift, img):
    I = imread_u(img, 0)
    M = imread_u(str(img) + ".mask.png", 0)
    M = cv2.dilate(M, np.ones((9, 9), np.uint8)) if M is not None else None
    k, d = sift.detectAndCompute(I, M)
    return np.float32([p.pt for p in k]), d, I.shape




SIDES = {   # reference v7 frames per side of the ship (auto_cp_refs_<side>.txt hold the camera groups)
    "port": [f"kzPVXWsR3RA_s000_{i:04d}" for i in range(20)],
    "stern": None, "stbd": None, "bow": None,
}


def side_refs(side):
    """[(stem, xmp path)] of the reference frames for one side: v7 cameras, plus for any
    side the extra placed frames listed in auto_cp_refs_<side>_extra.txt (one xmp path per
    line; frames placed earlier that see that part of the ship from closer by)."""
    if SIDES[side] is not None:
        stems = SIDES[side]
    else:
        stems = (WORK / f"auto_cp_refs_{side}.txt").read_text().split()
        stems = stems[::max(1, len(stems) // 25)]          # at most ~25 v7 reference frames
    out = [(s, REF / f"{s}.xmp") for s in stems]
    extra = WORK / f"auto_cp_refs_{side}_extra.txt"
    if extra.exists():
        out += [(Path(p).stem, Path(p)) for p in extra.read_text(encoding="utf-8").split()]
    return out


def find_image(stem):
    for d in (WORK / "input").iterdir():
        if d.is_dir() and d.name not in ("curate", "auto_port"):
            for f in d.iterdir():
                if f.stem == stem and f.suffix.lower() == ".jpg":
                    return f
    raise FileNotFoundError(stem)


class Placer:
    def __init__(self):
        V, T, F = read_textured(str(V7))
        self.V, self.T, self.F = V / 1000.0, T, F
        self.tex = cv2.imread(str(V7_TEX))
        self.sift = cv2.SIFT_create(8000)
        self.bf = cv2.BFMatcher()
        self.cache = {}

    def refs(self, side):
        if side not in self.cache:
            out = []
            for stem, xmp in side_refs(side):
                img = find_image(stem)
                pts, d, (h, w) = features(self.sift, img)
                c = read_cam(xmp)
                fpx = c["f"] * max(w, h)
                ids = ids_only(self.V, self.F, c["R"], c["C"], fpx, w, h)
                X = backproject(pts, ids, self.V, self.F, c["R"], c["C"], fpx, w, h)
                ok = ~np.isnan(X[:, 0])
                out.append((stem, X[ok], d[ok], pts[ok]))
            self.cache[side] = out
            print(f"[{side}: {len(out)} reference frames]", flush=True)
        return self.cache[side]

    def place(self, img, side):
        """-> (agree, n_ref, R, C, f35, n_matches) or (agree, n_ref, None...)"""
        pts, d, (h, w) = features(self.sift, img)
        if d is None or len(d) < 20:
            return (0, 0, None, None, None, 0)
        X, x, src = [], [], []
        sides = side if isinstance(side, (tuple, list)) else (side,)
        refs = [r for s in sides for r in self.refs(s)]
        for k, (name, Xr, dr, pr) in enumerate(refs):
            mm = [m for m, n in self.bf.knnMatch(dr, d, k=2) if m.distance < 0.75 * n.distance]
            if len(mm) < 15:
                continue
            a = np.float32([pr[m.queryIdx] for m in mm])
            b = np.float32([pts[m.trainIdx] for m in mm])
            _, inl = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.999)
            if inl is None or inl.sum() < 15:
                continue
            mm = [m for m, q in zip(mm, inl.ravel()) if q]
            X += [Xr[m.queryIdx] for m in mm]
            x += [pts[m.trainIdx] for m in mm]
            src += [k] * len(mm)
        if len(X) < MIN_INL:
            return (0, 0, None, None, None, len(X))
        X, x, src = np.array(X), np.array(x, np.float64), np.array(src)
        r = None
        for f35 in (24, 35, 50, 80, 130, 200, 320):
            q = solve(X, x, f35 / 36 * max(w, h), w, h)
            if q and (r is None or q[0] > r[0]):
                r = q
        if r is None:
            return (0, 0, None, None, None, len(X))
        return (r[0], len(set(src[r[4]])), r[1], r[2], r[3] / max(w, h) * 36, len(X))

    def overlay(self, img, R, C, f35):
        I = imread_u(img)
        h, w = I.shape[:2]
        hw, hh = w // 2, h // 2
        Rimg, _ = render(self.V, self.T, self.F, self.tex, R, C, f35 / 36 * max(hw, hh), hw, hh)
        I = cv2.resize(I, (hw, hh))
        return cv2.resize(np.hstack([cv2.addWeighted(I, 0.5, Rimg, 0.5, 0), I]), (1280, 360))


CODES = {"1": "bow", "2": "port", "3": "stbd", "4": "stern"}


def read_labels(path):
    """side_labels.txt: <shot> <label per thumbnail>... (thumbnails at evenly spread frames).
    A label is digits 1 bow, 2 port, 3 stbd, 4 stern (several = all those faces visible),
    5 = do not use; 'x/5' = maybe, try x."""
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        out[p[0]] = [tuple(CODES[c] for c in lab.split("/")[0] if c in CODES) for lab in p[1:]]
    return out


def main(out_dir, every, *shots):
    """Per shot: the user's labels (side_labels.txt) give each frame's side(s), from the
    nearest labelled thumbnail; unlabelled shots get their side from the livery rule
    (tools_side_rule), or for no clear stripe the better of stern / bow by matching."""
    out = Path(out_dir)
    (out / "priors").mkdir(parents=True, exist_ok=True)
    pl = Placer()
    labels = read_labels(WORK / "side_labels.txt")
    log = out / "auto_cp.csv"
    if not log.exists():
        log.write_text("stem,side,matches,agree,ref_frames,x,y,z,f35\n", encoding="utf-8")
    for shot in shots:
        frames = sorted(p for p in (WORK / "input" / shot).iterdir() if p.suffix.lower() == ".jpg")
        if not frames:
            continue
        todo = frames[::int(every)]
        if shot in labels:
            labs = labels[shot]
            pos = np.linspace(0, len(frames) - 1, len(labs))
            side_of_frame = {f: labs[int(np.argmin(np.abs(pos - frames.index(f))))] for f in todo}
            print(f"{shot}: user labels {['+'.join(l) or 'skip' for l in labs]}", flush=True)
        else:
            votes = [side_of(f)[1] for f in [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(8, len(frames)))]]
            v = float(np.mean(votes))
            cands = ["port"] if v > 0.1 else ["stbd"] if v < -0.1 else ["stern", "bow"]
            sample = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(3, len(frames)))]
            score = {s: sum(pl.place(f, s)[0] for f in sample) for s in cands}
            side = max(score, key=score.get)
            print(f"{shot}: stripe vote {v:+.2f}, scores {score} -> {side}", flush=True)
            side_of_frame = {f: (side,) for f in todo}
        tiles, n_ok = [], 0
        for img in todo:
            sides = side_of_frame[img]
            if not sides:
                continue
            a, nref, R, C, f35, nm = pl.place(img, sides)
            ok = R is not None and a >= MIN_INL and nref >= 2
            with log.open("a", encoding="utf-8") as g:
                g.write(f"{img.stem},{'+'.join(sides)},{nm},{a},{nref}" +
                        (f",{C[0]:.3f},{C[1]:.3f},{C[2]:.3f},{f35:.2f}\n" if ok else ",,,,\n"))
            if not ok:
                continue
            n_ok += 1
            write_xmp(out / "priors" / f"{img.stem}.xmp", R, C, f35)
            print(f"  {img.stem} [{'+'.join(sides)}]: {a} of {nm} agree ({nref} refs), C {C.round(1)}, f35 {f35:.1f}",
                  flush=True)
            if len(tiles) < 6 and n_ok % 3 == 1:
                tiles.append(pl.overlay(img, R, C, f35))
        if tiles:
            cv2.imwrite(str(out / f"check_{shot}.jpg"), np.vstack(tiles))
        print(f"{shot}: {n_ok} frames placed", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
