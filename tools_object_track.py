"""Carry the cameras corrected at an object over to photos where its painted face is not visible (2026-12-24).

tools_object_align.py corrects the photos that show the crane's lettering. Here the other frames of the same video shots
follow: image features on the object (SIFT, inside its masks) are matched from corrected frames to the next one, the object's
mesh gives their 3D points, and the frame's camera gets the same kind of small correction (shift, roll, zoom, orbit about the
object). Frames are done outward from the corrected ones; every solved frame can serve as a reference for the next, with the
original ones preferred.

usage (PYTHONPATH=.): python tools_object_track.py <object> --mesh <mesh.obj> [--align align.json] [--out align_track.json]
       [--scenes kzPVXWsR3RA_s000,...] [--test 16]     --test: redo that many photos with a known correction and compare
writes <out> (the corrected cameras of --align plus the new ones, marked "tracked") and a csv with the quality of each"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import tools_object_masks as M
from analysis.object_orthophoto import surface
from tools_object_align import Cam
from tools_sil_eval import read_obj

RUN = Path("work-rs-data2/shipsdf/run31")
BIG = ("C-kt0kA8Kuw_s000", "2wvUV9YMxco_s001", "2wvUV9YMxco_s005", "kzPVXWsR3RA_s000", "7Zu2H4cpkBQ_s000")      # long shots: one process each, "rest" = all others
PRIOR = np.array([1.0, 1.0, 0.02, 0.02, 0.020, 0.020])


def number(n):
    m = re.search(r"_(\d+)\.jpg$", n); return int(m.group(1)) if m else -1


def matrix(c):
    """rotation with the run's small per-photo rotation folded in"""
    return np.asarray(c["R"]) @ cv2.Rodrigues(-np.asarray(c["rot"], np.float64))[0]


def pix(c, X, R=None):
    q = (X - c["C"]) @ (matrix(c) if R is None else R).T
    return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2]


class Frame:
    """crop of a photo round the object: SIFT features (in full photo pixels)"""

    def __init__(self, c, corners, pad_m, up=2.0):
        self.c = c; uv, z = pix(c, corners); self.pxm = c["fx"] / np.linalg.norm(c["C"] - corners.mean(0)); p = pad_m * self.pxm
        self.x0, self.y0 = int(max(0, uv[:, 0].min() - p)), int(max(0, uv[:, 1].min() - p))
        self.x1, self.y1 = int(min(c["w"], uv[:, 0].max() + p)), int(min(c["h"], uv[:, 1].max() + p))
        self.ok = (z > 0).all() and self.x1 - self.x0 > 40 and self.y1 - self.y0 > 30
        if not self.ok:
            return
        im = cv2.imdecode(np.fromfile(str(M.BA / "dense/images" / c["name"]), np.uint8), 0)[self.y0:self.y1, self.x0:self.x1]
        self.up = float(np.clip(up * 25 / self.pxm, 0.7, 2.5)); g = cv2.resize(im, None, fx=self.up, fy=self.up, interpolation=cv2.INTER_CUBIC)
        g = cv2.createCLAHE(3.0, (8, 8)).apply(g); k, d = cv2.SIFT_create(6000, contrastThreshold=0.012, edgeThreshold=14).detectAndCompute(g, None)
        self.uv = np.array([a.pt for a in k], np.float64).reshape(-1, 2) / self.up + (self.x0 - .5 + .5 / self.up, self.y0 - .5 + .5 / self.up) + .5
        d = d / np.maximum(d.sum(1, keepdims=True), 1e-9) if d is not None else np.zeros((0, 128)); self.d = np.sqrt(d).astype(np.float32)      # RootSIFT


def lift(f, P, mask):
    """3D points of the features of a corrected frame (z-buffer of the mesh's surface points), nan where they are not on the object"""
    c = f.c; uv, z = pix(c, P); W, H = f.x1 - f.x0, f.y1 - f.y0; s = 1.0 if f.pxm > 25 else 2.0; w, h = int(W * s), int(H * s)
    iu, iv = ((uv[:, 0] - f.x0) * s).astype(int), ((uv[:, 1] - f.y0) * s).astype(int); k = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h) & (z > 0)
    Z = np.full(w * h, 1e9); np.minimum.at(Z, iv[k] * w + iu[k], z[k]); Z = Z.reshape(h, w).astype(np.float32)
    lo, hi = cv2.erode(Z, np.ones((3, 3), np.uint8)), cv2.dilate(np.where(Z > 1e8, -1, Z).astype(np.float32), np.ones((3, 3), np.uint8))
    a, b = np.clip(((f.uv[:, 0] - f.x0) * s).astype(int), 0, w - 1), np.clip(((f.uv[:, 1] - f.y0) * s).astype(int), 0, h - 1)
    zz = lo[b, a]; good = (zz < 1e8) & (hi[b, a] - zz < 0.25)                                  # not on a depth step
    if mask is not None:
        m = cv2.erode((mask >= 128).astype(np.uint8), np.ones((3, 3), np.uint8)); good &= m[np.clip(f.uv[:, 1].astype(int), 0, c["h"] - 1), np.clip(f.uv[:, 0].astype(int), 0, c["w"] - 1)] > 0
    ray = np.c_[(f.uv[:, 0] - c["cx"]) / c["fx"], (f.uv[:, 1] - c["cy"]) / c["fy"], np.ones(len(f.uv))]
    return np.where(good[:, None], c["C"] + (ray * zz[:, None]) @ matrix(c), np.nan)


def match(a, Xa, b, gate_m):
    """features of a (with 3D points Xa) found again in b: indices"""
    i = np.flatnonzero(np.isfinite(Xa[:, 0]))
    if len(i) < 12 or len(b.uv) < 12:
        return np.zeros((0, 2), int)
    S = a.d[i] @ b.d.T; uv, _ = pix(b.c, Xa[i]); far = np.hypot(uv[:, None, 0] - b.uv[None, :, 0], uv[:, None, 1] - b.uv[None, :, 1]) > gate_m * b.pxm
    S[far] = -1; o = np.argsort(-S, 1)[:, :6]; s = np.take_along_axis(S, o, 1); d = np.sqrt(np.maximum(2 - 2 * s, 0))
    near = np.hypot(*(b.uv[o[:, 1:]] - b.uv[o[:, :1]]).transpose(2, 0, 1)) < 3.0                 # the same spot found twice is no rival
    rival = np.where(near, 9.0, d[:, 1:]).min(1); ok = (s[:, 0] > 0) & (d[:, 0] < 0.86 * rival) & (d[:, 0] < 0.75)
    back = np.argmax(S, 0); same = np.hypot(*(a.uv[i[back[o[:, 0]]]] - a.uv[i]).T) < 3.0
    return np.c_[i, o[:, 0]][ok & same]


def solve(c, X0, X, uv, sig):
    """correction p of camera c from 3D points X seen at uv (px): robust Gauss-Newton, wide first; inliers and covariance"""
    cam = Cam(c, X0); p = np.zeros(6); r = uv - cam.project(X, p); H = np.zeros((40, 40))
    q = (r / cam.pxm / 0.1).round().astype(int)                                                  # most common shift (10 cm bins)
    keys, cnt = np.unique(q, axis=0, return_counts=True); near = [(cnt[(np.abs(keys - k) <= 1).all(1)].sum(), *k) for k in keys]; best = max(near)
    k = (np.abs(q - best[1:]) <= 1.5).all(1); p[:2] = np.median(r[k], 0) / cam.pxm
    pr = PRIOR.copy()
    for scale in (6, 4, 3, 2, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0):
        s = np.maximum(sig, 0.4) * scale
        for _ in range(3):
            f0 = cam.project(X, p); r = (uv - f0) / s[:, None]; w = 1 / (1 + (r ** 2).sum(1) / 4) ** 2                           # Geman-McClure
            J = np.zeros((len(X), 2, 6)); e = np.array([.01, .01, 1e-3, 1e-3, 1e-3, 1e-3])
            for j in range(6):
                t = p.copy(); t[j] += e[j]; J[:, :, j] = (cam.project(X, t) - f0) / e[j] / s[:, None]
            rs = p / pr; wp = 1 / (1 + rs ** 2 / 9); H = np.einsum("n,nri,nrj->ij", w, J, J) + np.diag(wp / pr ** 2)
            d = np.linalg.solve(H, np.einsum("n,nri,nr->i", w, J, r) - wp * p / pr ** 2); p = p + d
            if np.abs(d).max() < 1e-5:
                break
    r = np.hypot(*(uv - cam.project(X, p)).T); inl = r < 3 * np.maximum(sig, 0.4)
    return cam, p, inl, r, np.linalg.inv(H)


def spread(cam, p, cov, corners):
    """1-sigma error (m) at the worst corner of the object, from the solution's covariance (tracks of neighbouring features are not
    independent: sigma x 3)"""
    f0 = cam.project(corners, p); J = np.stack([(cam.project(corners, p + d) - f0) / 1e-4 for d in np.eye(6) * 1e-4], -1)
    return 3 * float(np.sqrt(np.einsum("nri,ij,nrj->n", J, cov, J)).max() / cam.pxm)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("--mesh"); ap.add_argument("--align", default="align.json")
    ap.add_argument("--out", default="align_track.json"); ap.add_argument("--masks", default="masks_parts"); ap.add_argument("--scenes", default=""); ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--reach", type=int, default=6, help="frames apart at most"); ap.add_argument("--refs", type=int, default=4); ap.add_argument("--gate", type=float, default=3.0)
    ap.add_argument("--cross", action="store_true", help="also photos of scenes without any corrected photo, from similar views of other scenes"); ap.add_argument("--drop", default="drop_v3.txt")
    ap.add_argument("--min-pxm", type=float, default=10.0); ap.add_argument("--tracks", help="<align>_tracks.npz of tools_object_tracks.py: use its solved points instead of the mesh")
    ap.add_argument("--min-inliers", type=int, default=25); ap.add_argument("--max-sd", type=float, default=0.06, help="largest expected error at the object's ends (m)")
    o = ap.parse_args()
    d, ob = M.load_object(o.object); al = json.load(open(d / o.align)); X0 = np.array(al["centre"])
    raw = {c["name"]: c for c in M.cameras(RUN)[0]}; cor = {c["name"]: c for c in M.cameras(RUN, align=d / o.align)[0]}
    P = None
    if not o.tracks:
        V, F = (np.asarray(a) for a in read_obj(o.mesh)); P, _ = surface(V.astype(float), F.astype(int), 0.02)
    corners = np.concatenate([M.shape_corners(s) for s in ob["env"]]); box = M.box_corners(np.array(ob["box"]))
    frames = {}
    def frame(n, c, pad):
        if (n, pad) not in frames:
            frames[(n, pad)] = Frame(c, box, pad)
        return frames[(n, pad)]
    lifted = {}
    if o.tracks:                                                                            # solved details of tools_object_tracks.py: exact 3D points
        z, tz = np.load(d / "tracks_matches.npz"), np.load(d / o.tracks); own = np.searchsorted(z["start"], tz["feature"], side="right") - 1
        for i, n in enumerate(str(v) for v in z["names"]):
            k = own == i; f = argparse.Namespace(c=cor.get(n), uv=z["uv"][tz["feature"][k]].astype(float), ok=True); f.d = z["desc"][tz["feature"][k]].astype(np.float32); f.d /= np.maximum(np.linalg.norm(f.d, axis=1, keepdims=True), 1e-9); lifted[n] = (f, tz["X"][tz["point"][k]])
    def points(n):
        if n not in lifted:
            m = cv2.imread(str(d / o.masks / (n + ".png")), 0) if (d / o.masks / (n + ".png")).is_file() else None
            f = frame(n, cor[n], 0.3); lifted[n] = (f, lift(f, P, m) if f.ok else None)
        return lifted[n]
    def track(n, refs):
        b = frame(n, raw[n], o.gate); XX, uv, sg, src, got = [], [], [], [], []
        if not b.ok:
            return None
        for r in refs:
            f, X = points(r)
            if X is None:
                continue
            m = match(f, X, b, o.gate); got += [(j, X[i]) for i, j in m]; XX.append(X[m[:, 0]]); uv.append(b.uv[m[:, 1]]); sg.append(np.full(len(m), max(0.5, 0.012 * b.pxm))); src += [r] * len(m)
        if not XX or sum(map(len, XX)) < 12:
            return None
        XX, uv, sg = np.concatenate(XX), np.concatenate(uv), np.concatenate(sg); cam, p, inl, r, cov = solve(raw[n], X0, XX, uv, sg)
        q = dict(matches=len(XX), inliers=int(inl.sum()), rms_cm=float(np.sqrt((r[inl] ** 2).mean()) / cam.pxm * 100) if inl.any() else 999, sd_cm=100 * spread(cam, p, cov, corners),
                 wide_m=float(np.ptp(XX[inl][:, 0]) + np.ptp(XX[inl][:, 1])) if inl.sum() > 2 else 0, high_m=float(np.ptp(XX[inl][:, 2])) if inl.sum() > 2 else 0, shift_m=float(np.hypot(*p[:2])), refs=" ".join(refs))
        if o.tracks:                                                                        # its matched details carry on to the next frames
            j = {}
            for (a, x), g in zip(got, inl):
                if g:
                    j.setdefault(a, []).append(x)
            k = np.array(sorted(j), int); pend[n] = (argparse.Namespace(c=None, uv=b.uv[k], d=b.d[k], ok=True), np.array([np.mean(j[a], 0) for a in k]).reshape(-1, 3))
        return cam, p, q
    pend = {}
    scenes = defaultdict(list)
    left_out = {l.split("#")[0].strip() for l in open(d / o.drop, encoding="utf-8")} if o.drop and (d / o.drop).is_file() else set()
    usable = lambda n: n in cor and n not in left_out and (not o.tracks or n in lifted)
    for n in raw:
        if n not in left_out and (n not in cor or usable(n)):
            scenes[M.scene_of(n)].append(n)
    X0_ = lambda c: np.asarray(c["C"]) - X0
    azi = {n: np.degrees(np.arctan2(X0_(c)[0], -X0_(c)[1])) for n, c in raw.items()}; ppm = {n: c["fx"] / np.linalg.norm(X0_(c)) for n, c in raw.items()}

    def similar(n):
        """corrected photos of other scenes from about the same direction, two at most per scene, sharp ones first"""
        q = [(abs((azi[m] - azi[n] + 180) % 360 - 180) - 0.15 * ppm[m], m) for m in cor if usable(m) and M.scene_of(m) != M.scene_of(n) and abs((azi[m] - azi[n] + 180) % 360 - 180) < 18 and max(ppm[m], ppm[n]) / min(ppm[m], ppm[n]) < 3]
        out, per = [], defaultdict(int)
        for _, m in sorted(q):
            if per[M.scene_of(m)] < 2:
                out.append(m); per[M.scene_of(m)] += 1
        return out[:8]
    if o.test:                                                                              # known photos, from their neighbours only
        rng = np.random.default_rng(3); cand = [n for n in cor if any(m != n and 0 < abs(number(m) - number(n)) <= o.reach for m in scenes[M.scene_of(n)] if m in cor)]
        for n in sorted(rng.choice(cand, min(o.test, len(cand)), replace=False)):
            refs = sorted([m for m in scenes[M.scene_of(n)] if m in cor and m != n], key=lambda m: abs(number(m) - number(n)))[:o.refs]; refs = [m for m in refs if abs(number(m) - number(n)) <= o.reach]
            t = track(n, refs)
            if t is None:
                print(f"{n[:34]:34s} no matches"); continue
            cam, p, q = t; e = np.hypot(*(cam.project(corners, p) - pix(cor[n], corners)[0]).T) / cam.pxm * 100; e0 = np.hypot(*(cam.project(corners, np.zeros(6)) - pix(cor[n], corners)[0]).T) / cam.pxm * 100
            print(f"{n[:34]:34s} {q['inliers']:4d}/{q['matches']:4d} inliers, rms {q['rms_cm']:.1f} cm, expected {q['sd_cm']:.1f} cm; against the lettering solution: median {np.median(e):.1f} cm, worst corner {e.max():.1f} (run camera {np.median(e0):.0f})")
        return
    rows, new = [], {}
    for s, names in scenes.items():
        if o.scenes and (s not in o.scenes.split(",") if o.scenes != "rest" else s in BIG):
            continue
        known = {n for n in names if n in cor}; todo = [n for n in names if n not in cor and ppm[n] >= o.min_pxm]; first = set(known); failed = defaultdict(int)
        if not known and o.cross:                                                           # no corrected photo in this scene: similar views of other scenes
            for n in list(todo):
                refs = similar(n); t = track(n, refs) if refs else None
                if t is None:
                    continue
                cam, p, q = t; good = q["inliers"] >= o.min_inliers and q["sd_cm"] <= 100 * o.max_sd and q["wide_m"] >= 3 and q["inliers"] >= 0.25 * q["matches"]
                print(f"{n[:46]:46s} {'ok ' if good else 'NO '} {q['inliers']:4d}/{q['matches']:4d} inliers, rms {q['rms_cm']:.1f} cm, expected {q['sd_cm']:.1f} cm, over {q['wide_m']:.1f} x {q['high_m']:.1f} m, moved {q['shift_m'] * 100:.0f} cm, from {len(refs)} photos of other scenes", flush=True)
                if good:
                    R, C, z_ = cam.result(p); c = dict(raw[n]); c.update(R=R, C=C, rot=np.zeros(3), fx=c["fx"] * z_, fy=c["fy"] * z_); cor[n] = c; known.add(n); todo.remove(n); lifted.update({n: pend[n]} if n in pend else {})
                    new[n] = dict(R=R.tolist(), C=C.tolist(), zoom=float(z_), after_m=q["rms_cm"] / 100, shift_m=q["shift_m"], p=p.tolist(), tracked=True, sd_m=q["sd_cm"] / 100); rows.append(dict(photo=n, **q))
        while known and todo:
            dist = lambda n: min(abs(number(n) - number(k)) for k in known)
            todo.sort(key=lambda n: (failed[n], dist(n), number(n))); n = todo[0]
            if dist(n) > o.reach or failed[n] >= 2:
                break
            refs = sorted([k for k in known if abs(number(k) - number(n)) <= o.reach], key=lambda k: abs(number(k) - number(n)) + (0 if k in first else 0.5))[:o.refs]
            t = track(n, refs); good = t is not None and t[2]["inliers"] >= o.min_inliers and t[2]["sd_cm"] <= 100 * o.max_sd and t[2]["wide_m"] >= 1.5
            q = t[2] if t else dict(matches=0, inliers=0, rms_cm=999, sd_cm=999, wide_m=0, high_m=0, shift_m=0, refs=" ".join(refs))
            print(f"{n[:34]:34s} {'ok ' if good else 'NO '} {q['inliers']:4d}/{q['matches']:4d} inliers, rms {q['rms_cm']:.1f} cm, expected {q['sd_cm']:.1f} cm, over {q['wide_m']:.1f} x {q['high_m']:.1f} m, moved {q['shift_m'] * 100:.0f} cm, from {', '.join(str(number(r)) for r in refs)}", flush=True)
            if good:
                cam, p, _ = t; R, C, z = cam.result(p); c = dict(raw[n]); c.update(R=R, C=C, rot=np.zeros(3), fx=c["fx"] * z, fy=c["fy"] * z); cor[n] = c; known.add(n); todo.remove(n)
                if n in pend:
                    lifted[n] = pend[n]
                new[n] = dict(R=R.tolist(), C=C.tolist(), zoom=float(z), after_m=q["rms_cm"] / 100, shift_m=q["shift_m"], p=p.tolist(), tracked=True, sd_m=q["sd_cm"] / 100); rows.append(dict(photo=n, **q))
            else:
                failed[n] += 1
    al["cams"].update(new); json.dump(al, open(d / o.out, "w"), indent=0)
    if rows:
        with open(d / (Path(o.out).stem + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(new)} photos added -> {d / o.out} ({len(al['cams'])} in all)")


if __name__ == "__main__":
    main()
