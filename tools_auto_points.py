"""Automatic control points on textured spots (lettering, window corners, panel seams) in weak areas of the model.

For each region (a box in the BA12 frame) the tool:
  1. picks photos that see the region large and unblocked (seed photos, different directions),
  2. finds strong corners there and starts each one in 3D where its ray hits a ShipSDF run's surface,
  3. matches the corner in every other photo that sees the spot: the target photo is warped into the seed photo through
     the local surface plane, then normalized cross-correlation (sub-pixel peak; flat or repeated peaks are rejected),
  4. triangulates it with the BA12 camera poses (robust; outlier views dropped), matches again around the new point,
     triangulates again,
  5. keeps it only if it is seen in >= --min-views photos from >= --min-scenes video shots, with a clear angle spread,
     RMS reprojection <= --max-rms px and a 3D sigma <= --max-sigma m.
A patch that is not flat (railing in front of a wall, a corner against the sky, a reflection) does not match across
wide angles, so it drops out by itself.

Output: CSV (point,x,y,z,views,scenes,angle_deg,rms_px,sigma_cm,dist_cm,region,seed,u,v) in the BA12 frame, plus a check
sheet. The user's clicks are never read or written. Photos in DO NOT USE / _doubles / unplaced and the user's wrong-camera
list are never used.

usage: PYTHONPATH=. python tools_auto_points.py <run> <out.csv> --region name:x0,x1,y0,y1,z0,z1 [...] [--sheet out.jpg]
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_shipsdf as T
from tools_sil_eval import read_cameras

BA = Path("work-rs-data2/control-mesh-ba12")
DEV = "cuda"
BOX_LO, BOX_HI = np.array([0.0, -13.0, 4.6]), np.array([104.0, 13.0, 40.0])


def excluded_names():
    """File names in the folders the user excluded (DO NOT USE, _doubles, unplaced), lower case."""
    out = set()
    for p in Path("work-rs-data2/by_angle").rglob("*"):
        if p.is_file() and any(part.casefold() in ("do not use", "_doubles", "unplaced") for part in p.parts):
            out.add(p.name.casefold())
    return out


def scene_of(name):
    m = re.match(r"(.+?_s\d{3})_\d+", name)
    return m.group(1) if m else name


def load_model(run):
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location=DEV)
    ck["model"].setdefault("bend", torch.zeros(3, device=DEV))
    ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=DEV))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(DEV)
    m.load_state_dict(ck["model"]); m.eval()
    return m


class Field:
    """Signed distance (metres) of a ShipSDF run, batched."""
    def __init__(self, m):
        self.m = m
        self.c = T.CENTER.to(DEV)

    @torch.no_grad()
    def sdf(self, X):
        out = [self.m.sdf((X[k:k + 32768] - self.c) / T.SCALE) * T.SCALE for k in range(0, len(X), 32768)]
        return torch.cat(out) if out else torch.zeros(0, device=DEV)

    def normal(self, X):
        X = X.clone().requires_grad_(True)
        with torch.enable_grad():
            s = self.m.sdf((X - self.c) / T.SCALE) * T.SCALE
            g = torch.autograd.grad(s.sum(), X)[0]
        return (g / (g.norm(dim=-1, keepdim=True) + 1e-9)).detach()

    @torch.no_grad()
    def raycast(self, O, D, tmax, steps=260):
        """First surface hit along rays O + t D (D unit), t in (t0, tmax); inf where none."""
        O = torch.as_tensor(O, dtype=torch.float32, device=DEV); D = torch.as_tensor(D, dtype=torch.float32, device=DEV)
        tmax = torch.as_tensor(tmax, dtype=torch.float32, device=DEV).expand(len(O)).clone()
        lo = torch.as_tensor(BOX_LO, dtype=torch.float32, device=DEV); hi = torch.as_tensor(BOX_HI, dtype=torch.float32, device=DEV)
        inv = 1.0 / torch.where(D.abs() < 1e-9, torch.full_like(D, 1e-9), D)
        ta, tb = (lo - O) * inv, (hi - O) * inv
        t0 = torch.minimum(ta, tb).amax(-1).clamp(min=0.3); t1 = torch.minimum(torch.maximum(ta, tb).amin(-1), tmax)
        t = t0.clone(); tprev = t0.clone()
        alive = t0 < t1
        hit = torch.full((len(O),), float("inf"), device=DEV)
        for _ in range(steps):
            idx = alive.nonzero().squeeze(1)
            if len(idx) == 0:
                break
            s = self.sdf(O[idx] + D[idx] * t[idx, None])
            h = s < 0.004
            if h.any():
                hi_ = idx[h]
                a, b = tprev[hi_].clone(), t[hi_].clone()        # sign change in [a, b] (or b already on it)
                for _ in range(10):
                    mid = 0.5 * (a + b)
                    sm = self.sdf(O[hi_] + D[hi_] * mid[:, None])
                    inside = sm < 0
                    b = torch.where(inside, mid, b); a = torch.where(inside, a, mid)
                hit[hi_] = b
                alive[hi_] = False
            go = idx[~h]
            tprev[go] = t[go]
            t[go] = t[go] + (s[~h] * 0.8).clamp(0.01, 1.5)
            alive[go] = t[go] < t1[go]
        return hit


class Cams:
    def __init__(self, cams):
        self.c = cams
        self.name = [c["name"] for c in cams]
        self.K = np.array([[[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]] for c in cams])
        self.R = np.array([c["R"] for c in cams]); self.t = np.array([c["t"] for c in cams])
        self.C = -np.einsum("nji,nj->ni", self.R, self.t)
        self.wh = np.array([[c["w"], c["h"]] for c in cams], float)
        self.f = np.array([c["fx"] for c in cams])
        self.scene = [scene_of(n) for n in self.name]
        self._img = {}

    def project(self, i, X):
        Xc = X @ self.R[i].T + self.t[i]
        uv = (Xc[..., :2] / Xc[..., 2:3]) * [self.K[i, 0, 0], self.K[i, 1, 1]] + [self.K[i, 0, 2], self.K[i, 1, 2]]
        return uv, Xc[..., 2]

    def ray(self, i, uv):
        """World ray directions (unit) through COLMAP pixel coordinates uv (n,2)."""
        x = np.c_[(uv[:, 0] - self.K[i, 0, 2]) / self.K[i, 0, 0], (uv[:, 1] - self.K[i, 1, 2]) / self.K[i, 1, 1], np.ones(len(uv))]
        d = x @ self.R[i]            # R^T x
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def gray(self, i):
        if i not in self._img:
            if len(self._img) > 120:
                self._img.pop(next(iter(self._img)))
            im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / self.name[i]), np.uint8), cv2.IMREAD_GRAYSCALE)
            self._img[i] = im.astype(np.float32)
        return self._img[i]

    def homography(self, i, j, X0, n):
        """Seed i -> target j pixel homography (COLMAP pixels) induced by the plane through X0 with normal n."""
        a = self.R[i].T @ np.linalg.inv(self.K[i])
        d = float(n @ X0); Ci = self.C[i]
        H = self.K[j] @ (np.outer(self.R[j] @ Ci + self.t[j], n) + (d - n @ Ci) * self.R[j]) @ a
        return H / H[2, 2]


def hpt(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


SHIFT = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])      # cv2 pixel -> COLMAP pixel
UNSHIFT = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])


def _no(why, r):
    if why is not None:
        why.append(r)
    return None


def match(cams, i, j, uv_s, X0, n, h, R, why=None):
    """Find seed pixel uv_s (COLMAP) of photo i in photo j. R: search radius in SEED pixels (the depth along the seed ray
    is what is unknown). The patch is widened so it covers at least 11 target pixels. Returns (uv_t COLMAP, ncc,
    second-best ncc) or None."""
    H = cams.homography(i, j, X0, n)
    Hcv = UNSHIFT @ H @ SHIFT
    p0 = uv_s - 0.5
    jac = np.stack([hpt(Hcv, p0 + e) - hpt(Hcv, p0 - e) for e in (np.array([1.0, 0]), np.array([0, 1.0]))], 1) / 2
    r = np.sqrt(abs(np.linalg.det(jac)))                    # target px per seed px
    if not 0.18 <= r <= 3.0 or np.linalg.cond(jac) > 4:
        return _no(why, "scale")
    h = int(np.clip(max(h, 5.5 / r), h, 32))
    R = R + 2.5 / r                                         # + room for about 2.5 target pixels of pose error
    if not np.isfinite(R):
        return _no(why, "scale")
    R = int(min(np.ceil(R), 48))
    S = h + R
    q0 = np.round(p0) - S                                   # window origin (cv2 seed pixels)
    tgt = cams.gray(j)
    M = Hcv @ np.array([[1, 0, q0[0]], [0, 1, q0[1]], [0, 0, 1.0]])
    src = tgt
    if r > 1.25:                                            # target finer than the seed: low-pass before resampling
        src = cv2.GaussianBlur(tgt, (0, 0), 0.6 * np.sqrt(r * r - 1))
    W = cv2.warpPerspective(src, M, (2 * S + 1, 2 * S + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    if (W < 0).any():
        return _no(why, "target-border")
    seed = cams.gray(i)
    if r < 0.8:                                             # target coarser than the seed: blur the seed patch to match
        sg = 0.6 * np.sqrt(1 / (r * r) - 1); m_ = int(3 * sg) + 3
        y0, x0 = int(p0[1]) - h - m_, int(p0[0]) - h - m_
        if y0 < 0 or x0 < 0 or y0 + 2 * h + 2 * m_ + 2 > seed.shape[0] or x0 + 2 * h + 2 * m_ + 2 > seed.shape[1]:
            return _no(why, "outside")
        blk = cv2.GaussianBlur(seed[y0:y0 + 2 * h + 2 * m_ + 2, x0:x0 + 2 * h + 2 * m_ + 2], (0, 0), sg)
        patch = cv2.getRectSubPix(blk, (2 * h + 1, 2 * h + 1), (p0[0] - x0, p0[1] - y0))
    else:
        patch = cv2.getRectSubPix(seed, (2 * h + 1, 2 * h + 1), (float(p0[0]), float(p0[1])))
    if patch.std() < 6:
        return _no(why, "texture")
    res = cv2.matchTemplate(W, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    x, y = loc
    if not (0 < x < res.shape[1] - 1 and 0 < y < res.shape[0] - 1):
        return _no(why, "edge-of-window")
    # second best = best other local maximum (the main peak's own shoulder does not count)
    lm = (res >= cv2.dilate(res, np.ones((3, 3), np.uint8))) & (res > -0.5)
    lm[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = False
    second = float(res[lm].max()) if lm.any() else -1.0
    # a corner needs a peak that is sharp in every direction (an edge gives a ridge)
    dxx = res[y, x - 1] - 2 * best + res[y, x + 1]; dyy = res[y - 1, x] - 2 * best + res[y + 1, x]
    dxy = (res[y - 1, x - 1] + res[y + 1, x + 1] - res[y - 1, x + 1] - res[y + 1, x - 1]) / 4
    ev = np.linalg.eigvalsh(np.array([[dxx, dxy], [dxy, dyy]]))       # both negative at a peak
    # (curvature per seed pixel^2 falls with r^2 when the target is coarser and was resampled up)
    if ev[1] > -0.01 * min(1.0, r) ** 2 or ev[0] / min(ev[1], -1e-12) > 12:
        return _no(why, "flat-peak")
    dx = 0.5 * (res[y, x - 1] - res[y, x + 1]) / (res[y, x - 1] - 2 * best + res[y, x + 1] - 1e-9)
    dy = 0.5 * (res[y - 1, x] - res[y + 1, x]) / (res[y - 1, x] - 2 * best + res[y + 1, x] - 1e-9)
    if abs(dx) > 1 or abs(dy) > 1:
        return _no(why, "subpixel")
    q = q0 + np.array([x + dx + h, y + dy + h])             # matched seed-frame position (cv2)
    uv_t = hpt(Hcv, q) + 0.5
    return uv_t, float(best), float(second)


def triangulate(cams, obs, X=None):
    """obs: list of (cam, uv). Least-squares point; returns X, residuals (px), covariance (m^2, 1 px noise)."""
    if X is None:
        A = []
        for i, uv in obs:
            P = cams.K[i] @ np.c_[cams.R[i], cams.t[i]]
            A += [uv[0] * P[2] - P[0], uv[1] * P[2] - P[1]]
        X = np.linalg.svd(np.array(A))[2][-1]
        X = X[:3] / X[3]
    for _ in range(8):
        r, Jm = [], []
        for i, uv in obs:
            Xc = cams.R[i] @ X + cams.t[i]
            fx, fy = cams.K[i, 0, 0], cams.K[i, 1, 1]
            p = np.array([fx * Xc[0] / Xc[2] + cams.K[i, 0, 2], fy * Xc[1] / Xc[2] + cams.K[i, 1, 2]])
            r.append(p - uv)
            dp = np.array([[fx / Xc[2], 0, -fx * Xc[0] / Xc[2] ** 2], [0, fy / Xc[2], -fy * Xc[1] / Xc[2] ** 2]]) @ cams.R[i]
            Jm.append(dp)
        r = np.concatenate(r); Jm = np.concatenate(Jm)
        dX = np.linalg.lstsq(Jm, -r, rcond=None)[0]
        X = X + dX
        if np.linalg.norm(dX) < 1e-5:
            break
    res = np.linalg.norm(r.reshape(-1, 2), axis=1)
    try:
        cov = np.linalg.inv(Jm.T @ Jm)
        if not np.all(np.isfinite(cov)) or np.any(np.linalg.eigvalsh(0.5 * (cov + cov.T)) < 0):
            cov = np.eye(3)
    except np.linalg.LinAlgError:
        cov = np.eye(3)
    cov = 0.5 * (cov + cov.T)
    return X, res, cov


def robust(cams, obs, max_px):
    X, res, cov = triangulate(cams, obs)
    while len(obs) > 3:
        k = int(np.argmax(res))
        if res[k] <= max(max_px, 3 * np.median(res)):
            break
        obs = obs[:k] + obs[k + 1:]
        X, res, cov = triangulate(cams, obs, X)
    return X, res, cov, obs


def spread_deg(cams, X, idx):
    d = X - cams.C[idx]; d /= np.linalg.norm(d, axis=1, keepdims=True)
    c = np.clip(d @ d.T, -1, 1)
    return float(np.degrees(np.arccos(c.min())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--region", action="append", required=True, help="name:x0,x1,y0,y1,z0,z1 (BA12 metres)")
    ap.add_argument("--seeds", type=int, default=6, help="seed photos per region")
    ap.add_argument("--seed-pool", type=int, default=40, help="photos ray cast when choosing seeds")
    ap.add_argument("--per-shot", type=int, default=4, help="photos per video shot tried for one corner")
    ap.add_argument("--corners", type=int, default=150, help="corners per seed photo")
    ap.add_argument("--half", type=int, default=10, help="patch half size (seed pixels)")
    ap.add_argument("--min-ncc", type=float, default=0.82)
    ap.add_argument("--min-views", type=int, default=5)
    ap.add_argument("--min-scenes", type=int, default=3, help="different video shots (or single photos) needed")
    ap.add_argument("--max-loso", type=float, default=0.05, help="max move (m) when one shot is left out")
    ap.add_argument("--max-dist", type=float, default=0.6, help="max distance (m) from the run's surface")
    ap.add_argument("--min-angle", type=float, default=10.0)
    ap.add_argument("--max-rms", type=float, default=1.0)
    ap.add_argument("--max-sigma", type=float, default=0.03)
    ap.add_argument("--max-rate", type=float, default=0.6, help="leave out photos whose mask false-outside rate "
                    "(photo_trust_ba12_v4.txt) is above this: training drops them too (wrong pose or wrong mask)")
    ap.add_argument("--max-views", type=int, default=40, help="target photos tried per corner (best resolution first)")
    ap.add_argument("--sheet")
    ap.add_argument("--pose-from", help="ShipSDF run whose camera_corrections.csv (small per-photo rotations) to apply")
    ap.add_argument("--gpu-frac", type=float, default=0.1)
    ap.add_argument("--skip-seeds", help="file of photo names (one per line) never used as seed photos, e.g. the seeds of "
                    "earlier searches, so a new search starts from other photos (they are still used as match views)")
    ap.add_argument("--known", help="CSV of points found before: seed corners whose ray hits the model within --known-r "
                    "of one are not matched again")
    ap.add_argument("--known-r", type=float, default=0.08, help="m, see --known")
    o = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)

    bad = excluded_names() | {l.strip().casefold() for l in open("work-rs-data2/cameras_wrong_user.txt", encoding="utf-8") if l.strip()}
    trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
    allc = [c for c in read_cameras(BA) if c["name"].casefold() not in bad and trust.get(c["name"], 0.0) <= o.max_rate
            and (BA / "dense/images" / c["name"]).exists()]
    if o.pose_from:                    # per-photo ray rotations a ShipSDF run learned (--pose): rd' = rd + w x rd
        corr = {}
        for r_ in csv.DictReader(open(f"work-rs-data2/shipsdf/{o.pose_from}/camera_corrections.csv", encoding="utf-8")):
            corr[r_["photo"]] = np.array([float(r_[k]) for k in ("rx_mrad", "ry_mrad", "rz_mrad")]) * 1e-3
        n_c = 0
        for c in allc:
            w = corr.get(c["name"])
            if w is None or not np.any(w):
                continue
            Rw, _ = cv2.Rodrigues(w.reshape(3, 1))
            C = -c["R"].T @ c["t"]
            c["R"] = c["R"] @ Rw.T                 # world ray d is seen as Rw d: camera rotation R Rw^T, same centre
            c["t"] = -c["R"] @ C
            n_c += 1
        print(f"camera rotations from {o.pose_from} applied to {n_c} photos", flush=True)
    cams = Cams(allc)
    print(f"{len(allc)} usable photos (mask rate <= {o.max_rate}; excluded folders and wrong cameras left out)", flush=True)
    skip = set()
    if o.skip_seeds:
        skip = {l.strip().casefold() for l in open(o.skip_seeds, encoding="utf-8") if l.strip()}
        print(f"{sum(c['name'].casefold() in skip for c in allc)} photos are not used as seeds (--skip-seeds)", flush=True)
    KN = None
    if o.known:
        KN = np.array([[float(r[c]) for c in "xyz"] for r in csv.DictReader(open(o.known, encoding="utf-8"))])
        print(f"{len(KN)} known points: corners within {o.known_r * 100:.0f} cm of one are skipped", flush=True)
    F = Field(load_model(o.run))

    rows = []
    for spec in o.region:
        if rows:
            write_rows(list(rows), o.out)          # save what we have after every region
        rname, box = spec.split(":")
        b = np.array(list(map(float, box.split(","))))
        lo, hi = b[[0, 2, 4]], b[[1, 3, 5]]
        # --- seed photos: many grid rays hitting the region, unblocked ---
        score = np.zeros(len(allc)); hits = {}
        corners3 = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        area = np.zeros(len(allc))
        for i in range(len(allc)):                     # cheap first pass: size of the region's box in the photo
            uv, z = cams.project(i, corners3)
            if (z <= 0.5).any():
                continue
            a = np.clip(uv.min(0), 0, cams.wh[i] - 1); bb = np.clip(uv.max(0), 0, cams.wh[i] - 1)
            if (bb - a).min() >= 40:
                area[i] = (bb - a).prod()
        pool = [i for i in np.argsort(-area)[:o.seed_pool] if area[i] > 0]
        G, O_, D_, own = [], [], [], []
        for i in pool:                                 # all pool photos' grid rays in one ray cast
            uv, z = cams.project(i, corners3)
            a = np.clip(uv.min(0), 0, cams.wh[i] - 1); bb = np.clip(uv.max(0), 0, cams.wh[i] - 1)
            gx, gy = np.meshgrid(np.arange(a[0], bb[0], 12.0), np.arange(a[1], bb[1], 12.0))
            g = np.c_[gx.ravel(), gy.ravel()]
            if len(g) > 6000:
                g = g[np.random.default_rng(0).choice(len(g), 6000, replace=False)]
            G.append(g); D_.append(cams.ray(i, g)); O_.append(np.repeat(cams.C[i][None], len(g), 0)); own.append(np.full(len(g), i))
        if pool:
            G, D_, O_, own = np.concatenate(G), np.concatenate(D_), np.concatenate(O_), np.concatenate(own)
            th = F.raycast(O_, D_, 1e4).cpu().numpy()
            P = O_ + D_ * th[:, None]
            inside = np.isfinite(th) & (P >= lo).all(1) & (P <= hi).all(1)
            for i in pool:
                s_ = (own == i) & inside
                score[i] = s_.sum() * 144.0            # pixels on the region's surface
                hits[i] = (G[s_], P[s_])
        order = np.argsort(-score)
        seeds, dirs = [], []
        cen = (lo + hi) / 2
        for i in order:
            if score[i] < 3000 or len(seeds) >= o.seeds:
                break
            if cams.name[i].casefold() in skip:
                continue
            v = cen - cams.C[i]; v /= np.linalg.norm(v)
            if any(v @ d > np.cos(np.radians(12)) for d in dirs):      # want clearly different directions
                continue
            seeds.append(i); dirs.append(v)
        print(f"region {rname}: seed photos " + ", ".join(f"{cams.name[i]} ({score[i] / 1e3:.0f}k px)" for i in seeds), flush=True)

        for i in seeds:
            img = cams.gray(i)
            g, P = hits[i]
            mask = np.zeros(img.shape, np.uint8)
            for (u, v) in g:
                cv2.rectangle(mask, (int(u - 6), int(v - 6)), (int(u + 6), int(v + 6)), 255, -1)
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
            mask[:o.half + 30, :] = 0; mask[-o.half - 30:, :] = 0; mask[:, :o.half + 30] = 0; mask[:, -o.half - 30:] = 0
            pts = cv2.goodFeaturesToTrack(img, o.corners, 0.02, 10, mask=mask, blockSize=5)
            if pts is None:
                continue
            pts = cv2.cornerSubPix(img, pts.astype(np.float32), (4, 4), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(-1, 2)
            uvs = pts.astype(np.float64) + 0.5                                  # COLMAP pixels
            D = cams.ray(i, uvs)
            th = F.raycast(np.repeat(cams.C[i][None], len(uvs), 0), D, 1e4).cpu().numpy()
            X0s = cams.C[i] + D * th[:, None]
            ok = np.isfinite(th) & (X0s >= lo - 0.3).all(1) & (X0s <= hi + 0.3).all(1)
            if KN is not None and ok.any():
                near = np.full(len(ok), False)
                near[ok] = np.sqrt(((X0s[ok][:, None, :] - KN[None]) ** 2).sum(-1)).min(1) < o.known_r
                ok &= ~near
            uvs, X0s = uvs[ok], X0s[ok]
            if not len(X0s):
                continue
            N0 = F.normal(torch.tensor(X0s, dtype=torch.float32, device=DEV)).cpu().numpy()
            # candidate photos per corner: in view, facing, similar scale, unblocked
            cand = []
            for k in range(len(X0s)):
                X0, n0 = X0s[k], N0[k]
                if np.dot(n0, cams.C[i] - X0) < 0:
                    n0 = -n0; N0[k] = n0
                lst = []
                gsd_s = np.linalg.norm(X0 - cams.C[i]) / cams.f[i]
                for j in range(len(allc)):
                    if j == i:
                        continue
                    uv, z = cams.project(j, X0[None])
                    if z[0] <= 1 or not (40 <= uv[0, 0] < cams.wh[j, 0] - 40 and 40 <= uv[0, 1] < cams.wh[j, 1] - 40):
                        continue
                    v = cams.C[j] - X0; L = np.linalg.norm(v)
                    if v @ n0 / L < np.cos(np.radians(72)):
                        continue
                    gsd = L / cams.f[j]
                    if not 0.18 <= gsd_s / gsd <= 3.0:
                        continue
                    lst.append((gsd, j))
                lst.sort()                                    # best resolution first, at most --per-shot photos per video shot
                per, pick = {}, []
                for gsd, j in lst:
                    sc = cams.scene[j]
                    if per.get(sc, 0) < o.per_shot:
                        per[sc] = per.get(sc, 0) + 1; pick.append(j)
                cand.append(pick[:o.max_views * 2])
            # visibility of each (corner, photo) pair in one batch
            pairs = [(k, j) for k in range(len(X0s)) for j in cand[k]]
            vis = {}
            if pairs:
                Xp = np.array([X0s[k] for k, _ in pairs]); Cp = cams.C[[j for _, j in pairs]]
                L = np.linalg.norm(Xp - Cp, axis=1); Dp = (Xp - Cp) / L[:, None]
                th = F.raycast(Cp, Dp, L + 0.5).cpu().numpy()
                for (k, j), t_, l_ in zip(pairs, th, L):
                    if np.isfinite(t_) and t_ > l_ - 0.25:
                        vis.setdefault(k, []).append(j)
            n_ok = 0; st = dict(cand=0, vis=0, m1=0, r1=0, m2=0, fin=0); import time as _t; t_m = _t.time()
            for k in range(len(X0s)):
                X0, n0 = X0s[k], N0[k]
                js = vis.get(k, [])[:o.max_views]
                st["cand"] += len(cand[k]); st["vis"] += len(js)
                if len(js) < o.min_views - 1:
                    continue
                obs = [(i, uvs[k])]
                ppm = cams.f[i] / np.linalg.norm(cams.C[i] - X0)          # seed pixels per metre at the spot
                for j in js:
                    a_ = cams.C[i] - X0; b_ = cams.C[j] - X0
                    sin_ = np.linalg.norm(np.cross(a_, b_)) / (np.linalg.norm(a_) * np.linalg.norm(b_))
                    R = 0.25 * ppm * sin_ + 1
                    mres = match(cams, i, j, uvs[k], X0, n0, o.half, R)
                    if mres and mres[1] >= o.min_ncc and mres[2] < mres[1] - 0.08:
                        obs.append((j, mres[0]))
                st["m1"] += len(obs) - 1
                if len(obs) < o.min_views:
                    continue
                X, res, cov, obs = robust(cams, obs, 2.0)
                st["r1"] += len(obs)
                if len(obs) < o.min_views or obs[0][0] != i:
                    continue
                # second pass: match again around the triangulated point (smaller window), then final triangulation
                n1 = F.normal(torch.tensor(X[None], dtype=torch.float32, device=DEV)).cpu().numpy()[0]
                if n1 @ (cams.C[i] - X) < 0:
                    n1 = -n1
                obs2 = [(i, uvs[k])]
                sig = float(np.sqrt(max(np.trace(cov), 0.0)))
                if not np.all(np.isfinite(X)):
                    continue
                for j in js:
                    a_ = cams.C[i] - X; b_ = cams.C[j] - X
                    sin_ = np.linalg.norm(np.cross(a_, b_)) / (np.linalg.norm(a_) * np.linalg.norm(b_))
                    R = min((3 * sig + 0.03) * ppm * sin_, 12) + 0.5
                    mres = match(cams, i, j, uvs[k], X, n1, o.half, R)
                    if mres and mres[1] >= o.min_ncc and mres[2] < mres[1] - 0.08:
                        obs2.append((j, mres[0]))
                st["m2"] += len(obs2) - 1
                if len(obs2) < o.min_views:
                    continue
                X, res, cov, obs2 = robust(cams, obs2, 1.5)
                idx = [j for j, _ in obs2]
                scenes = len({cams.scene[j] for j in idx})
                ang = spread_deg(cams, X, np.array(idx))
                rms = float(np.sqrt(np.mean(res ** 2)))
                sig = float(np.sqrt(np.linalg.eigvalsh(cov).max()) * max(rms, 0.5))
                # leave one video shot out at a time: the point must not move (a wrong match in a single shot, e.g. the
                # next letter of a word or the next window, is consistent on its own and only shows up this way)
                loso = 0.0
                if scenes >= o.min_scenes:
                    for sc in {cams.scene[j] for j in idx}:
                        sub = [ob for ob in obs2 if cams.scene[ob[0]] != sc]
                        if len({cams.scene[j] for j, _ in sub}) < 2 or len(sub) < 3:
                            continue
                        Xs, _, _ = triangulate(cams, sub, X)
                        loso = max(loso, float(np.linalg.norm(Xs - X)))
                dsurf = float(F.sdf(torch.tensor(X[None], dtype=torch.float32, device=DEV)).item())
                why = [w for w, bad_ in (("views", len(obs2) < o.min_views), ("shots", scenes < o.min_scenes), ("angle", ang < o.min_angle),
                                         ("rms", rms > o.max_rms), ("sigma", sig > o.max_sigma), ("seed", obs2[0][0] != i),
                                         ("leave-one-shot-out", loso > o.max_loso), ("far from model", abs(dsurf) > o.max_dist)) if bad_]
                for w in why:
                    st[w] = st.get(w, 0) + 1
                if why:
                    continue
                st["fin"] += 1
                d = float(F.sdf(torch.tensor(X[None], dtype=torch.float32, device=DEV)).item())
                rows.append(dict(X=X, views=len(obs2), scenes=scenes, angle=ang, rms=rms, sigma=sig, dist=d, region=rname, loso=loso,
                                 seed=cams.name[i], uv=uvs[k], obs=[(cams.name[j], uv) for j, uv in obs2]))
                n_ok += 1
            print(f"  {cams.name[i]}: {len(X0s)} corners on the region, {n_ok} accepted  (candidate views {st['cand']}, "
                  f"visible {st['vis']}, matched {st['m1']}, kept after triangulation {st['r1']}, second pass {st['m2']}; "
                  f"matching {_t.time() - t_m:.0f} s; rejected for " + ", ".join(f"{k} {v}" for k, v in st.items()
                  if k not in ("cand", "vis", "m1", "r1", "m2", "fin")) + ")", flush=True)

    keep = write_rows(rows, o.out)
    d = np.array([r["dist"] for r in keep]) * 100
    print(f"{len(keep)} points written to {o.out}" + (f"; distance to the {o.run} surface: median {np.median(np.abs(d)):.1f} cm, "
          f"p90 {np.percentile(np.abs(d), 90):.1f} cm, beyond 10 cm: {int((np.abs(d) > 10).sum())}" if len(d) else ""), flush=True)
    if o.sheet and keep:
        sheet(cams, keep, o.sheet)


def write_rows(rows, out):
    """Merge duplicates (same spot from several seeds; keep the best determined one) and write the CSV."""
    rows.sort(key=lambda r: (r["sigma"], -r["views"]))
    keep = []
    for r in rows:
        if all(np.linalg.norm(r["X"] - q["X"]) > 0.08 for q in keep):
            keep.append(r)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "x", "y", "z", "views", "scenes", "angle_deg", "rms_px", "sigma_cm", "loso_cm", "dist_cm", "region", "seed", "u", "v", "obs"])
        for k, r in enumerate(keep):
            w.writerow([f"auto {k}", *(f"{v:.4f}" for v in r["X"]), r["views"], r["scenes"], f"{r['angle']:.1f}", f"{r['rms']:.2f}",
                        f"{r['sigma'] * 100:.1f}", f"{r['loso'] * 100:.1f}", f"{r['dist'] * 100:.1f}", r["region"], r["seed"], f"{r['uv'][0]:.2f}", f"{r['uv'][1]:.2f}",
                        ";".join(f"{n}@{uv[0]:.2f},{uv[1]:.2f}" for n, uv in r["obs"])])
    return keep


def sheet(cams, keep, out, per=4, cell=150, max_rows=60):
    """One row per point: seed crop and up to `per` other photos (widest angles first), final point as a red cross."""
    name2i = {n: i for i, n in enumerate(cams.name)}
    rows = []
    for k, r in enumerate(keep[:max_rows]):
        idx = [name2i[n] for n, _ in r["obs"]]
        order = [0]
        d = r["X"] - cams.C[idx]; d /= np.linalg.norm(d, axis=1, keepdims=True)
        while len(order) < min(per + 1, len(idx)):
            rest = [q for q in range(len(idx)) if q not in order]
            order.append(max(rest, key=lambda q: min(np.arccos(np.clip(d[q] @ d[p], -1, 1)) for p in order)))
        tiles = []
        for q in order:
            i = idx[q]
            im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / cams.name[i]), np.uint8), cv2.IMREAD_COLOR)
            uv, _ = cams.project(i, r["X"][None]); uv = uv[0] - 0.5
            c = cv2.getRectSubPix(im, (40, 40), (float(uv[0]), float(uv[1])))
            c = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
            m = r["obs"][q][1] - 0.5 - uv                      # matched position relative to the final point
            s = cell / 40
            cx, cy = cell / 2 + m[0] * s, cell / 2 + m[1] * s
            cv2.drawMarker(c, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
            cv2.drawMarker(c, (cell // 2, cell // 2), (0, 0, 255), cv2.MARKER_CROSS, 18, 1)
            cv2.putText(c, cams.name[i][:22], (2, cell - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            tiles.append(c)
        while len(tiles) < per + 1:
            tiles.append(np.full((cell, cell, 3), 255, np.uint8))
        lab = np.full((cell, 230, 3), 255, np.uint8)
        X = r["X"]
        for li, t in enumerate([f"auto {k} ({r['region']})", f"x {X[0]:.2f} y {X[1]:.2f} z {X[2]:.2f}",
                                f"{r['views']} photos, {r['scenes']} shots", f"spread {r['angle']:.0f} deg, rms {r['rms']:.2f} px",
                                f"sigma {r['sigma'] * 100:.1f} cm, 1-out {r['loso'] * 100:.1f} cm", f"model surface {r['dist'] * 100:+.0f} cm"]):
            cv2.putText(lab, t, (4, 20 + 22 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.hstack([lab] + tiles))
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
