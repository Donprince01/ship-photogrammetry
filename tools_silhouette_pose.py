"""Camera poses by fitting the Rhino hull's silhouette to each frame's ship mask.

    python tools_silhouette_pose.py <shot> <start-xmp-dir> <out-dir> [waterline_m]

Why: the RealityScan solve of the kzPV video swapped bow and stern in part of the
video (the superstructure looks alike from both ends), and control points made from
that solve carry the same error, so PnP on them reproduces it. The mask is
independent evidence.

For each frame of <shot> in video order: candidates are the previous frame's result,
the frame's own pose from start-xmp-dir (if any) and that pose with the ship's ends
swapped (camera turned 180 degrees about the vertical through the ship's centre). Each
is refined (Nelder-Mead on rotation, centre, focal) to minimise a silhouette mismatch
with the mask: hull surface points above the waterline are splatted at quarter
resolution and closed into a silhouette S; cost = (|S - M| + 0.5 |M - S|) / |S u M|
(mask pixels the hull lacks, e.g. the mast, cost half). Best candidate wins.
Writes out-dir/<stem>.xmp (same format as tools_pnp_priors.py) and out-dir/fit.csv.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_icp import read_obj, sample_surface
from tools_pnp_priors import XMP
from tools_gcp_from_hull import read_cam

WORK = Path(__file__).parent / "work-rs-data2"
SCALE = 4
CENTRE = np.array([51.6, 0.0, 0.0])


def nelder_mead(fun, simplex, maxfev=600):
    """Plain Nelder-Mead (no scipy in the venv). Returns (best x, best value)."""
    S = [np.array(p, float) for p in simplex]
    F = [fun(p) for p in S]
    n = len(S) - 1
    for _ in range(maxfev):
        o = np.argsort(F)
        S, F = [S[i] for i in o], [F[i] for i in o]
        c = np.mean(S[:-1], axis=0)
        xr = c + (c - S[-1]); fr = fun(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1]); fe = fun(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (S[-1] - c); fc = fun(xc)
            if fc < F[-1]:
                S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (p - S[0]) for p in S[1:]]
                F = [F[0]] + [fun(p) for p in S[1:]]
        if np.max(np.abs(np.array(F) - F[0])) < 1e-5:
            break
    i = int(np.argmin(F))
    return S[i], F[i]


def silhouette(P, R, C, f35, w, h):
    Xc = (R @ (P - C).T).T
    z = Xc[:, 2]
    ok = z > 1
    f = f35 / 36 * max(w, h) / SCALE
    u = (Xc[ok, 0] / z[ok] * f + w / SCALE / 2).astype(int)
    v = (Xc[ok, 1] / z[ok] * f + h / SCALE / 2).astype(int)
    S = np.zeros((h // SCALE, w // SCALE), np.uint8)
    k = (u >= 0) & (u < w // SCALE) & (v >= 0) & (v < h // SCALE)
    S[v[k], u[k]] = 1
    S = cv2.morphologyEx(cv2.dilate(S, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return S, (~k).sum() + (~ok).sum()


def cost(S, M, outside):
    a, b = S.astype(bool), M
    return ((a & ~b).sum() + 0.5 * (b & ~a).sum() + 0.05 * outside) / max((a | b).sum(), 1)


def refine(P, M, R0, C0, f0, w, h):
    def unpack(x):
        R = cv2.Rodrigues(x[:3])[0] @ R0
        return R, C0 + x[3:6], f0 * np.exp(x[6])

    def fun(x):
        R, C, f = unpack(x)
        S, out = silhouette(P, R, C, f, w, h)
        return cost(S, M, out)

    dist = np.linalg.norm(C0 - CENTRE)
    step = np.array([0.03, 0.03, 0.03, dist * 0.03, dist * 0.03, dist * 0.03, 0.05])
    bx, bf = np.zeros(7), None
    for _ in range(3):                    # restarts shrink the simplex
        x, fx = nelder_mead(fun, np.vstack([bx, bx + np.diag(step)]), maxfev=300)
        if bf is None or fx < bf:
            bx, bf = x, fx
        step = step * 0.4
    R, C, f = unpack(bx)
    return bf, R, C, f


def swapped(R, C):
    Rz = np.diag([-1.0, -1.0, 1.0])
    return R @ Rz.T, Rz @ (C - CENTRE) + CENTRE


def main(shot, start_dir, out_dir, waterline=4.5):
    waterline = float(waterline)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    V, F = read_obj(Path(__file__).parent / "cc" / "turva_hull_rhino.obj")
    P = sample_surface(V, F, 40000, np.random.default_rng(0))
    P = P[P[:, 2] > waterline]
    frames = sorted((WORK / "input" / shot).glob(f"{shot}_*.jpg"))
    prev, rows = None, []
    for img in frames:
        st = img.stem
        M = cv2.imread(str(img) + ".mask.png", 0)
        h, w = M.shape
        M = cv2.resize(M, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA) > 127
        cands = []
        if prev is not None:
            cands.append(("prev",) + prev)
        x = Path(start_dir) / f"{st}.xmp"
        if x.exists():
            c = read_cam(x)
            cands.append(("own", c["R"], c["C"], c["f"] * 36))
            cands.append(("swapped",) + swapped(c["R"], c["C"]) + (c["f"] * 36,))
        if not cands:
            print(st, "no start pose, skipped", flush=True)
            continue
        res = []
        for name, R, C, f in cands:
            S, o = silhouette(P, R, C, f, w, h)
            c0 = cost(S, M, o)
            c1, R1, C1, f1 = refine(P, M, R, C, f, w, h)
            res.append((c1, name, c0, R1, C1, f1))
        res.sort(key=lambda r: r[0])
        c1, name, c0, R, C, f = res[0]
        prev = (R, C, f)
        others = " ".join(f"{r[1]}={r[0]:.3f}" for r in res[1:])
        print(f"{st}: {name} {c0:.3f}->{c1:.3f} ({others}) C={C.round(1)} f35={f:.1f}", flush=True)
        rows.append(f"{st},{name},{c1:.4f},{C[0]:.3f},{C[1]:.3f},{C[2]:.3f},{f:.2f}\n")
        (out / f"{st}.xmp").write_text(XMP.format(
            f35=f"{f:.3f}", R=" ".join(f"{v:.12f}" for v in R.ravel()),
            C=" ".join(f"{v:.6f}" for v in C)), encoding="utf-8")
        (out / "fit.csv").write_text("".join(rows), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
