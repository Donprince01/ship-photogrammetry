"""Camera priors for the helicopter frames from the helideck markings (no image warp).

    python tools_deck_cams.py <xmp-dir> <truth.png> <gcp-dir> <out-dir> <shot> [<shot> ...]

truth.png: top view of the helideck on the hull's deck plane (0.02 m pixels, frame
of tools_deck_ortho.py) with straight, symmetric markings. For each frame the truth
is drawn into the frame with a starting camera, then a homography (ECC, deck area
only) lines it up with what the frame really shows. That gives deck points with
known 3D position (deck plane) and image position. The camera (pose + focal, plain
pinhole) is solved by PnP (tools_pnp_priors.solve) from DECK_N of those deck points
plus the frame's hull control points (gcp-dir, hd* excluded): the deck alone leaves
focal length and distance poorly separated.

Starting camera: the frame's own (xmp-dir), then the previous good frame's new one.
A fit is accepted when the deck matches (correlation > 0.85) and the deck points
reproject within 3 px; out-dir/<stem>.xmp ("initial" prior) is written only then.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_ortho import WORK, deck_plane
from tools_gcp_from_hull import read_cam, project
from tools_pnp_priors import XMP, solve

PX = 0.02
DECK_N = 60      # deck points per frame in the solve


def median_err(cam, rows, w, h):
    u, v, _ = project(cam, np.array([q[0] for q in rows]), w, h)
    return np.median(np.hypot(u - [q[1] for q in rows], v - [q[2] for q in rows]))


def attempt(cam, fg, ctx, hull, scales=(0.25, 0.5, 1.0)):
    Tg, valid, corners, world, gc, gr, Xg = ctx
    h, w = fg.shape
    u, v, _ = project(cam, world(corners[:, 0], corners[:, 1]), w, h)
    Hm = cv2.getPerspectiveTransform(corners, np.c_[u, v].astype(np.float32))
    render = cv2.warpPerspective(Tg, Hm, (w, h))
    mask = cv2.warpPerspective(valid, Hm, (w, h), flags=cv2.INTER_NEAREST)
    if mask.sum() < 1000:
        return None
    W = np.eye(3, dtype=np.float32)
    for s in scales:                                             # coarse to fine
        S = np.diag([s, s, 1]).astype(np.float32)
        try:
            _, Ws = cv2.findTransformECC(cv2.resize(fg, None, fx=s, fy=s), cv2.resize(render, None, fx=s, fy=s),
                                         (S @ W @ np.linalg.inv(S)).astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7),
                                         cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), 5)
        except cv2.error:
            return None
        W = np.linalg.inv(S) @ Ws @ S
    # frame(x) ~ render(W x): a truth pixel drawn at render point r is at W^-1 r in the frame
    m2 = cv2.warpPerspective(mask, W, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    ren2 = cv2.warpPerspective(render, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    match = np.corrcoef(fg[m2 > 0], ren2[m2 > 0])[0, 1]
    r = cv2.perspectiveTransform(np.c_[gc, gr].reshape(-1, 1, 2).astype(np.float32), Hm)
    x = cv2.perspectiveTransform(r, np.linalg.inv(W).astype(np.float32))[:, 0]
    idx = np.nonzero((x[:, 0] > 2) & (x[:, 0] < w - 2) & (x[:, 1] > 2) & (x[:, 1] < h - 2))[0]
    idx = idx[np.linspace(0, len(idx) - 1, min(len(idx), DECK_N)).astype(int)]
    deck = [(Xg[i], x[i, 0], x[i, 1]) for i in idx]
    best = solve(deck + hull, w, h)
    if best is None:
        return None
    err, f35, rv, tv = best
    R, _ = cv2.Rodrigues(rv)
    new = {"R": R, "C": -R.T @ tv[:, 0], "f": f35 / 36, "pp": (0, 0), "k": [0, 0, 0]}
    return {"match": match, "deck_err": median_err(new, deck, w, h), "cam": new, "f35": f35,
            "hull_err": median_err(new, hull, w, h) if hull else np.nan}


def main(xmp_dir, truth, gcp_dir, out_dir, *shots):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zd, H, tris = deck_plane(70, 100)
    lo, hi = H[tris].reshape(-1, 3).min(0), H[tris].reshape(-1, 3).max(0)
    T = cv2.imread(str(truth))
    Tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = (np.abs(T.astype(int) - 128).sum(2) > 0).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((25, 25), np.uint8))            # 0.5 m off the deck edge
    world = lambda c, r: np.c_[lo[0] + (c + 0.5) * PX, hi[1] - (r + 0.5) * PX, np.full(len(c), zd)]
    corners = np.array([[0, 0], [T.shape[1], 0], [T.shape[1], T.shape[0]], [0, T.shape[0]]], np.float32)
    rr, cc = np.mgrid[20:T.shape[0]:20, 20:T.shape[1]:20]
    keep = valid[rr, cc] > 0
    gc, gr = cc[keep].astype(float), rr[keep].astype(float)
    ctx = (Tg, valid, corners, world, gc, gr, world(gc, gr))
    G = {l.split(",")[0]: np.array(list(map(float, l.split(",")[1:])))
         for l in (Path(gcp_dir) / "gcp.csv").read_text(encoding="utf-8").splitlines()}
    meas = [l.split(",") for l in (Path(gcp_dir) / "measurements.csv").read_text(encoding="utf-8").splitlines()]
    for shot in shots:
        prev = None
        for jpg in sorted((WORK / "input" / shot).glob("*.jpg")):
            st = jpg.stem
            fg = cv2.cvtColor(cv2.imread(str(jpg)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            h, w = fg.shape
            hull = [(G[p], float(a), float(b)) for im, p, a, b in meas
                    if im == jpg.name and p in G and not p.startswith("hd")]
            own = read_cam(Path(xmp_dir) / f"{st}.xmp")
            best = None
            tries = [("own", own, s) for s in ((0.25, 0.5, 1.0), (0.5, 1.0), (1.0,))]
            tries += [("previous frame", prev, (0.25, 0.5, 1.0))] if prev else []
            for label, cam, sc in tries:
                r = attempt(cam, fg, ctx, hull, sc)
                if r and (best is None or r["match"] > best["match"]):
                    best = dict(r, start=label)
                if r and r["match"] > 0.85 and r["deck_err"] < 3:
                    break
            if best is None or best["match"] < 0.85 or best["deck_err"] >= 3:
                print(f"{st}: no good fit" + ("" if best is None else f" (match {best['match']:.2f}, deck {best['deck_err']:.1f} px)")
                      + ", no prior written")
                continue
            c = best["cam"]
            prev = c
            (out / f"{st}.xmp").write_text(XMP.format(
                f35=f"{best['f35']:.3f}", R=" ".join(f"{q:.12f}" for q in c["R"].ravel()),
                C=" ".join(f"{q:.6f}" for q in c["C"])), encoding="utf-8")
            old_hull = median_err(own, hull, w, h) if hull else np.nan
            print(f"{st} [start {best['start']}]: deck match {best['match']:.2f}, deck {best['deck_err']:.1f} px, "
                  f"hull {old_hull:.1f} -> {best['hull_err']:.1f} px, f35 {own['f'] * 36:.1f} -> {best['f35']:.1f}, "
                  f"moved {np.linalg.norm(c['C'] - own['C']):.1f} m, centre {c['C'].round(1)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
