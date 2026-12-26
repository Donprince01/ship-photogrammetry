"""Cameras for on-board frames looking forward over the helideck, from its markings.

    python tools_deck_onboard.py <truth.png> <out-dir> <shot> [<shot> ...]

The helideck is flat and its markings are known (truth.png: straight top view on
the hull's deck plane, tools_deck_ortho frame). For each frame, start cameras on and
around the bridge (looking forward and down at the deck, several focal lengths) and
the previous good frame's camera are tried; tools_deck_cams.attempt draws the deck
markings with the start camera and lines them up with the frame (ECC homography,
exact for a plane), then solves the camera from the deck points. Accepted when the
markings match (correlation > MIN_MATCH) within 3 px.
Writes out-dir/priors/<stem>.xmp (absolute, metres) and out-dir/check_<shot>.jpg.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_auto_cp import imread_u
from tools_deck_cams import PX, attempt
from tools_deck_ortho import WORK, deck_plane
from tools_pnp_priors import XMP
from tools_sil_shot import look_at

MIN_MATCH = 0.5      # on line images (markings only)


def lines(g, k):
    """White line markings only (bright minus local mean): same look in any light."""
    g = g.astype(np.float32)
    return cv2.GaussianBlur(np.clip(g - cv2.GaussianBlur(g, (0, 0), k), 0, None), (0, 0), 1.5)


def context(truth):
    zd, H, tris = deck_plane(70, 100)
    lo, hi = H[tris].reshape(-1, 3).min(0), H[tris].reshape(-1, 3).max(0)
    T = imread_u(truth)
    Tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = (np.abs(T.astype(int) - 128).sum(2) > 0).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((25, 25), np.uint8))
    world = lambda c, r: np.c_[lo[0] + (c + 0.5) * PX, hi[1] - (r + 0.5) * PX, np.full(len(c), zd)]
    corners = np.array([[0, 0], [T.shape[1], 0], [T.shape[1], T.shape[0]], [0, T.shape[0]]], np.float32)
    rr, cc = np.mgrid[20:T.shape[0]:20, 20:T.shape[1]:20]
    keep = valid[rr, cc] > 0
    gc, gr = cc[keep].astype(float), rr[keep].astype(float)
    return (lines(Tg, 8), valid, corners, world, gc, gr, world(gc, gr)), zd, Tg


def starts(zd):
    """Start cameras behind the helideck, looking forward over it (fine grid)."""
    for x in np.arange(56, 81, 2.0):
        for dz in (2, 3.5, 5, 6.5, 8, 10, 12, 15, 19):
            C = np.array([x, 0.0, zd + dz])
            for tx in (80, 86, 92, 98, 104):
                R = look_at(C, np.array([tx, 0.0, zd]))
                for f35 in (14, 17, 20, 24, 28, 33, 39, 46):
                    yield {"R": R, "C": C, "f": f35 / 36, "pp": (0, 0), "k": [0, 0, 0]}


def quick_score(cam, fg4, ctx, w, h):
    """Correlation of the markings drawn with cam and the frame (quarter size, no alignment)."""
    from tools_gcp_from_hull import project
    Tg, valid, corners, world, *_ = ctx
    u, v, z = project(cam, world(corners[:, 0], corners[:, 1]), w, h)
    if (np.asarray(z) <= 0).any():
        return -1
    Hm = np.diag([0.25, 0.25, 1]) @ cv2.getPerspectiveTransform(corners, np.c_[u, v].astype(np.float32))
    hh, ww = fg4.shape
    m = cv2.warpPerspective(ctx[-1 - 6 + 2] if False else valid, Hm, (ww, hh), flags=cv2.INTER_NEAREST) > 0
    if m.sum() < 0.03 * m.size:
        return -1
    r = cv2.warpPerspective(Tg, Hm, (ww, hh))
    return float(np.corrcoef(fg4[m], r[m])[0, 1])


def main(truth, out_dir, *shots):
    out = Path(out_dir)
    (out / "priors").mkdir(parents=True, exist_ok=True)
    ctx, zd, Tg_raw = context(truth)
    S = list(starts(zd))
    for shot in shots:
        prev, tiles, n_ok = None, [], 0
        frames = sorted(p for p in (WORK / "input" / shot).iterdir() if p.suffix.lower() == ".jpg")
        for jpg in frames:
            I = imread_u(jpg)
            fg = lines(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), 6)
            h, w = fg.shape
            fg4 = cv2.resize(fg, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            ranked = sorted(S, key=lambda c: -quick_score(c, fg4, ctx, w, h))[:8]
            cands = ([prev] if prev else []) + ranked
            best = None
            for k, cam in enumerate(cands):
                r = attempt(cam, fg, ctx, [], (0.25, 0.5, 1.0))
                if r and (best is None or r["match"] > best["match"]):
                    best = r
                if k == 0 and prev and r and r["match"] > MIN_MATCH and r["deck_err"] < 3:
                    break
            if best is not None and (best["match"] < MIN_MATCH or best["deck_err"] >= 3):
                r = attempt(best["cam"], fg, ctx, [], (0.5, 1.0))      # refine the best start at full size
                best = r if r and r["match"] > best["match"] else best
            if best is None or best["match"] < MIN_MATCH or best["deck_err"] >= 3:
                print(f"  {jpg.stem}: no fit" + (f" (match {best['match']:.2f}, {best['deck_err']:.1f} px)" if best else ""),
                      flush=True)
                continue
            c = best["cam"]
            prev = c
            n_ok += 1
            (out / "priors" / f"{jpg.stem}.xmp").write_text(XMP.format(
                f35=f"{best['f35']:.3f}", R=" ".join(f"{q:.12f}" for q in c["R"].ravel()),
                C=" ".join(f"{q:.6f}" for q in c["C"])), encoding="utf-8")
            print(f"  {jpg.stem}: deck match {best['match']:.2f}, {best['deck_err']:.1f} px, C {c['C'].round(1)}, "
                  f"f35 {best['f35']:.1f}", flush=True)
            if len(tiles) < 4:
                Tg, valid, corners, world, *_ = ctx
                from tools_gcp_from_hull import project
                u, v, _ = project(c, world(corners[:, 0], corners[:, 1]), w, h)
                Hm = cv2.getPerspectiveTransform(corners, np.c_[u, v].astype(np.float32))
                ren = cv2.warpPerspective(cv2.cvtColor(Tg_raw.astype(np.uint8), cv2.COLOR_GRAY2BGR), Hm, (w, h))
                m = cv2.warpPerspective(valid, Hm, (w, h)) > 0
                J = I.copy()
                J[m] = (0.5 * J[m] + 0.5 * ren[m]).astype(np.uint8)
                tiles.append(cv2.resize(np.hstack([J, I]), (1280, 360)))
        if tiles:
            cv2.imwrite(str(out / f"check_{shot}.jpg"), np.vstack(tiles))
        print(f"{shot}: {n_ok}/{len(frames)} frames placed", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
