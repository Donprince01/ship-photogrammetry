"""Guess cameras for photos the BA did not solve, so the mesh can be overlaid on them (tools_review_renders.py).

    python tools_guess_cameras.py <ba-dir> <rhino-transform.json> <out-dir> <image names...|@list.txt>

For each photo, two guesses in the BA frame:
  * pnp   - from the user's clicks on the BA's control points (>= 4 clicks): pose by solvePnP, focal length by
            a 1-D search (principal point at the centre, no distortion)
  * tool  - the points tool's own camera (cameras_merged.json, Rhino frame), moved into the BA frame
The better one by click error (pnp if no clicks fit) is written as <out-dir>/seed/cameras.txt + images.txt
(COLMAP text, same layout as a BA run) with a copy of ba-points.csv, plus <out-dir>/guesses.csv.
"""
import csv, json, sys, shutil
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "work-rs-data2" / "points_tool"))
import points_tool as T
import tools_ba_cams as B


def R_to_quat(R):
    q = np.empty(4); tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2; q[:] = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q[0] = (R[k, j] - R[j, k]) / s; q[1 + i] = s / 4; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def errors(R, t, f, cx, cy, k1, P, uv):
    c = P @ R.T + t
    if (c[:, 2] <= 0).any(): return np.full(len(P), 1e9)
    a, b = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]; r = 1 + k1 * (a * a + b * b)
    return np.hypot(f * a * r + cx - uv[:, 0], f * b * r + cy - uv[:, 1])


def pnp(P, uv, w, h):
    best = None
    for f in np.geomspace(0.4 * w, 25 * w, 90):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        ok, rv, tv = cv2.solvePnP(P, uv, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: continue
        ok, rv, tv = cv2.solvePnP(P, uv, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        R = cv2.Rodrigues(rv)[0]; e = errors(R, tv.ravel(), f, w / 2, h / 2, 0, P, uv)
        score = np.median(e)
        if best is None or score < best[0]: best = (score, R, tv.ravel(), f)
    return best


def main(ba, tf, out, names):
    ba, out = Path(ba), Path(out)
    if len(names) == 1 and names[0].startswith("@"): names = Path(names[0][1:]).read_text(encoding="utf-8").splitlines()
    X, _ = B.load(ba)
    tr = json.load(open(tf)); s, Rt, tt = tr["s"], np.array(tr["R"]), np.array(tr["t"])   # BA -> Rhino: s R x + t
    photos, blocked = T.catalog()
    clicks = T.read_clicks(T.OUTPUT, blocked)
    (out / "seed").mkdir(parents=True, exist_ok=True); shutil.copy(ba / "ba-points.csv", out / "ba-points.csv")
    cams, imgs, rows = [], [], []
    for n, name in enumerate(names, 1):
        key = T.file_key(name); ph = photos.get(key)
        if ph is None: rows.append([name, "not in tool", "", "", "", "", ""]); continue
        im = cv2.imdecode(np.fromfile(str(ph.path), np.uint8), cv2.IMREAD_UNCHANGED); h, w = im.shape[:2]
        mk = {l: np.array(v[1:], float) for l, v in clicks.get(key, {}).items() if l in X}
        P = np.array([X[l] for l in mk], float).reshape(-1, 3); uv = np.array(list(mk.values()), float).reshape(-1, 2)
        cand = {}
        if len(P) >= 4:
            sc, R, t, f = pnp(P, uv, w, h); cand["pnp"] = (sc, R, t, f, w / 2, h / 2, 0.0)
        c = ph.camera
        if c is not None:
            sx = w / c["w"]   # tool camera may be for another resolution
            Rw = np.array(c["R_world_to_cam"]); R = Rw @ Rt; C = Rt.T @ (np.array(c["C"]) - tt) / s
            t = -R @ C; f, cx, cy = c["f"] * sx, c["cx"] * sx, c["cy"] * sx
            sc = np.median(errors(R, t, f, cx, cy, c["k1"], P, uv)) if len(P) else np.nan
            cand["tool"] = (sc, R, t, f, cx, cy, c["k1"])
        if not cand: rows.append([name, "no guess", len(P), "", "", "", ""]); continue
        pick = min(cand, key=lambda k: (np.nan_to_num(cand[k][0], nan=1e8), k != "tool"))
        sc, R, t, f, cx, cy, k1 = cand[pick]
        q = R_to_quat(R); cid = n
        cams.append(f"{cid} SIMPLE_RADIAL {w} {h} {f} {cx + .5} {cy + .5} {k1}")
        imgs.append(f"{cid} {' '.join(map(str, q))} {' '.join(map(str, t))} {cid} {ph.path.name}\n")
        rows.append([name, pick, len(P), f"{cand['pnp'][0]:.1f}" if "pnp" in cand else "",
                     f"{cand['tool'][0]:.1f}" if "tool" in cand else "", f"{f:.0f}", f"{np.degrees(2*np.arctan(w/2/f)):.1f}"])
        print(rows[-1], flush=True)
    (out / "seed/cameras.txt").write_text("\n".join(cams) + "\n", encoding="utf-8")
    (out / "seed/images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    with open(out / "guesses.csv", "w", newline="", encoding="utf-8") as fo:
        wr = csv.writer(fo); wr.writerow(["image", "used", "clicks", "pnp_err_px", "tool_err_px", "f_px", "hfov_deg"]); wr.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
