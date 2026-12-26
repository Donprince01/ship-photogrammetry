"""Re-triangulate automatic points (tools_auto_points.py CSV with obs "photo@u,v;...") with the cameras of a BA folder
(PINHOLE, realityscan/input), e.g. after tools_sym_ba.py. Robust Gauss-Newton per point from the old position; rows,
labels and obs are kept, x y z and rms_px are replaced. Points with < 3 usable photos keep their old position.
usage: tools_retri_points.py <ba-dir> in.csv out.csv [in2.csv out2.csv ...]"""
import csv
import sys

import numpy as np

from tools_sil_eval import read_cameras


def triangulate(cams, obs, X):
    """obs: list of (camera dict, u, v). Cauchy-weighted GN (scale 1.5 px)."""
    for it in range(15):
        H = np.zeros((3, 3)); g = np.zeros(3); res = []
        for c, u, v in obs:
            Xc = c["R"] @ X + c["t"]
            if Xc[2] < 0.5:
                res.append(1e3); continue
            p = np.array([c["fx"] * Xc[0] / Xc[2] + c["cx"], c["fy"] * Xc[1] / Xc[2] + c["cy"]])
            r = p - (u, v)
            J = np.array([[c["fx"] / Xc[2], 0, -c["fx"] * Xc[0] / Xc[2] ** 2],
                          [0, c["fy"] / Xc[2], -c["fy"] * Xc[1] / Xc[2] ** 2]]) @ c["R"]
            e2 = float(r @ r); w = 1 / (1 + e2 / 2.25)
            H += w * J.T @ J; g += w * J.T @ r; res.append(np.sqrt(e2))
        dX = -np.linalg.solve(H + 1e-9 * np.eye(3), g)
        X = X + dX
        if np.linalg.norm(dX) < 1e-6:
            break
    return X, np.array(res)


def main():
    ba = sys.argv[1]
    cams = {c["name"].casefold(): c for c in read_cameras(ba)}
    for fin, fout in zip(sys.argv[2::2], sys.argv[3::2]):
        rows = list(csv.DictReader(open(fin, encoding="utf-8")))
        moved = []
        for r in rows:
            obs = []
            for ob in r["obs"].split(";"):
                n, uv = ob.split("@")
                c = cams.get(n.casefold())
                if c is not None:
                    u, v = map(float, uv.split(","))
                    obs.append((c, u, v))
            X0 = np.array([float(r[k]) for k in "xyz"])
            if len(obs) < 3:
                continue
            X, res = triangulate(cams, obs, X0.copy())
            if np.linalg.norm(X - X0) > 1.0:       # diverged: keep the old one
                continue
            moved.append(X - X0)
            r["x"], r["y"], r["z"] = f"{X[0]:.4f}", f"{X[1]:.4f}", f"{X[2]:.4f}"
            if "rms_px" in r:
                r["rms_px"] = f"{np.sqrt(np.mean(np.minimum(res, 20) ** 2)):.2f}"
        with open(fout, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        m = np.array(moved).reshape(-1, 3)
        print(f"{fin} -> {fout}: {len(m)} of {len(rows)} re-triangulated, move median {np.median(np.linalg.norm(m, axis=1)) * 100:.1f} cm, "
              f"p90 {np.percentile(np.linalg.norm(m, axis=1), 90) * 100:.1f} cm, mean dy {m[:, 1].mean() * 100:+.1f} cm", flush=True)


if __name__ == "__main__":
    main()
