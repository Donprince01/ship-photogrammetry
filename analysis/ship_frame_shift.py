"""How every spot of the ship moves from one camera set to the next (old cameras -> new cameras), from the matched details.

Every matched detail of the ship-wide camera solve (tools_ship_ba.py dense: 71,204 points with their pixels in every photo) is
triangulated a second time through the OLD cameras from the same pixels. New minus old is the move of that spot. Things that
were measured in the photos through the old cameras (openings, the parts put back into them, the compass-deck block) are
carried to the new cameras with the local move (fit()), instead of measuring them all again.

usage: PYTHONPATH=. python analysis/ship_frame_shift.py <sol_points.npz> <old run dir> <out.npz>
writes <out.npz>: X_old, move (new - old, m), sd (m, the detail's own error), n (views), name of the inputs
as a module: Shift(npz).fit(points, r=1.5) -> similarity-free translation + stretch per axis around the points"""
import sys, time
from pathlib import Path
import numpy as np


def fold(c):
    """the run's learned small turn (kept apart in c["rot"], see tools_object_masks.project) folded into the pose"""
    w = np.asarray(c.get("rot", np.zeros(3)), float); a = np.linalg.norm(w); R = np.asarray(c["R"], float); C = -R.T @ np.asarray(c["t"], float)
    if a > 0: K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / a; R = R @ (np.eye(3) - np.sin(a) * K + (1 - np.cos(a)) * K @ K)
    return dict(c, R=R, t=-R @ C, C=C, rot=np.zeros(3))


def triangulate(P0, op, R, C, f, c, uv, rounds=8, px=3.0):
    """Gauss-Newton per point with Cauchy weights; all arrays per observation except P0 (n, 3)"""
    P = P0.copy(); n = len(P)
    for k in range(rounds):
        X = np.einsum("nij,nj->ni", R, P[op] - C); z = np.maximum(X[:, 2], 0.1)
        r = np.c_[f[:, 0] * X[:, 0] / z + c[:, 0], f[:, 1] * X[:, 1] / z + c[:, 1]] - uv
        Jx = (f[:, :1] / z[:, None]) * (R[:, 0] - (X[:, 0] / z)[:, None] * R[:, 2]); Jy = (f[:, 1:] / z[:, None]) * (R[:, 1] - (X[:, 1] / z)[:, None] * R[:, 2])
        w = 1 / (1 + (r ** 2).sum(1) / px ** 2)
        H = np.zeros((n, 3, 3)); g = np.zeros((n, 3))
        for a in range(3):
            g[:, a] = np.bincount(op, w * (Jx[:, a] * r[:, 0] + Jy[:, a] * r[:, 1]), n)
            for b in range(a, 3):
                H[:, a, b] = H[:, b, a] = np.bincount(op, w * (Jx[:, a] * Jx[:, b] + Jy[:, a] * Jy[:, b]), n)
        H[:, range(3), range(3)] += 1e-3 * np.trace(H, axis1=1, axis2=2)[:, None] / 3 + 1e-9
        d = np.linalg.solve(H, g[..., None])[..., 0]; s = np.minimum(1, 1.0 / np.maximum(np.linalg.norm(d, axis=1), 1e-9)); P -= d * s[:, None]
    e = np.sqrt(np.bincount(op, w * (r ** 2).sum(1), n) / np.maximum(np.bincount(op, w, n), 1e-9))
    return P, e


class Shift:
    """local move of the ship between two camera sets"""
    def __init__(self, npz):
        z = np.load(npz); ok = z["good"]; self.X, self.D, self.sd = z["X_old"][ok], z["move"][ok], z["sd"][ok]

    def near(self, P, r=1.5):
        lo, hi = np.min(P, 0) - r, np.max(P, 0) + r
        return np.flatnonzero(((self.X > lo) & (self.X < hi)).all(1))

    def fit(self, P, r=1.5, slope=True, least=40, sel=None):
        """move of the points P: per coordinate a robust plane move = a + b (x - xm) of the details within r of their box"""
        P = np.atleast_2d(np.asarray(P, float)); i = self.near(P, r)
        while len(i) < least and r < 6: r *= 1.4; i = self.near(P, r)
        if sel is not None: i = i[sel(self.X[i])]
        X, D = self.X[i], self.D[i]; xm = X.mean(0); A = np.c_[np.ones(len(i)), (X - xm)[:, :1]] if slope and np.ptp(X[:, 0]) > 4 else np.ones((len(i), 1)); w0 = 1 / (0.03 ** 2 + self.sd[i].max(1) ** 2)
        co, sp = [], []
        for k in range(3):
            w = w0.copy()
            for _ in range(12):
                b = np.linalg.lstsq(A * np.sqrt(w)[:, None], D[:, k] * np.sqrt(w), rcond=None)[0]; res = D[:, k] - A @ b; s = max(1.4826 * np.median(np.abs(res)), 0.01); w = w0 / (1 + (res / (2 * s)) ** 2)
            co.append(b); sp.append(s)
        co = np.array(co); B = np.c_[np.ones(len(P)), (P - xm)[:, :1]][:, :co.shape[1]]
        return B @ co.T, dict(n=int(len(i)), r=round(r, 1), spread_cm=[round(100 * float(v), 1) for v in sp])


def main():
    import tools_object_masks as M
    t0 = time.time(); pts, run, out = sys.argv[1:4]; z = np.load(pts, allow_pickle=True); names = [str(n) for n in z["names"]]; op, oc, uv, X = z["op"], z["oc"], z["ouv"].astype(float), z["X"]
    cams = {c["name"].casefold(): fold(c) for c in M.cameras(Path(run))[0]}; have = np.array([n.casefold() in cams for n in names]); print(f"{have.sum()} of {len(names)} photos have an old camera")
    k = have[oc]; op, oc, uv = op[k], oc[k], uv[k]; R = np.stack([cams[n.casefold()]["R"] if h else np.eye(3) for n, h in zip(names, have)]); t = np.stack([cams[n.casefold()]["t"] if h else np.zeros(3) for n, h in zip(names, have)])
    C = -np.einsum("nji,nj->ni", R, t); f = np.array([[cams[n.casefold()][q] if h else 1.0 for q in ("fx", "fy")] for n, h in zip(names, have)]); c = np.array([[cams[n.casefold()][q] if h else 0.0 for q in ("cx", "cy")] for n, h in zip(names, have)])
    P, e = triangulate(X, op, R[oc], C[oc], f[oc], c[oc], uv); n = np.bincount(op, minlength=len(X)); D = X - P; good = (n >= 3) & (np.linalg.norm(D, axis=1) < 1.5) & (e < 12) & (z["sd"].max(1) < 0.25)
    np.savez_compressed(out, X_old=P, move=D, sd=z["sd"], n=n, err=e, good=good, points=pts, run=run); print(f"{good.sum()} of {len(X)} details; move 50/90 %: " + "/".join(f"{100 * v:.0f}" for v in np.quantile(np.linalg.norm(D[good], axis=1), [.5, .9])) + f" cm; miss in the old cameras {np.median(e[good]):.1f} px; {time.time() - t0:.0f} s; wrote {out}")


if __name__ == "__main__": main()
