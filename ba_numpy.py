"""Small bundle adjuster in plain numpy (no scipy).

Levenberg-Marquardt with analytic Jacobians, Huber weights (IRLS) and the points eliminated by a
Schur complement, so only a dense (6 x cameras) system is solved. Camera model: COLMAP
SIMPLE_RADIAL (f, cx, cy, k); cx, cy, k fixed, f optionally refined per camera (f_sigma prior). Pose: x_cam = R @ X + t; rotation updates are
applied on the left, R <- exp(d) @ R.
"""
import numpy as np


def quat_to_R(q):                      # q = (w, x, y, z), COLMAP order
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2; w = s / 4
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4
    q = np.array([w, x, y, z]); return q if w >= 0 else -q


def rodrigues(v):                       # (n,3) rotation vectors -> (n,3,3)
    th = np.linalg.norm(v, axis=1)[:, None, None]
    k = np.where(th[:, :, 0] > 1e-12, v / np.maximum(th[:, :, 0], 1e-12), 0)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def skew(a):
    S = np.zeros((len(a), 3, 3))
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
    S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = a[:, 2], -a[:, 1], a[:, 0]
    return S


class Problem:
    """obs: cam index, point index, observed uv, scale (residual multiplier = px_to_1920 / sigma)."""

    def __init__(self, f, cx, cy, k, cam, pt, uv, scale, prior_idx=None, prior_X=None, prior_sigma=None, huber=2.0,
                 f_sigma=None):
        self.f, self.cx, self.cy, self.k = (np.asarray(a, float).copy() for a in (f, cx, cy, k))
        # f_sigma: per-camera prior sigma (pixels) on the focal length; None keeps focal lengths fixed
        self.f0 = self.f.copy()
        self.f_sigma = None if f_sigma is None else np.broadcast_to(np.asarray(f_sigma, float), self.f.shape)
        self.cd = 6 if self.f_sigma is None else 7
        self.cam, self.pt, self.uv, self.scale = cam.astype(int), pt.astype(int), uv, scale
        self.prior_idx = np.zeros(0, int) if prior_idx is None else np.asarray(prior_idx, int)
        self.prior_X = np.zeros((0, 3)) if prior_X is None else np.asarray(prior_X, float)
        self.prior_sigma = np.zeros((0, 3)) if prior_sigma is None else np.broadcast_to(prior_sigma, self.prior_X.shape)
        self.huber = huber

    def project(self, R, t, X, with_jac=False):
        c, p = self.cam, self.pt
        RX = np.einsum("nij,nj->ni", R[c], X[p]); P = RX + t[c]
        z = np.maximum(P[:, 2], 1e-6); a, b = P[:, 0] / z, P[:, 1] / z
        f, k = self.f[c], self.k[c]; r2 = a * a + b * b; d = 1 + k * r2
        uv = np.c_[f * d * a + self.cx[c], f * d * b + self.cy[c]]
        if not with_jac:
            return uv, P[:, 2]
        Dab = np.empty((len(c), 2, 2))
        Dab[:, 0, 0] = f * (d + 2 * k * a * a); Dab[:, 0, 1] = f * 2 * k * a * b
        Dab[:, 1, 0] = Dab[:, 0, 1]; Dab[:, 1, 1] = f * (d + 2 * k * b * b)
        Dp = np.zeros((len(c), 2, 3))
        Dp[:, 0, 0] = 1 / z; Dp[:, 0, 2] = -P[:, 0] / z ** 2
        Dp[:, 1, 1] = 1 / z; Dp[:, 1, 2] = -P[:, 1] / z ** 2
        Jp = Dab @ Dp                                                    # d uv / d P
        Jc = np.concatenate([Jp @ -skew(RX), Jp], axis=2)               # d uv / d (rot, t)
        if self.cd == 7:                                                 # d uv / d f
            Jc = np.concatenate([Jc, np.stack([d * a, d * b], axis=1)[:, :, None]], axis=2)
        Jx = Jp @ R[c]                                                   # d uv / d X
        return uv, P[:, 2], Jc, Jx

    def residuals(self, R, t, X):
        uv, z = self.project(R, t, X)
        r = (uv - self.uv) * self.scale[:, None]
        r[z <= 1e-6] = 1e3
        rp = (X[self.prior_idx] - self.prior_X) / self.prior_sigma
        return r, rp

    def weights(self, r):
        n = np.linalg.norm(r, axis=1)
        return np.where(n <= self.huber, 1.0, self.huber / np.maximum(n, 1e-12))

    def cost(self, R, t, X):
        r, rp = self.residuals(R, t, X)
        n = np.linalg.norm(r, axis=1); h = self.huber
        c = float(np.sum(np.where(n <= h, 0.5 * n * n, h * n - 0.5 * h * h)) + 0.5 * np.sum(rp ** 2))
        if self.cd == 7:
            c += 0.5 * float(np.sum(((self.f - self.f0) / self.f_sigma) ** 2))
        return c

    def solve(self, R, t, X, iters=30, lam=1e-3, fixed_cams=(), log=print):
        nC, nP = len(R), len(X)
        R, t, X = R.copy(), t.copy(), X.copy()
        cost = self.cost(R, t, X)
        log(f"  start cost {cost:.1f}")
        fixed = np.zeros(nC, bool); fixed[list(fixed_cams)] = True
        order = np.argsort(self.pt, kind="stable")
        for it in range(iters):
            uv, z, Jc, Jx = self.project(R, t, X, with_jac=True)
            s = self.scale[:, None, None]
            r = (uv - self.uv) * self.scale[:, None]
            w = self.weights(r)[:, None, None]
            Jc, Jx = Jc * s, Jx * s
            # normal-equation blocks
            cd = self.cd
            U = np.zeros((nC, cd, cd)); np.add.at(U, self.cam, np.einsum("nki,nkj->nij", w * Jc, Jc))
            V = np.zeros((nP, 3, 3)); np.add.at(V, self.pt, np.einsum("nki,nkj->nij", w * Jx, Jx))
            W = np.einsum("nki,nkj->nij", w * Jc, Jx)                       # per observation 6x3
            gc = np.zeros((nC, cd)); np.add.at(gc, self.cam, np.einsum("nki,nk->ni", w * Jc, r))
            if cd == 7:
                U[:, 6, 6] += 1 / self.f_sigma ** 2
                gc[:, 6] += (self.f - self.f0) / self.f_sigma ** 2
            gx = np.zeros((nP, 3)); np.add.at(gx, self.pt, np.einsum("nki,nk->ni", w * Jx, r))
            if len(self.prior_idx):
                iv = 1 / self.prior_sigma ** 2
                V[self.prior_idx] += iv[:, :, None] * np.eye(3)
                gx[self.prior_idx] += (X[self.prior_idx] - self.prior_X) * iv
            while True:
                Ud = U + lam * (np.einsum("nii->ni", U)[:, :, None] * np.eye(cd) + 1e-9 * np.eye(cd))
                Vd = V + lam * (np.einsum("nii->ni", V)[:, :, None] * np.eye(3)) + 1e-9 * np.eye(3)
                Vi = np.linalg.inv(Vd)
                # Schur complement S = U - sum W Vi W^T over pairs of observations of the same point
                S = np.zeros((nC, nC, cd, cd))
                S[np.arange(nC), np.arange(nC)] = Ud
                WVi = np.einsum("nij,njk->nik", W, Vi[self.pt])
                o = order; ps = self.pt[o]
                starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]; ends = np.r_[starts[1:], len(o)]
                ii, jj = [], []
                for a0, a1 in zip(starts, ends):
                    idx = o[a0:a1]
                    if len(idx) > 1 or True:
                        g = np.repeat(idx, len(idx)); h = np.tile(idx, len(idx))
                        ii.append(g); jj.append(h)
                ii = np.concatenate(ii); jj = np.concatenate(jj)
                blk = np.einsum("nij,nkj->nik", WVi[ii], W[jj])
                np.add.at(S, (self.cam[ii], self.cam[jj]), -blk)
                rhs = -gc.copy()
                np.add.at(rhs, self.cam, np.einsum("nij,nj->ni", WVi, gx[self.pt]))
                Sm = S.transpose(0, 2, 1, 3).reshape(cd * nC, cd * nC); b = rhs.reshape(-1)
                keep = np.repeat(~fixed, cd)
                dc = np.zeros(cd * nC)
                dc[keep] = np.linalg.solve(Sm[np.ix_(keep, keep)], b[keep])
                dc = dc.reshape(nC, cd)
                tmp = gx.copy(); np.add.at(tmp, self.pt, np.einsum("nij,ni->nj", W, dc[self.cam]))
                dx = -np.einsum("nij,nj->ni", Vi, tmp)
                Rn = rodrigues(dc[:, :3]) @ R; tn = t + dc[:, 3:6]; Xn = X + dx
                f_old = self.f.copy()
                if cd == 7: self.f = self.f + dc[:, 6]
                cn = self.cost(Rn, tn, Xn)
                if cn < cost:
                    R, t, X = Rn, tn, Xn
                    log(f"  iter {it + 1}: cost {cost:.1f} -> {cn:.1f}  lambda {lam:.1e}  |dcam| {np.abs(dc).max():.3g}")
                    gain = (cost - cn) / max(cost, 1e-9); cost = cn; lam = max(lam / 3, 1e-7)
                    break
                self.f = f_old
                lam *= 5
                if lam > 1e6:
                    log("  no further improvement"); return R, t, X
            if gain < 1e-5:
                break
        return R, t, X
