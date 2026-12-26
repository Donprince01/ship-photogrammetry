# how well do the matched points predict each other? held-back points (every 10th of p3) against small surfaces made from the other points
import numpy as np, tools_ship_points as SP, sys
z = np.load("work-rs-data2/ship-points/p3/points.npz"); X, sd, ns = z["X"].astype(float), z["sd"].max(1), z["n_sc"]; good = (sd < .07) & (ns >= 2); test = good & (np.arange(len(X)) % 10 == 0); P = X[good & ~test]
q = np.load("work-rs-data2/ship-points/p4x/points.npz"); P = np.concatenate([P, q["X"][(q["sd"].max(1) < .07) & (q["n_sc"] >= 2)].astype(float)]); T = X[test]; print(len(P), "points,", len(T), "held back")
def near(T, P, r):
    key = lambda c: (c[:, 0] + 4000) * 10 ** 10 + (c[:, 1] + 4000) * 10 ** 5 + c[:, 2] + 4000; k = key(np.floor(P / r).astype(np.int64)); o = np.argsort(k, kind="stable"); ks = k[o]; c = np.floor(T / r).astype(np.int64); I, J = [], []
    for d in np.ndindex(3, 3, 3):
        h = key(c + np.array(d) - 1); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = b - a; ii = np.repeat(np.arange(len(T)), m); jj = o[np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; w = ((P[jj] - T[ii]) ** 2).sum(1) < r * r; I.append(ii[w]); J.append(jj[w])
    return np.concatenate(I), np.concatenate(J)
r = .35; I, J = near(T, P, r); o = np.argsort(I, kind="stable"); I, J = I[o], J[o]; st = np.searchsorted(I, np.arange(len(T) + 1)); out = np.full(len(T), np.nan); d1 = np.full(len(T), np.nan)
for i in range(len(T)):                                                      # distance to the nearest small triangle of neighbouring points (as a surface through the points would have it)
    j = J[st[i]:st[i + 1]]
    if len(j) < 3: continue
    q = P[j] - T[i]; d = np.linalg.norm(q, axis=1); d1[i] = d.min(); s = np.argsort(d)[:8]; q = q[s]; best = d.min(); n = len(q)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                A, B, C = q[a], q[b], q[c]; u, v = B - A, C - A; N = np.cross(u, v); L = N @ N
                if L < 1e-10: continue
                h = -(A @ N) / L * -1; w = -A; g = np.array([u @ u, u @ v, v @ v]); D = g[0] * g[2] - g[1] ** 2; s_, t_ = (g[2] * (w @ u) - g[1] * (w @ v)) / D, (g[0] * (w @ v) - g[1] * (w @ u)) / D
                if s_ >= -.05 and t_ >= -.05 and s_ + t_ <= 1.05: best = min(best, abs(A @ N) / np.sqrt(L))
    out[i] = best
print("held-back points with 3+ neighbours within 35 cm:", round(100 * float(np.isfinite(out).mean())), "%")
for n, b in [("everything", None)] + list({**SP.RECESS, **SP.AREAS}.items()):
    k = np.ones(len(T), bool) if b is None else ((T >= np.array(b, float).reshape(3, 2)[:, 0]) & (T <= np.array(b, float).reshape(3, 2)[:, 1])).all(1); m = k & np.isfinite(out)
    if m.sum() > 5: print(f"{n:14s} held back {k.sum():5d}, with neighbours {100 * m.sum() / k.sum():3.0f}% | nearest triangle cm 50/90 %: {100 * np.median(out[m]):5.1f} {100 * np.percentile(out[m], 90):5.1f} | nearest point {100 * np.median(d1[m]):5.1f} {100 * np.percentile(d1[m], 90):5.1f}")
np.savez("work-rs-data2/ship-rs/depth_test/self_check.npz", T=T, tri=out, d1=d1)
