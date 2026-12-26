# are points seen in one shot only (continuous video) as good as those matched across shots? distance to a plane through multi-shot neighbours
import numpy as np, tools_ship_points as SP
z = np.load("work-rs-data2/ship-points/p5/points.npz"); X, sd, ns, nph = z["X"].astype(float), z["sd"].max(1), z["n_sc"], z["n_ph"]; print("points", len(X), "| across shots and sd<7cm", int(((ns >= 2) & (sd < .07)).sum()), "| one shot, sd<7cm", int(((ns < 2) & (sd < .07)).sum()), "| one shot, sd<4cm", int(((ns < 2) & (sd < .04)).sum()), "| sd over 7cm", int((sd >= .07).sum()))
G = (ns >= 2) & (sd < .07); rng = np.random.default_rng(1); hold = G & (rng.random(len(X)) < .1); P = X[G & ~hold]
def fit(T, r=.35):
    key = lambda c: (c[:, 0] + 4000) * 10 ** 10 + (c[:, 1] + 4000) * 10 ** 5 + c[:, 2] + 4000; k = key(np.floor(P / r).astype(np.int64)); o = np.argsort(k, kind="stable"); ks = k[o]; c = np.floor(T / r).astype(np.int64); I, J = [], []
    for d in np.ndindex(3, 3, 3):
        h = key(c + np.array(d) - 1); a, b = np.searchsorted(ks, h), np.searchsorted(ks, h, side="right"); m = b - a; ii = np.repeat(np.arange(len(T)), m); jj = o[np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())]; w = ((P[jj] - T[ii]) ** 2).sum(1) < r * r; I.append(ii[w]); J.append(jj[w])
    I, J = np.concatenate(I), np.concatenate(J); o = np.argsort(I, kind="stable"); I, J = I[o], J[o]; st = np.searchsorted(I, np.arange(len(T) + 1)); out = np.full(len(T), np.nan)
    for i in range(len(T)):
        j = J[st[i]:st[i + 1]]
        if len(j) < 6: continue
        q = P[j]; best = None
        for _ in range(12):
            a = q[rng.choice(len(q), 3, replace=False)]; n = np.cross(a[1] - a[0], a[2] - a[0]); l = np.linalg.norm(n)
            if l < 1e-4: continue
            e = np.abs((q - a[0]) @ (n / l)); s = int((e < .04).sum())
            if best is None or s > best[0]: best = (s, a[0], n / l)
        if best and best[0] >= max(5, .7 * len(q)): out[i] = abs((T[i] - best[1]) @ best[2])             # only where the neighbours really lie on one flat face
    return out
def show(l, k, n=2500):
    i = np.flatnonzero(k); i = rng.choice(i, min(n, len(i)), replace=False); d = fit(X[i]); g = np.isfinite(d); print(f"{l:34s} {k.sum():6d} points, checked on flat places {g.sum():5d}: off by cm 50/75/90 % {100 * np.percentile(d[g], 50):5.1f} {100 * np.percentile(d[g], 75):5.1f} {100 * np.percentile(d[g], 90):5.1f}, over 15 cm {100 * (d[g] > .15).mean():.0f}%", flush=True)
show("across shots, sd<7cm (held out)", hold)
for a, b in ((0, .02), (.02, .04), (.04, .07)): show(f"one shot, sd {a * 100:.0f}-{b * 100:.0f} cm", (ns < 2) & (sd >= a) & (sd < b))
show("one shot, sd<7, 10+ photos", (ns < 2) & (sd < .07) & (nph >= 10)); show("across shots, sd 7-12 cm", (ns >= 2) & (sd >= .07) & (sd < .12))
