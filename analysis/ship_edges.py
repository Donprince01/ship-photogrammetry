"""Measure straight edges on the ship's side walls (openings, arms, rails) in every photo that sees them, through the cameras
of control-mesh-ba13: the strip around the edge is resampled onto the wall, averaged along the edge, and the strongest step in
brightness is the edge. One number per photo, so the spread between photos says how good the measurement is.

    E = Edges(surface)                      surface: Outer(run) or any function t(x, z, side) -> side * y of the wall (m)
    E.line(side, a, b, out=n2, ...)         a, b = (x, z) ends of the edge; out = side on which the wall lies ('up', 'down', 'fore', 'aft')
                                            -> dict(a, b moved ends, off per photo, spread)
module only; used by work-rs-data2/shipsdf/recess/measure_openings.py"""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import ship_side_views as V  # noqa: E402
from tools_sil_eval import read_cameras  # noqa: E402

OUT = dict(up=(0, 1), down=(0, -1), fore=(1, 0), aft=(-1, 0))


class Outer:
    """outermost surface of a trained run along y (side * y) at points (x, z); processor or graphics card"""
    def __init__(self, run, dev="cpu", net=False):
        import tools_shipsdf as T
        self.T, self.dev = T, dev; ck = torch.load(f"{run}/model.pt", weights_only=False, map_location=dev); ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
        for k, v in list(ck["model"].items()):
            if k == "prior_grid": ck["model"][k] = v
        T.DEV = dev; self.m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); self.m.load_state_dict(ck["model"]); self.m.eval(); self.it = ck.get("it"); self.f = self.m.net_sdf if net else self.m.sdf

    def sdf(self, P):
        out = []
        with torch.no_grad():
            for i in range(0, len(P), 40000): out.append((self.f((torch.as_tensor(P[i:i + 40000], dtype=torch.float32, device=self.dev) - self.T.CENTER.to(self.dev)) / self.T.SCALE) * self.T.SCALE).cpu().numpy())
        return np.concatenate(out)

    def __call__(self, q, side, t0=10.6, t1=2.0):
        q = np.atleast_2d(np.asarray(q, float)); ts = np.arange(t0, t1, -.1); n = len(q); P = np.zeros((n, len(ts), 3)); P[..., 0] = q[:, None, 0]; P[..., 1] = side * ts; P[..., 2] = q[:, None, 1]; v = self.sdf(P.reshape(-1, 3)).reshape(n, -1)
        hit = (v < 0).any(1); k = np.maximum(np.argmax(v < 0, 1), 1); hi, lo = ts[k - 1].copy(), ts[k].copy()                       # hi = outside, lo = inside; bisect
        for _ in range(6): m = (hi + lo) / 2; s = self.sdf(np.c_[q[:, 0], side * m, q[:, 1]]); hi, lo = np.where(s > 0, m, hi), np.where(s > 0, lo, m)
        return np.where(hit, (hi + lo) / 2, np.nan)


class Patches:
    """the wall from the flat patches of matched details: median of the outermost ones near (x, z)"""
    def __init__(self):
        z = np.load(V.I / "ties_ba13.npz"); X, N = z["X"].astype(float), z["n"].astype(float); f = np.abs(N[:, 1]) > .7; self.X, self.N = X[f], N[f]

    def __call__(self, q, side, r=.8):
        q = np.atleast_2d(np.asarray(q, float)); k = side * self.X[:, 1] > 5; X, N = self.X[k], self.N[k]; out = np.full(len(q), np.nan)
        for i, p in enumerate(q):
            d = np.hypot(X[:, 0] - p[0], X[:, 2] - p[1]); j = np.flatnonzero(d < r)
            if len(j) < 4: j = np.argsort(d)[:6]
            t = side * (X[j, 1] - ((p[0] - X[j, 0]) * N[j, 0] + (p[1] - X[j, 2]) * N[j, 2]) / N[j, 1]); m = np.quantile(t, .8); out[i] = np.median(t[t > m - .12])
        return out


class Edges:
    def __init__(self, surface, trust=.6):
        self.S = surface; self.cams = read_cameras(V.BA); self.tr = V.trusted(); self.im = {}; self.trust = trust

    def photo(self, c):
        n = c["name"]
        if n not in self.im:
            a = cv2.imread(str(V.BA / "dense/images" / n), 0); self.im[n] = cv2.imread(str(V.BA / "realityscan/input" / n), 0) if a is None else a
        return self.im[n]

    def select(self, side, P, top=9, names=None, min_cos=.5, skip=()):
        c0 = P.mean(0); out = []
        for c in self.cams:
            n = c["name"]
            if (names and not any(n.casefold().startswith(q.casefold()) for q in names)) or any(n.casefold().startswith(q.casefold()) for q in skip) or self.tr.get(n.casefold(), 9) > self.trust: continue
            v = -c["R"].T @ c["t"] - c0; d = np.linalg.norm(v); cs = side * v[1] / d; Y = P @ c["R"].T + c["t"]
            if cs < min_cos or d < 20 or (Y[:, 2] < 1).any(): continue
            u, w = c["fx"] * Y[:, 0] / Y[:, 2] + c["cx"], c["fy"] * Y[:, 1] / Y[:, 2] + c["cy"]
            if not ((u > 3) & (u < c["w"] - 4) & (w > 3) & (w < c["h"] - 4)).all(): continue
            out.append((c["fx"] / d * cs, n, c, float(np.degrees(np.arctan2(v[0], side * v[1])))))
        out.sort(key=lambda r: -r[0]); seen, sel = {}, []
        for r in out:
            if seen.get(V.scene(r[1]), 0) >= (1 if not names else 9): continue
            seen[V.scene(r[1])] = seen.get(V.scene(r[1]), 0) + 1; sel.append(r)
            if len(sel) == top: break
        return sel

    def plane(self, side, a, b, out, near=.08, far=.45):
        """t(s, d) of the wall beside the edge: fitted to the surface at distances near..far on the wall's side of it"""
        a, b, o = np.array(a, float), np.array(b, float), np.array(out, float); L = np.linalg.norm(b - a); e = (b - a) / L; n = np.array([-e[1], e[0]]); n = n if n @ o > 0 else -n
        s, d = np.meshgrid(np.linspace(.05 * L, .95 * L, max(6, int(L / .25))), np.linspace(near, far, 5)); s, d = s.ravel(), d.ravel(); t = self.S(a + s[:, None] * e + d[:, None] * n, side); k = np.isfinite(t); s, d, t = s[k], d[k], t[k]; A = np.c_[np.ones(len(s)), s, d]; g = np.abs(t - np.median(t)) < .25
        for _ in range(4):
            if g.sum() < 5: return (lambda s, d: np.full(np.shape(s), np.median(t))), e, n, L, 99.0
            c = np.linalg.lstsq(A[g], t[g], rcond=None)[0]; r = np.abs(A @ c - t); g = r < max(.03, 2.5 * np.median(r[g]))
        return (lambda s, d: c[0] + c[1] * s + c[2] * d), e, n, L, 100 * float(np.sqrt(np.mean((A[g] @ c - t[g]) ** 2)))

    def line(self, side, a, b, out, search=.25, margin=.15, parts=3, top=9, names=None, skip=(), t=None, dt=0.0, prior=.12, sign=0, detail=False):
        """the edge moved to where the photos show it. t: fixed depth function t(s, d) (else the wall beside the edge); dt: extra depth;
        sign: +1 = the wall's side is brighter, -1 darker, 0 either"""
        out = OUT[out] if isinstance(out, str) else out; tf, e, n, L, rms = self.plane(side, a, b, out)
        if t is not None: tf = t if callable(t) else (lambda s, d, v=t: np.full(np.shape(s), v))
        a = np.array(a, float); m = min(margin, .2 * L); ss = np.arange(m, L - m, .01); dd = np.arange(-search - .06, search + .061, .005); S, D = np.meshgrid(ss, dd, indexing="ij"); q = a + S[..., None] * e + D[..., None] * n; T = tf(S, D) + dt; P = np.stack([q[..., 0], side * T, q[..., 1]], -1); ends = P[[0, 0, -1, -1], [0, -1, 0, -1]]; res = []
        for sc, nm, c, az in self.select(side, ends, top, names, skip=skip):
            Y = P @ c["R"].T + c["t"]; u, v = (c["fx"] * Y[..., 0] / Y[..., 2] + c["cx"]).astype(np.float32), (c["fy"] * Y[..., 1] / Y[..., 2] + c["cy"]).astype(np.float32); st = cv2.remap(self.photo(c), u, v, cv2.INTER_LINEAR).astype(np.float32); sig = max(1.0, 100 / sc / 1.6)          # cm: a photo pixel
            row = []
            for k in np.array_split(np.arange(len(ss)), parts):
                p = np.median(st[k], 0); g = np.gradient(cv2.GaussianBlur(p[None], (0, 0), sig / .5)[0]) / .5; w = np.abs(g) if sign == 0 else np.maximum(sign * g, 0); w = w * np.exp(-.5 * (dd / prior) ** 2); w[np.abs(dd) > search] = 0; j = int(np.argmax(w)); row.append((ss[k].mean(), dd[j], abs(g[j])))
            row = np.array(row); res.append((nm, az, sc, np.median(row[:, 1]), np.average(row[:, 2]), row))
        if len(res) < 2: return dict(a=a, b=np.array(b, float), off=np.nan, spread=np.nan, n=len(res), wall_cm=rms)
        s_ = np.concatenate([r[5][:, 0] for r in res]); d_ = np.concatenate([r[5][:, 1] for r in res]); w_ = np.concatenate([np.minimum(r[5][:, 2], 30) + .5 for r in res]); A = np.c_[np.ones(len(s_)), s_ - L / 2]; w = w_.copy(); med = np.median([r[3] for r in res]); w = w / (1 + ((d_ - med) / .04) ** 2)
        for _ in range(15):
            c = np.linalg.lstsq(A * np.sqrt(w)[:, None], d_ * np.sqrt(w), rcond=None)[0]; r = d_ - A @ c; sg = max(1.4826 * np.median(np.abs(r)), .008); w = w_ / (1 + (r / (2 * sg)) ** 2)
        per = np.array([r[3] for r in res]); off = lambda s: c[0] + c[1] * (s - L / 2); R = dict(a=a + n * off(0), b=np.array(b, float) + n * off(L), off=float(c[0]), turn=float(c[1] * L), spread=float(1.4826 * np.median(np.abs(per - np.median(per)))), n=len(res), wall_cm=rms, t=float(np.mean(tf(ss, 0 * ss) + dt)))
        if detail: R["photos"] = [(r[0][:26], round(r[1]), round(100 * r[3], 1), round(float(r[4]), 1)) for r in res]
        return R
