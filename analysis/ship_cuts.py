"""Cuts through the ship: one or more networks (coloured outlines), RealityScan's mesh (green), the matched points near the cut (red = two shots
or more, orange = one shot) and, if given, the cells newly proven open (light yellow).
usage (PYTHONPATH=.): python analysis/ship_cuts.py <out.png> --run run32=<folder> --run run33=<folder> [--mesh <npz with V, F>] [--open new.npz --open-old old.npz]
       --cut x:71.0:-9.5,-5.5:15.5,20.5 [--cut y:0:…] [--thick .25] [--cols 3] [--scale 160]
a cut is <axis>:<place>:<range of the first other axis>:<range of the second other axis>, metres of the BA frame"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ship_edges import Outer  # noqa: E402
COL = [(200, 190, 60), (190, 40, 20), (200, 60, 200), (60, 60, 60)]


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--run", action="append", default=[]); p.add_argument("--mesh", default="work-rs-data2/ship-rs/v_base/ship_rs_nolid.npz"); p.add_argument("--open"); p.add_argument("--open-old"); p.add_argument("--cut", action="append", required=True); p.add_argument("--thick", type=float, default=.25); p.add_argument("--cols", type=int, default=3); p.add_argument("--scale", type=int, default=160); p.add_argument("--points", default="work-rs-data2/ship-points/p7"); p.add_argument("--sd", type=float, default=.07); o = p.parse_args(); S = o.scale
    q = np.load(Path(o.points) / "points.npz"); X, sd, ns = q["X"].astype(float), q["sd"].max(1), q["n_sc"]; ok = sd < o.sd; X, ns = X[ok], ns[ok]; runs = [(r.split("=")[0], Outer(r.split("=")[1])) for r in o.run]; M = None
    if o.mesh and Path(o.mesh).is_file(): z = np.load(o.mesh); M = z["V"][z["F"]].astype(np.float32)
    A = np.load(o.open) if o.open else None; B = np.load(o.open_old)["air"] if o.open_old else None; T = []
    if A is not None: air, org, st = A["air"].astype(bool), A["org"].astype(float), float(A["step"]); old = B.astype(bool) if B is not None else np.zeros_like(air); air = air & ~old
    for cut in o.cut:
        ax, at, ra, rb = cut.split(":"); ax = "xyz".index(ax); at = float(at); a, b = [i for i in range(3) if i != ax]; a0, a1 = map(float, ra.split(",")); b0, b1 = map(float, rb.split(",")); w, h = int((a1 - a0) * S), int((b1 - b0) * S); im = np.full((h, w, 3), 255, np.uint8); px = lambda u, v: (int((u - a0) * S), int((b1 - v) * S)); d = .02; U, W = np.meshgrid(np.arange(a0, a1, d), np.arange(b0, b1, d)); P = np.zeros((U.size, 3)); P[:, ax] = at; P[:, a] = U.ravel(); P[:, b] = W.ravel()
        if A is not None: i = np.rint((P - org) / st).astype(int); g = ((i >= 0) & (i < air.shape)).all(1); m = np.zeros(len(P), bool); m[g] = air[tuple(i[g].T)]; m = cv2.resize(m.reshape(U.shape)[::-1].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; im[m] = (150, 235, 255); m = np.zeros(len(P), bool); m[g] = old[tuple(i[g].T)]; m = cv2.resize(m.reshape(U.shape)[::-1].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; im[m] = (225, 250, 225)
        for (n, O), c in zip(runs, COL): s = np.asarray(O.sdf(P)).reshape(U.shape); s = cv2.resize(s.astype(np.float32)[::-1], (w, h), interpolation=cv2.INTER_LINEAR); cs, _ = cv2.findContours((s < 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, c, 2)
        if M is not None:
            s = M[:, :, ax] - at; m = (s.min(1) < 0) & (s.max(1) > 0) & (M[:, :, a].max(1) > a0) & (M[:, :, a].min(1) < a1) & (M[:, :, b].max(1) > b0) & (M[:, :, b].min(1) < b1)
            for tri, e in zip(M[m], s[m]):
                r = [tri[i] + e[i] / (e[i] - e[j]) * (tri[j] - tri[i]) for i, j in ((0, 1), (1, 2), (2, 0)) if (e[i] < 0) != (e[j] < 0)]
                if len(r) == 2: cv2.line(im, px(r[0][a], r[0][b]), px(r[1][a], r[1][b]), (50, 160, 50), 2)
        k = (np.abs(X[:, ax] - at) < o.thick) & (X[:, a] > a0) & (X[:, a] < a1) & (X[:, b] > b0) & (X[:, b] < b1)
        for v, m in zip(X[k], ns[k]): cv2.circle(im, px(v[a], v[b]), 4, (0, 0, 220) if m >= 2 else (0, 140, 255), -1)
        cv2.putText(im, f"{'xyz'[ax]} = {at:g} ({'xyz'[a]} {a0:g}..{a1:g}, {'xyz'[b]} {b0:g}..{b1:g}), {int(k.sum())} points", (8, 22), 0, .6, (0, 0, 0), 2); T.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT))
    H, L = [], o.cols
    for i in range(0, len(T), L): r = T[i:i + L]; hh = max(t.shape[0] for t in r); H.append(np.hstack([cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(230, 230, 230)) for t in r]))
    ww = max(t.shape[1] for t in H); im = np.vstack([cv2.copyMakeBorder(t, 0, 0, 0, ww - t.shape[1], cv2.BORDER_CONSTANT, value=(230, 230, 230)) for t in H]); f = min(1, 1900 / im.shape[1]); cv2.imwrite(o.out, cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)); print(o.out, im.shape, "; ".join(f"{n}: {('turquoise', 'blue', 'purple', 'grey')[i]}" for i, (n, _) in enumerate(runs)), "; RealityScan green; light green = open before, yellow = newly open")


if __name__ == "__main__": main()
