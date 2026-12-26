"""Measure the outlines of the side openings in all photos through the cameras of control-mesh-ba13 (25 Dec 2026).

Each side is measured on its own: the ship is not mirrored here (the starboard forward walkway runs 1.2 m further aft than the
port one; the starboard bay has no panel over the slot). Every edge starts from what was read on the straight side views
(analysis/ship_side_views.py) and is moved to where the photos show it (analysis/ship_edges.py); the corners are where
neighbouring edges cross.

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/measure_openings.py [name,name...] [--detail]
writes work-rs-data2/shipsdf/recess/openings_ba13.json: name -> pts (x, z), side, t (|y| of the wall at each point), spread per edge"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path[:0] = ["analysis"]
from ship_edges import Edges  # noqa: E402
import ship_edges as ES, ship_side_views as V  # noqa: E402

OUT = Path("work-rs-data2/shipsdf/recess/openings_ba13.json"); FU = (.7, .7)
# side, the wall it lies in (a region of ship_side_views.py: a leaning plane through the flat details around it), edges (a, b, side of the edge where the wall is[, search]); "=" keeps an edge as read
D = dict(
    port_fwd=(1, "port_fwd", [((63.2, 18.21), (68.6, 18.21), "up"), ((68.9, 18.2), (70.95, 16.2), FU), ((70.6, 16.16), (67.4, 16.16), "down"), ((67.17, 16.15), (66.16, 16.29), "down"), ((66.16, 16.29), (65.15, 16.55), "down"), ((65.15, 16.55), (64.44, 16.87), "down"), ((64.44, 16.87), (63.55, 17.35), "down"), ((63.55, 17.35), (62.85, 18.15), "aft")]),
    stbd_fwd=(-1, "stbd_fwd", [((62.6, 18.07), (68.0, 18.07), "up"), ((68.3, 18.07), (70.5, 16.17), FU), ((70.2, 16.17), (67.2, 16.17), "down"), ((66.83, 16.19), (66.0, 16.26), "down"), ((66.0, 16.26), (64.93, 16.5), "down"), ((64.93, 16.5), (63.97, 16.82), "down"), ((63.97, 16.82), (63.0, 17.05), "down"), ((63.0, 17.05), (62.2, 17.65), "aft"), ((62.2, 17.66), (61.7, 17.72), "down")]),
    port_bay=(1, "port_bay", [((38.0, 15.30), (44.3, 15.30), "up"), ((44.81, 14.8), (44.81, 10.8), "fore"), ((44.3, 10.31), (38.0, 10.31), "down"), ((37.50, 10.8), (37.50, 14.8), "aft")]),
    port_slot=(1, "port_paravane", [((27.4, 9.65), (36.0, 9.69), "up"), ((36.45, 9.45), (36.45, 8.95), "fore"), ((36.7, 8.79), (39.7, 8.70), "up")]),
    stbd_slot=(-1, "stbd_paravane", [((35.13, 10.8), (35.13, 8.95), "fore"), ((35.5, 8.79), (39.6, 8.69), "up")]),
    port_panel=(1, "port_notch", [((28.8, 12.98), (36.3, 12.98), "down"), ((27.13, 9.9), (27.13, 11.4), "fore"), ((27.2, 11.5), (28.6, 12.9), (.7, -.7))]),
    port_notch=(1, "port_notch", [((36.81, 13.2), (36.81, 14.5), "fore"), ((35.5, 14.72), (36.6, 14.72), "up")]),
)


def cross(p, q):
    """where the lines through p = (a, b) and q = (a, b) cross; None if they are nearly parallel"""
    d, e = p[1] - p[0], q[1] - q[0]; m = np.array([d, -e]).T; s = abs(np.linalg.det(m)) / np.linalg.norm(d) / np.linalg.norm(e); return None if s < .08 else p[0] + d * np.linalg.solve(m, q[0] - p[0])[0]


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; names = a[0].split(",") if a else list(D); res = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}; ed = Edges(lambda q, side: np.full(len(np.atleast_2d(q)), 8.5)); jobs = [(n, i) for n in names for i in range(len(D[n][2]))]
    z = np.load(V.I / "ties_ba13.npz"); X, N = z["X"].astype(float), z["n"].astype(float); W = {}
    for r in sorted({D[n][1] for n in names}): W[r], inf = V.wall(r, X, N); print(f"wall {r}: {inf}, |y| at the middle {float(W[r]([[np.mean(V.REG[r][1]), np.mean(V.REG[r][2])]])[0]):.3f}")
    def tilt(r, e):
        a, b, o = np.array(e[0], float), np.array(e[1], float), np.array(ES.OUT[e[2]] if isinstance(e[2], str) else e[2], float); u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]]); n = n if n @ o > 0 else -n
        return lambda s, d: W[r]((a + np.asarray(s)[..., None] * u + np.asarray(d)[..., None] * n).reshape(-1, 2)).reshape(np.shape(s))
    def run(j):
        s, t, E = D[j[0]]; e = E[j[1]]; return ed.line(s, e[0], e[1], e[2], t=tilt(t, e), search=e[3] if len(e) > 3 else .22, detail="--detail" in sys.argv, parts=2, margin=.08)
    with ThreadPoolExecutor(4) as ex: got = dict(zip(jobs, ex.map(run, jobs)))
    for n in names:
        s, t, E = D[n]; L = []; info = []
        for i, e in enumerate(E):
            r = got[n, i]; ok = np.isfinite(r["off"]) and r["n"] >= 2; ln = (r["a"], r["b"]) if ok else (np.array(e[0], float), np.array(e[1], float)); L.append(ln); info.append(dict(off_cm=round(100 * float(r["off"]), 1) if ok else None, spread_cm=round(100 * float(r["spread"]), 1) if ok else None, photos=int(r["n"])))
            print(f"{n:11s} {i} {np.round(e[0], 2)}-{np.round(e[1], 2)} -> {np.round(ln[0], 3)} {np.round(ln[1], 3)}  moved {info[-1]['off_cm']} cm, photos differ {info[-1]['spread_cm']} cm ({info[-1]['photos']})" + ("  " + str(r.get("photos")) if "--detail" in sys.argv else ""))
        closed = n in ("port_fwd", "stbd_fwd", "port_bay"); P = []
        for i in range(len(L) if closed else len(L) - 1):
            p, q = L[i], L[(i + 1) % len(L)]; c = cross(p, q); far = c is None or min(np.linalg.norm(c - p[1]), np.linalg.norm(c - q[0])) > .8; P += [((p[1] + q[0]) / 2).tolist()] if far and np.linalg.norm(p[1] - q[0]) < .4 else [p[1].tolist(), q[0].tolist()] if far else [c.tolist()]
        if not closed: P = [L[0][0].tolist()] + P + [L[-1][1].tolist()]
        res[n] = dict(side=s, wall=t, t=[round(float(v), 3) for v in W[t](np.array(P))], closed=closed, pts=[[round(v, 3) for v in p] for p in P], edges=info); print("   ", n, res[n]["pts"])
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__": main()
