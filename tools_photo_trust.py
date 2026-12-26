"""Score how well each photo's ship mask agrees with a reference hull mesh (wrong poses, wrong masks, hidden ship parts).

    python tools_photo_trust.py <ba-dir> <reference.obj> <out.txt> [--yup] [--inside 0.5] [--zmin 6]

For points 0.5 m inside the reference surface (above --zmin, away from the waterline), each photo taken from outside
the ship that sees at least 200 of them gets the share it puts outside its mask (mask < 64). Output: name<TAB>share,
worst first (work-rs-data2/shipsdf/photo_trust_ba12.txt was made this way from the RS BA12 mesh).
  ~0.01-0.05  normal (mask edges, thin parts)
  0.1-0.6     ship partly hidden by something in front (cranes, piers, shore) or a partial mask
  > 0.6       wrong camera pose, or the mask is of another object
tools_shipsdf.py --trust uses it: no outline vote above 0.1, photo dropped above 0.6.
Reference: a RealityScan mesh of the same BA run is fine (only gross disagreement matters).
"""
import argparse

import numpy as np
import torch

import tools_mesh_metrics as M
from tools_shipsdf import Data
from tools_sil_eval import read_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ba"); ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--yup", action="store_true"); ap.add_argument("--inside", type=float, default=0.5)
    ap.add_argument("--zmin", type=float, default=6.0); ap.add_argument("--max-side", type=float, default=800)
    o = ap.parse_args()
    data = Data(o.ba, o.max_side, 0, [0.0, -13.0, 4.6], [104.0, 13.0, 40.0])
    V, F = read_obj(o.mesh, o.yup)
    F = F[V[F].mean(1)[:, 2] >= o.zmin]
    P, N = M.samples(V, F, 60000)
    Q = P - o.inside * N
    rows = []
    for c, m in enumerate(data.meta):
        if not m["maskcam"]:                 # photos taken on board: no outline use anyway
            continue
        X = (Q - data.C[c]) @ data.Rw[c].T
        z = X[:, 2]
        ok = z > 0.1
        u = data.fx[c] * X[:, 0] / z.clamp(min=0.1) + data.cx[c]
        v = data.fy[c] * X[:, 1] / z.clamp(min=0.1) + data.cy[c]
        ok &= (u >= 0) & (u < data.W[c]) & (v >= 0) & (v < data.H[c])
        if ok.sum() < 200:
            continue
        val = data.mask[data.off[c] + v[ok].long() * data.W[c] + u[ok].long()]
        rows.append((m["name"], float((val < 64).float().mean())))
    rows.sort(key=lambda r: -r[1])
    with open(o.out, "w", encoding="utf-8") as f:
        f.write("".join(f"{n}\t{r:.4f}\n" for n, r in rows))
    r = np.array([x[1] for x in rows])
    print(f"{len(rows)} photos scored: median {np.median(r):.3f}; >0.1: {(r > 0.1).sum()}, >0.6: {(r > 0.6).sum()} -> {o.out}")


if __name__ == "__main__":
    main()
