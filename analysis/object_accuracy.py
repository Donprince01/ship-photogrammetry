"""How well do object meshes hit what was measured directly in the photos? (2026-12-24, DREGGEN)

- points: distance from each measured point (crane_points_ba.json) to the nearest mesh surface;
- gauges (object.json "gauges"): flat faces whose place is known (from the lettering, load plate, ...): the outermost mesh
  surface in front of each 5 cm cell of the face within +-0.35 m: share of cells with surface, offset (+ = sticks out), roughness.

usage (PYTHONPATH=.): python analysis/object_accuracy.py <object> label=mesh.obj [label=mesh.obj ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402

AX = {"x": 0, "y": 1, "z": 2}
REACH, CELL = 0.35, 0.05


def samples(V, F, step):
    """points on the surface, about one per step x step"""
    T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2
    k = np.maximum(1, np.ceil(A / step ** 2 * 1.5)).astype(int); i = np.repeat(np.arange(len(F)), k); rng = np.random.default_rng(0)
    a, b = rng.random(len(i)), rng.random(len(i)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    return T[i, 0] + a[:, None] * (T[i, 1] - T[i, 0]) + b[:, None] * (T[i, 2] - T[i, 0])


def gauge(P, g):
    """g: axis, at, side (+1 / -1: which way is out), a / b: ranges of the two other axes"""
    ax = AX[g["axis"]]; o1, o2 = [i for i in range(3) if i != ax]; a0, a1 = g["a"]; b0, b1 = g["b"]
    d = (P[:, ax] - g["at"]) * g["side"]; k = (np.abs(d) < REACH) & (P[:, o1] >= a0) & (P[:, o1] < a1) & (P[:, o2] >= b0) & (P[:, o2] < b1)
    na, nb = round((a1 - a0) / CELL), round((b1 - b0) / CELL); out = np.full(na * nb, -np.inf)
    i = np.minimum(((P[k, o1] - a0) / CELL).astype(int), na - 1) * nb + np.minimum(((P[k, o2] - b0) / CELL).astype(int), nb - 1)
    np.maximum.at(out, i, d[k]); v = out[np.isfinite(out)]
    if len(v) < 5:
        return f"{100 * len(v) / (na * nb):3.0f}% covered"
    m = np.median(v); return f"{100 * len(v) / (na * nb):3.0f}% covered, {100 * m:+5.1f} cm, rough {100 * np.median(np.abs(v - m)) * 1.48:4.1f} cm, 90% within {100 * np.quantile(np.abs(v), .9):4.1f}"


def measure(f, ob, X):
    """distances (cm) and gauge lines of one mesh; kept next to the mesh until it, the points or the gauges change"""
    f = Path(f); key = [f.stat().st_mtime, json.dumps(ob.get("gauges", [])), json.dumps({k: v.tolist() for k, v in X.items()})]; c = f.with_name(f.stem + "_accuracy.json")
    if c.is_file() and json.load(open(c))["key"] == key:
        return json.load(open(c))
    V, F = read_obj(str(f)); V, F = np.asarray(V, float), np.asarray(F, np.int64); lo, hi = np.array(ob["box"][0::2]) - .5, np.array(ob["box"][1::2]) + .5
    m = V[F].mean(1); F = F[((m >= lo) & (m <= hi)).all(1)]; P = samples(V, F, 0.012); dist = {}
    for k in X:
        b = P[(np.abs(P - X[k]) < 1.0).all(1)]; dist[k] = float(100 * np.sqrt(((b - X[k]) ** 2).sum(1).min())) if len(b) else 999.
    r = dict(key=key, faces=len(F), dist=dist, gauges=[gauge(P, g) for g in ob.get("gauges", [])]); json.dump(r, open(c, "w")); return r


def main():
    d, ob = M.load_object(sys.argv[1]); X = {k: np.array(v) for k, v in json.load(open(d / "crane_points_ba.json")).items()}; ms = [a.split("=", 1) for a in sys.argv[2:]]
    R = {l: measure(f, ob, X) for l, f in ms}
    print("faces in the box: " + ", ".join(f"{l} {R[l]['faces']}" for l in R)); print("\ndistance of the measured points to the surface (cm)"); print(f"{'':12s}" + "".join(f"{l[:9]:>10s}" for l in R))
    for k in sorted(X, key=lambda t: int(t.split()[-1])):
        print(f"{k:12s}" + "".join(f"{R[l]['dist'][k]:10.1f}" for l in R))
    print(f"{'median':12s}" + "".join(f"{np.median(list(R[l]['dist'].values())):10.1f}" for l in R))
    for i, g in enumerate(ob.get("gauges", [])):
        print(f"\n{g['name']}")
        for l in R:
            print(f"  {l:10s} {R[l]['gauges'][i]}")


if __name__ == "__main__":
    main()
