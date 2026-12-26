"""Which photos see which DREGGEN click points (points_tool points 90-102), and a shortlist to click first (2026-12-24).

A point counts as visible in a photo when it projects inside the image at >= --min-pxm, the camera is on the point's side
of the boom (S = starboard face, P = port face; "top" points also from clearly above), and nothing of the rest of the
ship (the run mesh without the parametric crane) is more than 0.3 m in front of it. The shortlist takes the sharpest
photos per side while keeping them apart in viewing direction and in video time.

usage: PYTHONPATH=. python analysis/crane_points_visibility.py <points.json> <out.csv> [--min-pxm 12] [--per-side 12]
points.json: {name: {"xyz": [x, y, z], "side": "S"|"P", "top": bool}} (BA12 m)"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402

RUN = Path("work-rs-data2/shipsdf/run31")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points"); ap.add_argument("out")
    ap.add_argument("--mesh", default="sdf_recess7_obj")
    ap.add_argument("--min-pxm", type=float, default=12); ap.add_argument("--per-side", type=int, default=12)
    ap.add_argument("--min-vis", type=int, default=3); ap.add_argument("--min-angle", type=float, default=4.0)
    ap.add_argument("--min-frames", type=int, default=12, help="frames between shortlisted frames of one video scene")
    o = ap.parse_args()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.25)
    pts = json.load(open(o.points))
    names = list(pts)
    P = torch.tensor([pts[n]["xyz"] for n in names], dtype=torch.float32, device=dev)
    S = torch.tensor([pts[n]["side"] == "S" for n in names], device=dev)
    top = torch.tensor([bool(pts[n].get("top")) for n in names], device=dev)
    d, ob = M.load_object("dreggen")
    V, F = M.load_mesh(RUN, o.mesh)
    own = M.own_faces(V, F, ob, RUN, o.mesh)
    Vt = torch.as_tensor(V, device=dev); Ft = torch.as_tensor(F.astype(np.int64), device=dev)[torch.as_tensor(~own, device=dev)]
    term = torch.cat([Vt[Ft].mean(1), Vt[torch.unique(Ft)]])
    del Vt, Ft
    cams, _ = M.cameras(RUN)
    rows = []
    for c in cams:
        u, v, z, dist = M.project(P, c)
        C = torch.as_tensor(c["C"], dtype=torch.float32, device=dev)
        inside = (z > 0.1) & (u > 5) & (v > 5) & (u < c["w"] - 5) & (v < c["h"] - 5)
        if not inside.any():
            continue
        pxm = c["fx"] / float(dist[inside].mean())
        if pxm < o.min_pxm:
            continue
        w = (C - P) / dist[:, None]
        side = torch.where(S, -w[:, 1], w[:, 1]) > 0.12
        side |= top & (w[:, 2] > 0.35)
        x0, y0 = max(0, int(u[inside].min()) - 40), max(0, int(v[inside].min()) - 40)
        x1, y1 = min(c["w"], int(u[inside].max()) + 40), min(c["h"], int(v[inside].max()) + 40)
        sc = min(1.0, 25 / pxm)
        zt = M.depth_map(term, c, (x0, y0, x1, y1), sc)
        vis = M.visible(P, c, zt, (x0, y0, x1, y1), sc, tol=0.3)[0] & inside & side
        if int(vis.sum()) == 0:
            continue
        Cc = (C - P[vis].mean(0)); Cc = (Cc / Cc.norm()).cpu().numpy()
        rows.append(dict(photo=c["name"], scene=M.scene_of(c["name"]), px_per_m=round(pxm, 1), n=int(vis.sum()),
                         nS=int((vis & S).sum()), nP=int((vis & ~S).sum()), dir=Cc,
                         **{n: int(b) for n, b in zip(names, vis.tolist())}))
    # shortlist per side: sharp first, apart in direction and in time
    first = []
    for side, key in (("S", "nS"), ("P", "nP")):
        got = []
        for r in sorted(rows, key=lambda r: -r["px_per_m"] * min(1.0, r[key] / 4)):
            if r[key] < o.min_vis or len(got) >= o.per_side:
                continue
            fr = re.search(r"_s\d+_(\d+)\.", r["photo"]); fr = int(fr.group(1)) if fr else None
            ok = True
            for g in got:
                fg = re.search(r"_s\d+_(\d+)\.", g["photo"]); fg = int(fg.group(1)) if fg else None
                if g["scene"] == r["scene"] and fr is not None and fg is not None and abs(fr - fg) < o.min_frames:
                    ok = False; break
                if np.degrees(np.arccos(np.clip(g["dir"] @ r["dir"], -1, 1))) < o.min_angle and g["scene"] == r["scene"]:
                    ok = False; break
            if ok:
                got.append(r); r["shortlist"] = side
        first += got
    with open(o.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "scene", "px_per_m", "shortlist", "n_visible", "n_stbd", "n_port"] + names)
        for r in sorted(rows, key=lambda r: (r.get("shortlist", "Z"), -r["px_per_m"])):
            w.writerow([r["photo"], r["scene"], r["px_per_m"], r.get("shortlist", ""), r["n"], r["nS"], r["nP"]] + [r[n] for n in names])
    print(f"{len(rows)} photos see at least one point (>= {o.min_pxm:.0f} px/m); "
          f"{sum(r['nS'] >= o.min_vis for r in rows)} with {o.min_vis}+ starboard points, {sum(r['nP'] >= o.min_vis for r in rows)} with {o.min_vis}+ port points")
    print("photos per point: " + ", ".join(f"{n} {sum(r[n] for r in rows)}" for n in names))
    for r in first:
        print(f"  {r['shortlist']} {r['photo'][:70]:70s} {r['px_per_m']:5.1f} px/m  S{r['nS']} P{r['nP']}")


if __name__ == "__main__":
    main()
