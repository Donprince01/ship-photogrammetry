"""Inputs of run 32 that hang on the cameras (2026-12-25), measured with control-mesh-ba13:
  clicks_sight_ba13.csv     the user's clicks that agree with the solved points (lines of sight that must be empty)
  auto_train_ba13.csv       automatic points measured again from solved photos only, badly fitting ones left out
  held_all_ba13.csv         the same for the points no run ever trained on
  cam_overrides_ba13.json   ba13's own cameras of the two on-deck photos + their foreground polygons (no training rays there)
Nothing of the user's is changed. usage (PYTHONPATH=.): python work-rs-data2/shipsdf/run32_inputs/prepare_points.py"""
import csv, json, ntpath
from collections import defaultdict
import numpy as np
from tools_points_cameras import ascii_name, rectify
from tools_retri_points import triangulate
from tools_sil_eval import read_cameras

O = "work-rs-data2/shipsdf/run32_inputs/"; BA = "work-rs-data2/control-mesh-ba13"
cams = {c["name"].casefold(): c for c in read_cameras(BA)}
solved = {str(n).casefold() for n in np.load("work-rs-data2/ship-ba/r3/sol3.npz")["names"]}
rd = lambda p: {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(p, encoding="utf-8"))}
cp = {**rd(BA + "/ba-points.csv"), **rd(O + "cp_overrides_ba13.csv")}


def proj(c, X):
    Y = c["R"] @ X + c["t"]
    return np.array([c["fx"] * Y[0] / Y[2] + c["cx"], c["fy"] * Y[1] / Y[2] + c["cy"]]) if Y[2] > 0.3 else np.array([1e6, 1e6])


# --- clicks
keep, per, no = [], defaultdict(list), 0
for l in open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8"):
    f = l.rstrip("\r\n").split(",")
    if len(f) < 4 or f[1] not in cp:
        continue
    n = ascii_name(ntpath.basename(f[0])); c = cams.get(n.casefold())
    if c is None or n.casefold() not in solved:
        no += 1; continue
    e = float(np.linalg.norm(proj(c, cp[f[1]]) - np.array(rectify(c["name"], float(f[2]), float(f[3]))))); lim = max(4.0, 6.0 * max(c["w"], c["h"]) / 1920)
    per[f[1]].append(e / (max(c["w"], c["h"]) / 1920))
    if e < lim:
        keep.append(f"{ntpath.dirname(f[0])}\\{c['name']},{f[1]},{f[2]},{f[3]}")
open(O + "clicks_sight_ba13.csv", "w", encoding="utf-8").write("\n".join(keep) + "\n")
print(f"clicks: {sum(map(len, per.values()))} in solved photos ({no} in others), {len(keep)} kept as lines of sight")
bad = sorted(((np.median(v), k.split()[-1], len(v), float(np.mean(np.array(v) < 6))) for k, v in per.items()), reverse=True)[:14]
print("points with the largest median miss (px at 1920): " + "; ".join(f"{k}: {m:.1f} px, {n} clicks, {100 * s:.0f} % within 6" for m, k, n, s in bad))
print("left out so far (33, 34, 67): " + "; ".join(f"{k}: {np.median(per['point ' + k]):.1f} px, {len(per['point ' + k])} clicks" for k in ("33", "34", "67")))


# --- automatic points
def again(files, out):
    rows, good, mv, why = [], [], [], defaultdict(int)
    for p in files:
        rows += list(csv.DictReader(open(p, encoding="utf-8")))
    for r in rows:
        obs = []
        for ob in r["obs"].split(";"):
            n, uv = ob.rsplit("@", 1); c = cams.get(n.casefold())
            if c is not None and n.casefold() in solved:
                obs.append((c, *(float(v) for v in uv.split(","))))
        if len(obs) < 3:
            why["fewer than 3 solved photos"] += 1; continue
        X0 = np.array([float(r[k]) for k in "xyz"]); X, e = triangulate(cams, obs, X0.copy()); ok = e < 3
        if ok.sum() < 3 or ok.mean() < 0.6 or np.median(e) > 2:
            why["photos disagree"] += 1; continue
        H = np.zeros((3, 3))
        for (c, u, v), k in zip(obs, ok):
            if k:
                Y = c["R"] @ X + c["t"]; J = np.array([[c["fx"] / Y[2], 0, -c["fx"] * Y[0] / Y[2] ** 2], [0, c["fy"] / Y[2], -c["fy"] * Y[1] / Y[2] ** 2]]) @ c["R"]; H += J.T @ J
        sd = float(np.sqrt(np.linalg.eigvalsh(np.linalg.inv(H))[-1]))           # 1 px per photo, worst direction
        if sd > 0.08:
            why["place known worse than 8 cm"] += 1; continue
        q = dict(r); q.update(x=f"{X[0]:.4f}", y=f"{X[1]:.4f}", z=f"{X[2]:.4f}", views=int(ok.sum()), rms_px=f"{np.sqrt((e[ok] ** 2).mean()):.2f}", sigma_cm=f"{100 * sd:.1f}",
                              obs=";".join(f"{c['name']}@{u:.2f},{v:.2f}" for (c, u, v), k in zip(obs, ok) if k))
        good.append(q); mv.append(np.linalg.norm(X - X0))
    with open(O + out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(good)
    print(f"{out}: {len(good)} of {len(rows)} points kept; left out {dict(why)}; moved 50/90 % {100 * np.median(mv):.1f}/{100 * np.quantile(mv, .9):.1f} cm; "
          f"fit {np.median([float(q['rms_px']) for q in good]):.2f} px, worst direction {np.median([float(q['sigma_cm']) for q in good]):.1f} cm (median)")


A = "work-rs-data2/auto_points/"
again([A + "auto_all26_train.csv"], "auto_train_ba13.csv"); again([A + f"held_v{i}.csv" for i in (9, 10, 11, 12)], "held_all_ba13.csv")

# --- on-deck photos
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8")); new = {}
for n, e in ov.items():
    c = cams[n.casefold()]; C = -c["R"].T @ c["t"]
    new[n] = dict(R=c["R"].tolist(), t=c["t"].tolist(), **{k: float(c[k]) for k in ("fx", "fy", "cx", "cy")}, focal_mm_eq=round(float(c["fx"]) / max(c["w"], c["h"]) * 36, 1),
                  camera=[round(float(v), 3) for v in C], ba_focal_mm_eq=e.get("ba_focal_mm_eq"), ba_camera=e.get("ba_camera"), tex_exclude=e["tex_exclude"])
    print(f"{n[:50]}: ba13's own camera, {new[n]['focal_mm_eq']} mm-eq at {new[n]['camera']}, {len(e['tex_exclude'])} foreground polygons kept")
json.dump(new, open(O + "cam_overrides_ba13.json", "w", encoding="utf-8"), indent=1)
