"""Ties seen by the overridden (re-solved) on-deck photos: reprojection error with the BA pose and with the new pose,
and where those ties are. usage: tie_override_check.py <ba> <override.json>"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
ba, ovp = sys.argv[1], sys.argv[2]
ov = json.load(open(ovp, encoding="utf-8"))
inp = Path(ba) / "realityscan/input"
lines = [l for l in open(inp / "images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
id2name, obs2d = {}, {}
for a, b in zip(lines[0::2], lines[1::2]):
    p = a.split(maxsplit=9)
    if len(p) < 10:
        continue
    iid = int(p[0]); n = p[9].strip(); id2name[iid] = n
    if n in ov:
        q = b.split()
        obs2d[iid] = np.array([[float(q[i]), float(q[i + 1]), float(q[i + 2])] for i in range(0, len(q), 3)])
cams = {c["name"]: c for c in read_cameras(ba)}
name2id = {v: k for k, v in id2name.items()}
res = {n: [] for n in ov}
for line in open(inp / "points3D.txt", encoding="utf-8"):
    if line.startswith("#"):
        continue
    p = line.split()
    X = np.array([float(v) for v in p[1:4]]); err = float(p[7])
    tr = [(int(p[8 + 2 * i]), int(p[9 + 2 * i])) for i in range((len(p) - 8) // 2)]
    for iid, k in tr:
        n = id2name.get(iid)
        if n not in ov:
            continue
        uv = obs2d[iid][k, :2]
        others = sorted(set(id2name[j].rsplit("_", 1)[0][:20] for j, _ in tr if j != iid))
        out = []
        for R, t, fx, fy, cx, cy in ((cams[n]["R"], cams[n]["t"], cams[n]["fx"], cams[n]["fy"], cams[n]["cx"], cams[n]["cy"]),
                                     (np.array(ov[n]["R"]), np.array(ov[n]["t"]), ov[n]["fx"], ov[n]["fy"], ov[n]["cx"], ov[n]["cy"])):
            Xc = R @ X + t
            out.append(np.hypot(fx * Xc[0] / Xc[2] + cx - uv[0], fy * Xc[1] / Xc[2] + cy - uv[1]) if Xc[2] > 0 else 1e9)
        res[n].append((X, err, len(tr), out[0], out[1], others))
for n, r in res.items():
    if not r:
        print(n[:50], "no ties"); continue
    X = np.array([a[0] for a in r]); e0 = np.array([a[3] for a in r]); e1 = np.array([a[4] for a in r])
    print(f"{n[:60]}: {len(r)} tie observations; BA pose err median {np.median(e0):.1f} px; new pose err median {np.median(e1):.1f} p90 {np.percentile(e1, 90):.0f} px; "
          f"within 10 px {int((e1 < 10).sum())}, 10-30 {int(((e1 >= 10) & (e1 < 30)).sum())}, >30 {int((e1 >= 30).sum())}")
    print("  tie x range", np.round(np.percentile(X[:, 0], [5, 50, 95]), 1), "z", np.round(np.percentile(X[:, 2], [5, 50, 95]), 1),
          "track len median", int(np.median([a[2] for a in r])))
    from collections import Counter
    c = Counter(s for a in r for s in a[5]); print("  seen also by:", c.most_common(8))
    for lim in (10, 30):
        bad = e1 >= lim
        if bad.any():
            print(f"  ties >= {lim} px with the new pose: x {np.round(np.percentile(X[bad, 0], [5, 50, 95]), 1)} z {np.round(np.percentile(X[bad, 2], [5, 50, 95]), 1)}")
