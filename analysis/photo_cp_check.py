"""Per-photo check of the BA12 cameras that paint a texture area: reprojection error of the user's clicks against the
control points (BA12 ba-points.csv + cp_overrides_20261219b.csv), in pixels and in cm at the clicked points' distance.
On-deck overrides (cam_overrides_ondeck_20261220.json) replace the BA12 pose for their photos.
usage: photo_cp_check.py <tex_sources.txt from tools_shipsdf_texture --debug-box> [more photo names]"""
import csv, json, ntpath, re, sys, numpy as np
sys.path.insert(0, ".")
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0].split("bp = {")[0])
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))
     if r["x"] not in ("", "nan")}
for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8")):
    P[r["point"]] = np.array([float(r[k]) for k in "xyz"])
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
clicks = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4 and r[1].strip() in P:
        try:
            clicks.setdefault(ntpath.basename(r[0]).casefold(), []).append((r[1].strip(), float(r[2]), float(r[3])))
        except ValueError:
            pass

areas, order = {}, []
cur = None
for l in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"debug box (.+?): \d+ texels", l)
    if m:
        cur = m.group(1); areas[cur] = []; continue
    m = re.match(r"  (\S.*?\.(?:jpg|png|jpeg))\s+(\d+)\s+(\d+)", l, re.I)
    if m and cur:
        areas[cur].append((m.group(1).strip(), int(m.group(2)), int(m.group(3))))
names = {c["name"].casefold(): c["name"] for c in read_cameras(BA)}


def full(n):
    n2 = n.casefold()
    if n2 in names:
        return names[n2]
    hits = [v for k, v in names.items() if k.startswith(n2)]
    return hits[0] if len(hits) == 1 else n


def check(name):
    key = name.casefold(); cl = clicks.get(key, [])
    if name in ov:
        e = ov[name]; R = np.array(e["R"]); t = np.array(e["t"]); fx, fy, cx, cy = e["fx"], e["fy"], e["cx"], e["cy"]
        def pr(X):
            q = R @ X + t
            return np.array([fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy]), q[2]
        f = fx; src = "override"
    elif key in seed:
        R, t, (f, cx, cy, kk) = seed[key]
        def pr(X):
            q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
            return np.array([f * a * d + cx, f * b * d + cy]), q[2]
        src = "BA12"
    else:
        return None
    res, dep = [], []
    for k, u, v in cl:
        uv, z = pr(P[k])
        if z > 0:
            res.append(np.linalg.norm(uv - (u, v))); dep.append(z)
    C = -R.T @ t
    return dict(n=len(res), med=np.median(res) if res else np.nan, p90=np.percentile(res, 90) if res else np.nan,
                dep=np.median(dep) if dep else np.nan, f=f, src=src, C=C,
                cm=(np.median(res) * np.median(dep) / f * 100) if res else np.nan, trust=trust.get(name, 0.0))


extra = sys.argv[2:]
if extra:
    areas["extra"] = [(n, 0, 0) for n in extra]
for a, lst in areas.items():
    print(f"\n== {a}")
    print(f"{'photo':52s} {'best':>7s} {'clicks':>6s} {'med px':>7s} {'p90 px':>7s} {'dist m':>7s} {'f px':>6s} {'med cm':>7s} trust  camera")
    for n, used, best in lst:
        nm = full(n); r = check(nm)
        if r is None:
            print(f"{nm[:52]:52s} {best:7d}  no camera"); continue
        flag = "  <-- check" if (r["n"] >= 2 and (r["cm"] > 15 or r["med"] > 8)) or r["n"] < 2 else ""
        print(f"{nm[:52]:52s} {best:7d} {r['n']:6d} {r['med']:7.1f} {r['p90']:7.1f} {r['dep']:7.0f} {r['f']:6.0f} {r['cm']:7.1f} {r['trust']:5.2f}"
              f"  [{r['C'][0]:.0f} {r['C'][1]:.0f} {r['C'][2]:.0f}] {r['src']}{flag}")
