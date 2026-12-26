"""Point 57's clicks sit on two different spots: find both (RANSAC over click rays with the BA12 cameras), assign every
click to the nearer one. usage: split57.py [point]"""
import sys, csv, ntpath, collections, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
PT = f"point {sys.argv[1] if len(sys.argv) > 1 else 57}"
clicks = [(r[0], float(r[2]), float(r[3])) for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")) if len(r) >= 4 and r[1].strip() == PT]
items = []
for path, u, v in clicks:
    key = ntpath.basename(path).casefold()
    items.append((path, key, u, v, ray_click(key, u, v) if key in seed else None))
rays = [(i, it[4]) for i, it in enumerate(items) if it[4] is not None]
print(f"{PT}: {len(clicks)} clicks, {len(rays)} on photos with a BA camera")
def proj_err(X, ray):
    C, d, f = ray; dep = np.dot(X - C, d)
    return np.inf if dep < 1 else np.linalg.norm(np.cross(X - C, d)) / dep * f
rng = np.random.default_rng(1)
def best_point(cands, thr=12.0, trials=4000):
    best, bestn = None, -1
    for _ in range(trials):
        a, b = rng.choice(len(cands), 2, replace=False)
        (ia, ra), (ib, rb) = cands[a], cands[b]
        if items[ia][1] == items[ib][1]: continue
        if np.degrees(np.arccos(np.clip(np.dot(ra[1], rb[1]), -1, 1))) < 3: continue
        X, _ = tri([ra, rb], robust=False)
        n = sum(proj_err(X, r) < thr for _, r in cands)
        if n > bestn: best, bestn = X, n
    inl = [(i, r) for i, r in cands if proj_err(best, r) < thr]
    X, e = tri([r for _, r in inl], X0=best)
    return X, inl
X1, in1 = best_point(rays)
rest = [(i, r) for i, r in rays if proj_err(X1, r) >= 25]
X2, in2 = best_point(rest) if len(rest) >= 2 else (None, [])
print("spot A:", np.round(X1, 3), f"{len(in1)} inlier clicks")
if X2 is not None: print("spot B:", np.round(X2, 3), f"{len(in2)} inlier clicks;  A-B distance {np.linalg.norm(X1 - X2):.2f} m")
assign = {}
for i, it in enumerate(items):
    if it[4] is None: assign[i] = ("no camera", np.nan, np.nan); continue
    ea = proj_err(X1, it[4]); eb = proj_err(X2, it[4]) if X2 is not None else np.inf
    lab = "A" if ea < eb else "B"
    if min(ea, eb) > 25: lab = "unclear"
    assign[i] = (lab, ea, eb)
cnt = collections.Counter(a[0] for a in assign.values()); print("assignment:", dict(cnt))
for lab in ("A", "B"):
    k = [i for i, a in assign.items() if a[0] == lab]
    if not k: continue
    X, e = tri([items[i][4] for i in k], X0=X1 if lab == "A" else X2)
    srcs = collections.Counter(src(items[i][1]) for i in k)
    print(f"spot {lab}: {np.round(X, 3)}  clicks {len(k)}  rms {np.sqrt(np.mean(e ** 2)):.1f} px  median {np.median(e):.1f} px  sources {len(srcs)}: {dict(srcs.most_common(6))}")
for i, a in assign.items():
    if a[0] in ("unclear", "no camera"): print(f"   {a[0]:9s} {items[i][1]}  ({items[i][2]:.0f}, {items[i][3]:.0f})  err A {a[1]:.0f} px  B {a[2]:.0f} px")
np.save(f"{S}/split57_assign.npy", np.array([(items[i][0], items[i][2], items[i][3], a[0]) for i, a in assign.items()], dtype=object), allow_pickle=True)
