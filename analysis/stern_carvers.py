"""Which training photos push the stern in: model pixels outside the (training) mask near the stern, per photo, next to
how well that photo's camera fits the user's stern clicks (3/4/7/8/24/32). usage: stern_carvers.py run"""
import sys, csv, ntpath, numpy as np, torch, cv2
from pathlib import Path
import tools_sil_eval as E
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.15)
S_ = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S_}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])     # seed cameras (with k) + BA
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy])
run = sys.argv[1]
growth = {}
for l in open("work-rs-data2/shipsdf/mask_growth_ba12.tsv", encoding="utf-8"):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 2: growth[f[0]] = float(np.clip(-float(f[1]), 0, 6))
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
stern = {f"point {k}" for k in (3, 4, 7, 8, 24, 32)}
res = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4 and r[1].strip() in stern:
        key = ntpath.basename(r[0]).casefold()
        if key in seed:
            res.setdefault(key, []).append(np.linalg.norm(proj(key, P[r[1].strip()]) - np.array([float(r[2]), float(r[3])])))
cams = [c for c in E.read_cameras(BA) if trust.get(c["name"], 0) <= 0.6 and not any(k in c["name"] for k in ("_doubles", "unplaced", "DO NOT USE"))]
V, F = E.read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
S = E.surface_samples(V, F, 20_000_000, dev)
box = np.array([[x, y, z] for x in (-1.0, 14.0) for y in (-11.0, 11.0) for z in (4.6, 12.0)])
rows = []
for c in cams:
    q = box @ c["R"].T + c["t"]
    if (q[:, 2] < 1).any(): continue
    s = min(1.0, 1200 / max(c["w"], c["h"])); W, H = round(c["w"] * s), round(c["h"] * s)
    uv = np.c_[(c["fx"] * q[:, 0] / q[:, 2] + c["cx"]) * s, (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]) * s]
    if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H: continue
    reg = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(reg, cv2.convexHull(uv.astype(np.int32)), 1); reg = reg > 0
    if reg.sum() < 200: continue
    m0 = cv2.imread(str(Path(BA) / "fusion-masks-orig" / (c["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
    if m0 is None: continue
    g = growth.get(c["name"], 3.5)
    m1 = np.where(cv2.distanceTransform((m0 >= 128).astype(np.uint8), cv2.DIST_L2, 5) > g, 255, 0).astype(np.uint8)
    M = cv2.resize(m1, (W, H), interpolation=cv2.INTER_AREA) > 127
    dep = E.render_depth(S, c, s, dev); sil = torch.isfinite(dep)
    for _ in range(2): sil = E.close3(sil)
    sil = sil.cpu().numpy()
    if (reg & sil).sum() < 100: continue
    extra = (reg & sil & ~M).sum(); miss = (reg & M & ~sil).sum()
    z = float(np.median(q[:, 2])); m_px = z / (c["fx"] * s)
    # extra as an average depth into the model along the stern outline: extra px / outline length px
    ol = max(1, (E.outline(sil) & reg).sum())
    key = c["name"].casefold(); rr = res.get(key, [])
    rows.append((extra / ol * m_px, miss / ol * m_px, extra, miss, c["name"], trust.get(c["name"], 0), np.median(rr) if rr else np.nan, len(rr)))
rows.sort(key=lambda r: -r[0])
print(f"{len(rows)} training photos see the stern box; model outside its mask (extra) / mask outside the model (missing), as mean metres along the stern outline")
print(f"{'photo':48s} {'extra m':>8s} {'miss m':>7s} {'trust':>6s} {'stern clicks':>12s}")
for r in rows[:30]:
    print(f"{r[4]:48s} {r[0]:8.2f} {r[1]:7.2f} {r[5]:6.2f} {('%5.1f px n%d' % (r[6], r[7])) if r[7] else '':>12s}")
ex = np.array([r[0] for r in rows]); print(f"extra m: median {np.median(ex):.2f}, p90 {np.percentile(ex, 90):.2f}; missing m: median {np.median([r[1] for r in rows]):.2f}")
np.save(f"{S_}/stern_carvers_{run}.npy", np.array([(r[4], r[0], r[1], r[5], r[6], r[7]) for r in rows], dtype=object), allow_pickle=True)
