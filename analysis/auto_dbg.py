"""Per-photo matching details for one seed corner: why do other video shots not match?"""
import sys, numpy as np, torch, cv2
import tools_auto_points as A
from tools_sil_eval import read_cameras
torch.cuda.set_per_process_memory_fraction(0.08)
seed, u, v = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
bad = A.excluded_names()
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
allc = [c for c in read_cameras(A.BA) if c["name"].casefold() not in bad and trust.get(c["name"], 0) <= 0.6 and (A.BA / "dense/images" / c["name"]).exists()]
cams = A.Cams(allc); F = A.Field(A.load_model("run14"))
i = cams.name.index(seed)
uv = np.array([[u, v]]); D = cams.ray(i, uv)
th = F.raycast(cams.C[i][None], D, 1e4).cpu().numpy(); X0 = cams.C[i] + D[0] * th[0]
n0 = F.normal(torch.tensor(X0[None], dtype=torch.float32, device="cuda")).cpu().numpy()[0]
if n0 @ (cams.C[i] - X0) < 0: n0 = -n0
print("X0", X0.round(3), "normal", n0.round(2))
rows = []
for j in range(len(allc)):
    if j == i: continue
    p, z = cams.project(j, X0[None])
    if z[0] <= 1 or not (40 <= p[0, 0] < cams.wh[j, 0] - 40 and 40 <= p[0, 1] < cams.wh[j, 1] - 40): continue
    vv = cams.C[j] - X0; L = np.linalg.norm(vv)
    if vv @ n0 / L < np.cos(np.radians(72)): continue
    th = F.raycast(cams.C[j][None], (-vv / L)[None], L + 0.5).cpu().numpy()[0]
    if not (np.isfinite(th) and th > L - 0.25): continue
    a_ = cams.C[i] - X0; sin_ = np.linalg.norm(np.cross(a_, vv)) / (np.linalg.norm(a_) * L); R = 0.25 * cams.f[i] / np.linalg.norm(a_) * sin_ + 1
    for mn in (0.0,):
        H = cams.homography(i, j, X0, n0)
        why = []; res = A.match(cams, i, j, uv[0], X0, n0, 10, R, why)
    ang = np.degrees(np.arccos(np.clip((cams.C[i] - X0) @ vv / np.linalg.norm(cams.C[i] - X0) / L, -1, 1)))
    gr = (np.linalg.norm(X0 - cams.C[i]) / cams.f[i]) / (L / cams.f[j])
    rows.append((cams.scene[j], cams.name[j], ang, gr, R, res, why))
rows.sort(key=lambda r: (r[0] == cams.scene[i], r[2]))
for sc, nm, ang, gr, R, res, why in rows[:70]:
    s = ("no result " + ",".join(why)) if res is None else f"ncc {res[1]:.2f} 2nd {res[2]:.2f} at {res[0].round(1)}"
    print(f"{nm[:44]:44s} angle {ang:5.1f}  res ratio {gr:4.2f}  win {R:4.1f}  {s}")
