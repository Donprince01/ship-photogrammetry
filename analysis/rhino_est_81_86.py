"""Rough positions for 81-86 (no clicks yet) -> Rhino sublayer Turva_CP_2026-12-19b::estimated_81_86 (nothing else touched)."""
import csv, json, sys, numpy as np, torch
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
cams = np.load(f"{S}/cams_81_86.npy", allow_pickle=True)[0]
est = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{S}/est_81_86_b.csv", encoding="utf-8"))}
def ray(cam, uv):
    R, t, (f, cx, cy, kk) = cam; a, b = (uv[0] - cx) / f, (uv[1] - cy) / f; a0, b0 = a, b
    for _ in range(20):
        d = 1 + kk * (a * a + b * b); a, b = a0 / d, b0 / d
    C = -R.T @ t; D = R.T @ np.array([a, b, 1.0]); return C, D / np.linalg.norm(D)
for lab, key, uv, side in (("point 83", "ep_vartiolaiva-turva.jpg", (3090.5, 1467.0), 1), ("point 84", "commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (2790.0, 2088.0), -1)):
    C, D = ray(cams[key], uv); s = (side * 6.5 - C[1]) / D[1]; est[lab] = C + s * D
    print(f"{lab}: ray crosses y = {side * 6.5:+.1f} at BA ({est[lab][0]:.3f}, {est[lab][1]:.3f}, {est[lab][2]:.3f}); a 0.3 m error in y moves it {0.3 * np.hypot(D[0], D[2]) / abs(D[1]) * 100:.0f} cm in x/z")
A, B = est["point 83"], est["point 84"]
print(f"mirror 83/84: dx {(A[0] - B[0]) * 100:+.0f} cm, dz {(A[2] - B[2]) * 100:+.0f} cm")
ck = torch.load("work-rs-data2/shipsdf/run26/model.pt", map_location="cpu", weights_only=False)
b = ck["model"]["bend"].numpy().astype(float)
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")); s_, R_, t_ = tf["s"], np.array(tf["R"]), np.array(tf["t"])
note = {"point 81": "my mark in ep_vartiolaiva-turva.jpg cast onto the run26 surface; about 10 cm uncertain",
        "point 85": "my mark in ep_vartiolaiva-turva.jpg cast onto the run26 surface; about 10 cm uncertain",
        "point 82": "my mark in commons_Turva_Lippujuhlan_..._11.jpg cast onto the run26 surface; that camera is weaker, about 20 cm uncertain (16 cm in x, 20 cm in z from mirror 81)",
        "point 86": "my mark in commons_Turva_Lippujuhlan_..._11.jpg cast onto the run26 surface; that camera is weaker, about 20 cm uncertain (31 cm in x, 17 cm in z from mirror 85)",
        "point 83": "the run26 model has no roof edge there; placed where the ray from ep_vartiolaiva-turva.jpg crosses |y| = 6.5 m (BA); 30 cm or more uncertain",
        "point 84": "the run26 model has no roof edge there; placed where the ray from commons_Turva_Lippujuhlan_..._11.jpg crosses |y| = 6.5 m (BA); 30 cm or more uncertain"}
data = []
for lab in ("point 81", "point 82", "point 83", "point 84", "point 85", "point 86"):
    p = est[lab].copy(); xn = (p[0] - T.CENTER_F[0]) / T.SCALE
    p[1] -= (b[0] + b[1] * xn + b[2] * xn * xn) * T.SCALE
    q = (s_ * R_ @ p + t_) * 1000.0; n = lab.split()[1]
    data.append((n + " (est)", float(q[0]), float(q[1]), float(q[2]), f"{lab}  ROUGH ESTIMATE, not measured (no clicks yet): {note[lab]}"))
    print(f"  {lab}: Rhino ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}) mm")
assert all(ord(c) < 128 for d in data for c in d[4])
script = '''import rhinoscriptsyntax as rs, scriptcontext as sc
import System.Drawing as SD
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = %s
if not rs.IsLayer("Turva_CP_2026-12-19b"): raise Exception("parent layer missing")
if rs.IsLayer(LAY):
    old = rs.ObjectsByLayer(LAY, False) or []
    if old: rs.DeleteObjects(old)          # only this script's own earlier objects on its own layer
else:
    rs.AddLayer(LAY, SD.Color.FromArgb(230, 200, 0))
for label, x, y, z, name in DATA:
    p = rs.AddPoint((x, y, z)); rs.ObjectLayer(p, LAY); rs.ObjectName(p, name)
    d = rs.AddTextDot(label, (x, y, z)); rs.ObjectLayer(d, LAY); rs.ObjectName(d, name)
rs.LayerVisible(LAY, True)
sc.doc.Views.Redraw()
print("added %%d rough points on %%s (visible: %%s)" %% (len(DATA), LAY, rs.LayerVisible(LAY)))
''' % repr(data)
open(sys.argv[1], "w", encoding="utf-8").write(script)
