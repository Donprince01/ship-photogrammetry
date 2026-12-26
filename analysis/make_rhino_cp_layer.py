"""Current control points (BA12 solution, as used for run26: symmetry fix on unpaired outer points, run26 mirror-plane
bend taken out) -> Rhino mm, as a Rhino script that puts them on a new layer. usage: make_rhino_cp_layer.py out.py"""
import sys, csv, json, numpy as np, torch
import tools_shipsdf as T
rows = list(csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8")))
OVR = "work-rs-data2/shipsdf/cp_overrides_20261219.csv"     # point 57 split (57 = band corner, 87 = white wall end)
byp = {r["point"]: r for r in rows}
for o in csv.DictReader(open(OVR, encoding="utf-8")):
    r = byp.get(o["point"])
    if r is None:
        r = {"point": o["point"]}; rows.append(r); byp[o["point"]] = r
    r.update(x=o["x"], y=o["y"], z=o["z"], clicks=o["clicks"])
excl = {"33", "34", "67"}
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in rows}
fix = np.load("work-rs-data2/shipsdf/symfix_delta.npz")
used = {k: v for k, v in P.items() if k.split()[-1] not in excl}
allp = np.array(list(used.values()))
moved = {}
for k, v in used.items():
    paired = np.any((np.abs(allp[:, 0] - v[0]) < 0.3) & (np.abs(allp[:, 2] - v[2]) < 0.3) & (np.abs(allp[:, 1] + v[1]) < 0.1) & (np.abs(v[1]) > 0.2))
    if not paired:
        nv = T.sym_fix_y(v[None], fix)[0]
        if abs(nv[1] - v[1]) > 0.005:
            moved[k] = nv[1] - v[1]; P[k] = nv
print("symmetry fix:", {k: round(d * 100, 1) for k, d in moved.items()})
ck = torch.load("work-rs-data2/shipsdf/run26/model.pt", map_location="cpu", weights_only=False)
b = ck["model"]["bend"].numpy().astype(float)
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = tf["s"], np.array(tf["R"]), np.array(tf["t"])
data = []
for r in sorted(rows, key=lambda r: int(r["point"].split()[1])):
    k = r["point"]; n = k.split()[1]; p = P[k].copy()
    xn = (p[0] - T.CENTER_F[0]) / T.SCALE
    p[1] -= (b[0] + b[1] * xn + b[2] * xn * xn) * T.SCALE          # straight, like sdf_final_straight.obj
    q = (s * R @ p + t) * 1000.0
    kind = "left_out" if n in excl else "used"
    note = f"{r['clicks']} clicks"
    if n in ("34", "67"): note += ", position is the Rhino placeholder (not from the photos)"
    elif n in excl: note += ", left out of run26 (unreliable)"
    if k in moved: note += f", symmetry fix {moved[k] * 100:+.0f} cm in y"
    if n == "87": note += ", new: split from 57 (white wall end, 3.6 m aft of 57)"
    if n == "57": note += ", cleaned 2026-12-19 (band corner only)"
    data.append((n, kind, float(q[0]), float(q[1]), float(q[2]), f"point {n}  {note}"))
print(len(data), "points;", sum(d[1] == "used" for d in data), "used,", sum(d[1] == "left_out" for d in data), "left out")
script = '''import rhinoscriptsyntax as rs, scriptcontext as sc
import System.Drawing as SD
PARENT = "Turva_CP_2026-12-19"
LAYS = {"used": (PARENT + "::used", SD.Color.FromArgb(255, 0, 255)), "left_out": (PARENT + "::left_out", SD.Color.FromArgb(255, 140, 0))}
DATA = %s
if not rs.IsLayer(PARENT): rs.AddLayer(PARENT, SD.Color.FromArgb(255, 0, 255))
for lay, col in LAYS.values():
    if rs.IsLayer(lay):
        old = rs.ObjectsByLayer(lay, False) or []
        if old: rs.DeleteObjects(old)          # only this script's own earlier objects
    else:
        rs.AddLayer(lay, col)
n = 0
for label, kind, x, y, z, name in DATA:
    lay = LAYS[kind][0]
    p = rs.AddPoint((x, y, z)); rs.ObjectLayer(p, lay); rs.ObjectName(p, name)
    d = rs.AddTextDot(label, (x, y, z)); rs.ObjectLayer(d, lay); rs.ObjectName(d, name)
    n += 1
rs.LayerVisible(PARENT, True)
for lay, col in LAYS.values(): rs.LayerVisible(lay, True)
if rs.IsLayer("Turva_GCP"): rs.LayerVisible("Turva_GCP", False)
sc.doc.Views.Redraw()
print("added %%d points on %%s; Turva_GCP visible: %%s" %% (n, PARENT, rs.LayerVisible("Turva_GCP")))
''' % repr(data)
open(sys.argv[1], "w", encoding="utf-8").write(script)
print("wrote", sys.argv[1])
