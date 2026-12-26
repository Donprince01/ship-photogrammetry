"""Control points as used for run28 (BA12 solution + cp_overrides_20261219b: 57/87 re-solved, new 88/89 stairs; symmetry
fix on unpaired outer points; run26 mirror-plane bend taken out, like sdf_final_straight.obj) -> Rhino mm, as a Rhino
script that puts them on a NEW layer Turva_CP_2026-12-19b and hides the older Turva_CP_2026-12-19 (nothing is deleted).
usage: make_rhino_cp_layer_b.py out.py"""
import sys, csv, json, numpy as np, torch
import tools_shipsdf as T
rows = list(csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8")))
OVR = "work-rs-data2/shipsdf/cp_overrides_20261219b.csv"
byp = {r["point"]: r for r in rows}
ovr = {}
for o in csv.DictReader(open(OVR, encoding="utf-8")):
    r = byp.get(o["point"])
    if r is None:
        r = {"point": o["point"]}; rows.append(r); byp[o["point"]] = r
    r.update(x=o["x"], y=o["y"], z=o["z"], clicks=o["used"])
    ovr[o["point"]] = o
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
what = {"57": "blue-band aft-bottom corner", "87": "aft end of the top edge of the white port wall (split from 57)",
        "88": "new: stairs, left side", "89": "new: stairs, right side"}
data = []
for r in sorted(rows, key=lambda r: int(r["point"].split()[1])):
    k = r["point"]; n = k.split()[1]; p = P[k].copy()
    xn = (p[0] - T.CENTER_F[0]) / T.SCALE
    p[1] -= (b[0] + b[1] * xn + b[2] * xn * xn) * T.SCALE          # straight, like sdf_final_straight.obj
    q = (s * R @ p + t) * 1000.0
    kind = "left_out" if n in excl else ("new_88_89" if n in ("88", "89") else "used")
    if k in ovr:
        o = ovr[k]; note = "%s of %s user clicks (%s px), re-solved 2026-12-19 23:10, %s" % (o["used"], o["clicks"], o["median_px"], what[n])
    else:
        note = f"{r['clicks']} clicks"
    if n in ("34", "67"): note += ", position is the Rhino placeholder (not from the photos)"
    elif n in excl: note += ", left out of the runs (unreliable)"
    if k in moved: note += f", symmetry fix {moved[k] * 100:+.0f} cm in y"
    data.append((n, kind, float(q[0]), float(q[1]), float(q[2]), f"point {n}  {note}"))
print(len(data), "points:", {kd: sum(d[1] == kd for d in data) for kd in ("used", "new_88_89", "left_out")})
for d in data:
    if d[0] in ("57", "87", "88", "89"): print("  %s  %.0f %.0f %.0f mm" % (d[0], d[2], d[3], d[4]))
assert all(ord(c) < 128 for d in data for c in d[5])
script = '''import rhinoscriptsyntax as rs, scriptcontext as sc
import System.Drawing as SD
PARENT = "Turva_CP_2026-12-19b"
OLD = "Turva_CP_2026-12-19"
LAYS = {"used": (PARENT + "::used", SD.Color.FromArgb(255, 0, 255)), "left_out": (PARENT + "::left_out", SD.Color.FromArgb(255, 140, 0)),
        "new_88_89": (PARENT + "::new_88_89", SD.Color.FromArgb(0, 200, 255))}
DATA = %s
if not rs.IsLayer(PARENT): rs.AddLayer(PARENT, SD.Color.FromArgb(255, 0, 255))
for lay, col in LAYS.values():
    if rs.IsLayer(lay):
        old = rs.ObjectsByLayer(lay, False) or []
        if old: rs.DeleteObjects(old)          # only this script's own earlier objects on its own new layer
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
if rs.IsLayer(OLD): rs.LayerVisible(OLD, False)
sc.doc.Views.Redraw()
print("added %%d points on %%s; %%s visible: %%s; Turva_GCP visible: %%s" %% (n, PARENT, OLD, rs.LayerVisible(OLD), rs.IsLayer("Turva_GCP") and rs.LayerVisible("Turva_GCP")))
''' % repr(data)
open(sys.argv[1], "w", encoding="utf-8").write(script)
print("wrote", sys.argv[1])
