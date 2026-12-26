"""Read blocker shapes drawn in Rhino (layers whose name contains 'blocker') into a zones JSON.

    python tools_blocker_rhino.py <zones.json>

Each object (extruded outline or box, NURBS is fine; hidden or locked too) becomes a zone: its outline
in XY (metres) and its Z range. A closed outline curve on its own becomes a zone from its height up
OUTLINE_HEIGHT_MM; outline curves that belong to a solid are skipped. Rules already in <zones.json> for a zone of the same name are kept; new zones get the
default rule (block photos that see the zone from below or under 8 degrees).
"""
import ast, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from tools_rhino_send import send

OUTLINE_HEIGHT_MM = 3000   # zone height for a blocker drawn as a flat closed outline only

CODE = r'''
import Rhino, scriptcontext as sc
st = Rhino.DocObjects.ObjectEnumeratorSettings(); st.HiddenObjects = True; st.LockedObjects = True
solids, curves = [], []
for o in sc.doc.Objects.GetObjectList(st):
    lay = sc.doc.Layers[o.Attributes.LayerIndex].FullPath
    if "blocker" not in lay.lower(): continue
    g = o.Geometry; name = o.Attributes.Name or lay.split("::")[-1]
    if isinstance(g, Rhino.Geometry.Curve):
        if g.IsClosed:
            ok, pl = g.TryGetPolyline()
            pts = [(p.X, p.Y) for p in pl] if ok else [(p.X, p.Y) for p in [g.PointAt(t) for t in g.DivideByCount(64, True)]]
            bb = g.GetBoundingBox(True); curves.append((name, pts, bb.Min.Z, bb.Max.Z, bb))
        continue
    b = g.ToBrep() if isinstance(g, Rhino.Geometry.Extrusion) else g
    if not isinstance(b, Rhino.Geometry.Brep): continue
    bb = b.GetBoundingBox(True); bot = None
    for f in b.Faces:
        fb = f.GetBoundingBox(True)
        if abs(fb.Max.Z - bb.Min.Z) < 1 and abs(fb.Min.Z - bb.Min.Z) < 1: bot = f
    pts = []
    if bot is not None:
        loop = bot.OuterLoop.To3dCurve(); ok, pl = loop.TryGetPolyline()
        pts = [(p.X, p.Y) for p in pl] if ok else [(p.X, p.Y) for p in [loop.PointAt(t) for t in loop.DivideByCount(64, True)]]
    if not pts:
        pts = [(bb.Min.X, bb.Min.Y), (bb.Max.X, bb.Min.Y), (bb.Max.X, bb.Max.Y), (bb.Min.X, bb.Max.Y)]
    solids.append((name, pts, bb.Min.Z, bb.Max.Z, bb))
out = [(n, p, z0, z1, "solid") for n, p, z0, z1, bb in solids]
for n, p, z0, z1, bb in curves:      # outline curves of a solid are skipped; lone outlines get a height later
    if any(abs(bb.Min.X - b2.Min.X) < 50 and abs(bb.Min.Y - b2.Min.Y) < 50 and abs(bb.Max.X - b2.Max.X) < 50
           and abs(bb.Max.Y - b2.Max.Y) < 50 and abs(z0 - b2.Min.Z) < 50 for _, _, _, _, b2 in solids): continue
    out.append((n, p, z0, z1, "outline"))
print(repr(out))
'''


def main(zfile):
    zfile = Path(zfile)
    old = {z["name"]: z for z in json.loads(zfile.read_text(encoding="utf-8"))["zones"]} if zfile.exists() else {}
    reply = send(CODE).strip().splitlines()[-1]
    shapes = ast.literal_eval(reply.replace("u'", "'"))
    zones = []
    seen = {}
    for name, pts, z0, z1, kind in shapes:
        if kind == "outline":
            z1 = z0 + OUTLINE_HEIGHT_MM           # a flat outline: zone from its height up
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1 or sum(s[0] == name for s in shapes) > 1:
            name = f"{name} {seen[name]}"
        z = {k: v for k, v in old.get(name, {}).items() if k not in ("polygon", "z", "box")}
        z.setdefault("block_elevation_deg", [-90, 8])
        z.update(name=name, polygon=[[round(x / 1000, 3), round(y / 1000, 3)] for x, y in pts],
                 z=[round(z0 / 1000, 3), round(z1 / 1000, 3)])
        zones.append(z)
        print(f"{name}: {kind}, {len(pts)} corners, X {min(p[0] for p in pts) / 1000:.1f}-{max(p[0] for p in pts) / 1000:.1f}, "
              f"Z {z0 / 1000:.2f} to {z1 / 1000:.2f} m")
    zfile.parent.mkdir(parents=True, exist_ok=True)
    zfile.write_text(json.dumps({"zones": zones}, indent=1), encoding="utf-8")
    print("->", zfile)


if __name__ == "__main__":
    main(*sys.argv[1:])
