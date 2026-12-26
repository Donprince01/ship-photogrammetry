# Export the visible user geometry of the open Rhino document as meshes (mm), one OBJ group per object.
# Read-only: nothing in the document is changed.
import Rhino
import scriptcontext as sc
import System
doc = sc.doc
OUT = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\usermodel\usermodel_mm.obj"
OUTC = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\usermodel\usermodel_curves_mm.txt"
mp = Rhino.Geometry.MeshingParameters.QualityRenderMesh
mp.Tolerance = 3.0
mp.MaximumEdgeLength = 400.0
mp.MinimumEdgeLength = 0.5
mp.GridAspectRatio = 4.0
mp.RefineGrid = True
mp.SimplePlanes = False
mp.JaggedSeams = False

def layer_ok(L):
    while L is not None:
        if not L.IsVisible:
            return False
        if L.ParentLayerId == System.Guid.Empty:
            return True
        L = doc.Layers.FindId(L.ParentLayerId)
    return True

def meshes_of(g, xf, depth=0):
    out = []
    if isinstance(g, Rhino.Geometry.InstanceReferenceGeometry):
        idef = doc.InstanceDefinitions.FindId(g.ParentIdefId)
        if idef is None or depth > 8:
            return out
        x2 = xf * g.Xform
        for o in idef.GetObjects():
            out += meshes_of(o.Geometry, x2, depth + 1)
        return out
    if isinstance(g, Rhino.Geometry.Extrusion):
        g = g.ToBrep(True)
    if isinstance(g, Rhino.Geometry.Brep):
        ms = Rhino.Geometry.Mesh.CreateFromBrep(g, mp)
        if ms:
            m = Rhino.Geometry.Mesh()
            for x in ms:
                m.Append(x)
            m.Transform(xf)
            out.append(m)
    elif isinstance(g, Rhino.Geometry.Mesh):
        m = g.DuplicateMesh()
        m.Transform(xf)
        out.append(m)
    elif isinstance(g, Rhino.Geometry.SubD):
        m = Rhino.Geometry.Mesh.CreateFromSubD(g, 2)
        if m:
            m.Transform(xf)
            out.append(m)
    return out

f = open(OUT, "w")
fc = open(OUTC, "w")
nv = 0
nobj = 0
ntri = 0
ncur = 0
for o in doc.Objects:
    if o.IsDeleted or o.IsHidden:
        continue
    L = doc.Layers[o.Attributes.LayerIndex]
    if not layer_ok(L):
        continue
    g = o.Geometry
    if isinstance(g, Rhino.Geometry.Curve):
        pl = g.ToPolyline(0, 0, 0.02, 0, 0, 2.0, 1.0, 0, True)
        pts = None
        if pl is not None:
            ok, poly = pl.TryGetPolyline()
            if ok:
                pts = list(poly)
        if pts is None:
            ts = g.DivideByCount(200, True)
            pts = [g.PointAt(t) for t in ts] if ts else []
        fc.write("%s;%s;%s;%d;%s\n" % (L.FullPath, o.Attributes.Name or "", o.Id, 1 if g.IsClosed else 0,
                 " ".join("%.1f,%.1f,%.1f" % (p.X, p.Y, p.Z) for p in pts)))
        ncur += 1
        continue
    ms = meshes_of(g, Rhino.Geometry.Transform.Identity)
    if not ms:
        continue
    m = Rhino.Geometry.Mesh()
    for x in ms:
        m.Append(x)
    m.Faces.ConvertQuadsToTriangles()
    m.Compact()
    name = o.Attributes.Name or ""
    if isinstance(g, Rhino.Geometry.InstanceReferenceGeometry):
        idef = doc.InstanceDefinitions.FindId(g.ParentIdefId)
        name = "block:" + (idef.Name if idef else "?")
    f.write("g %s|%s|%s\n" % (L.FullPath.replace(" ", "_"), name.replace(" ", "_"), o.Id))
    for v in m.Vertices:
        f.write("v %.2f %.2f %.2f\n" % (v.X, v.Y, v.Z))
    for fa in m.Faces:
        f.write("f %d %d %d\n" % (fa.A + 1 + nv, fa.B + 1 + nv, fa.C + 1 + nv))
    nv += m.Vertices.Count
    ntri += m.Faces.Count
    nobj += 1
f.close()
fc.close()
print("objects %d vertices %d triangles %d curves %d" % (nobj, nv, ntri, ncur))
print("doc modified:", doc.Modified)
