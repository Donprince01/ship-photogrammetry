import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
D = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\control-mesh-ba10\rhino"
TEX = D + r"\ctrlmesh_ba10_rshigh_tex.png"
PARENT, LAY = "ControlMesh_BA10", "ControlMesh_BA10::realityscan_high"
for o in [o for o in sc.doc.Objects if o.Attributes.Name == "Control mesh BA10 (RealityScan High, textured)"]: sc.doc.Objects.Delete(o, True)
if not rs.IsLayer(PARENT): rs.AddLayer(PARENT)
if not rs.IsLayer(LAY): rs.AddLayer(LAY, SD.Color.FromArgb(200, 200, 200))
b = System.IO.File.ReadAllBytes(D + r"\mesh_ba10_high.bin")
nv = System.BitConverter.ToInt32(b, 0); nf = System.BitConverter.ToInt32(b, 4)
xyz = System.Array.CreateInstance(System.Single, 3 * nv); System.Buffer.BlockCopy(b, 8, xyz, 0, 12 * nv)
uv = System.Array.CreateInstance(System.Single, 2 * nv); System.Buffer.BlockCopy(b, 8 + 12 * nv, uv, 0, 8 * nv)
fi = System.Array.CreateInstance(System.Int32, 3 * nf); System.Buffer.BlockCopy(b, 8 + 20 * nv, fi, 0, 12 * nf)
m = Rhino.Geometry.Mesh()
m.Vertices.Capacity = nv; m.Faces.Capacity = nf; m.TextureCoordinates.Capacity = nv
for i in range(nv):
    m.Vertices.Add(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])
    m.TextureCoordinates.Add(uv[2 * i], uv[2 * i + 1])
for i in range(nf):
    m.Faces.AddFace(fi[3 * i], fi[3 * i + 1], fi[3 * i + 2])
m.Normals.ComputeNormals(); m.Compact()
mi = sc.doc.Materials.Add()
mat = sc.doc.Materials[mi]; mat.Name = "ctrlmesh_ba10_rshigh"; mat.SetBitmapTexture(TEX); mat.CommitChanges()
a = Rhino.DocObjects.ObjectAttributes()
a.LayerIndex = sc.doc.Layers.FindByFullPath(LAY, -1)
a.MaterialIndex = mi; a.MaterialSource = Rhino.DocObjects.ObjectMaterialSource.MaterialFromObject
a.Name = "Control mesh BA10 (RealityScan High, textured)"
ok, log = m.IsValidWithLog()
print("valid", ok, log[:300] if not ok else "")
if not ok:
    m.Faces.CullDegenerateFaces(); m.Vertices.CullUnused(); m.Compact(); print("after cull", m.IsValid, m.Faces.Count)
g = sc.doc.Objects.AddMesh(m, a); print("guid", g); sc.doc.Views.Redraw()
print("added", m.Vertices.Count, "vertices", m.Faces.Count, "faces")
import json
PL = "ControlMesh_BA10::control points"
if not rs.IsLayer(PL): rs.AddLayer(PL, SD.Color.FromArgb(255, 0, 200))
for o in rs.ObjectsByLayer(PL) or []: rs.DeleteObject(o)
pts = json.load(open(D + r"\points_ba10_rhino_mm.json"))
pa = Rhino.DocObjects.ObjectAttributes(); pa.LayerIndex = sc.doc.Layers.FindByFullPath(PL, -1)
for l, p in pts.items():
    pa.Name = l; sc.doc.Objects.AddPoint(Rhino.Geometry.Point3d(p[0], p[1], p[2]), pa)
    sc.doc.Objects.AddTextDot(Rhino.Geometry.TextDot(l.split()[-1], Rhino.Geometry.Point3d(p[0], p[1], p[2])), pa)
sc.doc.Views.Redraw(); print("points", len(pts))
