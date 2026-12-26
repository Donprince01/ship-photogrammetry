import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
# filled in per run by tools_shipsdf_rhino.py: BIN, PARENT, LAY, NAME
BIN = r"__BIN__"
PARENT, LAY = "__PARENT__", "__LAY__"
NAME = "__NAME__"
for o in [o for o in sc.doc.Objects if o.Attributes.Name == NAME]: sc.doc.Objects.Delete(o, True)
if not rs.IsLayer(PARENT): rs.AddLayer(PARENT)
if not rs.IsLayer(LAY): rs.AddLayer(LAY, SD.Color.FromArgb(200, 200, 200))
b = System.IO.File.ReadAllBytes(BIN)
nv = System.BitConverter.ToInt32(b, 0); nf = System.BitConverter.ToInt32(b, 4); hc = System.BitConverter.ToInt32(b, 8)
p = 12
xyz = System.Array.CreateInstance(System.Single, 3 * nv); System.Buffer.BlockCopy(b, p, xyz, 0, 12 * nv); p += 12 * nv
cp = p
if hc:
    p += 3 * nv + ((-3 * nv) % 4)
fi = System.Array.CreateInstance(System.Int32, 3 * nf); System.Buffer.BlockCopy(b, p, fi, 0, 12 * nf)
m = Rhino.Geometry.Mesh()
m.Vertices.Capacity = nv; m.Faces.Capacity = nf
for i in range(nv):
    m.Vertices.Add(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])
for i in range(nf):
    m.Faces.AddFace(fi[3 * i], fi[3 * i + 1], fi[3 * i + 2])
if hc:
    cols = System.Array.CreateInstance(SD.Color, nv)
    for i in range(nv):
        cols[i] = SD.Color.FromArgb(b[cp + 3 * i], b[cp + 3 * i + 1], b[cp + 3 * i + 2])
    m.VertexColors.SetColors(cols)
m.Normals.ComputeNormals()
ok, log = m.IsValidWithLog()
if not ok:
    m.Faces.CullDegenerateFaces(); m.Vertices.CullUnused(); m.Compact()
    print("after cull", m.IsValid, m.Faces.Count)
a = Rhino.DocObjects.ObjectAttributes()
a.LayerIndex = sc.doc.Layers.FindByFullPath(LAY, -1)
a.Name = NAME
g = sc.doc.Objects.AddMesh(m, a); sc.doc.Views.Redraw()
print("added", m.Vertices.Count, "vertices", m.Faces.Count, "faces", g)
