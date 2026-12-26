import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
# textured ShipSDF mesh (tools_shipsdf_texture.py): BIN = int32 nv, nf; float32 xyz (mm), uv, normal; int32 faces.
# Filled in per mesh: BIN, TEX, PARENT, LAY, NAME, MAT. The layer is new and hidden; nothing else changes. Never saves.
BIN = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\objects\dreggen\rs1f\rhino\rs1f_20261221_171129.bin"
TEX = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\objects\dreggen\rs1f\rhino\rs1f_colour_20261221_171129.jpg"
PARENT, LAY = "ShipSDF", "ShipSDF::dreggen_rs1f_realityscan_fine"
NAME, MAT = "DREGGEN from RealityScan (rs1, faces under 12 cm only)", "rs1f_colour_20261221_171129"
if not rs.IsLayer(PARENT): rs.AddLayer(PARENT)
new_layer = not rs.IsLayer(LAY)
if not new_layer:   # replace an earlier copy (FindByLayer also finds objects on hidden layers)
    for o in [o for o in (sc.doc.Objects.FindByLayer(sc.doc.Layers[sc.doc.Layers.FindByFullPath(LAY, -1)]) or []) if o.Attributes.Name == NAME]:
        sc.doc.Objects.Delete(o, True)
if new_layer: rs.AddLayer(LAY, SD.Color.FromArgb(200, 200, 200))
b = System.IO.File.ReadAllBytes(BIN)
nv = System.BitConverter.ToInt32(b, 0); nf = System.BitConverter.ToInt32(b, 4)
p = 8
xyz = System.Array.CreateInstance(System.Single, 3 * nv); System.Buffer.BlockCopy(b, p, xyz, 0, 12 * nv); p += 12 * nv
uv = System.Array.CreateInstance(System.Single, 2 * nv); System.Buffer.BlockCopy(b, p, uv, 0, 8 * nv); p += 8 * nv
nr = System.Array.CreateInstance(System.Single, 3 * nv); System.Buffer.BlockCopy(b, p, nr, 0, 12 * nv); p += 12 * nv
fi = System.Array.CreateInstance(System.Int32, 3 * nf); System.Buffer.BlockCopy(b, p, fi, 0, 12 * nf)
b = None
m = Rhino.Geometry.Mesh()
m.Vertices.Capacity = nv; m.Faces.Capacity = nf; m.TextureCoordinates.Capacity = nv; m.Normals.Capacity = nv
for i in range(nv):
    m.Vertices.Add(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])
    m.TextureCoordinates.Add(uv[2 * i], uv[2 * i + 1])
    m.Normals.Add(nr[3 * i], nr[3 * i + 1], nr[3 * i + 2])
for i in range(nf):
    m.Faces.AddFace(fi[3 * i], fi[3 * i + 1], fi[3 * i + 2])
ok, log = m.IsValidWithLog()
if not ok:
    print("not valid: " + log[:300])
    m.Faces.CullDegenerateFaces(); m.Vertices.CullUnused(); m.Compact()
    print("after cull", m.IsValid, m.Faces.Count)
mi = sc.doc.Materials.Find(MAT, True)
if mi < 0:
    mi = sc.doc.Materials.Add()
mat = sc.doc.Materials[mi]; mat.Name = MAT; mat.SetBitmapTexture(TEX); mat.CommitChanges()
a = Rhino.DocObjects.ObjectAttributes()
a.LayerIndex = sc.doc.Layers.FindByFullPath(LAY, -1)
a.MaterialIndex = mi; a.MaterialSource = Rhino.DocObjects.ObjectMaterialSource.MaterialFromObject
a.Name = NAME
g = sc.doc.Objects.AddMesh(m, a)
if new_layer: rs.LayerVisible(LAY, False)
sc.doc.Views.Redraw()
print("added", m.Vertices.Count, "vertices", m.Faces.Count, "faces", g, "layer", LAY, "visible", rs.LayerVisible(LAY))

rs.LayerVisible(LAY, True)
sc.doc.Views.Redraw()
print('shown', LAY)
