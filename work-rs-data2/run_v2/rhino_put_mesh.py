import rhinoscriptsyntax as rs
import Rhino
import scriptcontext as sc
import System.Drawing as SD

F = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\run_v2\ms_v2_mesh.obj"
lay = "MS_v2::mesh"
if not rs.IsLayer("MS_v2"):
    rs.AddLayer("MS_v2")
if not rs.IsLayer(lay):
    rs.AddLayer(lay, SD.Color.FromArgb(200, 200, 200))
m = Rhino.Geometry.Mesh()
for line in open(F):
    if line.startswith("v "):
        q = line.split()
        m.Vertices.Add(float(q[1]) * 1000, float(q[2]) * 1000, float(q[3]) * 1000)
        if len(q) >= 7:
            m.VertexColors.Add(SD.Color.FromArgb(int(float(q[4]) * 255), int(float(q[5]) * 255), int(float(q[6]) * 255)))
    elif line.startswith("f "):
        i = [int(t.split("/")[0]) - 1 for t in line.split()[1:4]]
        m.Faces.AddFace(i[0], i[1], i[2])
m.Normals.ComputeNormals()
m.Compact()
a = Rhino.DocObjects.ObjectAttributes()
a.LayerIndex = sc.doc.Layers.FindByFullPath(lay, -1)
a.Name = "MS_v2 mesh"
sc.doc.Objects.AddMesh(m, a)
sc.doc.Views.Redraw()
print("mesh added:", m.Vertices.Count, "vertices,", m.Faces.Count, "faces")
