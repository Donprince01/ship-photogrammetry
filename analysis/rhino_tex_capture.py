import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
# Check how Rhino shows the textured mesh, without touching the user's layers or views: a temporary copy 500 m above
# the model on a temporary layer, captured from a temporary floating view in Rendered mode; all three are removed after.
NAME = "ShipSDF run26 with recesses, photo texture 1.5 cm (run26_recess_tex_20261220c)"
OUT = r"C:\Projects\Turva-Photogrammetry\scratch"
TMPL = "ShipSDF::tmp_texture_check"
DZ = 500000.0
src = [o for o in sc.doc.Objects.FindByLayer(sc.doc.Layers[sc.doc.Layers.FindByFullPath("ShipSDF::run26_recesses_photo_texture", -1)]) if o.Attributes.Name == NAME][0]
li = -1; gid = None; view = None
try:
    rs.AddLayer(TMPL, SD.Color.FromArgb(200, 200, 200))
    li = sc.doc.Layers.FindByFullPath(TMPL, -1)
    m2 = src.Geometry.Duplicate(); m2.Translate(0, 0, DZ)
    a = src.Attributes.Duplicate(); a.LayerIndex = li; a.Name = "tmp texture check"
    gid = sc.doc.Objects.AddMesh(m2, a)
    view = sc.doc.Views.Add("tmp texture check", Rhino.Display.DefinedViewportProjection.Front, SD.Rectangle(60, 60, 1700, 1000), True)
    vp = view.ActiveViewport
    mode = Rhino.Display.DisplayModeDescription.FindByName("Rendered")
    vp.DisplayMode = mode
    # 1: close-up of the port superstructure, parallel, looking from +y
    vp.ChangeToParallelProjection(True)
    tgt = Rhino.Geometry.Point3d(46000, 0, 14500 + DZ)
    vp.SetCameraLocations(tgt, Rhino.Geometry.Point3d(46000, 200000, 14500 + DZ))
    vp.CameraUp = Rhino.Geometry.Vector3d(0, 0, 1)
    vp.ZoomBoundingBox(Rhino.Geometry.BoundingBox(30000, 0, 5000 + DZ, 62000, 9000, 24000 + DZ))
    view.Redraw()
    bmp = view.CaptureToBitmap(SD.Size(2400, 1400), mode)
    bmp.Save(OUT + r"\rh_cap_zoom.jpg", SD.Imaging.ImageFormat.Jpeg)
    # 2: three-quarter view from port bow, above
    vp.ChangeToPerspectiveProjection(True, 50.0)
    bb = m2.GetBoundingBox(True)
    c = bb.Center
    vp.SetCameraLocations(c, Rhino.Geometry.Point3d(c.X + 70000, c.Y + 90000, c.Z + 60000))
    vp.CameraUp = Rhino.Geometry.Vector3d(0, 0, 1)
    vp.ZoomBoundingBox(bb)
    view.Redraw()
    bmp = view.CaptureToBitmap(SD.Size(2400, 1400), mode)
    bmp.Save(OUT + r"\rh_cap_34.jpg", SD.Imaging.ImageFormat.Jpeg)
    print("captured")
finally:
    if view is not None:
        view.Close()
    if gid is not None:
        sc.doc.Objects.Delete(gid, True)
    if li >= 0:
        sc.doc.Layers.Delete(li, True)
    sc.doc.Views.Redraw()
    print("cleaned up", rs.IsLayer(TMPL), len([o for o in sc.doc.Objects if o.Attributes.Name == "tmp texture check"]))
