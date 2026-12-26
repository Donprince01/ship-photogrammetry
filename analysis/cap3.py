import Rhino, scriptcontext as sc, System
v = sc.doc.Views.ActiveView; vp = v.ActiveViewport
info = Rhino.DocObjects.ViewportInfo(vp)
mode = vp.DisplayMode
obj = [o for o in sc.doc.Objects if o.Attributes.Name == "Control mesh BA (OpenMVS, textured)"][0]
bb = obj.Geometry.GetBoundingBox(True)
vp.SetCameraLocations(bb.Center, bb.Center + Rhino.Geometry.Vector3d(20000, -90000, 25000))
vp.ZoomBoundingBox(bb)
vp.DisplayMode = Rhino.Display.DisplayModeDescription.FindByName("Rendered")
v.Redraw()
bmp = v.CaptureToBitmap(System.Drawing.Size(1600, 900))
bmp.Save(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\control-mesh-ba\rhino\view_openmvs_stbd.png")
vp.DisplayMode = mode; vp.SetViewProjection(info, True); v.Redraw()
print(bb.Min, bb.Max)
