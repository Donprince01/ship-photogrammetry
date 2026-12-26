import Rhino, System, scriptcontext as sc
import System.Drawing as SD
OUT = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\control-mesh-ba10\rhino\cap"
SHOW = ["ControlMesh_BA10::realityscan_high", "ControlMesh_BA10::realityscan_high_flattened", "ControlMesh_BA10::realityscan_high_flat3", "ControlMesh_BA10::realityscan_high_flat4"]
view = sc.doc.Views.ActiveView; vp = view.ActiveViewport
saved_cam = (vp.CameraLocation, vp.CameraTarget, vp.Camera35mmLensLength, vp.IsPerspectiveProjection, vp.DisplayMode.Id, vp.CameraUp)
saved_vis = [(l.Index, l.IsVisible) for l in sc.doc.Layers]
try:
    targets = [l for l in SHOW if sc.doc.Layers.FindByFullPath(l, -1) >= 0]
    bb = Rhino.Geometry.BoundingBox.Empty
    for o in sc.doc.Objects:
        if sc.doc.Layers[o.Attributes.LayerIndex].FullPath == SHOW[0]: bb.Union(o.Geometry.GetBoundingBox(True))
    c = bb.Center
    vp.DisplayMode = Rhino.Display.DisplayModeDescription.FindByName("Shaded")
    shots = {"stbd": (Rhino.Geometry.Point3d(c.X, c.Y - 260000, c.Z + 20000), c),
             "port": (Rhino.Geometry.Point3d(c.X, c.Y + 260000, c.Z + 20000), c),
             "stbdclose": (Rhino.Geometry.Point3d(c.X + 5000, c.Y - 90000, c.Z + 5000), Rhino.Geometry.Point3d(c.X + 5000, c.Y, c.Z - 3000))}
    for t in targets:
        for l in sc.doc.Layers:
            if l.ParentLayerId == System.Guid.Empty or True:
                pass
        for l in sc.doc.Layers:
            if l.IsDeleted or not l.FullPath: continue
            on = l.FullPath == t or t.startswith(l.FullPath + "::")
            if l.IsVisible != on: l.IsVisible = on; l.CommitChanges()
        for name, (loc, tgt) in shots.items():
            if not vp.IsPerspectiveProjection: vp.ChangeToPerspectiveProjection(True, 50)
            vp.Camera35mmLensLength = 100 if name != "stbdclose" else 50
            vp.SetCameraLocations(tgt, loc); vp.CameraUp = Rhino.Geometry.Vector3d.ZAxis
            view.Redraw()
            bmp = view.CaptureToBitmap(SD.Size(1800, 900))
            bmp.Save(OUT + "_" + t.split("::")[-1] + "_" + name + ".png"); bmp.Dispose()
    print("captured", targets)
finally:
    for i, v in saved_vis:
        l = sc.doc.Layers[i]
        if not l.IsDeleted and l.IsVisible != v: l.IsVisible = v; l.CommitChanges()
    loc, tgt, lens, persp, dm, up = saved_cam
    if not persp: vp.ChangeToParallelProjection(True)
    vp.SetCameraLocations(tgt, loc); vp.Camera35mmLensLength = lens; vp.CameraUp = up
    vp.DisplayMode = Rhino.Display.DisplayModeDescription.GetDisplayMode(dm)
    view.Redraw(); print("view and layers restored")
