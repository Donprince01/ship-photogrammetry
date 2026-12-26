import Rhino, System, scriptcontext as sc
import System.Drawing as SD
OUT = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\shipsdf\rhino\run9h"
SETS = [("hull", ["ShipSDF::run9_sections::Hull stations", "ShipSDF::run9_sections::Hull waterlines", "ShipSDF::run9_sections::Hull outline"]), ("hullmesh", ["ShipSDF::run9_sections::Hull stations", "ShipSDF::run9_sections::Hull waterlines", "ShipSDF::run9_sections::Hull outline", "ShipSDF::run9_filled_own_reconstruction"])]
view = sc.doc.Views.ActiveView; vp = view.ActiveViewport
saved_cam = (vp.CameraLocation, vp.CameraTarget, vp.Camera35mmLensLength, vp.IsPerspectiveProjection, vp.DisplayMode.Id, vp.CameraUp)
saved_vis = [(l.Index, l.IsVisible) for l in sc.doc.Layers]
P = Rhino.Geometry.Point3d
shots = {"sternq": (P(-22000, -28000, 30000), P(12000, 0, 9000), 50), "heli": (P(110000, -30000, 40000), P(80000, 0, 16000), 50),
         "side": (P(50000, -150000, 14000), P(50000, 0, 14000), 70)}
done = []
try:
    vp.DisplayMode = Rhino.Display.DisplayModeDescription.FindByName("Shaded")
    for key, show in SETS:
        for l in sc.doc.Layers:
            if l.IsDeleted or not l.FullPath: continue
            on = any(l.FullPath == t or t.startswith(l.FullPath + "::") or l.FullPath.startswith(t + "::") for t in show)
            if l.IsVisible != on: l.IsVisible = on; l.CommitChanges()
        for name, (loc, tgt, lens) in shots.items():
            if not vp.IsPerspectiveProjection: vp.ChangeToPerspectiveProjection(True, 50)
            vp.Camera35mmLensLength = lens
            vp.SetCameraLocations(tgt, loc); vp.CameraUp = Rhino.Geometry.Vector3d.ZAxis
            view.Redraw()
            bmp = view.CaptureToBitmap(SD.Size(1600, 900))
            f = OUT + "_" + key + "_" + name + ".png"; bmp.Save(f); bmp.Dispose(); done.append(f)
    print("captured", len(done))
finally:
    for i, v in saved_vis:
        l = sc.doc.Layers[i]
        if not l.IsDeleted and l.IsVisible != v: l.IsVisible = v; l.CommitChanges()
    loc, tgt, lens, persp, dm, up = saved_cam
    if not persp: vp.ChangeToParallelProjection(True)
    vp.SetCameraLocations(tgt, loc); vp.Camera35mmLensLength = lens; vp.CameraUp = up
    vp.DisplayMode = Rhino.Display.DisplayModeDescription.GetDisplayMode(dm)
    view.Redraw(); print("view and layers restored")
