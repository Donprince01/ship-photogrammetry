import scriptcontext as sc, Rhino, System
v = sc.doc.Views.ActiveView
vp = v.ActiveViewport
print("view", vp.Name, "persp", vp.IsPerspectiveProjection, "mode", vp.DisplayMode.EnglishName)
print("cam", vp.CameraLocation, "target", vp.CameraTarget, "up", vp.CameraUp, "lens", vp.Camera35mmLensLength, "size", vp.Size)
bmp = v.CaptureToBitmap(System.Drawing.Size(vp.Size.Width * 2, vp.Size.Height * 2))
bmp.Save(r"C:\Projects\Turva-Photogrammetry\scratch\user_view.png")
print("saved")
