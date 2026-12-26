import Rhino, scriptcontext as sc
d = sc.doc
print("doc: %s | path: %s | modified: %s" % (d.Name, d.Path, d.Modified))
tops = [L for L in d.Layers if not L.IsDeleted and L.ParentLayerId == System.Guid.Empty] if False else []
import System
n_vis_obj = 0
for o in d.Objects:
    n_vis_obj += 1
print("objects drawn-able (visible layers, not hidden): %d" % n_vis_obj)
for L in d.Layers:
    if L.IsDeleted or L.ParentLayerId != System.Guid.Empty:
        continue
    print("top layer: %s | visible=%s | persistent=%s" % (L.FullPath, L.IsVisible, L.GetPersistentVisibility() if hasattr(L, "GetPersistentVisibility") else "?"))
v = d.Views.ActiveView
print("active view: %s | display mode: %s" % (v.ActiveViewport.Name, v.ActiveViewport.DisplayMode.EnglishName))
