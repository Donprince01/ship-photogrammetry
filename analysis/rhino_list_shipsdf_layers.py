import scriptcontext as sc
out = []
for L in sc.doc.Layers:
    if L.IsDeleted: continue
    fp = L.FullPath
    if fp.startswith("ShipSDF::run2") or fp.startswith("ShipSDF::run3"):
        n = len(sc.doc.Objects.FindByLayer(L) or [])
        out.append("%s  visible=%s  objects=%d" % (fp, L.IsVisible, n))
print("\n".join(sorted(out)))
