import scriptcontext as sc
out = []
for l in sc.doc.Layers:
    if l.IsDeleted:
        continue
    fp = l.FullPath
    if fp.startswith("ShipSDF"):
        n = len(sc.doc.Objects.FindByLayer(l) or [])
        out.append("%s | visible=%s | objects=%d" % (fp, l.IsVisible, n))
print("\n".join(out))
