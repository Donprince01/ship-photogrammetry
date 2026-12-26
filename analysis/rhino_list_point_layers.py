import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
st = Rhino.DocObjects.ObjectEnumeratorSettings()
st.HiddenObjects = True; st.LockedObjects = True; st.VisibleFilter = False; st.NormalObjects = True
st.IncludeLights = False; st.IncludeGrips = False; st.ReferenceObjects = True
cnt = {}
for o in sc.doc.Objects.GetObjectList(st):
    lay = sc.doc.Layers[o.Attributes.LayerIndex].FullPath
    k = (lay, str(o.ObjectType).split(".")[-1])
    cnt[k] = cnt.get(k, 0) + 1
for (lay, t), n in sorted(cnt.items()):
    low = lay.lower()
    if t in ("Point", "TextDot", "Annotation", "PointSet") or "point" in low or "cp" in low or "control" in low:
        print("%-70s %-12s %5d  visible=%s" % (lay, t, n, rs.LayerVisible(lay)))
print("layers total:", sc.doc.Layers.ActiveCount, " object groups:", len(cnt))
