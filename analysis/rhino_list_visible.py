import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
st = Rhino.DocObjects.ObjectEnumeratorSettings()
st.HiddenObjects = False; st.LockedObjects = True; st.VisibleFilter = True; st.IncludeLights = False; st.IncludeGrips = False
cnt = {}
for o in sc.doc.Objects.GetObjectList(st):
    lay = sc.doc.Layers[o.Attributes.LayerIndex].FullPath
    k = (lay, str(o.ObjectType).split(".")[-1])
    cnt[k] = cnt.get(k, 0) + 1
for (lay, t), n in sorted(cnt.items()):
    print("%-75s %-16s %6d" % (lay, t, n))
print("top-level layers:", ", ".join("%s(%s)" % (l, "on" if rs.LayerVisible(l) else "off") for l in rs.LayerNames() if "::" not in l))
