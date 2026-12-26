# -*- coding: utf-8 -*-
"""Rhino 7 helpers for photogrammetry pieces (IronPython, sent via tools_rhino_pieces.py).

The sender prepends ACTION and its arguments:
  ACTION = "import": PATH, NAME, OFFSET (x, y, z mm), SIZE (target bbox diagonal mm)
      Reads an OBJ (with texture from its MTL), scales it so its bounding-box diagonal
      is SIZE, centres it at OFFSET, adds it on layer "Photogrammetry (Claude)::pieces::NAME".
  ACTION = "pairs": NAME
      Reads the point objects on layer "...::pieces::NAME pairs" in the order they were
      made: 1st on the piece, 2nd the same spot on the hull, 3rd on the piece, and so on.
      Fits move + rotation + uniform scale (Horn / Umeyama, pure Python) and applies it
      to the piece mesh. Prints the residual per pair.
"""
import math
import os
import Rhino
import System
from Rhino.Geometry import Mesh, Point3d

PARENT = "Photogrammetry (Claude)"


def layer(full, rgb=(200, 200, 200), visible=True):
    i = sc.doc.Layers.FindByFullPath(full, -1)
    if i >= 0:
        return i
    parts = full.split("::")
    parent_id = System.Guid.Empty
    for k in range(1, len(parts) + 1):
        path = "::".join(parts[:k])
        j = sc.doc.Layers.FindByFullPath(path, -1)
        if j < 0:
            L = Rhino.DocObjects.Layer()
            L.Name = parts[k - 1]
            L.ParentLayerId = parent_id
            L.Color = System.Drawing.Color.FromArgb(*rgb)
            j = sc.doc.Layers.Add(L)
        parent_id = sc.doc.Layers[j].Id
    return j


def read_obj(path):
    V, T, F, mtl = [], [], [], None
    for line in open(path):
        if line.startswith("v "):
            p = line.split()
            V.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("vt "):
            p = line.split()
            T.append((float(p[1]), float(p[2])))
        elif line.startswith("f "):
            F.append([tuple(int(x) - 1 if x else -1 for x in (t.split("/") + [""])[:2]) for t in line.split()[1:]])
        elif line.startswith("mtllib"):
            mtl = line.split(None, 1)[1].strip()
    tex = None
    if mtl:
        mp = os.path.join(os.path.dirname(path), mtl)
        if os.path.exists(mp):
            for l in open(mp):
                if l.strip().startswith("map_Kd"):
                    # relative to the MTL, not the OBJ (they can sit in different folders)
                    tex = os.path.join(os.path.dirname(mp), l.split(None, 1)[1].strip())
    if tex and not os.path.exists(tex):
        print("texture not found: %s" % tex)
        tex = None
    return V, T, F, tex


def import_piece(path, name, offset, size):
    """size None: keep the OBJ's own coordinates (already in the Rhino frame, mm)."""
    V, T, F, tex = read_obj(path)
    xs, ys, zs = [v[0] for v in V], [v[1] for v in V], [v[2] for v in V]
    lo, hi = (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
    if size is None:
        c, s, offset = [0.0, 0.0, 0.0], 1.0, (0.0, 0.0, 0.0)
    else:
        c = [(lo[k] + hi[k]) / 2 for k in range(3)]
        diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
        s = size / diag
    m = Mesh()
    key = {}
    for f in F:
        ids = []
        for v, t in f:
            k = (v, t)
            i = key.get(k)
            if i is None:
                p = V[v]
                i = m.Vertices.Add((p[0] - c[0]) * s + offset[0], (p[1] - c[1]) * s + offset[1], (p[2] - c[2]) * s + offset[2])
                if T and t >= 0:
                    m.TextureCoordinates.Add(T[t][0], T[t][1])
                key[k] = i
            ids.append(i)
        if len(ids) == 3:
            m.Faces.AddFace(ids[0], ids[1], ids[2])
        elif len(ids) == 4:
            m.Faces.AddFace(ids[0], ids[1], ids[2], ids[3])
    m.Faces.CullDegenerateFaces()
    m.Vertices.CullUnused()
    m.Normals.ComputeNormals()
    m.Compact()
    li = layer(PARENT + "::pieces::" + name, (230, 160, 60))
    layer(PARENT + "::pieces::" + name + " pairs", (255, 0, 255))
    attr = Rhino.DocObjects.ObjectAttributes()
    attr.LayerIndex = li
    attr.Name = "piece " + name
    if tex:
        mat = Rhino.DocObjects.Material()
        mat.Name = "piece " + name
        mat.SetBitmapTexture(tex)
        attr.MaterialIndex = sc.doc.Materials.Add(mat)
        attr.MaterialSource = Rhino.DocObjects.ObjectMaterialSource.MaterialFromObject
    gid = sc.doc.Objects.AddMesh(m, attr)
    print("imported %s: %d faces, scale %.4f, valid %s, id %s" % (name, m.Faces.Count, s, m.IsValid, gid))


def umeyama(P, Q):
    n = float(len(P))
    cp = [sum(p[k] for p in P) / n for k in range(3)]
    cq = [sum(q[k] for q in Q) / n for k in range(3)]
    A = [[p[k] - cp[k] for k in range(3)] for p in P]
    B = [[q[k] - cq[k] for k in range(3)] for q in Q]
    R, t = horn(P, Q)                       # rotation from Horn (scale-free)
    # scale: sum(B . R A) / sum(|A|^2)
    num = sum(sum(B[i][r] * sum(R[r][c] * A[i][c] for c in range(3)) for r in range(3)) for i in range(len(A)))
    den = sum(sum(a * a for a in A[i]) for i in range(len(A)))
    s = num / den
    t = [cq[r] - s * sum(R[r][c] * cp[c] for c in range(3)) for r in range(3)]
    return R, s, t


def horn(P, Q):
    n = float(len(P))
    cp = [sum(p[k] for p in P) / n for k in range(3)]
    cq = [sum(q[k] for q in Q) / n for k in range(3)]
    S = [[0.0] * 3 for _ in range(3)]
    for p, q in zip(P, Q):
        a = [p[k] - cp[k] for k in range(3)]
        b = [q[k] - cq[k] for k in range(3)]
        for r in range(3):
            for c in range(3):
                S[r][c] += a[r] * b[c]
    Sxx, Sxy, Sxz = S[0]
    Syx, Syy, Syz = S[1]
    Szx, Szy, Szz = S[2]
    N = [[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
         [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
         [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
         [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]]
    shift = sum(abs(x) for row in N for x in row) + 1.0
    for r in range(4):
        N[r][r] += shift
    v = [1.0, 0.0, 0.0, 0.0]
    for _ in range(500):
        w = [sum(N[r][c] * v[c] for c in range(4)) for r in range(4)]
        norm = math.sqrt(sum(x * x for x in w))
        v = [x / norm for x in w]
    q0, qx, qy, qz = v
    R = [[q0*q0 + qx*qx - qy*qy - qz*qz, 2*(qx*qy - q0*qz), 2*(qx*qz + q0*qy)],
         [2*(qy*qx + q0*qz), q0*q0 - qx*qx + qy*qy - qz*qz, 2*(qy*qz - q0*qx)],
         [2*(qz*qx - q0*qy), 2*(qz*qy + q0*qx), q0*q0 - qx*qx - qy*qy + qz*qz]]
    t = [cq[r] - sum(R[r][c] * cp[c] for c in range(3)) for r in range(3)]
    return R, t


def pairs(name):
    ids = rs.ObjectsByLayer(PARENT + "::pieces::" + name + " pairs") or []
    objs = [sc.doc.Objects.FindId(i) for i in ids]
    objs = [o for o in objs if o.ObjectType == Rhino.DocObjects.ObjectType.Point]
    objs.sort(key=lambda o: o.RuntimeSerialNumber)          # creation order
    pts = [(o.Geometry.Location.X, o.Geometry.Location.Y, o.Geometry.Location.Z) for o in objs]
    if len(pts) < 6 or len(pts) % 2:
        print("need an even number of points, at least 6 (3 pairs); found %d" % len(pts))
        return
    P, Q = pts[0::2], pts[1::2]
    R, s, t = umeyama(P, Q)
    for i, (p, q) in enumerate(zip(P, Q)):
        x = [s * sum(R[r][c] * p[c] for c in range(3)) + t[r] for r in range(3)]
        print("pair %d: off by %.0f mm" % (i + 1, math.sqrt(sum((x[k] - q[k]) ** 2 for k in range(3)))))
    target = [o for o in sc.doc.Objects if o.Attributes.Name == "piece " + name]
    for o in target:
        m = o.Geometry.Duplicate()
        for i in range(m.Vertices.Count):
            v = m.Vertices[i]
            p = (float(v.X), float(v.Y), float(v.Z))
            m.Vertices.SetVertex(i, *[s * sum(R[r][c] * p[c] for c in range(3)) + t[r] for r in range(3)])
        m.Normals.ComputeNormals()
        sc.doc.Objects.Replace(o.Id, m)
    print("moved piece %s: scale x%.4f" % (name, s))


if ACTION == "import":
    import_piece(PATH, NAME, OFFSET, SIZE)
elif ACTION == "pairs":
    pairs(NAME)
