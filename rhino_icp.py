# -*- coding: utf-8 -*-
"""ICP inside Rhino 7 (IronPython, sent through rhino_listener.py / tools_rhino_send.py).

Moves one mesh onto your Rhino geometry. Set these names before sending (the sender
prepends them, see tools_rhino_icp.py):
  MOVING   object name of the mesh to move
  TEST     True: first make a copy shifted by a known amount and align that copy,
           then report how far it ends up from the original
  KEEP     fraction of closest pairs kept per round (trimmed ICP), default 0.5
Reference = breps on REF_LAYERS plus Default-layer breps inside the ship envelope.
Pure Python (no numpy in IronPython): trimmed point-to-plane ICP, 6x6 normal equations.
"""
import math
import random
import Rhino
import System
from Rhino.Geometry import Point3d, Transform, Mesh, MeshingParameters, Vector3d

REF_LAYERS = ["hull", "Layer 01 NORDIC::Layer_0"]
ENVELOPE = ((3000, -9500, -3500), (100500, 9500, 23500))   # Turva in Rhino mm
try:
    MOVING
except NameError:
    MOVING = "Turva photogrammetry (aligned, mm)"
try:
    TEST
except NameError:
    TEST = False
try:
    KEEP
except NameError:
    KEEP = 0.5
try:
    SCALE
except NameError:
    SCALE = False   # True: also solve a uniform scale (for hand-placed pieces)


def inside(bb):
    lo, hi = ENVELOPE
    return (bb.Min.X >= lo[0] and bb.Min.Y >= lo[1] and bb.Min.Z >= lo[2]
            and bb.Max.X <= hi[0] and bb.Max.Y <= hi[1] and bb.Max.Z <= hi[2])


def reference_mesh():
    ids = []
    for name in REF_LAYERS:
        ids += list(rs.ObjectsByLayer(name) or [])
    for i in rs.ObjectsByLayer("Default") or []:
        o = sc.doc.Objects.FindId(i)
        if o.ObjectType == Rhino.DocObjects.ObjectType.Brep and inside(o.Geometry.GetBoundingBox(True)):
            ids.append(i)
    ref = Mesh()
    mp = MeshingParameters.FastRenderMesh
    for i in ids:
        g = sc.doc.Objects.FindId(i).Geometry
        if isinstance(g, Rhino.Geometry.Brep):
            for m in Mesh.CreateFromBrep(g, mp) or []:
                ref.Append(m)
    return ref, len(ids)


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
        N[r][r] += shift                       # make the largest eigenvalue dominant
    v = [1.0, 0.0, 0.0, 0.0]
    for _ in range(300):
        w = [sum(N[r][c] * v[c] for c in range(4)) for r in range(4)]
        norm = math.sqrt(sum(x * x for x in w))
        v = [x / norm for x in w]
    q0, qx, qy, qz = v
    R = [[q0*q0 + qx*qx - qy*qy - qz*qz, 2*(qx*qy - q0*qz), 2*(qx*qz + q0*qy)],
         [2*(qy*qx + q0*qz), q0*q0 - qx*qx + qy*qy - qz*qz, 2*(qy*qz - q0*qx)],
         [2*(qz*qx - q0*qy), 2*(qz*qy + q0*qx), q0*q0 - qx*qx - qy*qy + qz*qz]]
    t = [cq[r] - sum(R[r][c] * cp[c] for c in range(3)) for r in range(3)]
    return R, t


def apply(R, t, p):
    return tuple(R[r][0] * p[0] + R[r][1] * p[1] + R[r][2] * p[2] + t[r] for r in range(3))


def compose(R2, t2, R1, t1):
    """(R2,t2) after (R1,t1)."""
    R = [[sum(R2[r][k] * R1[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    t = [sum(R2[r][k] * t1[k] for k in range(3)) + t2[r] for r in range(3)]
    return R, t


def solve(A, b):
    """Gaussian elimination with partial pivoting (small dense system)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def rodrigues(w):
    a = math.sqrt(sum(x * x for x in w))
    if a < 1e-15:
        return [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    k = [x / a for x in w]
    K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]
    K2 = [[sum(K[r][m] * K[m][c] for m in range(3)) for c in range(3)] for r in range(3)]
    s, c = math.sin(a), 1 - math.cos(a)
    return [[(1.0 if r == cc else 0.0) + s * K[r][cc] + c * K2[r][cc] for cc in range(3)] for r in range(3)]


def icp(mesh, ref, rounds=60):
    """Trimmed point-to-plane ICP (linearised, 6x6 normal equations per round)."""
    lo, hi = ENVELOPE
    pts = []
    for i in range(mesh.Vertices.Count):
        v = mesh.Vertices[i]
        if lo[0] - 1000 < v.X < hi[0] + 1000 and abs(v.Y) < hi[1] + 1000 and v.Z < hi[2]:
            pts.append((float(v.X), float(v.Y), float(v.Z)))
    random.seed(0)
    pts = random.sample(pts, min(4000, len(pts)))
    cen = [sum(p[k] for p in pts) / len(pts) for k in range(3)]   # rotate about the centre
    Rt = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    tt = [0.0, 0.0, 0.0]
    for it in range(rounds):
        pairs = []
        for p in pts:
            mp = ref.ClosestMeshPoint(Point3d(p[0], p[1], p[2]), 0.0)
            if mp is None:
                continue
            q, n = mp.Point, ref.NormalAt(mp)
            d = math.sqrt((p[0] - q.X) ** 2 + (p[1] - q.Y) ** 2 + (p[2] - q.Z) ** 2)
            pairs.append((d, p, (q.X, q.Y, q.Z), (n.X, n.Y, n.Z)))
        pairs.sort(key=lambda x: x[0])
        kept = pairs[: int(len(pairs) * KEEP)]
        med = pairs[len(pairs) // 2][0]
        dim = 7 if SCALE else 6
        AtA = [[0.0] * dim for _ in range(dim)]
        Atb = [0.0] * dim
        for _, p, q, n in kept:
            r = [p[k] - cen[k] for k in range(3)]
            a = [r[1] * n[2] - r[2] * n[1], r[2] * n[0] - r[0] * n[2], r[0] * n[1] - r[1] * n[0], n[0], n[1], n[2]]
            if SCALE:
                a.append(sum(n[k] * r[k] for k in range(3)))   # d(scale) about the centre
            b = sum(n[k] * (q[k] - p[k]) for k in range(3))
            for i in range(dim):
                Atb[i] += a[i] * b
                for j in range(dim):
                    AtA[i][j] += a[i] * a[j]
        x = solve(AtA, Atb)
        sc_ = 1.0 + (x[6] if SCALE else 0.0)
        R = [[sc_ * v for v in row] for row in rodrigues(x[:3])]   # scaled rotation
        t = [cen[k] + x[3 + k] - sum(R[k][m] * cen[m] for m in range(3)) for k in range(3)]
        pts = [apply(R, t, p) for p in pts]
        Rt, tt = compose(R, t, Rt, tt)
        move = max(math.sqrt(sum((apply(R, t, p)[k] - p[k]) ** 2 for k in range(3))) for p in pts[::50])
        cen = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
        total_scale = (abs(Rt[0][0] * (Rt[1][1] * Rt[2][2] - Rt[1][2] * Rt[2][1])
                           - Rt[0][1] * (Rt[1][0] * Rt[2][2] - Rt[1][2] * Rt[2][0])
                           + Rt[0][2] * (Rt[1][0] * Rt[2][1] - Rt[1][1] * Rt[2][0]))) ** (1.0 / 3)
        print("round %2d: median %.0f mm, kept-mean %.0f mm, max move %.1f mm, scale %.4f"
              % (it, med, sum(k[0] for k in kept) / len(kept), move, total_scale))
        if move < 1.0 and it > 3:
            break
    return Rt, tt


def move_mesh(mesh, R, t):
    for i in range(mesh.Vertices.Count):
        v = mesh.Vertices[i]
        x, y, z = apply(R, t, (float(v.X), float(v.Y), float(v.Z)))
        mesh.Vertices.SetVertex(i, x, y, z)
    mesh.Normals.ComputeNormals()


def find(name):
    for o in sc.doc.Objects:
        if o.Attributes.Name == name and o.ObjectType == Rhino.DocObjects.ObjectType.Mesh:
            return o
    return None


ref, nref = reference_mesh()
print("reference: %d breps -> %d mesh faces" % (nref, ref.Faces.Count))
obj = find(MOVING)
mesh = obj.Geometry.Duplicate()
attr = obj.Attributes.Duplicate()
if TEST:
    centre = mesh.GetBoundingBox(True).Center
    shake = Transform.Rotation(math.radians(2.0), Vector3d(0.3, 0.2, 1.0), centre)
    shake = Transform.Translation(Vector3d(800, -500, 400)) * shake
    mesh.Transform(shake)
    original = obj.Geometry
R, t = icp(mesh, ref)
move_mesh(mesh, R, t)
if TEST:
    worst = max(mesh.Vertices[i].DistanceTo(original.Vertices[i]) for i in range(0, mesh.Vertices.Count, 50))
    print("TEST: copy shifted 2 deg + (800,-500,400) mm; after ICP max distance from the original %.0f mm" % worst)
    attr.Name = MOVING + " (ICP test)"
else:
    attr.Name = MOVING + " (ICP)"
gid = sc.doc.Objects.AddMesh(mesh, attr)
print("added %s on the same layer" % attr.Name)
