"""Cross-sections of an OBJ mesh (BA12 frame): planes x=const (y-z panels) or z=const (x-y panels).
usage: mesh_sections.py <out.jpg> <mesh.obj> x=6,8,10 [--win y0,y1,z0,z1] [--px 60] [--circ y,z,r;...] [--mesh2 other.obj]
       mesh_sections.py <out.jpg> <mesh.obj> z=8.0,9.0 --win x0,x1,y0,y1
mesh 1 white, mesh 2 orange, circles (e.g. pipe guesses) green."""
import sys, numpy as np, cv2
argv = sys.argv[1:]
def opt(k, d):
    if k in argv:
        i = argv.index(k); v = argv[i + 1]; del argv[i:i + 2]; return v
    return d
win = [float(v) for v in opt("--win", "-9,-2,7,12").split(",")]
px = float(opt("--px", 60)); circ = opt("--circ", ""); mesh2 = opt("--mesh2", "")
out, mesh, spec = argv[0], argv[1], argv[2]
ax = "xyz".index(spec[0]); vals = [float(v) for v in spec[2:].split(",")]
def read_obj(p):
    V, F = [], []
    for line in open(p, "rb"):
        if line[:2] == b"v ":
            V.append([float(t) for t in line.split()[1:4]])
        elif line[:2] == b"f ":
            F.append([int(t.split(b"/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V), np.array(F)
meshes = [read_obj(mesh)] + ([read_obj(mesh2)] if mesh2 else [])
oth = [k for k in range(3) if k != ax]           # panel axes (horizontal, vertical)
W = int((win[1] - win[0]) * px); H = int((win[3] - win[2]) * px)
panels = []
for val in vals:
    img = np.zeros((H, W, 3), np.uint8)
    for g in np.arange(np.ceil(win[0]), win[1] + 1e-6, 1.0):
        x = int((g - win[0]) * px); cv2.line(img, (x, 0), (x, H), (60, 60, 60), 1); cv2.putText(img, f"{g:.0f}", (x + 2, H - 4), 0, 0.35, (150, 150, 150), 1)
    for g in np.arange(np.ceil(win[2]), win[3] + 1e-6, 1.0):
        y = int((win[3] - g) * px); cv2.line(img, (0, y), (W, y), (60, 60, 60), 1); cv2.putText(img, f"{g:.0f}", (2, y - 2), 0, 0.35, (150, 150, 150), 1)
    for mi, (V, F) in enumerate(meshes):
        d = V[:, ax] - val
        dF = d[F]
        cross = (dF.min(1) < 0) & (dF.max(1) > 0)
        for tri in F[cross]:
            P = V[tri]; dd = d[tri]; pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (dd[a] < 0) != (dd[b] < 0):
                    t = dd[a] / (dd[a] - dd[b]); pts.append(P[a] + t * (P[b] - P[a]))
            if len(pts) == 2:
                q = [(int((p[oth[0]] - win[0]) * px), int((win[3] - p[oth[1]]) * px)) for p in pts]
                cv2.line(img, q[0], q[1], (255, 255, 255) if mi == 0 else (0, 160, 255), 1, cv2.LINE_AA)
    for c in [c for c in circ.split(";") if c]:
        a, b, r = map(float, c.split(","))
        cv2.circle(img, (int((a - win[0]) * px), int((win[3] - b) * px)), max(int(r * px), 1), (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"{'xyz'[ax]}={val:g}", (5, 14), 0, 0.5, (0, 255, 255), 1)
    panels.append(cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 90, 0)))
cols = max(1, int(1800 // panels[0].shape[1]))
rows = [np.hstack(panels[i:i + cols] + [np.zeros_like(panels[0])] * (cols - len(panels[i:i + cols]))) for i in range(0, len(panels), cols)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
