import sys, json, csv, numpy as np
obj, tf, out = sys.argv[1:4]
V, VT, FV, FT = [], [], [], []
for l in open(obj, 'rb'):
    if l[:2] == b'v ': V.append(l.split()[1:4])
    elif l[:3] == b'vt ': VT.append(l.split()[1:3])
    elif l[:2] == b'f ':
        p = [t.split(b'/') for t in l.split()[1:4]]; FV.append([int(a[0]) for a in p]); FT.append([int(a[1]) for a in p])
V = np.array(V, float); VT = np.array(VT, float); FV = np.array(FV) - 1; FT = np.array(FT) - 1
X = V
T = json.load(open(tf)); s, R, t = T['s'], np.array(T['R']), np.array(T['t'])
Xr = (s * X @ R.T + t) * 1000
# check against control points
P = {r['point']: np.array([float(r[k]) for k in 'xyz']) for r in csv.DictReader(open('ba-points.csv'))}
pm = json.load(open('rhino/points_ba12_rhino_mm.json')); k = 'point 0'
print('check point 0:', ((s * P[k] @ R.T + t) * 1000).round(1), pm[k])
pair = FV.astype(np.int64) * len(VT) + FT
u, inv = np.unique(pair.ravel(), return_inverse=True)
xyz = Xr[u // len(VT)].astype(np.float32); uv = VT[u % len(VT)].astype(np.float32); fi = inv.reshape(-1, 3).astype(np.int32)
with open(out, 'wb') as f:
    f.write(np.array([len(xyz), len(fi)], np.int32).tobytes()); f.write(xyz.tobytes()); f.write(uv.tobytes()); f.write(fi.tobytes())
print(len(xyz), 'vertices', len(fi), 'faces ->', out)
