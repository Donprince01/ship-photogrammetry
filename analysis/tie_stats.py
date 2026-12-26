import numpy as np, sys
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
from tools_sil_eval import read_cameras
ba = 'C:/Projects/Turva-Photogrammetry/work-rs-data2/control-mesh-ba12'
inp = ba + '/realityscan/input'
lines = [l for l in open(inp + '/images.txt', encoding='utf-8').read().splitlines() if not l.startswith('#')]
id2name = {}
for line in lines[0::2]:
    p = line.split(maxsplit=9)
    if len(p) >= 10: id2name[int(p[0])] = p[9].strip()
cams = {c['name']: c for c in read_cameras(ba)}
Cn = {n: -c['R'].T @ c['t'] for n, c in cams.items()}
lo, hi = np.array([0.3, -12.7, 4.9]), np.array([103.7, 12.7, 39.7])
angs, nobs, dists = [], 0, []
for line in open(inp + '/points3D.txt', encoding='utf-8'):
    if line.startswith('#'): continue
    p = line.split()
    if float(p[7]) > 2 or (len(p) - 8) // 2 < 3: continue
    X = np.array(list(map(float, p[1:4])))
    if not (np.all(X > lo) and np.all(X < hi)): continue
    ids = [int(v) for v in p[8::2]]
    C = np.array([Cn[id2name[i]] for i in ids if i in id2name and id2name[i] in Cn])
    if len(C) < 2: continue
    v = X - C; d = np.linalg.norm(v, axis=1); v = v / d[:, None]
    cosm = np.clip(v @ v.T, -1, 1).min()
    angs.append(np.degrees(np.arccos(cosm))); nobs += len(C); dists.append(np.median(d))
angs = np.array(angs); dists = np.array(dists)
print(len(angs), 'ties,', nobs, 'observations')
for a in (1, 2, 3, 5, 10): print(f'max triangulation angle >= {a} deg: {(angs >= a).mean():.1%}')
print('median camera distance p10/50/90:', np.percentile(dists, [10, 50, 90]).round(1))
