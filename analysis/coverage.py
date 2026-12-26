"""Share of a run's surface (above the waterline) within R m of an automatic point: per point set and per region,
plus the largest uncovered patches (1 m voxels, connected) for the last set. CPU only.
usage: coverage.py <run> <R> name=csv[:trained|:all] [...]"""
import sys, csv, numpy as np, torch, networkx as nx
run, R = sys.argv[1], float(sys.argv[2])
sets = []
for a in sys.argv[3:]:
    name, spec = a.split("=", 1)
    path, mode = (spec.rsplit(":", 1) + ["all"])[:2] if spec.endswith((":trained", ":all")) else (spec, "all")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    idx = np.array([int(r["point"].split()[-1]) for r in rows]); X = np.array([[float(r[c]) for c in "xyz"] for r in rows])
    if mode == "trained": X = X[idx % 5 != 0]
    sets.append((name, X))
V = []
with open(f"work-rs-data2/shipsdf/{run}/sdf_final.obj", "rb") as fh:
    for ln in fh:
        if ln.startswith(b"v "): V.append(ln[2:].split()[:3])
V = np.array(V, dtype=np.float32)[::3]
V = V[V[:, 2] > 4.8]
print(f"{run}: {len(V)} surface samples above z 4.8")
Vt = torch.tensor(V)
def near(X):
    Xt = torch.tensor(X, dtype=torch.float32); d = torch.empty(len(Vt))
    for i in range(0, len(Vt), 50000): d[i:i + 50000] = torch.cdist(Vt[i:i + 50000], Xt).min(1).values
    return d.numpy()
REG = dict(wheelhouse=(56,70,-10,10,18.5,23.5), compass_top=(55,70,-7.5,7.5,22.3,26), bridge_deck=(42,58,-8.5,8.5,18.3,22.5),
           rear_faces=(26,47,-9.5,9.5,9,22), rear_aftwall=(22,30,-9.5,9.5,7.9,17.5), heli_gap=(66,76,-9,9,13,19.5),
           helideck=(76,92,-9,9,15.5,19), aft_deck=(2,26,-8,8,7.4,9.5), port_side=(44,68,7.5,10,10,19.5), stbd_side=(44,68,-10,-7.5,10,19.5),
           hull_stbd=(8,96,-10.6,-4,4.8,15), hull_port=(8,96,4,10.6,4.8,15), bow=(92,100.5,-6,6,4.8,17.5), stern=(0,8,-10.5,10.5,4.8,11),
           fc_sides=(68,92,-9.5,9.5,13,17.6))
D = {}
for name, X in sets:
    D[name] = near(X)
    print(f"{name:10s} {len(X):4d} points: within {R} m {100 * (D[name] < R).mean():5.1f}%   within 0.3 m {100 * (D[name] < 0.3).mean():5.1f}%   median gap {np.median(D[name]):.2f} m")
print("by region (share within %.1f m): " % R + "  ".join(n for n, _ in sets))
for r, (x0, x1, y0, y1, z0, z1) in REG.items():
    m = (V[:, 0] > x0) & (V[:, 0] < x1) & (V[:, 1] > y0) & (V[:, 1] < y1) & (V[:, 2] > z0) & (V[:, 2] < z1)
    print(f"  {r:13s} n {m.sum():6d}  " + "  ".join(f"{100 * (D[n][m] < R).mean():5.1f}%" for n, _ in sets))
last = sets[-1][0]; U = V[D[last] >= R]
k = np.floor(U).astype(int); keys, cnt = np.unique(k, axis=0, return_counts=True)
G = nx.Graph(); S = {tuple(q): c for q, c in zip(keys, cnt)}
G.add_nodes_from(S)
off = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
for q in S:
    for o in off:
        n2 = (q[0] + o[0], q[1] + o[1], q[2] + o[2])
        if n2 in S: G.add_edge(q, n2)
comps = sorted(nx.connected_components(G), key=lambda c: -sum(S[q] for q in c))
print(f"largest uncovered patches ({last}, > {R} m from any point; share of the surface):")
for c in comps[:25]:
    a = np.array(list(c)); n = sum(S[q] for q in c)
    print(f"  {100 * n / len(V):4.1f}%  x {a[:,0].min()}..{a[:,0].max()+1}  y {a[:,1].min()}..{a[:,1].max()+1}  z {a[:,2].min()}..{a[:,2].max()+1}")
