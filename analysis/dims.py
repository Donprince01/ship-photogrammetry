"""Overall length / beam of the user's model and of the photo model (run 11), both in the Rhino frame (m)."""
import sys, json, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
used = np.unique(F[~np.isin(G, app)].ravel()); U = V[used] / 1000
print(f"your model (no pods): x {U[:,0].min():.2f}..{U[:,0].max():.2f} (length {np.ptp(U[:,0]):.2f}), y {U[:,1].min():.2f}..{U[:,1].max():.2f} (beam {np.ptp(U[:,1]):.2f}), z {U[:,2].min():.2f}..{U[:,2].max():.2f}")
for zc in (5.1, 7.85, 16.0):
    s = np.abs(U[:, 2] - zc) < 0.1
    print(f"   at z {zc}: x {U[s,0].min():.2f}..{U[s,0].max():.2f}, |y| max {np.abs(U[s,1]).max():.2f}")
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
xs = []
with open("work-rs-data2/shipsdf/run11/sdf_final_straight.obj") as f:
    for line in f:
        if line.startswith("v "): xs.append(line.split()[1:4])
X = np.array(xs, float); X = Tb["s"] * X @ np.array(Tb["R"]).T + np.array(Tb["t"])
print(f"photo model run11: x {X[:,0].min():.2f}..{X[:,0].max():.2f} (length {np.ptp(X[:,0]):.2f}), y {X[:,1].min():.2f}..{X[:,1].max():.2f}, z {X[:,2].min():.2f}..{X[:,2].max():.2f}")
for zc in (5.3, 7.85, 12.0):
    s = np.abs(X[:, 2] - zc) < 0.1
    print(f"   at z {zc}: x {X[s,0].min():.2f}..{X[s,0].max():.2f}, |y| max {np.abs(X[s,1]).max():.2f}")
mid = (X[:, 0] > 20) & (X[:, 0] < 50) & (X[:, 2] > 5.3) & (X[:, 2] < 7.5)
print(f"   hull half-breadth x 20-50, z 5.3-7.5: median of |y| max per 1 m slice:",
      np.median([np.abs(X[mid & (np.floor(X[:,0]) == k), 1]).max() for k in range(20, 50)]).round(3))
