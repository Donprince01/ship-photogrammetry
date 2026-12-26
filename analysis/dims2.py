"""Photo model run11 (Rhino frame, m): stem / transom positions per height band, and the helideck outline shape."""
import json, numpy as np
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
xs = []
with open("work-rs-data2/shipsdf/run11/sdf_final_straight.obj") as f:
    for line in f:
        if line.startswith("v "): xs.append(line.split()[1:4])
B = np.array(xs, float); X = Tb["s"] * B @ np.array(Tb["R"]).T + np.array(Tb["t"])
np.save("C:/Projects/Turva-Photogrammetry/scratch/run11_verts_rhino.npy", X.astype(np.float32))
print("band z      stem x (|y|<1.5)   transom x (|y|<7)")
for z0 in np.arange(5.2, 20, 1.0):
    s = (X[:, 2] >= z0) & (X[:, 2] < z0 + 1)
    a = s & (np.abs(X[:, 1]) < 1.5); b = s & (np.abs(X[:, 1]) < 7)
    print(f"{z0:5.1f}-{z0+1:4.1f}   {np.percentile(X[a,0], 99.9) if a.sum() > 50 else np.nan:7.2f}   {np.percentile(X[b,0], 0.1) if b.sum() > 50 else np.nan:7.2f}")
# helideck: points near the deck plane (BA z = 15.788 + 0.01194 x), forward of x 80
hz = 15.788 + 0.01194 * B[:, 0]
top = (np.abs(B[:, 2] - hz) < 0.12) & (B[:, 0] > 74)
H = X[top]
print("helideck-plane points", len(H), "x", H[:, 0].min().round(2), H[:, 0].max().round(2), "y", H[:, 1].min().round(2), H[:, 1].max().round(2))
for xc in (80, 84, 86, 88, 90, 92, 94, 96, 98, 100):
    s = np.abs(H[:, 0] - xc) < 0.25
    if s.sum(): print(f"  x {xc}: y {H[s,1].min():6.2f} .. {H[s,1].max():6.2f}  (width {np.ptp(H[s,1]):5.2f})")
