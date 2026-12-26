import json, numpy as np
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = float(tf["s"]), np.array(tf["R"]), np.array(tf["t"])
to_ba = lambda X: ((X - t) / s) @ R
to_rh = lambda X: s * X @ R.T + t
for f in ("prior_run12", "prior_run13"):
    z = np.load(f"work-rs-data2/usermodel/{f}.npz"); G = z["grid"].astype(np.float32); org = z["org"]; st = float(z["step"])
    out = []
    for nm, xr, yr in [("behind heli", 73.0, 0.0), ("behind heli", 75.5, 3.0), ("heli", 80.0, 0.0), ("heli", 90.0, 3.0), ("beside heli", 85.0, 7.8), ("bow tip", 98.0, 0.0)]:
        pb = to_ba(np.array([[xr, yr, 16.5]]))[0]
        i, j = int(round((pb[0] - org[0]) / st)), int(round((pb[1] - org[1]) / st))
        col = G[i, j]; zs = org[2] + np.arange(len(col)) * st
        k = np.nonzero(col < 0)[0]
        if not len(k): out.append(f"{nm} {xr:g},{yr:g}: none"); continue
        k = k.max(); ztop = zs[k] + st * col[k] / (col[k] - col[k + 1])          # BA z of the top surface
        plane = 15.788 + 0.01194 * pb[0]
        zr = to_rh(np.array([[pb[0], pb[1], ztop]]))[0, 2]
        out.append(f"{nm} {xr:g},{yr:g}: top {ztop - plane:+.2f} m vs helideck plane (Rhino {zr:.2f})")
    print(f, "\n  " + "\n  ".join(out))
