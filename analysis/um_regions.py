"""Median offset (ours - yours, m) per region of the user's model, for several runs. usage: python um_regions.py run9 run11"""
import sys, numpy as np
runs = sys.argv[1:]
D = {r: np.load(f"work-rs-data2/usermodel/offsets_{r}_samples.npy") for r in runs}
P = D[runs[0]][:, :3]; ax = D[runs[0]][:, 3].astype(int)
x, y, z = P[:, 0] / 1000, np.abs(P[:, 1]) / 1000, P[:, 2] / 1000
R = [  # name, axis, mask
 ("hull side aft, x 10-50, z 5.2-7.8 (Y)", 1, (x > 10) & (x < 50) & (z < 7.8) & (y > 8.8)),
 ("hull side fwd, x 55-80, z 5.2-10.7 (Y)", 1, (x > 55) & (x < 80) & (z < 10.7)),
 ("bow flare upper, x 82-100, z 10.7-16.1 (Y)", 1, (x > 82) & (z > 10.7) & (z < 16.1)),
 ("aft bulwark, x 0-35, z 7.85-9.5 (Y)", 1, (x < 35) & (z > 7.85) & (z < 9.5) & (y > 8.5)),
 ("aft working deck 7.85, x 0-35 (Z)", 2, (x < 35) & (np.abs(z - 7.85) < 0.15)),
 ("deck 10.7, x 25-45 (Z)", 2, (x > 25) & (x < 45) & (np.abs(z - 10.7) < 0.15)),
 ("deck 13.35 (Z)", 2, np.abs(z - 13.35) < 0.15),
 ("deck 16.1, x < 70 (Z)", 2, (x < 70) & (np.abs(z - 16.1) < 0.15)),
 ("deck behind helideck, x 70-76.5 (Z)", 2, (x > 70) & (x < 76.5) & (z > 15) & (z < 17)),
 ("helideck top, x 77-97 (Z)", 2, (x > 76.8) & (z > 16) & (z < 16.8)),
 ("deck 18.75 (Z)", 2, np.abs(z - 18.75) < 0.15),
 ("bridge roof 22.96 (Z)", 2, np.abs(z - 22.956) < 0.2),
 ("superstructure sides |y| 7.8-8.5 (Y)", 1, (y > 7.8) & (y < 8.5) & (z > 10.7)),
 ("superstructure front walls, x 55-77, z 16-23 (X)", 0, (x > 55) & (x < 77) & (z > 16)),
 ("transom, x < 8 (X)", 0, x < 8),
]
print(f"{'region':52s}" + "".join(f"{r:>16s}" for r in runs) + "     (median m, % with a surface within 1.5 m)")
for nm, a, msk in R:
    s = msk & (ax == a)
    row = f"{nm:52s}"
    for r in runs:
        d = D[r][s, 4]; ok = np.isfinite(d)
        row += f"   {np.median(d[ok]) if ok.any() else np.nan:+6.2f} ({100 * ok.mean():3.0f}%)"
    print(row + f"   n {s.sum()}")
