import sys, numpy as np
out = []
for spec in sys.argv[1:]:          # xc,yc,r,z0,z1
    xc, yc, r, z0, z1 = map(float, spec.split(","))
    a = np.linspace(0, 2 * np.pi, 37)
    for z in (z0, z1):
        out.append(";".join(f"{xc + r * np.cos(t):.3f},{yc + r * np.sin(t):.3f},{z:.3f}" for t in a))
    for t in np.linspace(0, 2 * np.pi, 9)[:-1]:
        out.append(f"{xc + r * np.cos(t):.3f},{yc + r * np.sin(t):.3f},{z0:.3f};{xc + r * np.cos(t):.3f},{yc + r * np.sin(t):.3f},{z1:.3f}")
print("|".join(out))
