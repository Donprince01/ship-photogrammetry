import sys, numpy as np, cv2
im = cv2.imread(sys.argv[1]); side = int(sys.argv[2]); X0, X1, Z0, Z1 = [float(v) for v in sys.argv[3].split(",")]; r = float(sys.argv[4])
xa, za, xb, zb = [float(v) for v in sys.argv[5].split(",")]; hw = float(sys.argv[6])
g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
col = lambda x: (X1 - x) / r if side > 0 else (x - X0) / r
for x in np.arange(min(xa, xb), max(xa, xb) + 1e-6, 0.5):
    zc = za + (zb - za) * (x - xa) / (xb - xa); j = int(round(col(x)))
    i0, i1 = int((Z1 - (zc + hw)) / r), int((Z1 - (zc - hw)) / r)
    p = g[i0:i1, max(j - 4, 0):j + 5].mean(1); d = np.gradient(p)
    zz = Z1 - (np.arange(i0, i1)) * r
    pos = [k for k in np.argsort(-d) if d[k] > 6][:6]; neg = [k for k in np.argsort(d) if d[k] < -6][:6]
    f = lambda ks: " ".join(f"{zz[k]:.2f}({d[k]:+.0f})" for k in sorted(ks, key=lambda k: -zz[k]))
    print(f"x {x:5.2f} centre {zc:.2f} | brighter-below at {f(pos)} | darker-below at {f(neg)}")
