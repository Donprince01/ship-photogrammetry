import numpy as np, cv2, re
d=np.loadtxt("t8_src/sparse.ply",skiprows=11); P=d[:,:3]
X={}
for l in open("t8_out/report.txt",encoding="utf-8",errors="replace"):
    m=re.match(r"\s*point (\d+)\s.*X \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",l)
    if m: X[int(m[1])]=np.array([float(m[2]),float(m[3]),float(m[4])])
B=np.array([X[p] for p in (2,23,44,45,46)]); c=B.mean(0); n=np.linalg.svd(B-c)[2][2]
if n[2]<0: n=-n
h=(P-c)@n
m=(abs(P[:,0])<6)&(P[:,1]>-48)&(P[:,1]<-22)&(abs(h)<1.5)
Q=P[m]; hq=h[m]; print(len(Q),"pts; height off CP plane pct 5/25/50/75/95:",np.percentile(hq,[5,25,50,75,95]).round(2))
# grid median height, 1m cells
xs=np.arange(-6,6.01,1); ys=np.arange(-48,-21.99,1)
print("rows y, cols x -6..6 (cm, '.'=empty)")
for y in ys[:-1]:
    row=[]
    for x in xs[:-1]:
        s=(Q[:,0]>=x)&(Q[:,0]<x+1)&(Q[:,1]>=y)&(Q[:,1]<y+1)
        row.append(f"{int(round(np.median(hq[s])*100)):5d}" if s.sum()>=3 else "    .")
    lab=" ".join(f"p{k}" for k,v in X.items() if k in (2,23,44,45,46,47,48) and y<=v[1]<y+1)
    print(f"{y:6.0f}"+"".join(row)+"  "+lab)
