import numpy as np, torch
import tools_shipsdf as T, tools_mesh_metrics as M
ck = torch.load('work-rs-data2/shipsdf/run7_it8000/model.pt', weights_only=False, map_location='cpu')
P, sig, op, oc = T.load_ties('work-rs-data2/control-mesh-ba12', ck['names'], ck['box_lo'], ck['box_hi'])
P = np.asarray(P)
V, F = M.read_obj('work-rs-data2/control-mesh-ba12/realityscan/export/turva-rs.obj', True)
S, N = M.samples(V, F, 10_000_000); S, N = S.cpu().numpy(), N.cpu().numpy()
def side_pos(Q, NQ, x0, x1, z0, z1, sgn):
    m = (Q[:, 0] > x0) & (Q[:, 0] < x1) & (Q[:, 2] > z0) & (Q[:, 2] < z1) & (Q[:, 1] * sgn > 4)
    if NQ is not None: m &= NQ[:, 1] * sgn > 0.7
    y = Q[m, 1] * sgn
    if len(y) < 30: return np.nan, len(y)
    top = np.percentile(y, 90); y = y[y > top - 0.6]          # the outer skin only
    return np.median(y) * sgn, len(y)
print("centre of the hull sides (port + stbd)/2 in metres, and half-breadth, per 6 m along the ship, z 6-10")
print("   x      ties: centre  halfbr   RS mesh: centre  halfbr")
rows = []
for x0 in range(8, 92, 6):
    out = []
    for Q, NQ in ((P, None), (S, N)):
        yp, n1 = side_pos(Q, NQ, x0, x0 + 6, 6, 10, 1); ys, n2 = side_pos(Q, NQ, x0, x0 + 6, 6, 10, -1)
        out += [(yp + ys) / 2, (yp - ys) / 2]
    rows.append([x0 + 3] + out)
    print(f"  {x0+3:4d}   {out[0]*100:+8.1f} cm {out[1]:6.2f}   {out[2]*100:+10.1f} cm {out[3]:6.2f}")
R = np.array(rows)
for k, lab in ((1, 'ties'), (3, 'RS mesh')):
    g = ~np.isnan(R[:, k]); A = np.c_[np.ones(g.sum()), R[g, 0] - 50]
    c, *_ = np.linalg.lstsq(A, R[g, k], rcond=None)
    print(f"{lab}: centre at x 50 = {c[0]*100:+.1f} cm, slope {c[1]*100:+.2f} cm per m (yaw {np.degrees(np.arctan(c[1])):+.3f} deg), scatter {np.std(R[g,k]-A@c)*100:.1f} cm")
print("by height (x 30-60):")
for z0 in (5.5, 7, 8.5, 10, 12, 14):
    out = []
    for Q, NQ in ((P, None), (S, N)):
        yp, _ = side_pos(Q, NQ, 30, 60, z0, z0 + 1.5, 1); ys, _ = side_pos(Q, NQ, 30, 60, z0, z0 + 1.5, -1)
        out += [(yp + ys) / 2, (yp - ys) / 2]
    print(f"   z {z0:4.1f}-{z0+1.5:4.1f}: ties centre {out[0]*100:+6.1f} cm (hb {out[1]:.2f})   RS centre {out[2]*100:+6.1f} cm (hb {out[3]:.2f})")
