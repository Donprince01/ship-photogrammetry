"""As raycast_81_86.py, but first refine each photo's camera rotation (3 params, centre fixed) on the user's clicks of
solved points in that photo; for 83/84 (ray misses the run26 surface) report the closest surface to the ray."""
import csv, ntpath, sys, numpy as np, torch
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_sil_eval as E
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
V, F = E.read_obj("work-rs-data2/shipsdf/run26/sdf_final.obj", False)
c = V[F].mean(1); F = F[(c[:, 0] > 30) & (c[:, 0] < 80) & (c[:, 2] > 12)]
Sp = E.surface_samples(V, F, 8_000_000, dev)
def rodr(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
def proj(cam, X):
    R, t, (f, cx, cy, kk) = cam; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy])
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
P.update({r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
keys = {"ep_vartiolaiva-turva.jpg": "ep_vartiolaiva-turva.jpg", "commons_turva_lippujuhlan_päivän_2017_laivastoesittely_11.jpg": "commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg"}
obs = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4 and ntpath.basename(r[0]).casefold() in keys and r[1].strip() in P:
        obs.setdefault(keys[ntpath.basename(r[0]).casefold()], []).append((r[1].strip(), np.array([float(r[2]), float(r[3])])))
cams = {}
for k, ob in obs.items():
    R0, t0, intr = seed[k]; C = -R0.T @ t0; w = np.zeros(3)
    def res(w):
        R = rodr(w) @ R0; t = -R @ C
        return np.concatenate([proj((R, t, intr), P[l]) - uv for l, uv in ob])
    r0 = res(w)
    for _ in range(20):
        J = np.stack([(res(w + e) - res(w - e)) / 2e-7 for e in np.eye(3) * 1e-7], 1)
        w = w - np.linalg.lstsq(J, res(w), rcond=None)[0]
    r1 = res(w); R = rodr(w) @ R0; cams[k] = (R, -R @ C, intr)
    e0 = np.linalg.norm(r0.reshape(-1, 2), axis=1); e1 = np.linalg.norm(r1.reshape(-1, 2), axis=1)
    print(f"{k}: rotation fix {np.degrees(np.linalg.norm(w)) * 3600:.0f} arcsec; click errors (px) before " + " ".join(f"{l.split()[-1]}:{e:.1f}" for (l, _), e in zip(ob, e0)) + "  after " + " ".join(f"{e:.1f}" for e in e1))
def cast(cam, uv, r=1.2):
    R, t, (f, cx, cy, kk) = cam
    Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
    q = Sp @ Rt.T + tt; ok = q[:, 2] > 1
    a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b)
    du, dv = f * a * d + cx - uv[0], f * b * d + cy - uv[1]
    dd = torch.sqrt(du * du + dv * dv); dd[~ok] = 1e9
    sel = dd < r
    if sel.sum() < 3:
        i = int(torch.argmin(dd)); return None, float(dd[i]), Sp[i].cpu().numpy(), float(q[i, 2])
    z = q[sel, 2]; zmin = z.min(); front = sel.clone(); front[sel] = z < zmin + 0.06
    return Sp[front].mean(0).cpu().numpy(), 0.0, None, float(zmin)
marks = {"point 85": ("ep_vartiolaiva-turva.jpg", (2570.1, 1476.6)), "point 81": ("ep_vartiolaiva-turva.jpg", (2791.6, 1476.6)),
         "point 83": ("ep_vartiolaiva-turva.jpg", (3090.5, 1467.0)),
         "point 84": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (2790.0, 2088.0)),
         "point 82": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (3083.4, 2111.5)),
         "point 86": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (3299.5, 2111.5))}
est = {}
for lab, (k, uv) in marks.items():
    X, dpx, near, z = cast(cams[k], uv)
    if X is None:
        print(f"{lab}: ray misses; nearest model surface {dpx:.0f} px from the mark, at BA ({near[0]:.2f}, {near[1]:.2f}, {near[2]:.2f}), {z:.0f} m"); continue
    est[lab] = X; print(f"{lab}: BA ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f})")
for a, b in (("point 81", "point 82"), ("point 85", "point 86")):
    A, B = est[a], est[b]
    print(f"mirror {a[6:]}/{b[6:]}: dx {(A[0] - B[0]) * 100:+.0f} cm, dz {(A[2] - B[2]) * 100:+.0f} cm, |y| {abs(A[1]) * 100:.0f} vs {abs(B[1]) * 100:.0f} cm")
np.save(f"{S}/cams_81_86.npy", np.array([cams], dtype=object), allow_pickle=True)
with open(f"{S}/est_81_86_b.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["point", "x", "y", "z", "photo", "u", "v"])
    for lab, X in est.items(): w.writerow([lab, f"{X[0]:.4f}", f"{X[1]:.4f}", f"{X[2]:.4f}", marks[lab][0], *marks[lab][1]])
