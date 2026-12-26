"""Estimate 81-86 (no clicks yet): cast the camera ray through my mark onto the run26 surface (first surface along the
ray, from dense surface samples). Calibrate on the user's clicks of solved points in the same two photos."""
import csv, ntpath, sys, numpy as np, torch
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_sil_eval as E
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
V, F = E.read_obj("work-rs-data2/shipsdf/run26/sdf_final.obj", False)
c = V[F].mean(1); F = F[(c[:, 0] > 30) & (c[:, 0] < 80) & (c[:, 2] > 12)]
Sp = E.surface_samples(V, F, 8_000_000, dev)
print("surface samples", len(Sp))
def cast(key, uv, r=1.2):
    R, t, (f, cx, cy, kk) = seed[key]
    Rt, tt = torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev)
    q = Sp @ Rt.T + tt; ok = q[:, 2] > 1
    a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; d = 1 + kk * (a * a + b * b)
    du, dv = f * a * d + cx - uv[0], f * b * d + cy - uv[1]
    sel = ok & (du * du + dv * dv < r * r)
    if sel.sum() < 3: return None
    z = q[sel, 2]; zmin = z.min()
    front = sel.clone(); front[sel] = z < zmin + 0.06
    X = Sp[front].mean(0).cpu().numpy()
    return X, float(zmin), float(zmin / f), int(front.sum())
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
P.update({r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
keys = {"ep_vartiolaiva-turva.jpg": "ep_vartiolaiva-turva.jpg", "commons_turva_lippujuhlan_päivän_2017_laivastoesittely_11.jpg": "commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg"}
print("calibration: user's clicks on solved points in the same photos, ray -> run26 surface vs the solved point (cm)")
errs = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) < 4: continue
    k = ntpath.basename(r[0]).casefold()
    if k not in keys or r[1].strip() not in P: continue
    kk_ = keys[k]; res = cast(kk_, (float(r[2]), float(r[3])))
    if res is None: continue
    X, z, mpx, n = res; e = X - P[r[1].strip()]
    R_ = seed[kk_][0]; dc = R_ @ e          # camera frame: x right, y down, z depth
    errs.setdefault(k, []).append((r[1].strip(), np.linalg.norm(e) * 100, dc[2] * 100, np.hypot(dc[0], dc[1]) * 100, mpx * 100))
for k, es in errs.items():
    print(f" {k}: {len(es)} clicks, |error| median {np.median([x[1] for x in es]):.1f} cm; along the ray median {np.median([x[2] for x in es]):+.1f} cm; across {np.median([x[3] for x in es]):.1f} cm; {np.median([x[4] for x in es]):.1f} cm/px")
    print("   ", ", ".join(f"{p.split()[-1]}:{a:.0f}({b:+.0f})" for p, a, b, c_, d_ in sorted(es, key=lambda x: int(x[0].split()[-1]))))
marks = {"point 85": ("ep_vartiolaiva-turva.jpg", (2570.1, 1476.6)), "point 81": ("ep_vartiolaiva-turva.jpg", (2791.6, 1476.6)),
         "point 83": ("ep_vartiolaiva-turva.jpg", (3090.5, 1467.0)),
         "point 84": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (2790.0, 2088.0)),
         "point 82": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (3083.4, 2111.5)),
         "point 86": ("commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg", (3299.5, 2111.5))}
est = {}
for lab, (k, uv) in marks.items():
    res = cast(k, uv)
    if res is None: print(lab, "ray misses the model"); continue
    X, z, mpx, n = res; est[lab] = X
    print(f"{lab}: BA ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f})  {z:.0f} m from the camera, {mpx * 100:.1f} cm/px, {n} samples")
for a, b in (("point 81", "point 82"), ("point 83", "point 84"), ("point 85", "point 86")):
    if a in est and b in est:
        A, B = est[a], est[b]
        print(f"mirror {a[6:]}/{b[6:]}: dx {(A[0] - B[0]) * 100:+.0f} cm, dz {(A[2] - B[2]) * 100:+.0f} cm, |y| {abs(A[1]) * 100:.0f} vs {abs(B[1]) * 100:.0f} cm")
with open(f"{S}/est_81_86.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["point", "x", "y", "z", "photo", "u", "v"])
    for lab, X in est.items(): w.writerow([lab, f"{X[0]:.4f}", f"{X[1]:.4f}", f"{X[2]:.4f}", marks[lab][0], *marks[lab][1]])
