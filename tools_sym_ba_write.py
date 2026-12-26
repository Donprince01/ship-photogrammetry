"""Write a BA folder with the cameras of tools_sym_ba.py (2026-12-19).

  realityscan/input/cameras.txt  BA12 PINHOLE cameras, fx fy from the solve
  realityscan/input/images.txt   new poses, BA12 2D points kept
  realityscan/input/points3D.txt every BA12 tie re-triangulated with the new cameras (robust GN), error = mean px
  ba-points.csv                  control points from the solve (others unchanged)
  dense/images, fusion-masks-orig: junctions to the BA12 folders (read only; remove a junction with rmdir, never
                                   with a recursive delete, which would empty the BA12 folder)
  rhino/ba12_to_rhino.json       copied (same frame)
usage: tools_sym_ba_write.py <sym_ba.npz> <new-ba-dir>"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools_sym_ba import R2q

BA = Path("work-rs-data2/control-mesh-ba12")


def main():
    S = np.load(sys.argv[1], allow_pickle=False)
    out = Path(sys.argv[2])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    (out / "realityscan/input").mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in S["names"]]
    pose = {n.casefold(): (S["R"][i], S["C"][i], S["F"][i]) for i, n in enumerate(names)}
    inp = BA / "realityscan/input"
    lines = open(inp / "images.txt", encoding="utf-8").read().splitlines()
    head = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    cam_of, new_body, img = {}, [], {}
    for h, pl in zip(body[0::2], body[1::2]):
        q = h.split(maxsplit=9)
        name = q[9].strip()
        R, C, F = pose[name.casefold()]
        t = -R @ C
        qv = R2q(R)
        if qv[0] < 0:
            qv = -qv
        new_body += [" ".join([q[0]] + [repr(float(v)) for v in qv] + [repr(float(v)) for v in t] + [q[8], name]), pl]
        cam_of[q[8]] = F
        img[int(q[0])] = (R, t, pl)
    with open(out / "realityscan/input/images.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + new_body) + "\n")
    cams = {}
    with open(out / "realityscan/input/cameras.txt", "w", encoding="utf-8", newline="\n") as f:
        for l in open(inp / "cameras.txt", encoding="utf-8").read().splitlines():
            if l.startswith("#") or not l.strip():
                f.write(l + "\n"); continue
            p = l.split()
            if p[0] in cam_of:
                p[4], p[5] = repr(float(cam_of[p[0]][0])), repr(float(cam_of[p[0]][1]))
            cams[p[0]] = [float(v) for v in p[4:8]]
            f.write(" ".join(p) + "\n")
    print(f"wrote {len(new_body) // 2} poses and {len(cams)} cameras", flush=True)
    # ties: re-triangulate with the new cameras
    camid = {}
    p2d = {}
    for h, pl in zip(new_body[0::2], new_body[1::2]):
        q = h.split(maxsplit=9)
        iid = int(q[0]); camid[iid] = q[8]
        a = np.array(pl.split(), float).reshape(-1, 3) if pl.strip() else np.zeros((0, 3))
        p2d[iid] = a
    rows = []
    obs_p, obs_i, obs_uv = [], [], []
    for l in open(inp / "points3D.txt", encoding="utf-8"):
        if l.startswith("#"):
            rows.append(l.rstrip("\n")); continue
        p = l.split()
        k = len(rows)
        rows.append(p)
        tr = np.array(p[8:], int).reshape(-1, 2)
        for iid, j in tr:
            if iid in p2d and j < len(p2d[iid]):
                obs_p.append(k); obs_i.append(iid); obs_uv.append(p2d[iid][j, :2])
    obs_p, obs_i, obs_uv = np.array(obs_p), np.array(obs_i), np.array(obs_uv)
    Rm = np.array([img[i][0] for i in obs_i]); tm = np.array([img[i][1] for i in obs_i])
    K = np.array([cams[camid[i]] for i in obs_i])      # fx fy cx cy
    pts = {k: np.array([float(v) for v in rows[k][1:4]]) for k in set(obs_p.tolist())}
    keys = np.array(sorted(pts)); pos = {k: j for j, k in enumerate(keys)}
    X = np.array([pts[k] for k in keys]); X0 = X.copy()
    oj = np.array([pos[k] for k in obs_p])
    for it in range(12):
        Xc = np.einsum("nij,nj->ni", Rm, X[oj]) + tm
        z = np.maximum(Xc[:, 2], 0.5)
        uv = K[:, :2] * Xc[:, :2] / z[:, None] + K[:, 2:]
        r = uv - obs_uv
        e2 = (r * r).sum(1); w = 1 / (1 + e2 / 2.25)
        J = np.zeros((len(oj), 2, 3))
        J[:, 0, 0] = K[:, 0] / z; J[:, 0, 2] = -K[:, 0] * Xc[:, 0] / z ** 2
        J[:, 1, 1] = K[:, 1] / z; J[:, 1, 2] = -K[:, 1] * Xc[:, 1] / z ** 2
        J = J @ Rm
        H = np.zeros((len(X), 3, 3)); g = np.zeros((len(X), 3))
        np.add.at(H, oj, w[:, None, None] * np.einsum("nki,nkj->nij", J, J))
        np.add.at(g, oj, w[:, None] * np.einsum("nki,nk->ni", J, r))
        dX = -np.linalg.solve(H + 1e-6 * np.eye(3), g[..., None])[..., 0]
        dX[np.linalg.norm(dX, axis=1) > 2.0] = 0
        X = X + dX
    Xc = np.einsum("nij,nj->ni", Rm, X[oj]) + tm
    uv = K[:, :2] * Xc[:, :2] / np.maximum(Xc[:, 2], 0.5)[:, None] + K[:, 2:]
    err = np.sqrt(((uv - obs_uv) ** 2).sum(1))
    merr = np.bincount(oj, err, len(X)) / np.maximum(np.bincount(oj, None, len(X)), 1)
    bad = np.linalg.norm(X - X0, axis=1) > 1.5
    X[bad] = X0[bad]
    mv = np.linalg.norm(X - X0, axis=1)
    print(f"ties: {len(X)} re-triangulated, move median {np.median(mv) * 100:.1f} cm p90 {np.percentile(mv, 90) * 100:.1f}, "
          f"{bad.sum()} kept (diverged); error median {np.median(merr):.2f} px", flush=True)
    with open(out / "realityscan/input/points3D.txt", "w", encoding="utf-8", newline="\n") as f:
        for k, p in enumerate(rows):
            if isinstance(p, str):
                f.write(p + "\n"); continue
            if k in pos:
                j = pos[k]
                p = [p[0]] + [repr(float(v)) for v in X[j]] + p[4:7] + [f"{merr[j]:.4f}"] + p[8:]
            f.write(" ".join(p) + "\n")
    # control points
    lab = [str(v) for v in S["plabel"]]; kind = S["pkind"]
    cp = {lab[i]: S["X"][i] for i in range(len(lab)) if kind[i] == 1}
    rs = list(csv.DictReader(open(BA / "ba-points.csv", encoding="utf-8")))
    n = 0
    for r in rs:
        if r["point"] in cp:
            r["x"], r["y"], r["z"] = (f"{v:.4f}" for v in cp[r["point"]]); n += 1
    with open(out / "ba-points.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0].keys())); w.writeheader(); w.writerows(rs)
    print(f"ba-points.csv: {n} control points from the solve", flush=True)
    (out / "rhino").mkdir(exist_ok=True)
    shutil.copy(BA / "rhino/ba12_to_rhino.json", out / "rhino/ba12_to_rhino.json")
    for d in ("dense/images", "fusion-masks-orig"):
        link = out / d
        link.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link.resolve()), str((BA / d).resolve())], check=True,
                       stdout=subprocess.DEVNULL)
    (out / "README.txt").write_text(__doc__, encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
