"""Mirror-symmetric re-adjustment of the BA12 cameras (2026-12-19).

The BA12 cameras put the outer midship surfaces of Turva ~25-38 cm further from y = 0 on port than on starboard (hull at
x 40-65: port |y| 9.2, stbd 8.85), while the inner faces, bow and stern are symmetric. Every photo source agrees within its
side (leave-one-source-out < 1 cm), so it is a soft mode of the camera network, not one bad video.

This re-solves per-photo pose corrections (rotation, centre, focal scale) together with the 3D points, from:
  * automatic points (tools_auto_points.py obs, PINHOLE pixels of the undistorted photos),
  * the user's control-point clicks (original photos, SIMPLE_RADIAL seed cameras -> PINHOLE pixels),
  * BA12 tie points (realityscan/input points3D/images),
plus mirror constraints: the user's mirror pairs (x, -y, z) and port/stbd automatic-point pairs on the outer hull and
walls (|y_port| = |y_stbd| at the same x, z). Robust (Cauchy) pixel loss, weak priors keep the cameras near BA12.
With --no-sym the same solve runs without the mirror terms (reference: how much the photos object to symmetry).

usage: tools_sym_ba.py <out-dir> [--no-sym] [--no-ties] [--iters N] [--write-ba <new BA folder>]
"""
import argparse
import collections
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tools_sil_eval import read_cameras
from step4_anchored_ba import ascii_name

BA = Path("work-rs-data2/control-mesh-ba12")
AUTO = Path("work-rs-data2/auto_points/auto_all25.csv")
CLICKS = Path("work-rs-data2/points_tool/clicks_manual.csv")
TRUST = Path("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt")
WRONG = Path("work-rs-data2/cameras_wrong_user.txt")
# user mirror pairs that are real mirrors (bow pairs 27/31, 28/30, anchor pockets 58-61, 68/69, 33/34 left out)
PAIRS = [(0, 5), (1, 6), (3, 7), (4, 8), (13, 14), (12, 11), (9, 10), (19, 22), (21, 20), (39, 40), (16, 15), (44, 46),
         (36, 37), (38, 41), (17, 18), (48, 47), (24, 32), (53, 54), (55, 56), (77, 78), (79, 80), (62, 63), (65, 66)]
BOX_LO, BOX_HI = np.array([0.0, -13.0, 4.6]), np.array([104.0, 13.0, 40.0])


def src(name):
    m = re.match(r"(.+?)_s\d{3}_\d{4}\.", name)
    return m.group(1) if m else name.rsplit(".", 1)[0]


def excluded_names():
    out = set()
    root = Path("work-rs-data2")
    for p in root.rglob("*"):
        if p.is_file() and any(part.casefold() in ("do not use", "_doubles", "unplaced") for part in p.parts):
            out.add(p.name.casefold())
    return out


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def rodrigues(w):
    """(N,3) rotation vectors -> (N,3,3), differentiable, safe at 0."""
    th2 = (w * w).sum(-1, keepdim=True)
    th2c = th2.clamp_min(1e-12)             # the unused branch of torch.where must keep a finite value and gradient
    th = torch.sqrt(th2c)
    K = torch.zeros(w.shape[0], 3, 3, dtype=w.dtype, device=w.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -w[:, 2], w[:, 1], w[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -w[:, 0], -w[:, 1], w[:, 0]
    a = torch.where(th2 > 1e-12, torch.sin(th) / th, 1 - th2 / 6)[..., None]
    b = torch.where(th2 > 1e-12, (1 - torch.cos(th)) / th2c, 0.5 - th2 / 24)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + a * K + b * (K @ K)


def load(o):
    t0 = time.time()
    bad = excluded_names() | {l.strip().casefold() for l in open(WRONG, encoding="utf-8") if l.strip()}
    drop = {l.split("\t")[0].casefold() for l in open(TRUST, encoding="utf-8") if "\t" in l and float(l.split("\t")[1]) > 0.6}
    cams = [c for c in read_cameras(BA)]
    for c in cams:
        c["use"] = c["name"].casefold() not in bad and c["name"].casefold() not in drop
    cidx = {c["name"].casefold(): i for i, c in enumerate(cams)}
    print(f"{len(cams)} cameras, {sum(not c['use'] for c in cams)} without observations (user-flagged wrong, excluded "
          f"folders, photo-trust drop)", flush=True)
    obs_cam, obs_pt, obs_uv, obs_kind = [], [], [], []      # kind 0 auto, 1 click, 2 tie
    pts, pkind, plabel = [], [], []
    # automatic points
    rows = list(csv.DictReader(open(o.auto, encoding="utf-8")))
    for r in rows:
        k = len(pts)
        pts.append([float(r[a]) for a in "xyz"]); pkind.append(0); plabel.append(r["point"])
        for ob in r["obs"].split(";"):
            n, uv = ob.split("@")
            i = cidx.get(n.casefold())
            if i is None or not cams[i]["use"]:
                continue
            u, v = map(float, uv.split(","))
            obs_cam.append(i); obs_pt.append(k); obs_uv.append((u, v)); obs_kind.append(0)
    n_auto = len(pts)
    # user clicks -> PINHOLE pixels through the SIMPLE_RADIAL seed cameras (same poses)
    scam = {}
    for l in open(BA / "seed/cameras.txt", encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        q = l.split(); scam[int(q[0])] = [float(v) for v in q[4:]]
    seedcam = {}
    for l in open(BA / "seed/images.txt", encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        q = l.split(maxsplit=9)
        if len(q) >= 10 and q[8].isdigit() and int(q[8]) in scam:
            seedcam[q[9].strip().casefold()] = scam[int(q[8])]
    bp = {}
    for r in csv.DictReader(open(BA / "ba-points.csv", encoding="utf-8")):
        if r["x"] not in ("", "nan"):
            bp[r["point"]] = [float(r[a]) for a in "xyz"]
    cpk = {}
    n_click = 0
    for r in csv.reader(open(CLICKS, encoding="utf-8")):
        if len(r) < 4 or r[1] not in bp:
            continue
        n = ascii_name(r[0].replace("\\", "/").rsplit("/", 1)[-1]).casefold()
        i = cidx.get(n)
        if i is None or not cams[i]["use"] or n not in seedcam:
            continue
        f, cx, cy, kk = seedcam[n]
        ad, bd = (float(r[2]) - cx) / f, (float(r[3]) - cy) / f
        a, b = ad, bd
        for _ in range(20):
            r2 = a * a + b * b; a, b = ad / (1 + kk * r2), bd / (1 + kk * r2)
        c = cams[i]
        if r[1] not in cpk:
            cpk[r[1]] = len(pts); pts.append(bp[r[1]]); pkind.append(1); plabel.append(r[1])
        obs_cam.append(i); obs_pt.append(cpk[r[1]]); obs_uv.append((c["fx"] * a + c["cx"], c["fy"] * b + c["cy"])); obs_kind.append(1)
        n_click += 1
    n_cp = len(cpk)
    # BA ties
    n_tie = 0
    if not o.no_ties:
        inp = BA / "realityscan/input"
        lines = [l for l in open(inp / "images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
        p2d = {}
        for h, pl in zip(lines[0::2], lines[1::2]):
            q = h.split(maxsplit=9)
            if len(q) < 10:
                continue
            i = cidx.get(q[9].strip().casefold())
            if i is None or not cams[i]["use"]:
                continue
            a = np.array(pl.split(), float).reshape(-1, 3) if pl.strip() else np.zeros((0, 3))
            a = a[a[:, 2] >= 0]
            for (u, v, pid) in a:
                p2d.setdefault(int(pid), []).append((i, u, v))
        rng = np.random.default_rng(0)
        cand = []
        for line in open(inp / "points3D.txt", encoding="utf-8"):
            if line.startswith("#"):
                continue
            p = line.split()
            X = np.array([float(v) for v in p[1:4]])
            if float(p[7]) > o.tie_err or not (np.all(X > BOX_LO) and np.all(X < BOX_HI)):
                continue
            ob = p2d.get(int(p[0]), [])
            if len({i for i, _, _ in ob}) < 3:
                continue
            cand.append((X, ob))
        if len(cand) > o.max_ties:
            cand = [cand[j] for j in np.sort(rng.choice(len(cand), o.max_ties, replace=False))]
        for X, ob in cand:
            k = len(pts); pts.append(list(X)); pkind.append(2); plabel.append("tie")
            for i, u, v in ob:
                obs_cam.append(i); obs_pt.append(k); obs_uv.append((u, v)); obs_kind.append(2); n_tie += 1
    print(f"points: {n_auto} automatic, {n_cp} control points, {len(pts) - n_auto - n_cp} ties; observations: "
          f"{sum(k == 0 for k in obs_kind)} automatic, {n_click} clicks, {n_tie} ties ({time.time() - t0:.0f} s)", flush=True)
    return cams, np.array(pts), np.array(pkind), plabel, np.array(obs_cam), np.array(obs_pt), np.array(obs_uv), np.array(obs_kind), rows, cpk


def sym_pairs(P, pkind, plabel, cpk):
    """User mirror pairs (index a, b) and automatic outer-wall pairs (one partner per point)."""
    cp_pairs = [(cpk[f"point {a}"], cpk[f"point {b}"]) for a, b in PAIRS if f"point {a}" in cpk and f"point {b}" in cpk]
    A = np.flatnonzero(pkind == 0)
    sel = A[(np.abs(P[A, 1]) > 7.5) & (P[A, 0] > 30) & (P[A, 0] < 72)]
    port, stbd = sel[P[sel, 1] > 0], sel[P[sel, 1] < 0]
    used, au = set(), []
    for i in port[np.argsort(P[port, 0])]:
        k = stbd[(np.abs(P[stbd, 0] - P[i, 0]) < 1.0) & (np.abs(P[stbd, 2] - P[i, 2]) < 0.3) & (np.abs(-P[stbd, 1] - P[i, 1]) < 0.6)]
        k = [j for j in k if j not in used]
        if not k:
            continue
        j = min(k, key=lambda j: abs(P[j, 0] - P[i, 0]) + 2 * abs(P[j, 2] - P[i, 2]))
        used.add(j); au.append((i, j))
    return np.array(cp_pairs, int).reshape(-1, 2), np.array(au, int).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--auto", default=str(AUTO))
    ap.add_argument("--no-sym", action="store_true")
    ap.add_argument("--no-ties", action="store_true")
    ap.add_argument("--max-ties", type=int, default=60000)
    ap.add_argument("--tie-err", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--px-scale", type=float, default=1.5, help="Cauchy scale (px of a 1920 px wide photo)")
    ap.add_argument("--w-tie", type=float, default=0.5)
    ap.add_argument("--sig-rot", type=float, default=5e-3)
    ap.add_argument("--sig-c", type=float, default=2.0)
    ap.add_argument("--sig-f", type=float, default=0.05)
    ap.add_argument("--sig-cp", type=float, default=0.02, help="mirror pairs of user points: precision (m)")
    ap.add_argument("--sig-auto", type=float, default=0.03, help="port/stbd automatic pairs: precision (m)")
    ap.add_argument("--w-sym", type=float, default=1.0)
    ap.add_argument("--gpu-frac", type=float, default=0.15)
    o = ap.parse_args()
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    cams, P0, pkind, plabel, oc, op, ouv, ok, rows, cpk = load(o)
    cpp, aup = sym_pairs(P0, pkind, plabel, cpk)
    print(f"mirror terms: {len(cpp)} user pairs, {len(aup)} automatic outer-wall pairs" + (" (OFF: --no-sym)" if o.no_sym else ""), flush=True)
    D = dict(dtype=torch.float64, device=dev)
    R0 = torch.tensor(np.array([c["R"] for c in cams]), **D)
    C0 = torch.tensor(np.array([-c["R"].T @ c["t"] for c in cams]), **D)
    F0 = torch.tensor(np.array([[c["fx"], c["fy"]] for c in cams]), **D)
    PP = torch.tensor(np.array([[c["cx"], c["cy"]] for c in cams]), **D)
    WS = torch.tensor(np.array([1920.0 / c["w"] for c in cams]), **D)     # px -> px of a 1920-wide photo
    oc_t, op_t = torch.tensor(oc, device=dev), torch.tensor(op, device=dev)
    uv_t = torch.tensor(ouv, **D)
    wk = torch.tensor(np.where(ok == 2, o.w_tie, 1.0), **D)
    Pt0 = torch.tensor(P0, **D)
    # unknowns in scaled units: rotation mrad, centre dm, focal %, points cm
    th_r = torch.zeros(len(cams), 3, **D, requires_grad=True)
    th_c = torch.zeros(len(cams), 3, **D, requires_grad=True)
    th_f = torch.zeros(len(cams), 1, **D, requires_grad=True)
    th_p = torch.zeros(len(P0), 3, **D, requires_grad=True)
    cpp_t, aup_t = torch.tensor(cpp, device=dev), torch.tensor(aup, device=dev)
    M = torch.tensor([1.0, -1.0, 1.0], **D)
    s2 = o.px_scale ** 2

    def parts(th_r, th_c, th_f, th_p):
        R = rodrigues(th_r * 1e-3) @ R0
        C = C0 + th_c * 0.1
        F = F0 * torch.exp(th_f * 0.01)
        X = Pt0 + th_p * 0.01
        Xc = torch.einsum("nij,nj->ni", R[oc_t], X[op_t] - C[oc_t])
        z = Xc[:, 2].clamp_min(0.5)
        uv = F[oc_t] * Xc[:, :2] / z[:, None] + PP[oc_t]
        r = (uv - uv_t) * WS[oc_t, None]
        return r, X

    def loss_fn(sym=True):
        r, X = parts(th_r, th_c, th_f, th_p)
        e2 = (r * r).sum(1)
        L = (wk * s2 * torch.log1p(e2 / s2)).sum()
        L = L + ((th_r * 1e-3 / o.sig_rot) ** 2).sum() + ((th_c * 0.1 / o.sig_c) ** 2).sum() + ((th_f * 0.01 / o.sig_f) ** 2).sum()
        if sym and not o.no_sym:      # Cauchy in units of sigma, cut-off 5 sigma: 2-3 cm precision, robust past ~10-15 cm
            if len(cpp):
                u2 = ((X[cpp_t[:, 0]] - X[cpp_t[:, 1]] * M) ** 2).sum(1) / o.sig_cp ** 2
                L = L + o.w_sym * (25 * torch.log1p(u2 / 25)).sum()
            if len(aup):
                u2 = (X[aup_t[:, 0], 1] + X[aup_t[:, 1], 1]) ** 2 / o.sig_auto ** 2
                L = L + o.w_sym * (25 * torch.log1p(u2 / 25)).sum()
        return L

    def report(tag):
        with torch.no_grad():
            r, X = parts(th_r, th_c, th_f, th_p)
            e = r.norm(dim=1).cpu().numpy(); Xn = X.cpu().numpy()
        line = f"[{tag}] reprojection (1920-px) median / p90:"
        s2_ = o.px_scale ** 2
        for k, nm in ((0, "auto"), (1, "clicks"), (2, "ties")):
            if (ok == k).any():
                cost = float((s2_ * np.log1p(e[ok == k] ** 2 / s2_)).sum())
                line += f"  {nm} {np.median(e[ok == k]):.2f} / {np.percentile(e[ok == k], 90):.2f} (cost {cost:.0f})"
        print(line, flush=True)
        if len(aup):
            d = (Xn[aup[:, 0], 1] + Xn[aup[:, 1], 1]) * 100
            xm = (Xn[aup[:, 0], 0] + Xn[aup[:, 1], 0]) / 2
            for a, b in ((30, 40), (40, 50), (50, 60), (60, 72)):
                k = (xm >= a) & (xm < b)
                if k.sum():
                    print(f"      outer pairs x {a}-{b}: port |y| - stbd |y| median {np.median(d[k]):+6.1f} cm  (n {k.sum()}),  "
                          f"port |y| {np.median(Xn[aup[k, 0], 1]):.3f}  stbd |y| {np.median(-Xn[aup[k, 1], 1]):.3f}", flush=True)
        for a, b in ((1, 6), (0, 5), (55, 56), (19, 22), (17, 18), (3, 7)):
            ia, ib = cpk.get(f"point {a}"), cpk.get(f"point {b}")
            if ia is not None and ib is not None:
                print(f"      CP {a}/{b}: y {Xn[ia, 1]:+.3f} / {Xn[ib, 1]:+.3f}  (|y| diff {(abs(Xn[ia, 1]) - abs(Xn[ib, 1])) * 100:+.1f} cm)", flush=True)
        return e, Xn

    e0, _ = report("start (BA12 cameras, given points)")
    # first triangulate points for the given cameras (cameras frozen), then solve everything
    for stage, params, iters, sym in (("points", [th_p], 400, False), ("all", [th_r, th_c, th_f, th_p], o.iters, True)):
        opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, history_size=50, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-12)
        def closure():
            opt.zero_grad(); L = loss_fn(sym); L.backward(); return L
        t0 = time.time()
        L = opt.step(closure)
        print(f"stage {stage}: loss {float(L.detach()):.1f} ({time.time() - t0:.0f} s)", flush=True)
        report(stage)
    with torch.no_grad():
        R = (rodrigues(th_r * 1e-3) @ R0).cpu().numpy(); C = (C0 + th_c * 0.1).cpu().numpy()
        F = (F0 * torch.exp(th_f * 0.01)).cpu().numpy(); X = (Pt0 + th_p * 0.01).cpu().numpy()
        dr = (th_r * 1e-3).norm(dim=1).cpu().numpy() * 1000; dc = (th_c * 0.1).cpu().numpy(); df = th_f[:, 0].cpu().numpy()
    # who moved: per source and side of the ship the camera is on
    print("camera corrections by source (median over its photos): |rotation| mrad, centre dx dy dz (cm), focal %", flush=True)
    by = collections.defaultdict(list)
    for i, c in enumerate(cams):
        if c["use"]:
            by[src(c["name"])].append(i)
    for s, ii in sorted(by.items(), key=lambda kv: -len(kv[1]))[:30]:
        ii = np.array(ii)
        print(f"   {s[:44]:44s} n {len(ii):3d}  cam y {np.median(C0.cpu().numpy()[ii, 1]):+7.1f}  rot {np.median(dr[ii]):5.2f}  "
              f"dC {np.median(dc[ii, 0]) * 100:+6.1f} {np.median(dc[ii, 1]) * 100:+6.1f} {np.median(dc[ii, 2]) * 100:+6.1f}  f {np.median(df[ii]):+5.2f}", flush=True)
    np.savez(out / "sym_ba.npz", names=np.array([c["name"] for c in cams]), R=R, C=C, F=F, use=np.array([c["use"] for c in cams]),
             X=X, pkind=pkind, plabel=np.array(plabel), P0=P0, dr=dr, dc=dc, df=df)
    # corrected automatic points (same rows, new x y z)
    with open(out / "auto_sym.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for k, r in enumerate(rows):
            r = dict(r); r["x"], r["y"], r["z"] = f"{X[k, 0]:.4f}", f"{X[k, 1]:.4f}", f"{X[k, 2]:.4f}"; w.writerow(r)
    print(f"wrote {out / 'sym_ba.npz'} and {out / 'auto_sym.csv'}", flush=True)


if __name__ == "__main__":
    main()
