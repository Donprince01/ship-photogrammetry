"""Correct the run's cameras at one object (the DREGGEN crane) from points on it (2026-12-24).

Every photo gets a small correction that is only meant for the object: turn (3), zoom (1) and orbit about the object (2, the
view direction); the object's points are solved with them (small bundle adjustment). Points come from
  - tools_object_face.py matches (<object>/face_<name>.csv: lettering corners in ~180 photos),
  - hand picks (<object>/picks.json: {point: {photo: [u, v]}}, rectified px),
  - the user's clicks on the same point names in the points tool (original px -> rectified).
Photos without any point keep the run's camera and are listed as such. The object's place in the ship frame is the robust mean
over the sources (each video scene counts once).

usage (PYTHONPATH=.): python tools_object_align.py <object> [--faces stbd,port] [--no-clicks] [--hold point 95,point 96]
writes <object>/align.json (points, per-photo cameras) and align.csv"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import tools_object_masks as M

RUN = Path("work-rs-data2/shipsdf/run31")
TOOL = Path("work-rs-data2/points_tool")
SIG = np.array([1.0, 1.0, 0.02, 0.02, 0.020, 0.020])     # shift right/down (m, per source), roll, log zoom, orbit az/el (rad)


def rodr(w):
    return cv2.Rodrigues(np.asarray(w, np.float64))[0]


def orbit(q):
    """turn about z by q[0], then about the horizontal axis across the view by q[1] (small angles)"""
    return rodr([0, 0, q[0]]) @ rodr([q[1], 0, 0])


class Cam:
    """the run's camera with a correction p = [right m, down m, roll, log zoom, orbit az, orbit el] at the object centre X0"""

    def __init__(self, c, X0):
        self.c, self.X0 = c, X0
        self.R = c["R"] @ cv2.Rodrigues(-np.asarray(c["rot"], np.float64))[0]
        self.d = np.linalg.norm(c["C"] - X0); self.pxm = c["fx"] / self.d
        v = (X0 - c["C"]) / self.d; h = np.array([v[1], -v[0], 0.0]); h /= max(np.linalg.norm(h), 1e-9)      # horizontal axis across the view
        self.B = np.array([h, np.cross([0, 0, 1.0], h), [0, 0, 1.0]]).T                                          # orbit axes in ship frame

    def parts(self, p):
        W = rodr([-p[1] / self.d, p[0] / self.d, p[2]])
        Q = self.B @ orbit(p[4:]) @ self.B.T
        return W @ self.R, Q, np.exp(p[3])

    def project(self, X, p):
        R, Q, s = self.parts(p); q = ((X - self.X0) @ Q - (self.c["C"] - self.X0)) @ R.T
        return np.c_[self.c["fx"] * s * q[:, 0] / q[:, 2] + self.c["cx"], self.c["fy"] * s * q[:, 1] / q[:, 2] + self.c["cy"]]

    def result(self, p):
        """corrected world-to-camera rotation, centre and focal length"""
        R, Q, s = self.parts(p); return R @ Q.T, self.X0 + Q @ (self.c["C"] - self.X0), s


def observations(o, d, cams):
    """[(point, photo, u, v, sigma px)]"""
    obs = []
    extra = json.load(open(d / "face_accept.json", encoding="utf-8")) if (d / "face_accept.json").exists() else {}
    for fc in [f for f in o.faces.split(",") if f]:
        yes, no = set(extra.get(fc, {}).get("also", [])), set(extra.get(fc, {}).get("not", [])); n = 0
        for r in csv.DictReader(open(d / f"face_{fc}.csv", encoding="utf-8")):
            sc, co, pxm = float(r["score"]), float(r["core"]), float(r["px_per_m"])
            if r["photo"] in no or not (sc >= 0.75 or co >= 0.78 or r["photo"] in yes):
                continue
            sig = max(0.8, 0.02 * pxm) * (1.0 if max(sc, co) >= 0.85 else 1.8); n += 1
            for k in [k[:-2] for k in r if k.startswith("point") and k.endswith("_u")]:
                obs.append((k, r["photo"], float(r[k + "_u"]), float(r[k + "_v"]), sig))
        print(f"  {fc} face: {n} photos")
    if (d / "picks.json").exists():
        P = json.load(open(d / "picks.json", encoding="utf-8")); n = 0
        for k, v in P.items():
            for ph, uv in v.items():
                if ph in cams:
                    c = cams[ph]; pxm = c["fx"] / np.linalg.norm(c["C"] - np.array(o.centre)); n += 1
                    obs.append((k, ph, uv[0], uv[1], max(1.2, 0.03 * pxm)))
        print(f"  hand picks: {n} on {len(P)} points")
    if not o.no_clicks:
        from tools_points_cameras import ascii_name, rectify
        names = {ascii_name(n): n for n in cams}; n = 0
        labels = {k for k, *_ in obs} | {f"point {i}" for i in range(90, 200)}
        for row in csv.reader(open(TOOL / "clicks_manual.csv", encoding="utf-8-sig")):
            if len(row) >= 4 and row[1] in labels:
                ph = names.get(ascii_name(Path(row[0].replace("\\", "/")).name))
                if ph:
                    u, v = rectify(ph, float(row[2]), float(row[3])); c = cams[ph]; n += 1
                    obs.append((row[1], ph, u, v, max(1.0, 0.03 * c["fx"] / np.linalg.norm(c["C"] - np.array(o.centre)))))
        print(f"  the user's clicks: {n}")
    return obs


def solve(o, cams, obs, X, hold=()):
    X0 = np.array(o.centre); photos = sorted({p for k, p, *_ in obs if k not in hold}); pi = {p: i for i, p in enumerate(photos)}
    names = sorted({k for k, *_ in obs if k not in hold}); ki = {k: i for i, k in enumerate(names)}
    cam = [Cam(cams[p], X0) for p in photos]; scene = [M.scene_of(p) for p in photos]; cnt = Counter(scene)
    by = [[] for _ in photos]
    for k, p, u, v, s in obs:
        if k not in hold:
            by[pi[p]].append((ki[k], u, v, s))
    P = np.zeros((len(photos), 6)); XX = np.array([X[k] for k in names], float); X_start = XX.copy()
    nP, nX = 6 * len(photos), 3 * len(names); sig_shift = np.array([0.30 * np.sqrt(cnt[s]) for s in scene])
    for it in range(o.iters):
        H, g = np.zeros((nP + nX, nP + nX)), np.zeros(nP + nX); cost = 0
        for i, c in enumerate(cam):
            idx = np.array([b[0] for b in by[i]]); uv = np.array([b[1:3] for b in by[i]]); sg = np.array([b[3] for b in by[i]])
            f0 = c.project(XX[idx], P[i]); r = (uv - f0) / sg[:, None]
            w = 1 / (1 + (r ** 2).sum(1) / 9.0); cost += float((9 * np.log1p((r ** 2).sum(1) / 9.0)).sum())           # Cauchy, 3 sigma
            J = np.zeros((len(idx), 2, 6)); e = np.array([.01, .01, 1e-3, 1e-3, 1e-3, 1e-3])
            for k in range(6):
                q = P[i].copy(); q[k] += e[k]; J[:, :, k] = (c.project(XX[idx], q) - f0) / e[k] / sg[:, None]
            K = np.zeros((len(idx), 2, 3))
            for k in range(3):
                Y = XX[idx].copy(); Y[:, k] += .01; K[:, :, k] = (c.project(Y, P[i]) - f0) / .01 / sg[:, None]
            a = slice(6 * i, 6 * i + 6)
            H[a, a] += np.einsum("n,nri,nrj->ij", w, J, J); g[a] += np.einsum("n,nri,nr->i", w, J, r)
            for n, j in enumerate(idx):
                b = slice(nP + 3 * j, nP + 3 * j + 3); m = w[n] * J[n].T @ K[n]
                H[a, b] += m; H[b, a] += m.T; H[b, b] += w[n] * K[n].T @ K[n]; g[b] += w[n] * K[n].T @ r[n]
            s = SIG.copy(); s[:2] = sig_shift[i]; rs = P[i] / s; wp = np.ones(6)
            wp[:2] = 1 / (1 + (rs[:2] ** 2).sum()); wp[3:] = 1 / (1 + (rs[3:] ** 2).sum() / 9)                         # heavy tails: a few cameras are far off
            H[a, a] += np.diag(wp / s ** 2); g[a] -= wp * P[i] / s ** 2
        flat = o.flat                                                                                                  # corners of one face share their y
        for grp in flat:
            j = [ki[k] for k in grp if k in ki]
            for u in j:
                for v in j:
                    H[nP + 3 * u + 1, nP + 3 * v + 1] += ((u == v) - 1 / len(j)) / 0.01 ** 2; g[nP + 3 * u + 1] -= ((u == v) - 1 / len(j)) * XX[v, 1] / 0.01 ** 2
        for ka, kb, ax, sg in o.ties:                                                                                  # the same place on both sides of the object
            if ka in ki and kb in ki:
                a, b = nP + 3 * ki[ka] + "xyz".index(ax), nP + 3 * ki[kb] + "xyz".index(ax); r_ = XX[ki[ka], "xyz".index(ax)] - XX[ki[kb], "xyz".index(ax)]; w_ = 1 / sg ** 2
                H[a, a] += w_; H[b, b] += w_; H[a, b] -= w_; H[b, a] -= w_; g[a] -= w_ * r_; g[b] += w_ * r_
        H[np.arange(nP, nP + nX), np.arange(nP, nP + nX)] += 1 / 1.0 ** 2; g[nP:] -= (XX - X_start).ravel() / 1.0 ** 2
        dx = np.linalg.solve(H, g); P += dx[:nP].reshape(-1, 6); XX += dx[nP:].reshape(-1, 3)
        if np.abs(dx).max() < 1e-4:
            break
    cov = np.linalg.inv(H); sd = np.sqrt(np.diag(cov))[nP:].reshape(-1, 3)
    return photos, cam, P, dict(zip(names, XX)), dict(zip(names, sd))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("object"); ap.add_argument("--faces", default="stbd,port"); ap.add_argument("--no-clicks", action="store_true")
    ap.add_argument("--no-ties", action="store_true", help="without points_start.json \"ties\" (the same place seen on both sides)")
    ap.add_argument("--hold", default="", help="points left out of the solve and predicted instead (a check)")
    ap.add_argument("--iters", type=int, default=20); ap.add_argument("--out", default="align")
    o = ap.parse_args()
    d, _ = M.load_object(o.object); start = json.load(open(d / "points_start.json", encoding="utf-8"))
    o.centre, o.flat, o.ties = start["centre"], start.get("flat", []), [] if o.no_ties else start.get("ties", [])
    cams = {c["name"]: c for c in M.cameras(RUN)[0]}; X = {k: np.array(v, float) for k, v in start["points"].items()}
    obs = observations(o, d, cams); obs = [b for b in obs if b[0] in X]
    hold = {f"point {h.strip().split()[-1]}" for h in o.hold.split(",") if h.strip()}
    photos, cam, P, XX, sd = solve(o, cams, obs, X, hold); pi = {p: i for i, p in enumerate(photos)}
    err = defaultdict(list); before = defaultdict(list)
    for k, p, u, v, s in obs:
        if k in hold or p not in pi:
            continue
        i = pi[p]; e = cam[i].project(XX[k][None], P[i])[0] - (u, v); b = cam[i].project(XX[k][None], np.zeros(6))[0] - (u, v)
        err[p].append(np.hypot(*e)); before[p].append(np.hypot(*b))
    e = np.concatenate([np.array(v) / cam[pi[p]].pxm for p, v in err.items()]); b = np.concatenate([np.array(v) / cam[pi[p]].pxm for p, v in before.items()])
    px = np.concatenate([np.array(v) for v in err.values()])
    print(f"{len(photos)} photos, {len(XX)} points: error on the object before {np.median(b) * 100:.0f} cm (p90 {np.percentile(b, 90) * 100:.0f}), "
          f"after {np.median(e) * 100:.1f} cm (p90 {np.percentile(e, 90) * 100:.1f}) = {np.median(px):.2f} px (p90 {np.percentile(px, 90):.2f})")
    for k in sorted(XX, key=lambda k: int(k.split()[1])):
        n = sum(1 for q in obs if q[0] == k)
        print(f"  {k:10s} x {XX[k][0]:7.3f} y {XX[k][1]:7.3f} z {XX[k][2]:7.3f}  +- {sd[k][0] * 100:.1f} {sd[k][1] * 100:.1f} {sd[k][2] * 100:.1f} cm  ({n} photos), moved {np.round((XX[k] - X[k]) * 100, 0).astype(int)} cm")
    for ka, kb, ax, sg in o.ties:
        if ka in XX and kb in XX:
            print(f"  tie {ax}: {ka} - {kb} = {(XX[ka] - XX[kb])['xyz'.index(ax)] * 100:+.1f} cm (allowed {sg * 100:.0f})")
    s = {n: np.median(np.abs(P[:, i])) for i, n in enumerate(("right", "down", "roll", "zoom", "orbit az", "orbit el"))}
    print("  median correction: " + ", ".join(f"{n} {v * (100 if i < 2 else 57.3 if i != 3 else 100):.1f} {'cm' if i < 2 else '%' if i == 3 else 'deg'}" for i, (n, v) in enumerate(s.items())))
    if hold:                                       # triangulate the held-out points with the corrected and the original cameras
        for k in sorted(hold):
            q = [(pi[p], np.array([u, v])) for kk, p, u, v, _ in obs if kk == k and p in pi]
            if len(q) < 2:
                print(f"  held out {k}: seen in {len(q)} corrected photos"); continue
            for name, on in (("run cameras", 0.0), ("corrected", 1.0)):
                Y = X[k].copy()
                for _ in range(30):
                    J, r = [], []
                    for i, uv in q:
                        f0 = cam[i].project(Y[None], P[i] * on)[0]; J.append(np.array([(cam[i].project((Y + dd)[None], P[i] * on)[0] - f0) / 1e-3 for dd in np.eye(3) * 1e-3]).T / cam[i].pxm); r.append((uv - f0) / cam[i].pxm)
                    J, r = np.vstack(J + [np.eye(3) * 1e-3]), np.concatenate(r + [np.zeros(3)]); st = np.linalg.lstsq(J, r, rcond=None)[0]; Y += st
                    if np.abs(st).max() < 1e-6:
                        break
                res = np.array([np.hypot(*(cam[i].project(Y[None], P[i] * on)[0] - uv)) / cam[i].pxm for i, uv in q])
                print(f"  held out {k} ({len(q)} photos), {name:12s}: rms {np.sqrt((res ** 2).mean()) * 100:5.1f} cm, worst {res.max() * 100:5.1f} cm at {np.round(Y, 2)}")
    out = dict(centre=o.centre, points={k: [float(a) for a in v] for k, v in XX.items()}, sd_m={k: [float(a) for a in v] for k, v in sd.items()}, cams={})
    with open(d / f"{o.out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["photo", "scene", "px_per_m", "right_m", "down_m", "roll_deg", "zoom", "orbit_az_deg", "orbit_el_deg", "points", "before_cm", "after_cm"])
        for p, i in pi.items():
            R, C, sc = cam[i].result(P[i])
            out["cams"][p] = dict(R=R.tolist(), C=C.tolist(), zoom=float(sc), after_m=float(np.median(err[p]) / cam[i].pxm), shift_m=float(np.hypot(*P[i, :2])))
            w.writerow([p, M.scene_of(p), round(cam[i].pxm, 1)] + [round(float(v), 3) for v in (P[i, 0], P[i, 1], np.degrees(P[i, 2]), sc, np.degrees(P[i, 4]), np.degrees(P[i, 5]))]
                       + [len(err[p]), round(float(np.median(before[p]) / cam[i].pxm * 100), 1), round(float(np.median(err[p]) / cam[i].pxm * 100), 1)])
    json.dump(out, open(d / f"{o.out}.json", "w"), indent=0)
    print(f"wrote {d / (o.out + '.json')} and .csv")


if __name__ == "__main__":
    main()
