"""Analyse one of the user's RealityScan saves from a copy (their files are only read).

    python tools_save_analyse.py <save-name> <tag>

<save-name> is work-rs-data2/gcp_curate3/<save-name>.rsproj. The project and its folder are
copied to gcp_curate3/<tag>_copy(.rsproj); from the copy RealityScan exports the control
point measurements, the selected model and the selected component's cameras (XMPs, moved
out of the image folders) into gcp_curate3/<tag>_out. Then prints:
  - components, aligned cameras per source folder/shot
  - per control point: clicks, aligned clicks, median/max reprojection error, worst clicks
Writes <tag>_out/cp_report.csv (point, image, u, v, err_px).
"""
import collections
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from step4_realityscan import RS_EXE
from tools_gcp_from_hull import project, read_cam

ROOT = Path(__file__).parent
W = ROOT / "work-rs-data2"
G = W / "gcp_curate3"
IMG_DIRS = [W / "input", W / "onboard_bow_all", W / "aerial_reardeck_all", W / "aerial_all", W / "useful_unused_photos"]


def copy_and_export(save, tag):
    src, cp, out = G / save, G / f"{tag}_copy", G / f"{tag}_out"
    for p in (cp, out):
        shutil.rmtree(p, ignore_errors=True)
        p.mkdir()
    for f in src.iterdir():
        if f.name != ".lock":
            shutil.copy(f, cp)
    t = (G / f"{save}.rsproj").read_text(encoding="utf-8").replace(f"{save}\\", f"{tag}_copy\\")
    (G / f"{tag}_copy.rsproj").write_text(t, encoding="utf-8")
    for d in IMG_DIRS:                      # exportXMP needs no xmp lying around
        assert not any(d.rglob("*.xmp")), f"xmp files already in {d}"
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-load", str(G / f"{tag}_copy.rsproj"),
           "-exportControlPointsMeasurements", str(out / "cp_measurements.csv"),
           "-exportSelectedModel", str(out / "model.obj"), str(ROOT / "rs_export_absolute.xml"),
           "-exportXMPForSelectedComponent", "-quit"]
    with open(out / "rs_log.txt", "w", encoding="utf-8", errors="replace") as f:
        print("RS exit", subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode, flush=True)
    cams = out / "cams"
    cams.mkdir(exist_ok=True)
    n = 0
    for d in IMG_DIRS:
        for x in d.rglob("*.xmp"):
            dst = cams / x.parent.relative_to(W)      # keep folders: an image can be in the project twice
            dst.mkdir(parents=True, exist_ok=True)
            x.replace(dst / x.name)
            n += 1
    print(n, "camera files moved to", cams, flush=True)
    return out


def Pmat(c, w, h):
    s = max(w, h)
    K = np.array([[c["f"] * s, 0, w / 2 + c["pp"][0] * s], [0, c["f"] * s, h / 2 + c["pp"][1] * s], [0, 0, 1]])
    return K @ np.c_[c["R"], -c["R"] @ c["C"]]


def triangulate(obs):
    A = []
    for _, u, v, c, w, h, P in obs:
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def errors(obs, X):
    e = []
    for _, u, v, c, w, h, P in obs:
        uu, vv, z = project(c, X[None], w, h)
        e.append(float(np.hypot(uu[0] - u, vv[0] - v)) if z[0] > 0 else 1e9)
    return np.array(e)


def robust(obs, tol=6.0, it=500):
    """RANSAC triangulation: (X, errors) with the most clicks within tol px."""
    rng = np.random.default_rng(0)
    best = (-1, None)
    for _ in range(it if len(obs) > 2 else 1):
        idx = rng.choice(len(obs), 2, replace=False)
        X = triangulate([obs[i] for i in idx])
        e = errors(obs, X)
        n = (e < tol).sum()
        if n > best[0]:
            best = (n, X)
    X = best[1]
    inl = [o for o, e in zip(obs, errors(obs, X)) if e < tol]
    if len(inl) >= 2:
        X = triangulate(inl)
    return X, errors(obs, X)


def analyse(save, out):
    t = (G / f"{save}.rsproj").read_text(encoding="utf-8")
    fs = re.findall(r'<input [^>]*?fileName="([^"]*)"', t)
    folder = {Path(f.replace("\\", "/")).stem: f.replace("\\", "/").rsplit("/", 1)[0].replace("../", "") for f in fs}
    print(len(fs), "inputs;", len(re.findall(r"<component ", t)), "components in project file")
    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        rel = x.relative_to(out / "cams").with_suffix("").as_posix()      # e.g. input/curate3/<stem>
        cams[rel] = read_cam(x)
    def key(path):
        q = Path(str(path).replace("\\", "/"))
        try:
            return q.relative_to(W.resolve()).with_suffix("").as_posix()
        except ValueError:
            parts = q.with_suffix("").as_posix().split("/work-rs-data2/")
            return parts[-1]
    ok = {k: c for k, c in cams.items() if c and c["f"] * 36 < 150}

    def grp(stem):
        f = folder.get(stem, "?")
        if f.startswith("input/") and f != "input/curate3":
            return f
        return f + ":" + re.sub(r"_\d{4}$", "", stem)
    tot = collections.Counter(grp(s) for s in folder)
    got = collections.Counter(grp(k.rsplit("/", 1)[1]) for k in ok)
    print("same image in two folders:", sum(1 for s in folder if sum(1 for k in ok if k.endswith("/" + s)) > 1),
          "aligned twice")
    print(f"\n{len(ok)} aligned cameras in the selected component ({len(cams)} exported)")
    print("aligned / in project, per source:")
    for k in sorted(tot, key=lambda k: (-tot[k])):
        print(f"  {got.get(k, 0):4d} / {tot[k]:4d}  {k}")

    M = collections.defaultdict(list)
    for r in csv.reader(open(out / "cp_measurements.csv", encoding="utf-8")):
        M[r[1].strip()].append((Path(r[0]), float(r[2]), float(r[3])))
    size, rep = {}, []
    print("\ncontrol points (RANSAC triangulation from aligned clicks):")
    for name in sorted(M, key=lambda n: int(n.split()[-1]) if n.split()[-1].isdigit() else 999):
        obs, unal = [], 0
        for p, u, v in M[name]:
            c = ok.get(key(p))
            if c is None:
                unal += 1
                rep.append([name, p.stem, u, v, ""])
                continue
            if p not in size:
                size[p] = Image.open(p).size
            w, h = size[p]
            obs.append((key(p).replace("aerial_reardeck_all/", "A:").replace("onboard_bow_all/", "B:").split("/")[-1], u, v, c, w, h, Pmat(c, w, h)))
        if len(obs) < 2:
            print(f"  {name:10s} {len(M[name]):3d} clicks, {len(obs)} aligned: cannot check")
            continue
        X, e = robust(obs)
        for o, ee in zip(obs, e):
            rep.append([name, o[0], o[1], o[2], f"{ee:.1f}"])
        bad = sorted([(o[0], int(min(ee, 99999))) for o, ee in zip(obs, e) if ee >= 6], key=lambda t: -t[1])
        print(f"  {name:10s} {len(M[name]):3d} clicks, {len(obs):3d} aligned | median {np.median(e):6.1f} px |"
              f" X {X.round(2)} | off>6px: {len(bad)} {bad[:4]}" + (f" | unaligned {unal}" if unal else ""))
    with open(out / "cp_report.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["point", "image", "u", "v", "err_px"]] + rep)
    mo = next(out.glob("model*.obj"), None)
    if mo:
        V = np.array([l.split()[1:4] for l in open(mo) if l.startswith("v ")], float)
        print(f"\nmodel {mo.name}: {len(V)} verts, box {V.min(0).round(1)} .. {V.max(0).round(1)}")


if __name__ == "__main__":
    save, tag = sys.argv[1], sys.argv[2]
    out = G / f"{tag}_out"
    if "--no-export" not in sys.argv:
        out = copy_and_export(save, tag)
    analyse(save, out)
