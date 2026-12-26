"""Give the points tool the run's cameras, so its predicted markers land close to the right spot (2026-12-24).

The points tool (work-rs-data2/points_tool) draws predictions on the ORIGINAL photos with
  x_cam = R (X - C), u = f x/z (1 + k1 r2) + cx, v = f y/z (1 + k1 r2) + cy    (X in Rhino metres)
and used cameras of 2026-12-05 (before the BA runs). Here every usable photo of the run gets the camera the run uses:
  - BA12 rectified photos (PINHOLE) + the run's camera overrides + its small per-photo rotations;
  - the original photo is reached through BA12's lens model (SIMPLE_RADIAL in <ba>/sparse/cameras.bin, on the staged
    copy; the by_angle original may be larger): f, cx, cy, k1 are fitted on a pixel grid;
  - poses go to the Rhino frame with <ba>/rhino/ba12_to_rhino.json.
Photos the run does not use keep their old camera.

check: project BA12's solved points (ba-points.csv) into the photos and compare with the user's clicks.
write: old cameras_merged.json to C:/Projects/Archive, then the new file (refuses while the points tool runs).

usage (PYTHONPATH=.): python tools_points_cameras.py check | write
"""
import csv
import json
import re
import shutil
import struct
import subprocess
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import tools_object_masks as M
import tools_shipsdf as T
from tools_sil_eval import read_cameras

ROOT = Path(__file__).resolve().parent
TOOL = ROOT / "work-rs-data2/points_tool"
BA = ROOT / "work-rs-data2/control-mesh-ba12"
RUN = ROOT / "work-rs-data2/shipsdf/run31"
ARCHIVE = Path("C:/Projects/Archive")


def ascii_name(name):
    """photo name as the BA copies have it: non-ASCII letters (päivän) became underscores"""
    return re.sub(r"[^\x00-\x7f]", "_", unicodedata.normalize("NFC", name)).casefold()


def read_colmap_cameras(path):
    """camera_id -> (w, h, params) of SIMPLE_RADIAL cameras in a COLMAP cameras.bin"""
    out = {}
    b = open(path, "rb").read()
    n, = struct.unpack_from("<Q", b, 0); p = 8
    for _ in range(n):
        cid, model, w, h = struct.unpack_from("<iiQQ", b, p); p += 24
        if model != 2:
            raise ValueError(f"camera {cid}: model {model}, expected SIMPLE_RADIAL")
        out[cid] = (w, h, struct.unpack_from("<4d", b, p)); p += 32
    return out


def read_colmap_images(path):
    """name -> (R, t, camera_id) of a COLMAP images.bin"""
    from tools_sil_eval import qvec2rot
    out = {}
    b = open(path, "rb").read()
    n, = struct.unpack_from("<Q", b, 0); p = 8
    for _ in range(n):
        _, *q = struct.unpack_from("<i4d", b, p); p += 36
        t = struct.unpack_from("<3d", b, p); p += 24
        cid, = struct.unpack_from("<i", b, p); p += 4
        e = b.index(b"\0", p); name = b[p:e].decode("utf-8"); p = e + 1
        m, = struct.unpack_from("<Q", b, p); p += 8 + m * 24
        out[name] = (qvec2rot(q), np.array(t), cid)
    return out


def fit(xn, uv, p0):
    """f, cx, cy, k1 with u = f x (1 + k1 r2) + cx, v = f y (1 + k1 r2) + cy (Gauss-Newton)"""
    p = np.array(p0, float); r2 = (xn ** 2).sum(1)
    for _ in range(50):
        f, cx, cy, k = p; d = 1 + k * r2
        r = np.r_[f * xn[:, 0] * d + cx - uv[:, 0], f * xn[:, 1] * d + cy - uv[:, 1]]
        J = np.c_[np.r_[xn[:, 0] * d, xn[:, 1] * d], np.r_[np.ones(len(xn)), np.zeros(len(xn))],
                  np.r_[np.zeros(len(xn)), np.ones(len(xn))], np.r_[f * xn[:, 0] * r2, f * xn[:, 1] * r2]]
        dp = np.linalg.lstsq(J, -r, rcond=None)[0]; p += dp
        if np.abs(dp).max() < 1e-9 * max(1, abs(f)):
            break
    return p, np.hypot(r[:len(xn)], r[len(xn):]).max()


@lru_cache(maxsize=1)
def lenses():
    """rectified photo name -> (original path, scale of the original over the staged copy, BA12 lens, rectified pinhole)"""
    sys.path.insert(0, str(TOOL))
    import points_tool as P
    by_name = {ascii_name(ph.path.name): ph.path for ph in P.catalog()[0].values()}
    colcam, colimg = read_colmap_cameras(BA / "sparse/cameras.bin"), read_colmap_images(BA / "sparse/images.bin")
    out = {}
    for c in read_cameras(BA):
        path = by_name.get(ascii_name(c["name"]))
        if path is not None and c["name"] in colimg:
            ws, hs, lens = colcam[colimg[c["name"]][2]]
            out[c["name"]] = (path, Image.open(path).size[0] / ws, lens, (c["fx"], c["fy"], c["cx"], c["cy"]))
    return out


def rectify(name, u, v):
    """pixel of the original photo (a click in the points tool) -> pixel of BA12's rectified photo"""
    _, sc, (f, cx, cy, k), (fx, fy, px, py) = lenses()[name]
    x, y = (u / sc - cx) / f, (v / sc - cy) / f; rd = np.hypot(x, y); r = rd
    for _ in range(30):                                                     # r (1 + k r2) = rd
        r -= (r * (1 + k * r * r) - rd) / (1 + 3 * k * r * r)
    q = r / rd if rd > 1e-12 else 1.0
    return x * q * fx + px, y * q * fy + py


def unrectify(name, u, v):
    """pixel of BA12's rectified photo -> pixel of the original photo"""
    _, sc, (f, cx, cy, k), (fx, fy, px, py) = lenses()[name]
    x, y = (u - px) / fx, (v - py) / fy; d = 1 + k * (x * x + y * y)
    return (f * x * d + cx) * sc, (f * y * d + cy) * sc


def cameras():
    """tool cameras for the run's usable photos: name -> dict, plus a report line per problem"""
    sys.path.insert(0, str(TOOL))
    import points_tool as P
    photos, _ = P.catalog()
    by_name = {ascii_name(ph.path.name): ph.path for ph in photos.values()}   # the BA copies have ASCII names
    colcam, colimg = read_colmap_cameras(BA / "sparse/cameras.bin"), read_colmap_images(BA / "sparse/images.bin")
    pin = {c["name"]: c for c in read_cameras(BA)}                      # rectified, before the run's overrides
    run_cams, _ = M.cameras(RUN)
    Tm = json.load(open(BA / "rhino/ba12_to_rhino.json"))
    s_, R_, t_ = Tm["s"], np.array(Tm["R"]), np.array(Tm["t"])
    out, notes = {}, []
    for c in run_cams:
        n = c["name"]
        path = by_name.get(ascii_name(n))
        if path is None or n not in colimg:
            notes.append(f"{n}: not in the points tool's by_angle photos" if path is None else f"{n}: not in the BA model")
            continue
        Rb, tb, cid = colimg[n]; ws, hs, (fs, cxs, cys, ks) = colcam[cid]
        pc = pin[n]
        if np.abs(Rb - pc["R"]).max() > 1e-6 or np.abs(tb - pc["t"]).max() > 1e-4 * max(1, np.abs(tb).max()):
            notes.append(f"{n}: rectified pose differs from the BA pose"); continue
        W0, H0 = Image.open(path).size
        if abs(W0 / H0 - ws / hs) > 0.02:
            notes.append(f"{n}: original {W0} x {H0} does not match the BA copy {ws} x {hs}"); continue
        sc = W0 / ws
        gu, gv = np.meshgrid(np.linspace(0, c["w"], 14), np.linspace(0, c["h"], 10))
        gu, gv = gu.ravel(), gv.ravel()
        xb, yb = (gu - pc["cx"]) / pc["fx"], (gv - pc["cy"]) / pc["fy"]        # BA12 pinhole -> normalised
        d = 1 + ks * (xb ** 2 + yb ** 2)
        uo, vo = (fs * xb * d + cxs) * sc, (fs * yb * d + cys) * sc              # original photo px
        ok = (uo > -0.05 * W0) & (uo < 1.05 * W0) & (vo > -0.05 * H0) & (vo < 1.05 * H0)
        xn = np.c_[(gu - c["cx"]) / c["fx"], (gv - c["cy"]) / c["fy"]][ok]        # the run's camera (override or same)
        p, err = fit(xn, np.c_[uo, vo][ok], (fs * sc, cxs * sc, cys * sc, ks))
        if err > 1.0:
            notes.append(f"{n}: lens fit off by up to {err:.1f} px{' (override camera)' if c['fx'] != pc['fx'] else ''}")
        Re = c["R"] @ cv2.Rodrigues(-np.asarray(c["rot"], np.float64))[0]
        C = np.asarray(c["C"], np.float64)
        out[n] = dict(image=path.resolve().relative_to("C:/Projects").as_posix(), w=W0, h=H0, f=float(p[0]), cx=float(p[1]),
                      cy=float(p[2]), k1=float(p[3]), R_world_to_cam=(Re @ R_.T).tolist(), C=(s_ * R_ @ C + t_).tolist(),
                      source="run31 (BA12 lens, overrides, learned rotation)")
    return out, notes, (s_, R_, t_)


def check(cams, tf):
    """BA12's solved points through the new cameras against the user's clicks (px at 1920 wide)"""
    s_, R_, t_ = tf
    pts = {r["point"]: s_ * R_ @ np.array([float(r[k]) for k in "xyz"]) + t_ for r in csv.DictReader(open(BA / "ba-points.csv"))}
    by = {Path(c["image"]).name.casefold(): c for c in cams.values()}
    per = defaultdict(list)
    for row in csv.reader(open(TOOL / "clicks_manual.csv", encoding="utf-8-sig")):
        if len(row) < 4 or row[1] not in pts:
            continue
        c = by.get(Path(row[0].replace("\\", "/")).name.casefold())
        if c is None:
            continue
        q = np.array(c["R_world_to_cam"]) @ (pts[row[1]] - np.array(c["C"]))
        if q[2] <= 0:
            continue
        a, b = q[0] / q[2], q[1] / q[2]; r = 1 + c["k1"] * (a * a + b * b)
        u, v = c["f"] * a * r + c["cx"], c["f"] * b * r + c["cy"]
        per[row[1]].append(np.hypot(u - float(row[2]), v - float(row[3])) * 1920 / c["w"])
    allr = np.concatenate([np.array(v) for v in per.values()])
    print(f"BA12 points against {len(allr)} user clicks in {len(cams)} photos (px at 1920 wide): "
          f"median {np.median(allr):.1f}, p75 {np.percentile(allr, 75):.1f}, p90 {np.percentile(allr, 90):.1f}")
    worst = sorted(((np.median(v), k, len(v)) for k, v in per.items()), reverse=True)[:6]
    print("  points with the largest medians: " + ", ".join(f"{k} {m:.0f} ({n})" for m, k, n in worst))


def tool_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'points_tool\\.py' }).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ("", "0")


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "check"
    cams, notes, tf = cameras()
    print(f"{len(cams)} photos get the run31 camera")
    for l in notes[:15]:
        print("  " + l)
    if len(notes) > 15:
        print(f"  ... {len(notes) - 15} more")
    check(cams, tf)
    if step != "write":
        return
    if tool_running():
        sys.exit("the points tool is running: close it first")
    dst = TOOL / "cameras_merged.json"
    old = json.loads(dst.read_text(encoding="utf-8-sig"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(dst, ARCHIVE / f"cameras_merged_before_run31_{stamp}.json")
    new = {Path(c["image"]).name.casefold() for c in cams.values()}
    keep = [c for c in old["cameras"] if Path(c["image"]).name.casefold() not in new]
    old["cameras"] = list(cams.values()) + keep
    old["note"] = (old.get("note", "") + " | 2026-12-24: photos used by run31 have run31's cameras (tools_points_cameras.py); "
                   "the others keep their older cameras.").strip(" |")
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(old), encoding="utf-8")
    tmp.replace(dst)
    print(f"wrote {dst}: {len(cams)} run31 cameras + {len(keep)} older ones; backup in {ARCHIVE}")


if __name__ == "__main__":
    main()
