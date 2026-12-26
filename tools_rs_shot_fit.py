"""Place a shot that shares no tie points with the posed footage: RealityScan solves the
shot alone, then one similarity (rotation, position, scale, plus a common focal factor)
moves the whole solved shot onto the Rhino hull by fitting the hull silhouette to the
ship masks of many frames at once.

    python tools_rs_shot_fit.py <out-dir> <shot> [<shot> ...]

Per shot, in out-dir/<shot>/:
1. RealityScan aligns the shot's frames alone (one lens for the shot) and exports the
   largest component's cameras (xmp_internal/, RealityScan's arbitrary frame).
2. Start: the key frame's pose from a global silhouette search (tools_sil_shot.key_pose),
   tried as is and with the ship's ends swapped; the scale is scanned.
3. Nelder-Mead on the 8 parameters, cost = mean silhouette cost over up to 16 frames
   spread through the shot (tools_silhouette_pose.cost).
4. Writes priors/<stem>.xmp for every camera of the component (absolute, Rhino frame,
   metres; tools_pnp_priors format), fit.txt and check.jpg (hull outline on six frames).

Relative camera positions stay exactly as RealityScan solved them, so a single fit
uses all frames' evidence; a per-frame silhouette fit is far less certain because the
hull model lacks the mast and detail on top.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from step4_realityscan import RS_EXE, THOROUGH
from tools_gcp_from_hull import read_cam
from tools_icp import read_obj, sample_surface
from tools_pnp_priors import XMP
from tools_sil_shot import check_sheet, key_pose, mask
from tools_silhouette_pose import CENTRE, cost, nelder_mead, silhouette, swapped

WORK = Path(__file__).parent / "work-rs-data2"


def rs_align(shot, out):
    inp = WORK / "input" / shot
    if list(inp.glob("*.xmp")):
        sys.exit(f"{inp} holds .xmp files; move them away first")
    project = out / "shot.rsproj"
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-newScene"]
    for s in THOROUGH:
        cmd += ["-set", s]
    cmd += ["-addFolder", str(inp), "-selectImage", f"g/{shot}/", "set", "-setPriorCalibrationGroup", "0",
            "-setPriorLensGroup", "0", "-align", "-selectMaximalComponent", "-save", str(project),
            "-exportXMPForSelectedComponent", "-quit"]
    with open(out / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    dst = out / "xmp_internal"
    dst.mkdir(exist_ok=True)
    for x in inp.glob("*.xmp"):
        shutil.move(str(x), dst / x.name)
    cams = {}
    for x in sorted(dst.glob("*.xmp")):
        c = read_cam(x)
        if c is not None:
            cams[x.stem] = c
    return cams


def apply(x, Q0, cams):
    """x = rotation vector (3), translation (3), log scale, log focal factor."""
    Q = cv2.Rodrigues(x[:3])[0] @ Q0
    s, k = np.exp(x[6]), np.exp(x[7])
    return {st: (c["R"] @ Q.T, s * Q @ c["C"] + x[3:6], c["f"] * 36 * k) for st, c in cams.items()}


def fit_shot(P, shot, out):
    out.mkdir(parents=True, exist_ok=True)
    frames = sorted((WORK / "input" / shot).glob(f"{shot}_*.jpg"))
    cams = rs_align(shot, out)
    print(f"{shot}: RealityScan component {len(cams)}/{len(frames)} frames", flush=True)
    if len(cams) < 3:
        return None
    imgs = {f.stem: f for f in frames}
    use = [s for s in sorted(cams)]
    use = [use[int(i)] for i in np.linspace(0, len(use) - 1, min(16, len(use)))]
    masks = {s: mask(imgs[s]) for s in use}

    kf, c0, Ra, Ca, fa = key_pose(P, [imgs[s] for s in sorted(cams)], shot)
    ki = cams[kf.stem]
    C_int = np.array([c["C"] for c in cams.values()])
    spread_int = np.linalg.norm(C_int - C_int.mean(0), axis=1).mean() + 1e-9
    dist_abs = np.linalg.norm(Ca - CENTRE)

    def total(x, Q0):
        posed = apply(x, Q0, {s: cams[s] for s in use})
        v = []
        for s, (R, C, f) in posed.items():
            M, w, h = masks[s]
            S, o = silhouette(P, R, C, f, w, h)
            v.append(cost(S, M, o))
        return float(np.mean(v))

    best = None
    for name, (R0, C0) in (("as found", (Ra, Ca)), ("ends swapped", swapped(Ra, Ca))):
        Q0 = R0.T @ ki["R"]                       # R_abs = R_int Q^T for the key frame
        k0 = np.log(fa / (ki["f"] * 36))
        for ls in np.log(dist_abs * np.geomspace(0.003, 1.0, 13) / spread_int):
            t = C0 - np.exp(ls) * Q0 @ ki["C"]
            x = np.r_[0, 0, 0, t, ls, k0]
            v = total(x, Q0)
            if best is None or v < best[0]:
                best = (v, x, Q0, name)
    v, x, Q0, name = best
    print(f"{shot}: start ({name}) cost {v:.3f}", flush=True)
    step = np.r_[0.03, 0.03, 0.03, [dist_abs * 0.03] * 3, 0.1, 0.05]
    for _ in range(4):
        x1, v1 = nelder_mead(lambda z: total(z, Q0), np.vstack([x, x + np.diag(step)]), maxfev=500)
        if v1 < v:
            x, v = x1, v1
        step *= 0.5
    posed = apply(x, Q0, cams)
    pri = out / "priors"
    pri.mkdir(exist_ok=True)
    poses = {}
    for st, (R, C, f) in posed.items():
        (pri / f"{st}.xmp").write_text(XMP.format(
            f35=f"{f:.3f}", R=" ".join(f"{q:.12f}" for q in R.ravel()),
            C=" ".join(f"{q:.6f}" for q in C)), encoding="utf-8")
    for s in use:
        R, C, f = posed[s]
        M, w, h = masks[s]
        S, o = silhouette(P, R, C, f, w, h)
        poses[imgs[s]] = (cost(S, M, o), R, C, f)
    check_sheet(P, poses, out / "check.jpg")
    Cs = np.array([p[1] for p in posed.values()])
    msg = (f"{shot}: fitted cost {v:.3f} over {len(use)} frames; {len(cams)} cameras, "
           f"distance to ship {np.linalg.norm(Cs - CENTRE, axis=1).min():.0f}-"
           f"{np.linalg.norm(Cs - CENTRE, axis=1).max():.0f} m, height {Cs[:, 2].min():.0f}-{Cs[:, 2].max():.0f} m, "
           f"f35 {np.median([p[2] for p in posed.values()]):.0f}")
    print(msg, flush=True)
    (out / "fit.txt").write_text(msg + "\n", encoding="utf-8")
    return v


def main(out_dir, *shots):
    V, F = read_obj(Path(__file__).parent / "cc" / "turva_hull_rhino.obj")
    P = sample_surface(V, F, 40000, np.random.default_rng(0))
    P = P[P[:, 2] > 4.5]
    for shot in shots:
        fit_shot(P, shot, Path(out_dir).absolute() / shot)


if __name__ == "__main__":
    main(*sys.argv[1:])
