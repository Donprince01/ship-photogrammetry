"""Grow one RealityScan alignment shot by shot: add footage, keep only what lands right.

    python tools_rs_grow.py <grow-dir> <gcp-dir> <shot> [<shot> ...]

grow-dir/priors/ holds the accepted cameras (XMP, absolute = Rhino frame, metres);
seed it once with the cameras to start from. For each shot, in the order given:

1. RealityScan aligns all shots of the accepted cameras plus the new shot
   (tools_rs_gcp_run, align only): accepted cameras locked (pose, focal, lens), the
   new shot's frames free, gcp-dir control points for the georeference.
2. The largest component's cameras are exported (XMP, RealityScan's internal frame)
   and moved out of the input folders. The internal-frame offset is measured on the
   locked cameras (exported minus prior position), which also shows they stayed put.
3. Each new frame is checked against its ship mask: the Rhino hull (above the
   waterline) is projected with the new camera and compared with the mask
   (tools_silhouette_pose.cost; 0 = perfect). The locked cameras' costs give the
   baseline. A frame is accepted when its cost is below ACCEPT x the baseline's 90th
   percentile, its camera is above the water and within 1.5 km of the ship.
4. Accepted frames go into grow-dir/priors (they are locked from the next shot on);
   grow-dir/log.csv gets one line per shot.

A shot whose frames do not reach the main component, or fail the check, adds
nothing; the run directory (grow-dir/<nn>_<shot>) stays for inspection.
"""
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import tools_rs_gcp_run
from step4_realityscan import RS_EXE
from tools_gcp_from_hull import read_cam
from tools_icp import read_obj, sample_surface
from tools_silhouette_pose import SCALE, cost, silhouette

WORK = Path(__file__).parent / "work-rs-data2"
ACCEPT = 1.3
CENTRE = np.array([51.6, 0.0, 8.0])

XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="initial" xcr:Coordinates="absolute"
       xcr:DistortionModel="{model}" xcr:FocalLength35mm="{f35}" xcr:Skew="0" xcr:AspectRatio="1"
       xcr:PrincipalPointU="{ppu}" xcr:PrincipalPointV="{ppv}" xcr:CalibrationPrior="initial"
       xcr:CalibrationGroup="-1" xcr:DistortionGroup="-1" xcr:InTexturing="1" xcr:InMeshing="1"
       xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{R}</xcr:Rotation>
      <xcr:Position>{C}</xcr:Position>
      <xcr:DistortionCoeficients>{dist}</xcr:DistortionCoeficients>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def shot_of(stem):
    return stem.rsplit("_", 1)[0] if not stem.startswith("photo_") else stem


def export_cameras(project, dst):
    """Largest component's cameras -> dst (XMP, internal frame); input folders left clean."""
    inp = WORK / "input"
    if list(inp.rglob("*.xmp")):
        sys.exit(f"{inp} holds .xmp files; move them away first")
    cmd = [str(RS_EXE), "-headless", "-silent", str(project.parent / "crash"), "-stdConsole",
           "-set", "appQuitOnError=true", "-load", str(project), "-selectMaximalComponent",
           "-exportXMPForSelectedComponent", "-quit"]
    with open(project.parent / "rs_export_xmp.log", "w", encoding="utf-8", errors="replace") as log:
        import subprocess
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    dst.mkdir(parents=True, exist_ok=True)
    for x in inp.rglob("*.xmp"):
        shutil.move(str(x), dst / x.name)
    return sorted(dst.glob("*.xmp"))


def mask_cost(P, cam, img):
    M = cv2.imread(str(img) + ".mask.png", 0)
    if M is None:
        return np.nan
    h, w = M.shape
    M = cv2.resize(M, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA) > 127
    S, out = silhouette(P, cam["R"], cam["C"], cam["f"] * 36, w, h)
    return cost(S, M, out)


def write_prior(src_xmp, dst, offset):
    t = src_xmp.read_text(encoding="utf-8")
    cam = read_cam(src_xmp)
    g = lambda k, d: (re.search(k + r'="([^"]*)"', t) or [None, d])[1]
    dist = re.search(r"<xcr:DistortionCoeficients>(.*?)<", t)
    dst.write_text(XMP.format(
        model=g("xcr:DistortionModel", "brown3"), f35=g("xcr:FocalLength35mm", "35"),
        ppu=g("xcr:PrincipalPointU", "0"), ppv=g("xcr:PrincipalPointV", "0"),
        R=" ".join(f"{q:.12f}" for q in cam["R"].ravel()),
        C=" ".join(f"{q:.6f}" for q in cam["C"] + offset),
        dist=dist.group(1) if dist else "0 0 0 0 0 0"), encoding="utf-8")


def main(grow_dir, gcp_dir, *new_shots):
    grow, gcp_dir = Path(grow_dir).absolute(), Path(gcp_dir).absolute()
    pri = grow / "priors"
    V, F = read_obj(Path(__file__).parent / "cc" / "turva_hull_rhino.obj")
    P = sample_surface(V, F, 40000, np.random.default_rng(0))
    P = P[P[:, 2] > 4.5]
    log = grow / "log.csv"
    if not log.exists():
        log.write_text("step,shot,frames,in_component,accepted,baseline_p90,median_cost,offset_spread_m\n",
                       encoding="utf-8")
    for shot in new_shots:
        step = len(log.read_text(encoding="utf-8").splitlines())
        run_dir = grow / f"{step:02d}_{shot}"
        prior_stems = {x.stem for x in pri.glob("*.xmp")}
        shots = sorted({shot_of(s) for s in prior_stems} | {shot})
        print(f"\n=== step {step}: {shot} ({len(shots)} shots, {len(prior_stems)} locked frames)", flush=True)
        tools_rs_gcp_run.main(str(run_dir), str(gcp_dir), "0.1", *shots, f"priors={pri}", "lock=all", "align_only")
        project = run_dir / "turva.rsproj"
        frames = sorted((WORK / "input" / shot).glob("*.jpg"))
        if not project.exists():
            print("no project saved (RealityScan failed)", flush=True)
            log.open("a").write(f"{step},{shot},{len(frames)},0,0,,,\n")
            continue
        xmps = {x.stem: x for x in export_cameras(project, run_dir / "xmp_internal")}
        locked = [s for s in xmps if s in prior_stems]
        d = np.array([read_cam(xmps[s])["C"] - read_cam(pri / f"{s}.xmp")["C"] for s in locked])
        offset = np.median(d, axis=0) if len(d) else np.zeros(3)
        spread = float(np.abs(d - offset).max()) if len(d) else np.nan
        print(f"component: {len(xmps)} cameras, {len(locked)} locked; internal offset {offset.round(3)}, "
              f"locked cameras off by at most {spread:.3f} m", flush=True)
        base = []
        for s in locked[::4]:
            c = read_cam(pri / f"{s}.xmp")
            img = WORK / "input" / shot_of(s) / f"{s}.jpg"
            base.append(mask_cost(P, c, img))
        p90 = float(np.nanpercentile(base, 90))
        acc, costs = 0, []
        for img in frames:
            s = img.stem
            if s not in xmps:
                print(f"  {s}: not in the main component", flush=True)
                continue
            c = read_cam(xmps[s])
            c["C"] = c["C"] + offset
            k = mask_cost(P, c, img)
            costs.append(k)
            dist = np.linalg.norm(c["C"] - CENTRE)
            ok = k < ACCEPT * p90 and c["C"][2] > 0 and dist < 1500
            print(f"  {s}: cost {k:.3f}, centre {c['C'].round(1)}, {dist:.0f} m, f35 {c['f'] * 36:.1f} "
                  f"-> {'accepted' if ok else 'rejected'}", flush=True)
            if ok:
                write_prior(xmps[s], pri / f"{s}.xmp", offset)
                acc += 1
        med = float(np.median(costs)) if costs else np.nan
        print(f"step {step} {shot}: {acc}/{len(frames)} accepted (baseline p90 {p90:.3f}, median cost {med:.3f})",
              flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{step},{shot},{len(frames)},{len(costs)},{acc},{p90:.4f},{med:.4f},{spread:.4f}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
