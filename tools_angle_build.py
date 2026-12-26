"""Fresh RealityScan build from the angle-sorted images (tools_sort_by_angle.py) with the user's clicks.

    python tools_angle_build.py <tag> [passes]

New scene, thorough matching, one folder per viewing angle (masks <image>.jpg.mask.png next to the images), one lens group per video shot, import
by_angle/<tag>_cp.csv, align <passes> times, keep the largest component, save
work-rs-data2/by_angle_build/turva_<tag>.rsproj, export clicks and cameras (XMPs moved out of the image folders).
"""
import collections, re, subprocess, sys
from pathlib import Path
from step4_realityscan import RS_EXE, THOROUGH

W = Path(__file__).parent.resolve() / "work-rs-data2"
SRC = W / "by_angle"


def main(tag, passes="2"):
    out = W / "by_angle_build"; out.mkdir(exist_ok=True)
    proj = out / f"turva_{tag}.rsproj"
    folders = sorted(d for d in SRC.iterdir() if d.is_dir() and not d.name.startswith("_") and d.name != "unplaced")   # _doubles and unplaced left out (user)
    shots = collections.Counter(re.sub(r"_\d{4}$", "", p.stem) for d in folders for p in d.glob("*.jpg")
                                if re.search(r"_s\d{3}_\d{4}$", p.stem))
    priors = any(SRC.rglob("*.xmp"))          # start positions from tools_angle_priors.py next to the images
    extra = ["sfmEnableCameraPrior=true", "sfmMergeGeoreferencedComponents=true"] if priors else []
    lines = [f"-set {s}" for s in THOROUGH + extra] + [f'-addFolder "{d}"' for d in folders]
    for g, (shot, n) in enumerate(sorted(s for s in shots.items() if s[1] >= 3)):
        lines += [f"-selectImage g/{shot}_/ set", f"-setPriorCalibrationGroup {g}", f"-setPriorLensGroup {g}"]
    lines += ["-deselectAllImages", f'-importControlPointsMeasurements "{SRC / f"{tag}_cp.csv"}"']
    lines += ["-align"] * int(passes) + ["-selectMaximalComponent", f'-save "{proj}"',
              f'-exportControlPointsMeasurements "{out / f"{tag}_cp_measurements.csv"}"',
              "-exportXMPForSelectedComponent", f'-save "{proj}"']
    cmd_file = out / f"{tag}.rscmd"; cmd_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-execRSCMD", str(cmd_file), "-quit"]
    with open(out / f"{tag}_log.txt", "w", encoding="utf-8", errors="replace") as f:
        print("RS exit", subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode, flush=True)
    cams, n = out / f"{tag}_cams", 0
    for x in SRC.rglob("*.xmp"):
        d = cams / x.parent.name; d.mkdir(parents=True, exist_ok=True); x.replace(d / x.name); n += 1
    print(n, "camera files moved to", cams, "| lens groups:", sum(1 for v in shots.values() if v >= 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
