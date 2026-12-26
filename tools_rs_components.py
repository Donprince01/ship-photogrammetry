"""List which images are in each RealityScan component of a project.

    python tools_rs_components.py <project.rsproj> <input-dir> <out.json>

For every component: load the project headless, select it, export its XMP camera
files (RealityScan writes them next to the input images), record those image names,
then delete the XMP files again. Writes {component name: [image stems]}.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

RS_EXE = Path(r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")


def main(project, input_dir, out):
    project, input_dir = Path(project).absolute(), Path(input_dir).absolute()   # RealityScan needs absolute paths
    names = re.findall(r'<component name="([^"]+)"', project.read_text(encoding="utf-8", errors="replace"))
    if list(input_dir.rglob("*.xmp")):
        sys.exit(f"{input_dir} already holds .xmp files; move them away first")
    result = {}
    for name in names:
        cmd = [str(RS_EXE), "-headless", "-silent", str(project.parent / "crash"), "-stdConsole",
               "-set", "appQuitOnError=true", "-load", str(project),
               "-selectComponent", name, "-exportXMPForSelectedComponent", "-quit"]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        xmps = sorted(input_dir.rglob("*.xmp"))
        result[name] = [x.stem for x in xmps]
        for x in xmps:
            x.unlink()
        shots = sorted({s.rsplit("_", 1)[0] for s in result[name]})
        print(f"{name}: exit {r.returncode}, {len(xmps)} images, shots {shots}", flush=True)
    Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
