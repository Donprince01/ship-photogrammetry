"""Remove images from a copy of a RealityScan project (the copy's .rsproj only).

    python tools_rs_drop_inputs.py <src-tag> <new-tag> <list.txt>

gcp_curate3/<src-tag>_copy(.rsproj) is copied to <new-tag>_copy(.rsproj) and every <input> element whose
image path is in list.txt (full paths, one per line) is removed. Check the result by loading it
headless and comparing exported cameras (tools_save_analyse.py): RealityScan may index images by order.
"""
import re
import shutil
import sys
from pathlib import Path

import tools_save_analyse as T


def main(src, new, lst):
    G = T.G.resolve()
    drop = {Path(l.strip()).resolve().as_posix().lower() for l in Path(lst).read_text(encoding="utf-8").splitlines() if l.strip()}
    shutil.rmtree(G / f"{new}_copy", ignore_errors=True)
    shutil.copytree(G / f"{src}_copy", G / f"{new}_copy")
    t = (G / f"{src}_copy.rsproj").read_text(encoding="utf-8").replace(f"{src}_copy\\", f"{new}_copy\\")
    n = 0

    def cut(m):
        nonlocal n
        f = (G / m.group(1).replace("\\", "/")).resolve().as_posix().lower()
        if f in drop:
            n += 1
            return ""
        return m.group(0)
    t = re.sub(r'[ \t]*<input fileName="([^"]*)"(?:[^>]*/>|[^>]*>.*?</input>)\r?\n', cut, t, flags=re.S)
    (G / f"{new}_copy.rsproj").write_text(t, encoding="utf-8")
    print(n, "inputs removed;", len(re.findall("<input ", t)), "left")


if __name__ == "__main__":
    main(*sys.argv[1:])
