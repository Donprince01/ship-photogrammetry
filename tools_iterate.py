"""One improvement round on the user's save copies.

    python tools_iterate.py <prev-tag> <new-tag> [validated points, default 13,14,24,26,32,35]

  1. tools_cp_clean   on <prev-tag> (cameras + clicks of the previous run): drops clicks that disagree
                      (never on validated points, single photos or duplicated images)
  2. tools_cp_crossref: references every well-fixed point in aligned pictures that lack it
  3. tools_copy_fix_run : <prev-tag>_copy -> <new-tag>_copy, clicks replaced, align, newest component
                        (no mesh: aligning a copy that has a mesh crashes RealityScan 2.2)
  4. tools_save_analyse report -> <new-tag>_out/report.txt
"""
import subprocess
import sys

import tools_save_analyse as T

PY = sys.executable


def run(*args):
    print(">", " ".join(args[1:3]), flush=True)
    subprocess.run([PY, "-u", *args], check=True)


def main(prev, new, validated="13,14,24,26,32,35"):
    G = T.G
    run("tools_cp_clean.py", f"{prev}_copy", prev, "", validated)
    run("tools_cp_crossref.py", prev, str(G / f"{prev}_copy.rsproj"), str(G / f"{prev}_out/cp_clean.csv"),
        str(G / f"{prev}_out/cp_xref.csv"))
    p = G / f"{prev}_out/cp_xref.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(l for l in lines if l.isascii()) + "\n", encoding="utf-8")   # RS import can't read non-ASCII paths
    run("tools_copy_fix_run.py", prev, new, str(p))
    with open(G / f"{new}_out/report.txt", "w", encoding="utf-8") as f:
        subprocess.run([PY, "-u", "tools_save_analyse.py", f"{new}_copy", new, "--no-export"], stdout=f, check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
