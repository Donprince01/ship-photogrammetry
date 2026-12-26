"""Run rhino_icp.py inside Rhino 7 through the live link.

    python tools_rhino_icp.py "<mesh object name>" [test|scale|run] [keep]
"""
import sys
from pathlib import Path

from tools_rhino_send import send

name = sys.argv[1] if len(sys.argv) > 1 else "Turva photogrammetry (aligned, mm)"
test = len(sys.argv) > 2 and sys.argv[2] == "test"
scale = len(sys.argv) > 2 and sys.argv[2] == "scale"
keep = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
head = "MOVING = %r\nTEST = %r\nKEEP = %r\nSCALE = %r\n" % (name, test, keep, scale)
print(send(head + (Path(__file__).parent / "rhino_icp.py").read_text(encoding="utf-8")))
