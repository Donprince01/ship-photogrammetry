"""Drive rhino_pieces.py in Rhino 7 through the live link.

    python tools_rhino_pieces.py import <piece.obj> <name> <offset_x,y,z mm> [size_mm]
    python tools_rhino_pieces.py place <piece_mm.obj> <name>      (already in Rhino mm: no move, no scale)
    python tools_rhino_pieces.py pairs <name>
"""
import sys
from pathlib import Path

from tools_rhino_send import send

code = (Path(__file__).parent / "rhino_pieces.py").read_text(encoding="utf-8")
if sys.argv[1] == "import":
    path = str(Path(sys.argv[2]).absolute())
    off = tuple(float(v) for v in sys.argv[4].split(","))
    size = float(sys.argv[5]) if len(sys.argv) > 5 else 30000.0
    head = "ACTION = 'import'\nPATH = %r\nNAME = %r\nOFFSET = %r\nSIZE = %r\n" % (path, sys.argv[3], off, size)
elif sys.argv[1] == "place":
    head = "ACTION = 'import'\nPATH = %r\nNAME = %r\nOFFSET = None\nSIZE = None\n" % (
        str(Path(sys.argv[2]).absolute()), sys.argv[3])
else:
    head = "ACTION = 'pairs'\nNAME = %r\n" % sys.argv[2]
print(send(head + code))
