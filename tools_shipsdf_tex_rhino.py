"""Put a textured ShipSDF mesh (from tools_shipsdf_texture.py) into the open Rhino document (listener, port 8765).

The mesh goes on its own layer; a NEW layer is created hidden. An earlier object with the same name on that layer is
replaced; --replace NAME also removes another object of mine on that layer (and its material). Never saves.

usage: PYTHONPATH=. python tools_shipsdf_tex_rhino.py <run-dir> <prefix> --layer ShipSDF::run26_recesses_photo_texture
         --name "..." [--replace "old object name" --replace-mat old_material] [--no-send]
"""
import argparse
from pathlib import Path

from tools_rhino_send import send

TEMPLATE = Path("work-rs-data2/shipsdf/rhino_put_sdf_tex_template.py")

REMOVE = '''import Rhino, scriptcontext as sc
LAY, OLD, OLDMAT = "__LAY__", "__OLD__", "__OLDMAT__"
li = sc.doc.Layers.FindByFullPath(LAY, -1)
n = 0
if li >= 0:
    for o in [o for o in (sc.doc.Objects.FindByLayer(sc.doc.Layers[li]) or []) if o.Attributes.Name == OLD]:
        sc.doc.Objects.Delete(o, True); n += 1
mi = sc.doc.Materials.Find(OLDMAT, True) if OLDMAT else -1
if mi >= 0:
    sc.doc.Materials.DeleteAt(mi)
print("removed", n, "object(s); material removed:", mi >= 0)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("prefix")
    ap.add_argument("--layer", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--replace"); ap.add_argument("--replace-mat", default="")
    ap.add_argument("--no-send", action="store_true")
    o = ap.parse_args()
    run = Path(o.run).resolve()
    pages = sorted(run.glob(f"rhino/{o.prefix}_p*.bin"), key=lambda p: int(p.stem.rsplit("_p", 1)[1]))
    if not pages:
        raise SystemExit(f"no {o.prefix}_p*.bin in {run / 'rhino'}")
    scripts = []
    for b in pages:                      # one mesh object per texture page
        k = b.stem.rsplit("_p", 1)[1]
        s = TEMPLATE.read_text(encoding="utf-8")
        name = o.name if len(pages) == 1 else f"{o.name} page {k}"
        for key, v in {"__BIN__": str(b), "__TEX__": str(run / "tex" / f"{o.prefix}_p{k}.jpg"), "__PARENT__": o.layer.split("::")[0],
                       "__LAY__": o.layer, "__NAME__": name, "__MAT__": f"{o.prefix}_p{k}"}.items():
            s = s.replace(key, v)
        out = run / "rhino" / f"rhino_put_{o.prefix}_p{k}.py"
        out.write_text(s, encoding="ascii")
        print("wrote", out); scripts.append(s)
    if o.no_send:
        return
    if o.replace:
        r = REMOVE.replace("__LAY__", o.layer).replace("__OLD__", o.replace).replace("__OLDMAT__", o.replace_mat)
        print(send(r))
    for s in scripts:
        print(send(s))


if __name__ == "__main__":
    main()
