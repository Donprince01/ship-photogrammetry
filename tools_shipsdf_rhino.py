"""Put a ShipSDF mesh into Rhino (new layer, vertex colours), through the Rhino listener.

    python tools_shipsdf_rhino.py <run-dir> <ba_to_rhino.json> [--mesh sdf_mesh] [--layer ShipSDF::run1]

Writes <run-dir>/rhino/<mesh>.bin (Rhino mm) and rhino_put_<mesh>.py, then sends the script to Rhino.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("tf")
    ap.add_argument("--mesh", default="sdf_mesh"); ap.add_argument("--layer")
    ap.add_argument("--name"); ap.add_argument("--no-send", action="store_true")
    o = ap.parse_args()
    run = Path(o.run).resolve()
    (run / "rhino").mkdir(exist_ok=True)
    out = run / "rhino" / f"{o.mesh}.bin"
    cmd = [sys.executable, str(HERE / "tools_mesh_to_rhino_bin.py"), str(run / f"{o.mesh}.obj"), o.tf, str(out)]
    if (run / f"{o.mesh}_colors.npy").is_file():
        cmd += ["--colors", str(run / f"{o.mesh}_colors.npy")]
    subprocess.run(cmd, check=True)
    layer = o.layer or f"ShipSDF::{run.name}_{o.mesh}"
    parent = layer.split("::")[0]
    name = o.name or f"ShipSDF {run.name} {o.mesh} (own reconstruction, vertex colours)"
    tpl = (HERE / "work-rs-data2/shipsdf/rhino_put_sdf_template.py").read_text(encoding="utf-8")
    script = tpl.replace("__BIN__", str(out)).replace("__PARENT__", parent).replace("__LAY__", layer).replace("__NAME__", name)
    put = run / "rhino" / f"rhino_put_{o.mesh}.py"
    put.write_text(script, encoding="utf-8")
    if not o.no_send:
        from tools_rhino_send import send
        print(send(script))


if __name__ == "__main__":
    main()
