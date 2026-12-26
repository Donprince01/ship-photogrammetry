"""Photo texture of a ship mesh with pasted parts (tools_shipsdf_parts.py join): every part through the cameras corrected at that part and its own masks,
the ship without the parts' pixels; then the Rhino files, one object each, all on one layer (25 Dec 2026).

usage (PYTHONPATH=.): python tools_shipsdf_tex_parts.py <run folder> <mesh> --layer ShipSDF::run37_parts_photo_texture [--gpu-frac .48] [--only ship,lifeboat] [--tag 20261225_2330] [--dry]
writes <run>/<prefix>… as tools_shipsdf_texture.py does and <run>/last_parts_texture.txt (one prefix per line, the ship last)"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

S = Path("work-rs-data2/shipsdf"); BA = "work-rs-data2/control-mesh-ba13"; I = S / "run32_inputs"


def log(s): print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def main(o):
    run = Path(o.run); info = json.load(open(run / f"{o.mesh}_parts.json", encoding="utf-8")); tag = o.tag or time.strftime("%Y%m%d_%H%M"); env = dict(os.environ, PYTHONPATH=".", PYTHONUNBUFFERED="1", TURVA_BA=BA, TURVA_TRUST=str(I / "photo_trust_ba13.txt"), TURVA_RUN=str(S / "run32")); py = sys.executable; done = []; at = info["ship_faces"]; J = []
    for p in info["parts"]:
        a, b = at, at + p["faces"]; at = b; big = p["faces"] > 250_000 or p["name"] in o.big.split(",")
        J.append((p["name"], ["--faces", f"{a}:{b}", "--object", p["name"], "--object-align", "align_p.json", "--object-masks", "masks_auto", "--texel", "0.01", "--erode", "1", "--cell", "0.04", "--wpow", "4", "--page", "8192" if big else "4096", "--page-h", "4096"]))
    J.append(("ship", ["--faces", f"0:{info['ship_faces']}", "--not-objects", ",".join(p["name"] for p in info["parts"]), "--object-masks", "masks_auto", "--page-h", "9600", "--trust", str(I / "photo_trust_ba13.txt"), "--cp-override", str(I / "cp_overrides_ba13.csv"), "--cam-override", str(I / "cam_overrides_ba13.json"), "--clicks", str(I / "clicks_sight_ba13.csv"),
                       "--tf", f"{BA}/rhino/ba12_to_rhino.json", "--tex-exclude", str(S / "tex_exclude_20261225.json"), "--through", str(S / "run36_inputs/through.npz"), "--wpow", "4", "--even-sides"]))
    for name, args in J:
        if o.only and name not in o.only.split(","): continue
        pre = f"{run.name}_{o.short}_{name}_{tag}"; cmd = [py, "tools_shipsdf_texture.py", BA, str(run), "--mesh", o.mesh, *args, "--gpu-frac", str(o.gpu_frac), "--prefix", pre]
        if o.dry: print(" ".join(cmd)); continue
        t = time.time(); f = open(run / f"tex_{name}.log", "w", encoding="utf-8"); r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode; f.close(); last = [l for l in open(run / f"tex_{name}.log", encoding="utf-8", errors="replace").read().splitlines() if l.strip()][-1:]
        log(f"{name}: {'ok' if r == 0 else f'FAILED ({r})'} in {time.time() - t:.0f} s: {last[0][:170] if last else ''}")
        if r: continue
        r = subprocess.run([py, "tools_shipsdf_tex_rhino.py", str(run), pre, "--layer", o.layer, "--name", f"{run.name} {name}" + (" as trained, photo texture" if name == "ship" else " from its own run, photo texture"), "--no-send"], env=env, stdout=subprocess.DEVNULL).returncode; log(f"{name}: Rhino file {'ok' if r == 0 else 'FAILED'}"); done.append(pre)
    if done: open(run / "last_parts_texture.txt", "a" if o.only else "w", encoding="utf-8").write("\n".join(done) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("mesh"); p.add_argument("--layer", required=True); p.add_argument("--gpu-frac", type=float, default=.48); p.add_argument("--only", default=""); p.add_argument("--tag"); p.add_argument("--short", default="p"); p.add_argument("--big", default="dreggen5,stern"); p.add_argument("--dry", action="store_true"); main(p.parse_args())
