"""Overnight run: place what is left, gather every placed camera, build v12 and compare.

    python tools_overnight.py

1. Retry the 10 pictures that failed, with the user's new labels and the 22 extra
   stern reference frames (auto_cp12); place the last added photos (stern deck aft,
   starboard aft with crane); place the two helideck photos from the deck markings.
2. Wait for the helideck run on the bridge shots (deck_onboard/log.txt) to finish.
3. Gather all placed cameras (later runs win for the same frame). Keep a camera when it
   is above the water, within 2 km, below 60 m unless the shot is aerial, and, for
   on-board shots, inside the hull's box. Frames labelled 5 are left out.
4. RealityScan: v7 cameras + all kept frames, locked; align only; texture v7's shape
   (flat deck) with all of them -> gcp_curate2/turva_curate2.rsproj and v12.
5. Renders v7 / v11 / v12 from five sides (gcp_curate2/cmp_v7_v11_v12.png) and
   places v12 in Rhino on a new layer (when the Rhino link answers).
Progress goes to work-rs-data2/overnight_log.txt.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
W = ROOT / "work-rs-data2"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
LOG = W / "overnight_log.txt"


def log(msg):
    line = time.strftime("%H:%M ") + msg
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(*args, out=None):
    log("run " + " ".join(str(a) for a in args[:4]) + (" ..." if len(args) > 4 else ""))
    with open(out or (W / "overnight_sub.txt"), "a", encoding="utf-8", errors="replace") as f:
        r = subprocess.run([PY, "-u", *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    log(f"  exit {r.returncode}")
    return r.returncode


def labels():
    out = {}
    for line in (W / "side_labels.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if p and not p[0].startswith("#"):
            out[p[0]] = p[1:]
    return out


def main():
    # 1. remaining placements
    if not (W / "auto_cp12" / "auto_cp.csv").exists():
        run("tools_auto_cp.py", "work-rs-data2/auto_cp12", "1", "photo_web_guardian", "photo_web_reuters2",
            "photo_web_yle39a", "photo_web_yle39b", "photo_web_yle13", "photo_web_vesselfinder",
            "photo_user_aftdeck_heli", "photo_user_stern_above", "photo_user_aftdeck_fwd2", "pohjantahden_full_s100",
            "photo_user_sterndeck_aft", "photo_user_stbd_aft_crane", out=W / "auto_cp12_log.txt")
    run("tools_auto_cp.py", "work-rs-data2/auto_cp13", "1", "photo_user_aftdeck_heli", out=W / "auto_cp13_log.txt")
    # 2. wait for the running helideck run (bridge shots), then do the two helideck photos
    for _ in range(240):
        t = (W / "deck_onboard" / "log.txt").read_text(encoding="utf-8", errors="replace")
        if "g4bAEaRdmnA_s001:" in t and "frames placed" in t.split("g4bAEaRdmnA_s001:")[-1]:
            break
        time.sleep(60)
    run("tools_deck_onboard.py", "work-rs-data2/gcp_merge2/helideck/helideck_straight_diffuse.png",
        "work-rs-data2/deck_onboard2", "photo_user_heli_winter", "photo_user_heli_helsinki",
        out=W / "deck_onboard2_log.txt")

    # 3. gather
    from tools_gcp_from_hull import read_cam
    lab = labels()
    where = {}
    for d in (W / "input").iterdir():
        if d.is_dir() and not d.name.startswith(("curate", "auto_port")):
            for f in d.iterdir():
                if f.suffix.lower() == ".jpg":
                    where[f.stem] = (d.name, f)
    runs = ["auto_cp", "auto_cp3", "auto_cp4", "auto_cp7", "auto_cp8", "auto_cp6", "auto_cp11", "auto_cp12", "auto_cp13",
            "deck_onboard", "deck_onboard2"]                       # later wins
    onboard = ("pohjantahden_full_s0", "pohjantahden_full_s1", "pohjantahden_full_s3", "photo_user_aftdeck",
               "photo_user_heli_", "photo_user_sterndeck", "g4bAEaRdmnA_s001")
    aerial = ("pohjantahden_full_s0", "pohjantahden_full_s2", "pohjantahden_full_s4", "photo_buildproces_aerial",
              "photo_web_", "photo_user_stern_above")
    chosen = {}
    for r in runs:
        for x in sorted((W / r / "priors").glob("*.xmp")) if (W / r / "priors").exists() else []:
            if x.stem not in where:
                continue
            shot, img = where[x.stem]
            if any(l.startswith("5") and "/" not in l for l in lab.get(shot, [])) and len(lab.get(shot, [])) == 1:
                continue
            c = read_cam(x)["C"]
            d = np.linalg.norm(c - [51.6, 0, 8])
            ok = c[2] > 0.5 and d < 2000 and (c[2] < 60 or shot.startswith(aerial))
            if shot.startswith(onboard) and not shot.startswith(("pohjantahden_full_s0", "pohjantahden_full_s2", "pohjantahden_full_s4")):
                ok = ok and -5 < c[0] < 105 and abs(c[1]) < 12 and c[2] < 45
            # the camera must be on the side the frame was labelled with (no mirrored placements)
            labs = lab.get(shot, [])
            if labs:
                pos = np.linspace(0, 1, len(labs))
                frames = sorted(p.stem for p in img.parent.iterdir() if p.suffix.lower() == ".jpg")
                k = frames.index(x.stem) / max(1, len(frames) - 1)
                code = labs[int(np.argmin(np.abs(pos - k)))].split("/")[0]
                if "2" in code and "3" not in code:
                    ok = ok and c[1] > -3
                if "3" in code and "2" not in code:
                    ok = ok and c[1] < 3
                if "1" in code and "4" not in code and not shot.startswith(onboard):
                    ok = ok and c[0] > 30
                if "4" in code and "1" not in code and not shot.startswith(onboard):
                    ok = ok and c[0] < 75
            if shot == "pohjantahden_full_s074":
                ok = ok and c[0] < 40
            if ok:
                chosen[x.stem] = (x, img)
            elif x.stem in chosen:
                del chosen[x.stem]
    log(f"gathered {len(chosen)} placed frames")
    dst, pri = W / "input" / "curate2", W / "gcp_curate2" / "priors"
    if dst.exists():
        shutil.rmtree(dst)
    if pri.exists():
        shutil.rmtree(pri)
    dst.mkdir(parents=True)
    pri.mkdir(parents=True)
    for x in (W / "gcp_grow" / "priors").glob("*.xmp"):
        shutil.copy(x, pri / x.name)
    for stem, (x, img) in chosen.items():
        shutil.copy(img, dst / img.name)
        m = Path(str(img) + ".mask.png")
        if m.exists():
            shutil.copy(m, dst / m.name)
        shutil.copy(x, pri / x.name)
    (W / "gcp_curate2").mkdir(exist_ok=True)
    (W / "gcp_curate2" / "frames.txt").write_text("\n".join(sorted(chosen)) + "\n", encoding="utf-8")

    # 4. RealityScan
    run("tools_rs_gcp_run.py", "work-rs-data2/gcp_curate2/run1", "work-rs-data2/gcp_deckcam", "0.1",
        "kzPVXWsR3RA_s000", "pohjantahden_full_s012", "pohjantahden_full_s052", "pohjantahden_full_s563", "curate2",
        "priors=work-rs-data2/gcp_curate2/priors", "lock=all", "align_only", out=W / "gcp_curate2" / "build_log.txt")
    run("tools_rs_retexture.py", "work-rs-data2/gcp_curate2/run1/turva.rsproj", "work-rs-data2/gcp_deckcam/run1/flatdeck_m.obj",
        "work-rs-data2/gcp_curate2/run1/retex", "turva_curate2_v12", "work-rs-data2/gcp_curate2/turva_curate2.rsproj",
        out=W / "gcp_curate2" / "build_log.txt")
    v12 = W / "gcp_curate2" / "run1" / "retex" / "turva_curate2_v12_mm.obj"
    if not v12.exists():
        log("v12 was not made; see gcp_curate2/build_log.txt")
        return

    # 5. compare and place
    sys.path.insert(0, str(ROOT))
    from tools_deck_check import read_textured
    from tools_render_match import render
    from tools_sil_shot import look_at
    meshes = {"v7": W / "gcp_deckcam/run1/retex/turva_deckcam_v7_mm.obj",
              "v11": W / "gcp_curate/run1/retex/turva_curate_v11_mm.obj", "v12": v12}
    views = {"port": (50, 160, 25), "stbd": (50, -160, 25), "bow": (190, -40, 35), "stern": (-90, 30, 30),
             "stern_high": (-60, -20, 70)}
    w, h = 700, 400
    rows = []
    loaded = {}
    for name, o in meshes.items():
        V, T, F = read_textured(str(o))
        tex = cv2.imread(str(o).replace("_mm.obj", "_diffuse.png"))
        loaded[name] = (V / 1000, T, F, tex)
    for vn, cam in views.items():
        row = []
        for name, (V, T, F, tex) in loaded.items():
            C = np.array(cam, float)
            R = look_at(C, np.array([50.0, 0, 8]))
            img, ids = render(V, T, F, tex, R, C, 50 / 36 * w, w, h)
            img[ids < 0] = 255
            cv2.putText(img, f"{name} {vn}", (10, 30), 0, 0.8, (0, 0, 255), 2)
            row.append(img)
        rows.append(np.hstack(row))
    cv2.imwrite(str(W / "gcp_curate2" / "cmp_v7_v11_v12.png"), np.vstack(rows))
    log("comparison -> gcp_curate2/cmp_v7_v11_v12.png")
    run("tools_rhino_pieces.py", "place", str(v12), "RealityScan v12 (v7 shape, all placed footage + photos)")
    log("done")


if __name__ == "__main__":
    main()
