"""Which photos run 32 uses, and for what (2026-12-25). Writes photo_trust_ba13.txt (as tools_photo_trust.py: > 0.6 = photo left out, > 0.1 = no
outline vote) and mask_growth_ba13.tsv (growth 2 px for the 16 new masks; the name also gives the run its own photo cache).
usage (PYTHONPATH=.): python prepare_photos.py <trust file measured with ba13 and the new masks>"""
import sys
from collections import defaultdict
import numpy as np
from tools_sil_eval import read_cameras

O = "work-rs-data2/shipsdf/run32_inputs/"; names = [c["name"] for c in read_cameras("work-rs-data2/control-mesh-ba13")]
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(sys.argv[1], encoding="utf-8") if "\t" in l}; why = defaultdict(list)
q = np.load("work-rs-data2/ship-ba/r3/sol3.npz"); q = {k: q[k] for k in q.files}; sn = [str(n) for n in q["names"]]


def out(n, reason):
    trust[n] = 1.0; why[reason].append(n)


for n in names:
    if n not in sn: out(n, "still on the old camera")
# a part of the ship more than 15 cm beside where the other shots have it (matched details)
ph, X, R, C, f, c = q["ph"], q["X"][q["pt"]], q["R"], q["C"], q["f"], q["c"]; Y = np.einsum("nij,nj->ni", R[ph], X - C[ph]); d = 100 * (f[ph] * Y[:, :2] / Y[:, 2:3] + c[ph] - q["uv"]) * (Y[:, 2:3] / f[ph]); reg = np.digitize(X[:, 0], [22, 45, 68])
for i, n in enumerate(sn):
    for r in range(4):
        g = (ph == i) & (reg == r) & (q["kind"] == 0)
        if g.sum() >= 8 and np.linalg.norm(np.median(d[g], 0)) > (15 if g.sum() >= 10 else 30) and trust.get(n, 0) < 1 and not n.startswith("kzPVXWsR3RA_s000_00"):
            out(n, "a part of the ship is more than 15 cm off")
shots = ("g4bAEaRdmnA_s029", "commons_14-08-12-helsinki-RalfR-N3S_0550", "commons_14-08-12-helsinki-RalfR-N3S_0551", "commons_14-08-12-helsinki-RalfR-N3S_0552", "commons_14-08-12-helsinki-RalfR-N3S_0553", "commons_14-08-12-helsinki-RalfR-N3S_0556")
eye = ("pic_5_518117", "d7f1577e", "JSCI0015_b", "5_Turva_TM_TeroTuominen", "user_sterndeck_aft")
for n in names:
    if n.startswith(shots) and trust.get(n, 0) < 1: out(n, "same shot as frames that are off")
    if n.startswith(eye) and trust.get(n, 0) < 1: out(n, "few clicks only, and off or full of things the model lacks (looked at)")
new = [f"kzPVXWsR3RA_s000_00{i}.jpg" for i in range(80, 96)]
for n in new: trust[n] = max(trust.get(n, 0), 0.3)                       # the harbour crane hides part of the ship: colours yes, outline no
for n, v in trust.items():
    if 0.6 < v < 1.0: trust[n] = 0.5; why["partly hidden, colours used, outline not"].append(n)
open(O + "photo_trust_ba13.txt", "w", encoding="utf-8").write("".join(f"{n}\t{v:.4f}\n" for n, v in sorted(trust.items(), key=lambda a: -a[1])))
g = {l.split("\t")[0]: l.rstrip("\n") for l in open("work-rs-data2/shipsdf/mask_growth_ba12.tsv", encoding="utf-8") if "\t" in l}
for n in new: g[n] = f"{n}\t-2.00\t0\t1920\t0.300"
open(O + "mask_growth_ba13.tsv", "w", encoding="utf-8").write("\n".join(g.values()) + "\n")
v = np.array([trust.get(n, 0) for n in names]); print(f"{len(names)} photos: {(v > .6).sum()} left out, {((v > .1) & (v <= .6)).sum()} colours only, {(v <= .1).sum()} with outline (or on board)")
for k, a in why.items(): print(f"  {k}: {len(a)}: " + ", ".join(n.replace('.jpg', '')[:34] for n in a))
