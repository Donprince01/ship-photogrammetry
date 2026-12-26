"""make_run36.py <test command file> [more options]: run36.cmd = the settings of the short test, for the whole run (33,000 -> 40,000 steps)"""
import sys
S = "work-rs-data2/shipsdf/"; t = open(S + sys.argv[1], encoding="utf-8").read().split(); out = t[3]; assert "test_" in out, out; t[3] = S + "run36"
new = {"--iters": "40000", "--ema-start": "0.95", "--ema-decay": "0.9995", "--ncc-ramp": "300", "--ema-every": "10"}
for k, v in new.items():
    if k in t: t[t.index(k) + 1] = v
for a in sys.argv[2:]:                      # --option=value replaces or adds, --option alone adds
    k, _, v = a.partition("=")
    if k in t and v: t[t.index(k) + 1] = v
    elif k not in t: t += [k] + ([v] if v else [])
open(S + "run36.cmd", "w", encoding="utf-8", newline="\n").write(" ".join(t) + "\n"); print(" ".join(t))
