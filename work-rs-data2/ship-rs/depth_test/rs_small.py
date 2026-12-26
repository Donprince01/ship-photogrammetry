"""RealityScan command line next to a training run: graphics card hidden (unless --gpu), four processor cores, low priority, no settings changed.
usage: rs_small.py <log> [--gpu] [--limit seconds] -- <RealityScan arguments>"""
import ctypes, os, subprocess, sys, time
i = sys.argv.index("--"); a, args = sys.argv[1:i], sys.argv[i + 1:]; lim = float(a[a.index("--limit") + 1]) if "--limit" in a else 300; env = dict(os.environ)
if "--gpu" not in a: env["CUDA_VISIBLE_DEVICES"] = "-1"
with open(a[0], "w", encoding="utf-8") as f:
    t = time.time(); p = subprocess.Popen([r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe", "-headless", "-silent", os.path.join(os.path.dirname(os.path.abspath(a[0])), "crash"), "-stdConsole"] + args, stdout=f, stderr=subprocess.STDOUT, env=env, creationflags=0x4000 | 0x08000000)
    k = ctypes.WinDLL("kernel32"); k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if "--gpu" not in a: k.SetProcessAffinityMask(int(p._handle), 0xF000)
    try: r = p.wait(lim)
    except subprocess.TimeoutExpired: p.kill(); r = "stopped after the time limit (my own process)"
print("RealityScan exit", r, f"{time.time() - t:.0f} s")
