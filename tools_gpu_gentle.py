"""Let other programs (Rhino, a game) go first on the graphics card: sets the GPU scheduling class and the CPU priority of
one of MY OWN runs. Windows then serves the others before it.

usage: python tools_gpu_gentle.py <pid> [idle|below|normal]          from a tool: tools_gpu_gentle.gentle()
"""
import ctypes
import os
import sys
from ctypes import wintypes

CLASS = {"idle": (0, 0x40), "below": (1, 0x4000), "normal": (2, 0x20)}       # D3DKMT class, CPU priority class


def gentle(pid=None, level="below"):
    k32, gdi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("gdi32")
    k32.OpenProcess.restype = wintypes.HANDLE; k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]; k32.CloseHandle.argtypes = [wintypes.HANDLE]
    f, g = gdi.D3DKMTSetProcessSchedulingPriorityClass, gdi.D3DKMTGetProcessSchedulingPriorityClass
    f.argtypes = [wintypes.HANDLE, ctypes.c_int]; g.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
    h = k32.OpenProcess(0x0200 | 0x0400, False, pid or os.getpid())               # set + query information
    if not h:
        return f"no access to process {pid}"
    a, b = ctypes.c_int(-1), ctypes.c_int(-1)
    g(h, ctypes.byref(a)); st = f(h, CLASS[level][0]); g(h, ctypes.byref(b)); cpu = k32.SetPriorityClass(h, CLASS[level][1])
    k32.CloseHandle(h)
    return f"GPU class {a.value} -> {b.value} (status {st & 0xffffffff:#x}), CPU priority {'set' if cpu else 'not set'}"


if __name__ == "__main__":
    print(gentle(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "below"))
