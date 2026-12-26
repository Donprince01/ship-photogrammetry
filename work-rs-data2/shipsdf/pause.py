"""pause.py <pid> stop|go : puts one of MY OWN runs on hold and lets it go on again (its memory stays)"""
import ctypes, sys
k, n = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll"); k.OpenProcess.restype = ctypes.c_void_p; h = k.OpenProcess(0x0800, False, int(sys.argv[1])); assert h, ctypes.get_last_error()
print(sys.argv[2], "status", hex((n.NtSuspendProcess if sys.argv[2] == "stop" else n.NtResumeProcess)(ctypes.c_void_p(h)) & 0xffffffff))
