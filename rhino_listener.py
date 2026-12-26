# -*- coding: utf-8 -*-
"""Live link for Claude: run inside Rhino 7 with  _RunPythonScript  (IronPython 2.7).

No Python threads (they crashed Rhino 7): a WinForms timer on Rhino's own UI thread
polls a .NET TcpListener on 127.0.0.1:8765 (this computer only) every 0.2 s. Code
sent by tools_rhino_send.py runs with rs, sc, Rhino and System available; the reply
is what it printed plus any error. Every error is caught and also written to
rhino_listener.log next to this script. Run the script again to stop the listener.
"""
import clr
clr.AddReference("System.Windows.Forms")
import os
import sys
import traceback
import System
from System.Net import IPAddress
from System.Net.Sockets import TcpListener
from System.Text import Encoding
from System.Windows.Forms import Timer
import Rhino
import rhinoscriptsyntax as rs
import scriptcontext as sc

PORT = 8765
KEY = "claude_listener"
END = "\n<<END>>\n"
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rhino_listener.log")


def log(msg):
    try:
        f = open(LOG, "a")
        f.write(msg + "\n")
        f.close()
    except Exception:
        pass


class Out(object):
    def __init__(self):
        self.parts = []

    def write(self, s):
        self.parts.append(unicode(s))

    def flush(self):
        pass


def run_code(code):
    out = Out()
    old = sys.stdout
    sys.stdout = out
    try:
        g = {"rs": rs, "sc": sc, "Rhino": Rhino, "System": System, "__name__": "__claude__"}
        exec code in g
    except Exception:
        out.parts.append(unicode(traceback.format_exc()))
    finally:
        sys.stdout = old
    try:
        sc.doc.Views.Redraw()
    except Exception:
        pass
    return u"".join(out.parts) or u"ok"


def handle(client):
    client.ReceiveTimeout = 10000
    client.SendTimeout = 10000
    stream = client.GetStream()
    buf = System.Array.CreateInstance(System.Byte, 65536)
    data = System.IO.MemoryStream()
    while True:
        n = stream.Read(buf, 0, buf.Length)
        if n <= 0:
            break
        data.Write(buf, 0, n)
        text = Encoding.UTF8.GetString(data.ToArray())
        if text.endswith(END):
            break
    text = Encoding.UTF8.GetString(data.ToArray())
    if text.endswith(END):
        text = text[: -len(END)]
    reply = run_code(text)
    raw = Encoding.UTF8.GetBytes(reply)
    stream.Write(raw, 0, raw.Length)
    stream.Flush()


def tick(sender, e):
    state = sc.sticky.get(KEY)
    if not state:
        return
    client = None
    try:
        if state["listener"].Pending():
            client = state["listener"].AcceptTcpClient()
            handle(client)
    except Exception:
        log(traceback.format_exc())
    finally:
        if client is not None:
            try:
                client.Close()
            except Exception:
                pass


def stop(state):
    try:
        state["timer"].Stop()
        state["timer"].Dispose()
    except Exception:
        log(traceback.format_exc())
    try:
        state["listener"].Stop()
    except Exception:
        log(traceback.format_exc())
    sc.sticky.pop(KEY, None)


def start():
    listener = TcpListener(IPAddress.Loopback, PORT)
    listener.Start()
    timer = Timer()
    timer.Interval = 200
    timer.Tick += tick
    sc.sticky[KEY] = {"listener": listener, "timer": timer}
    timer.Start()


try:
    old_state = sc.sticky.get(KEY)
    if old_state and "timer" in old_state:
        stop(old_state)
        print("Claude listener stopped.")
    else:
        sc.sticky.pop(KEY, None)          # leftover from the old threaded version
        start()
        print("Claude listener running on 127.0.0.1:%d (log: %s). Run again to stop." % (PORT, LOG))
except Exception:
    log(traceback.format_exc())
    print("Claude listener could not start; see " + LOG)
