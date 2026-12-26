"""Send IronPython code to the Rhino 7 listener (rhino_listener.py) and print the reply.

    python tools_rhino_send.py <script.py>
    python tools_rhino_send.py -c "print(rs.UnitSystemName())"
"""
import socket
import sys
from pathlib import Path


def send(code, port=8765, timeout=620):
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(code.encode("utf-8") + b"\n<<END>>\n")
        s.shutdown(socket.SHUT_WR)
        reply = b""
        while chunk := s.recv(65536):
            reply += chunk
    return reply.decode("utf-8", "replace")


if __name__ == "__main__":
    code = sys.argv[2] if sys.argv[1] == "-c" else Path(sys.argv[1]).read_text(encoding="utf-8")
    print(send(code))
