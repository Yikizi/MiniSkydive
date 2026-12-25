"""Give this command to the Python that waits at $HANDS_SPARE (see warm.py). Whatever does not work out runs normally."""
import _socket
import os
import sys

args = sys.argv[1:]
conn = None
if args[:1] == ["-u"]:
    args = args[1:]
    os.environ["PYTHONUNBUFFERED"] = "1"
if not args or args[0] in ("-", "-c") or not args[0].startswith("-"):
    try:
        conn = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        conn.settimeout(1)
        conn.connect(os.environ["HANDS_SPARE"])
        ready = conn.recv(1) == b"k"
        conn.settimeout(None)
    except (OSError, KeyError):
        ready = False
else:
    ready = False
if not ready:
    os.execv(os.environ["HANDS_PYTHON"], [os.environ["HANDS_PYTHON"], *args])
data = b"\0\0\0".join((
    os.fsencode(os.getcwd()),
    b"\0".join(b"." + os.fsencode(a) for a in args),  # the dot keeps an empty argument
    b"\0".join(k + b"=" + v for k, v in os.environb.items()),
))
data = len(data).to_bytes(8, "little") + data
fds = b"".join(n.to_bytes(4, sys.byteorder) for n in (0, 1, 2))
sent = conn.sendmsg([data[: 1 << 15]], [(_socket.SOL_SOCKET, _socket.SCM_RIGHTS, fds)])
conn.sendall(data[sent:])
code = conn.recv(1)
os._exit(code[0] if code else 1)
