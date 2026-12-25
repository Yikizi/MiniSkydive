"""A Python that has already loaded `hands` and waits for one script. Loading it takes up to a second; this way nobody waits.

handover.py connects and passes its arguments, folder, environment and stdin/stdout/stderr. The script then runs here as if it
had been started normally. If handover.py goes away (Esc, stop_script), this process and everything it started ends too.
"""
import atexit
import importlib
import os
import signal
import socket
import sys
import threading
import traceback
import types

import calm
import hands

used = threading.Event()
done = threading.Event()


def end_with_parent():
    while not used.wait(2):
        if os.getppid() == 1:  # the backend was killed and could not clean up
            os.unlink(path)
            try:
                os.rmdir(os.path.dirname(path))
            finally:
                os._exit(0)


def end_with_caller(conn):
    try:
        gone = not conn.recv(1)
    except OSError:
        gone = True
    if gone and not done.is_set():
        try:
            hands.let_go()
        finally:
            os.killpg(0, signal.SIGKILL)


def receive(conn):
    data, fds, _, _ = socket.recv_fds(conn, 1 << 16, 3)
    size = int.from_bytes(data[:8], "little")
    data = data[8:]
    while len(data) < size:
        more = conn.recv(1 << 16)
        if not more:
            os._exit(1)
        data += more
    cwd, args, env = (part.split(b"\0") if part else [] for part in data.split(b"\0\0\0"))
    return fds, os.fsdecode(cwd[0]), [os.fsdecode(a[1:]) for a in args], dict(os.fsdecode(e).split("=", 1) for e in env)


def run(args):
    """What `python ARGS` would do, for a script on stdin, after -c, or in a file."""
    first = args[0] if args else "-"
    if first == "-c":
        source, name, sys.argv, sys.path[0] = args[1], "<string>", ["-c", *args[2:]], ""
    elif first == "-":
        source, name, sys.argv, sys.path[0] = sys.stdin.buffer.read(), "<stdin>", args or [""], ""
    else:
        with open(first, "rb") as f:
            source = f.read()
        name, sys.argv, sys.path[0] = first, args, os.path.dirname(os.path.abspath(first))
    main = types.ModuleType("__main__")
    if name == first:
        main.__file__ = os.path.abspath(name)
    sys.modules["__main__"] = main
    try:
        exec(compile(source, name, "exec"), main.__dict__)
        return 0
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            return (e.code or 0) & 0xFF
        print(e.code, file=sys.stderr)
        return 1
    except BaseException as e:
        traceback.print_exception(type(e), e, e.__traceback__.tb_next)
        return 1


path = sys.argv[1]
server = socket.socket(socket.AF_UNIX)
server.bind(path + ".new")
server.listen(4)
os.rename(path + ".new", path)  # whoever sees it can use it
threading.Thread(target=end_with_parent, daemon=True).start()
conn, _ = server.accept()
used.set()
os.unlink(path)
conn.sendall(b"k")
server.close()
fds, cwd, args, env = receive(conn)
for target, fd in enumerate(fds):
    os.dup2(fd, target)
    os.close(fd)
threading.Thread(target=end_with_caller, args=(conn,), daemon=True).start()
os.chdir(cwd)
os.environ.clear()
os.environ.update(env)
sys.path += [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in sys.path]
if env.get("PYTHONUNBUFFERED"):
    sys.stdout.reconfigure(write_through=True)
importlib.reload(calm)
importlib.reload(hands)  # the app in front now, the picture size and the live picture of this script
code = run(args)
try:
    threading._shutdown()  # threads the script left running
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
except BaseException:
    pass
for fd in (1, 2):
    os.close(fd)
done.set()
try:
    conn.sendall(bytes([code]))
except OSError:
    pass
os._exit(code)
