import asyncio, os, sys, subprocess, json, re, ctypes
from pathlib import Path


class WinWarm:
    pending = None

    async def spawn(self):
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(Path(__file__).parent.parent / "script_lib" / "win_worker.py"),
            stdin=-1,
            stdout=-1,
            stderr=-1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def prepare(self):
        if self.pending is None:
            self.pending = asyncio.create_task(self.spawn())

    async def close(self):
        if self.pending:
            p = await self.pending
            self.pending = None
            p.stdin.close()
            await p.wait()

    async def run(self, code, env, cwd):
        self.prepare()
        t, self.pending = self.pending, None
        p = await t
        if p.returncode is not None:
            p = await self.spawn()
        self.prepare()
        u = ctypes.windll.user32
        u.GetForegroundWindow.restype = ctypes.c_void_p
        env = dict(env, HANDS_HWND=str(u.GetForegroundWindow() or 0))
        p.stdin.write(json.dumps([code, env, str(cwd)]).encode() + b"\n")
        p.stdin.close()
        return p


def source(cmd):
    m = re.fullmatch(
        r"""(?:\$PY|python3?|%PY%)\s+-c\s+("(?:[^"\\]|\\.)*")""",
        cmd.strip(),
        re.S | re.I,
    )
    if m:
        # Keep Python escapes like backslash-n intact inside the shell argument.
        return m[1][1:-1].replace(r'\"', '"')
    m = re.fullmatch(
        r"""(?:\$PY|python3?|%PY%)\s+-\s*(?:"\$@"\s*)?<<['"]?PY['"]?\s*\n(.*)\nPY""",
        cmd.strip(),
        re.S,
    )
    if m:
        return m[1]
    return None
