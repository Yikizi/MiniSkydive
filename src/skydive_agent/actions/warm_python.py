"""Keeps one Python with `hands` loaded for the next script. script_lib/warm.py is the other side."""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Spare:
    path: str
    proc: asyncio.subprocess.Process

    @property
    def untouched(self) -> bool:
        return self.proc.returncode is None and os.path.exists(self.path)


class WarmPython:
    def __init__(self) -> None:
        self._dir = ""
        self._spare: Spare | None = None
        self._making: asyncio.Task[None] | None = None
        self._count = 0
        self._closed = False

    def prepare(self, env: dict[str, str], *, after_s: float = 0.0) -> None:
        if not self._closed and self._spare is None and (self._making is None or self._making.done()):
            self._making = asyncio.create_task(self._make(env, after_s))

    async def _make(self, env: dict[str, str], after_s: float) -> None:
        await asyncio.sleep(after_s)  # not while the script before it wants the processor
        self._dir = self._dir or tempfile.mkdtemp(prefix="msk-", dir="/tmp")  # short: a socket's path may have 104 characters
        self._count += 1
        path = f"{self._dir}/{self._count}"
        with suppress(OSError):
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(Path(env["HANDS_LIB"]) / "warm.py"), path, env={**os.environ, **env}, start_new_session=True,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            self._spare = Spare(path, proc)

    def take(self, env: dict[str, str]) -> Spare | None:
        """The waiting Python, if it is ready. The next one is started right away."""
        spare = self._spare
        if spare is not None and spare.proc.returncode is None and not os.path.exists(spare.path):
            return None  # still loading
        self._spare = None
        self.prepare(env, after_s=1.0 if spare else 0.0)
        return spare if spare is not None and spare.untouched else None

    def give_back(self, spare: Spare) -> None:
        """The script did not need it."""
        if self._spare is None and not self._closed:
            self._spare = spare
        else:
            self._end(spare)

    @staticmethod
    def _end(spare: Spare) -> None:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(spare.proc.pid, signal.SIGKILL)

    async def close(self) -> None:
        self._closed = True
        if self._making is not None:
            self._making.cancel()
            await asyncio.gather(self._making, return_exceptions=True)
        if self._spare is not None:
            self._end(self._spare)
            await self._spare.proc.wait()
            self._spare = None
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
