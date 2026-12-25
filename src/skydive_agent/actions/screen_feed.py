"""A live picture of the screen for the planner's scripts, while one that looks at the screen runs.

The backend creates shared memory, the Mac app fills it (`ScreenFeed.swift`, which describes the layout) and
`script_lib/hands.py` reads it. The app captures because macOS lets a script's own capture hang.
"""
from __future__ import annotations

import asyncio
import mmap
import os
import struct
import sys
import time
import uuid
from contextlib import suppress
from typing import Awaitable, Callable

MAGIC = 0x4B534D46
HEADER = 4096
SLOTS = 24  # 0.4 s at 60 pictures a second, so that a busy script misses nothing
KEEP_S = 30.0  # the next script is usually seconds away


class ScreenFeed:
    def __init__(self, emit: Callable[..., Awaitable[None]], busy: Callable[[], bool]):
        self._emit, self._busy = emit, busy
        self.name = ""
        self._size = (0, 0)
        self._mem: mmap.mmap | None = None
        self._watcher: asyncio.Task[None] | None = None

    @property
    def state(self) -> int:
        """0 starting, 1 live, 2 failed or stopped."""
        return struct.unpack_from("<I", self._mem, 4)[0] if self._mem else 2

    @property
    def published(self) -> int:
        return struct.unpack_from("<Q", self._mem, 24)[0] if self._mem else 0

    async def start(self, width: int, height: int) -> str:
        """The name of the shared memory for `HANDS_FEED`; "" if there is none. Does not wait for the first picture."""
        if sys.platform != "darwin" or not (width and height):
            return ""
        if self.name and self._size == (width, height) and self.state != 2:
            return self.name
        await self.stop()
        import _posixshmem

        name = f"/msk-{uuid.uuid4().hex[:16]}"  # macOS allows 31 characters
        size = HEADER + width * height * 4 * SLOTS
        try:
            fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
            try:
                os.ftruncate(fd, size)
                self._mem = mmap.mmap(fd, size)
            finally:
                os.close(fd)
        except OSError as exc:
            print(f"[FEED] no shared memory: {exc}", flush=True)
            return ""
        struct.pack_into("<IIIII", self._mem, 0, MAGIC, 0, width, height, SLOTS)
        self.name, self._size = name, (width, height)
        await self._emit("feed.start", name=name)
        self._watcher = asyncio.create_task(self._watch())
        return name

    async def _watch(self) -> None:
        t0 = time.perf_counter()
        while self.state == 0 and time.perf_counter() - t0 < 5:
            await asyncio.sleep(0.01)
        took = (time.perf_counter() - t0) * 1000
        if self.state != 1:
            print(f"[FEED] no live picture after {took:.0f} ms (state {self.state}); scripts take screenshots instead", flush=True)
        else:
            print(f"[FEED] live after {took:.0f} ms, {self._size[0]}x{self._size[1]}", flush=True)
        used = time.perf_counter()
        while time.perf_counter() - used < KEEP_S:
            await asyncio.sleep(2)
            if self._busy():
                used = time.perf_counter()
        self._watcher = None
        await self.stop()

    async def stop(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is not None:
            watcher.cancel()
        name, self.name = self.name, ""
        mem, self._mem = self._mem, None
        if mem is not None:
            print(f"[FEED] stopped after {struct.unpack_from('<Q', mem, 24)[0]} pictures", flush=True)
            mem.close()
        if name:
            import _posixshmem

            with suppress(OSError):
                _posixshmem.shm_unlink(name)  # gone once the app and the scripts let go of it
            with suppress(Exception):  # the app may have quit
                await self._emit("feed.stop")
