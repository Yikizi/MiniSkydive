"""A live picture of the screen for the planner's scripts, while one that looks at the screen runs.

The backend creates shared memory, the Mac app fills it (`ScreenFeed.swift`, which describes the layout) and
`script_lib/hands.py` reads it. The app captures because macOS lets a script's own capture hang.
"""
from __future__ import annotations

import asyncio
import io
import mmap
import os
import struct
import sys
import time
import uuid
from contextlib import suppress
from typing import Awaitable, Callable

from PIL import Image

from ..script_lib import calm

MAGIC = 0x4B534D46
HEADER = 4096
SLOTS = 24  # 0.4 s at 60 pictures a second, so that a busy script misses nothing
KEEP_S = 30.0  # the next script is usually seconds away


def _jpeg(pixels: bytes, width: int, height: int, quality: int) -> bytes:
    out = io.BytesIO()
    Image.frombuffer("RGB", (width, height), pixels, "raw", "BGRX", 0, 1).save(out, "JPEG", quality=quality)
    return out.getvalue()


class ScreenFeed:
    def __init__(self, emit: Callable[..., Awaitable[None]], busy: Callable[[], bool]):
        self._emit, self._busy = emit, busy
        self.name = ""
        self._size = (0, 0)
        self._ring: calm.Pictures | None = None
        self._act: tuple[float, str, tuple[int, int] | None] | None = None
        self._mem: mmap.mmap | None = None
        self._watcher: asyncio.Task[None] | None = None

    @property
    def state(self) -> int:
        """0 starting, 1 live, 2 failed or stopped."""
        return struct.unpack_from("<I", self._mem, 4)[0] if self._mem else 2

    @property
    def published(self) -> int:
        return struct.unpack_from("<Q", self._mem, 24)[0] if self._mem else 0

    @property
    def live(self) -> bool:
        return self.state == 1 and self._mem is not None and time.time() - struct.unpack_from("<d", self._mem, 32)[0] < 1

    def acted(self, verb: str, pointer: tuple[int, int] | None = None) -> None:
        """Something was just done to the screen; `settled` then waits for what comes of it."""
        self._act = (time.time(), verb, pointer)

    async def _settle(self) -> None:
        act, self._act = self._act, None
        if self._ring is None:
            self._ring = calm.Pictures(self._mem, *self._size, SLOTS, self.name)
        ring, how = self._ring, {"react": 0.05, "most": 0.15}  # after a script: it has waited itself, so only not mid-change
        if act is not None and time.time() - act[0] < 5:
            typing = act[1] in ("type", "press", "hotkey", "key")
            how = {"pointer": act[2], "typing": typing, "react": 0.8 if act[1].startswith("open") else 0.3, "most": 2.0}
        r = await asyncio.to_thread(calm.settle, ring, act[0] if act else time.time(), **how)
        if act is not None:
            print(f"[SETTLE] {act[1]}: {r.why} after {(r.at - act[0]) * 1000:.0f} ms", flush=True)

    def finished(self, verb: str) -> None:
        """Long input (typing, a drag) is over: what matters is what the screen does from its end on."""
        if self._act and self._act[1] == verb and not verb.startswith("open") and time.time() - self._act[0] > 0.15:
            self._act = (time.time() - 0.03, *self._act[1:])

    async def opened(self) -> None:
        """If the last thing done was opening an app or a page: wait until it is there."""
        if self.live and self._act and self._act[1].startswith("open"):
            await self._settle()

    async def settled(self, quality: int) -> tuple[bytes, int, int] | None:
        """The screen as a JPEG once the last input has had its result, or the screen is still. None without a live picture."""
        if not self.live:
            return None
        await self._settle()
        w, h = self._size
        for _ in range(3):
            n = self.published
            if not self._mem or not n:
                return None
            at = HEADER + ((n - 1) % SLOTS) * w * h * 4
            pixels = self._mem[at : at + w * h * 4]
            if self.published - n < SLOTS - 1:
                return await asyncio.to_thread(_jpeg, pixels, w, h, quality), w, h
        return None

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
            ring, self._ring = self._ring, None
            if ring is not None:
                ring.signal.close()
                del ring
            with suppress(BufferError):  # someone is still waiting on it; it goes with them
                mem.close()
        if name:
            import _posixshmem

            with suppress(OSError):
                _posixshmem.shm_unlink(name)  # gone once the app and the scripts let go of it
            with suppress(Exception):  # the app may have quit
                await self._emit("feed.stop")
