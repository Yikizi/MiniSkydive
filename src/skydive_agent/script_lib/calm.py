"""Wait for what an input does to the screen, instead of for a guessed time.

An input has a *result*: the screen changes because of it, and then stops changing. `settle` waits for exactly that. It knows
 - what was moving before the input (a video, a spinner, a blinking caret): that is not the result;
 - that a button lighting up under the pointer is a receipt, not the result;
 - that something which keeps moving for half a second without spreading is an animation, and does not hold it up.
The pictures come from the shared memory the app fills (ScreenFeed.swift); a system notification says when there is a new one.
"""
from __future__ import annotations

import ctypes
import os
import select
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

TILE = 32  # screenshot pixels
RECEIPT = 72  # px around the pointer: the size of a button and its glow


class Signal:
    """Becomes ready when the app has stored a picture (Darwin notification). Without it: look every 2 ms."""

    def __init__(self, name: str):
        self.fd = self.token = -1
        try:
            lib = ctypes.CDLL(None)
            fd, token = ctypes.c_int(-1), ctypes.c_int(-1)
            if lib.notify_register_file_descriptor(f"ai.miniskydive.feed{name}".encode(), ctypes.byref(fd), 0, ctypes.byref(token)) == 0:
                self.fd, self.token, self._lib = fd.value, token.value, lib
                os.set_blocking(self.fd, False)
        except (OSError, AttributeError):
            pass
        self.heard = False

    def wait(self, timeout: float) -> None:
        if self.fd < 0:
            time.sleep(max(0.0, min(timeout, 0.002)))
            return
        # Until it has been heard once, the app may be one that does not send it.
        if select.select([self.fd], [], [], max(0.0, timeout if self.heard else min(timeout, 0.002)))[0]:
            self.heard = True
            try:
                os.read(self.fd, 4096)
            except BlockingIOError:
                pass

    def close(self) -> None:
        if self.token >= 0:
            self._lib.notify_cancel(self.token)
            self.fd = self.token = -1


class Pictures:
    """The ring of the last pictures, small enough to compare quickly."""

    def __init__(self, mem, width: int, height: int, slots: int, name: str = ""):
        self.w, self.h, self.slots = width, height, slots
        self.u64, self.f64 = np.frombuffer(mem, np.uint64, count=512), np.frombuffer(mem, np.float64, count=512)
        self.pictures = np.frombuffer(mem, np.uint8, offset=4096, count=slots * height * width * 4).reshape(slots, height, width, 4)
        self.signal = Signal(name)

    def newest(self) -> int:
        return int(self.u64[3])

    def small(self, n: int):
        """(when it was on the screen, half size, one channel) of picture n, or None if it has been written over."""
        i = (n - 1) % self.slots
        number, t = int(self.u64[8 + 2 * i]), float(self.f64[9 + 2 * i])
        a = self.pictures[i, ::2, ::2, 1].copy()
        return (t, a) if number == n == int(self.u64[8 + 2 * i]) else None

    def wait(self, timeout: float) -> None:
        self.signal.wait(timeout)


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which tiles differ. Three pixels are enough: a caret or a tick is small."""
    k = TILE // 2
    d = np.maximum(a, b) - np.minimum(a, b) > 22
    h, w = d.shape
    d = d[: h - h % k, : w - w % k]
    return d.reshape(h // k, k, w // k, k).sum((1, 3)) >= 3


@dataclass
class Settled:
    reacted: bool  # the screen changed because of the input
    calm: bool  # and it has stopped
    at: float  # when it was done changing, or when it was clear that nothing comes
    took: float
    why: str


def _around(shape, x, y, w, h) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[max(0, int(y) // TILE) : int(y + h - 1) // TILE + 1, max(0, int(x) // TILE) : int(x + w - 1) // TILE + 1] = True
    return m


def settle(src, since: float, *, pointer=None, typing=False, at=None, react=0.3, calm=0.06, most=3.0, stop=None) -> Settled:
    """Wait until the result of the input made at `since` (time.time()) is on the screen.

    pointer: where it was clicked; typing: it was a key; at: only changes in this box (x, y, w, h) count.
    react: how long to wait for a first change; calm: how long nothing may change; most: give up after this.
    """
    began = time.time()
    n = src.newest()
    earlier, later, k = [], [], n
    while k > max(0, n - src.slots + 2) and (got := src.small(k)) is not None:
        (earlier if got[0] < since else later).append(got)
        k -= 1
    if not earlier and not later:
        src.wait(react)
        return Settled(False, True, time.time(), time.time() - began, "no picture")
    earlier.reverse()
    before = earlier[-1] if earlier else later[-1]
    k = n - len(later)
    # What was moving anyway. Over a still screen the ring reaches far back, so a caret that blinks shows up here too.
    diffs = [(b[0], changed(a[1], b[1])) for a, b in zip(earlier, earlier[1:])]
    busy = np.zeros(changed(before[1], before[1]).shape, bool)
    if len(diffs) >= 3:
        fast = [d for t, d in diffs if since - t < 0.5]
        if len(fast) >= 6:
            busy |= np.mean(fast, axis=0) > 0.5
        if not typing and diffs[-1][0] - diffs[0][0] > 0.4:
            busy |= np.sum([d for _, d in diffs], axis=0) >= 3
    counts = np.ones(busy.shape, bool) if at is None else _around(busy.shape, *at)
    receipt = _around(busy.shape, pointer[0] - RECEIPT, pointer[1] - RECEIPT, 2 * RECEIPT, 2 * RECEIPT) if pointer and at is None else None
    last, first, last_change, noted = before, None, 0.0, None
    recent: deque = deque()
    while True:
        newest = src.newest()
        k = max(k, newest - src.slots + 2)
        while k < newest:
            k += 1
            got = src.small(k)
            if got is None or got[0] <= last[0]:
                continue
            d = changed(last[1], got[1])
            last = got
            recent.append((got[0], d))
            while recent and got[0] - recent[0][0] > 0.5:
                recent.popleft()
            if first and got[0] - first > 0.5 and len(recent) >= 8:
                endless = np.mean([r for _, r in recent], axis=0) > 0.6
                if (endless & ~busy).any():
                    busy |= endless
                    last_change = max([t for t, r in recent if (r & counts & ~busy).any()], default=first)
            real = d & counts & ~busy
            if not real.any():
                continue
            if receipt is not None and first is None and not (real & ~receipt).any():
                noted = got[0]
                continue
            first, last_change = first or got[0], got[0]
        now = time.time()
        if first:
            left = last_change + calm - now
            if left <= 0:
                return Settled(True, True, last_change, now - began, "calm")
        else:
            left = since + react - now
            if left <= 0:
                return Settled(noted is not None, True, noted or now, now - began, "only under the pointer" if noted else "nothing changed")
        if now - began > most or stop is not None and stop():
            return Settled(first is not None, False, now, now - began, "still changing")
        src.wait(min(left, began + most - now + 0.001))

