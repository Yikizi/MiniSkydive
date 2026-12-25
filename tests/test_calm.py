"""Waiting for the result of an input, with things around it that move anyway. A thread plays the screen."""
import asyncio
import ctypes
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

from skydive_agent.actions.screen_feed import HEADER, SLOTS, ScreenFeed
from skydive_agent.script_lib import calm

W, H = 640, 416
LIB = Path(calm.__file__).parent


class Screen:
    """draw(a, t) changes the picture; t is the time since the input. A picture is stored only if something changed, as on a Mac."""

    def __init__(self, draw, *, signal=True, fps=60):
        self.draw, self.signal, self.fps, self.input = draw, signal, fps, None
        self.stop = threading.Event()
        self.mem = bytearray(HEADER + SLOTS * H * W * 4)
        self.name = f"/msk-test-{time.time_ns()}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        time.sleep(self.lead)
        self.src = calm.Pictures(self.mem, W, H, SLOTS, self.name)
        return self

    lead = 0.7

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def run(self):
        u64, f64 = np.frombuffer(self.mem, np.uint64, count=512), np.frombuffer(self.mem, np.float64, count=512)
        pics = np.frombuffer(self.mem, np.uint8, offset=HEADER, count=SLOTS * H * W * 4).reshape(SLOTS, H, W, 4)
        lib, n, last, begun = ctypes.CDLL(None), 0, None, time.time()
        while not self.stop.is_set():
            now = time.time()
            a = np.full((H, W, 4), 200, np.uint8)
            self.draw(a, now - self.input if self.input else -1.0, now - begun)
            if last is None or (a != last).any():
                n += 1
                i = (n - 1) % SLOTS
                u64[8 + 2 * i] = 0
                pics[i] = a
                f64[9 + 2 * i] = now
                u64[8 + 2 * i] = u64[3] = n
                last = a
                if self.signal:
                    lib.notify_post(f"ai.miniskydive.feed{self.name}".encode())
            time.sleep(max(0, now + 1 / self.fps - time.time()))

    def act(self, **how):
        self.input = time.time()
        r = calm.settle(self.src, self.input, **how)
        return r, r.at - self.input, time.time() - self.input


def box(a, x, y, w, h, v):
    a[y : y + h, x : x + w] = v


def video(a, now):
    box(a, 400, 20, 120, 80, int(now * 60) * 37 % 250)


@pytest.mark.parametrize("signal", [True, False])
def test_it_ends_when_the_result_is_there(signal):
    def draw(a, t, now):
        if t > 0.12:
            box(a, 100, 100, 200, int(200 * min(1, (t - 0.12) / 0.15)), 90)  # a menu unfolds until 0.27 s

    with Screen(draw, signal=signal) as s:
        r, at, total = s.act(pointer=(50, 50))
        assert r.reacted and r.calm and 0.22 < at < 0.33 and total < 0.45
        assert s.src.signal.heard == signal


def test_what_moved_before_does_not_count():
    def draw(a, t, now):
        video(a, now)
        if t > 0.2:
            box(a, 100, 250, 200, 60, 90)

    with Screen(draw) as s:
        r, at, total = s.act(pointer=(50, 50))
        assert r.reacted and r.calm and 0.17 < at < 0.27 and total < 0.4

    with Screen(lambda a, t, now: video(a, now)) as s:
        r, at, total = s.act(pointer=(50, 50))
        assert not r.reacted and 0.28 < total < 0.45


def test_a_blinking_caret_is_not_the_result():
    def draw(a, t, now):
        box(a, 300, 300, 2, 18, 0 if now % 0.4 < 0.2 else 200)
        if t > 0.25:
            box(a, 100, 50, 200, 60, 90)

    s = Screen(draw)
    s.lead = 1.6
    with s:
        r, at, _ = s.act(pointer=(50, 50))
        assert r.reacted and 0.22 < at < 0.32


def test_a_button_that_lights_up_is_only_a_receipt():
    def draw(a, t, now):
        if 0 <= t:
            box(a, 80, 80, 90, 28, 120)
        if t > 0.28:
            box(a, 100, 200, 300, 150, 60)

    with Screen(draw) as s:
        r, at, _ = s.act(pointer=(120, 94))
        assert r.reacted and 0.25 < at < 0.35

    with Screen(lambda a, t, now: box(a, 80, 80, 20, 20, 0) if t > 0.03 else None) as s:  # a tick box: nothing else comes
        r, _, total = s.act(pointer=(90, 90))
        assert r.reacted and r.calm and "pointer" in r.why and total < 0.45


def test_an_endless_animation_does_not_hold_it_up():
    def draw(a, t, now):
        if t > 0.1:
            box(a, 100, 200, 300, 150, 60)
            box(a, 200, 250, 40, 40, int(now * 60) * 37 % 250)  # a spinner in the new window

    with Screen(draw) as s:
        r, _, total = s.act(pointer=(50, 50), most=3)
        assert r.reacted and r.calm and total < 1.1


def test_only_the_wanted_place_counts_and_there_is_an_end():
    def draw(a, t, now):
        if t > 0.05:
            box(a, 500, 20, 60, 60, 90)
        if t > 0.35:
            box(a, 100, 300, 60, 60, 90)

    with Screen(draw) as s:
        r, at, _ = s.act(at=(90, 290, 90, 90), react=1)
        assert r.reacted and 0.32 < at < 0.42

    with Screen(lambda a, t, now: box(a, 0, 0, W, H, int(now * 60) * 37 % 250) if t > 0 else None) as s:
        r, _, total = s.act(most=0.4)
        assert not r.calm and total < 0.6


def test_scripts_are_told_about_wasted_sleeps(tmp_path):
    async def go():
        import _posixshmem
        import mmap

        async def emit(kind, **d):
            if kind != "feed.start":
                return
            fd = _posixshmem.shm_open(d["name"], os.O_RDWR, mode=0)
            screen = Screen(lambda a, t, now: box(a, 100, 100, 200, 100, 90 if (tmp_path / "go").exists() else 200))
            screen.mem, screen.name = mmap.mmap(fd, os.fstat(fd).st_size), d["name"]
            os.close(fd)
            u32, f64 = np.frombuffer(screen.mem, np.uint32, count=16), np.frombuffer(screen.mem, np.float64, count=16)
            u32[1] = 1

            def beat():
                while not screen.stop.wait(0.05):
                    f64[4] = time.time()

            for f in (screen.run, beat):
                threading.Thread(target=f, daemon=True).start()
            emit.screen = screen

        feed = ScreenFeed(emit, busy=lambda: True)
        name = await feed.start(W, H)
        code = f"""
            import sys, time, pathlib
            from hands import *
            import hands
            hands._post = lambda e: pathlib.Path({str(tmp_path / 'go')!r}).touch()
            screen(0, 0, 5, 5); time.sleep(0.5)
            click(20, 20); t = time.time(); time.sleep(1.0); print("SLEPT", round(time.time() - t, 2))
            down(20, 20); time.sleep(0.5); up(20, 20)
            pathlib.Path({str(tmp_path / 'go')!r}).unlink(); time.sleep(0.2)
            patient(); click(20, 20); t = time.time(); a = screen(150, 150, 2, 2); print("SAW", int(a[0, 0, 0]), round(time.time() - t, 2))
        """
        env = {**os.environ, "PYTHONPATH": str(LIB), "HANDS_FEED": name, "HANDS_W": str(W), "HANDS_H": str(H)}
        p = await asyncio.create_subprocess_exec(sys.executable, "-c", textwrap.dedent(code), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = (x.decode() for x in await p.communicate())
        assert p.returncode == 0, err
        slept = float(out.split("SLEPT ")[1].split()[0])
        saw, took = out.split("SAW ")[1].split()
        assert 0.98 < slept < 1.1  # a sleep keeps its length
        assert "2 fixed sleeps" in err and "took 1.2 s" in err, err
        assert int(saw) == 90 and float(took) < 0.6
        emit.screen.stop.set()

        feed.acted("click", (20, 20))
        assert (await feed.settled(80))[1:] == (W, H)
        await feed.stop()

    asyncio.run(go())
