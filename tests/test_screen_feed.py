"""Scripts see a live picture through shared memory. A thread plays the Mac app here."""
import asyncio
import os
import sys
import textwrap
import threading
import time
import mmap

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

from skydive_agent.actions import screen_feed
from skydive_agent.actions.screen_feed import HEADER, SLOTS, ScreenFeed
from skydive_agent.actions.scripts import ScriptTools, ToolCall

W, H = 640, 416


class App:
    """What ScreenFeed.swift does: open, fill, beat. Picture n has the value n % 250 in blue, 7 in green, 9 in red."""

    def __init__(self, fps=60.0, still_after=10**9, fail=False, deaf=False):
        self.fps, self.still_after, self.fail, self.deaf = fps, still_after, fail, deaf
        self.sent, self.stop = [], threading.Event()

    async def emit(self, kind, **data):
        self.sent.append(kind)
        if kind == "feed.start" and not self.deaf:
            threading.Thread(target=self.run, args=(data["name"],), daemon=True).start()
        if kind == "feed.stop":
            self.stop.set()

    def run(self, name):
        import _posixshmem

        fd = _posixshmem.shm_open(name, os.O_RDWR, mode=0)
        mem = mmap.mmap(fd, os.fstat(fd).st_size)
        os.close(fd)
        u32, u64, f64 = (np.frombuffer(mem, t, count=512) for t in (np.uint32, np.uint64, np.float64))  # whole writes, as in Swift
        if self.fail:
            u32[1] = 2
            return
        pics = np.frombuffer(mem, np.uint8, offset=HEADER, count=SLOTS * H * W * 4).reshape(SLOTS, H, W, 4)
        n, t0 = 0, time.time()
        while not self.stop.is_set():
            f64[4] = time.time()
            if n < self.still_after:
                n += 1
                i = (n - 1) % SLOTS
                u64[8 + 2 * i] = 0
                pics[i] = (n % 250, 7, 9, 255)
                f64[9 + 2 * i] = time.time()
                u64[8 + 2 * i] = u64[3] = n
                u32[1] = 1
            time.sleep(max(0, t0 + n / self.fps - time.time()) if n < self.still_after else 0.1)


def run(tmp_path, app, body, busy=lambda: True):
    async def go():
        tools = ScriptTools(tmp_path, patience_s=20)
        tools.screen, tools.feed = (W, H), ScreenFeed(app.emit, busy=busy)
        code = "$PY - <<'PY'\nfrom hands import *\nimport hands\n" + textwrap.dedent(body) + "\nPY"
        script = await tools.begin(ToolCall("bash", body=code))
        res = await tools.finish(script)
        await tools.feed.stop()
        return res

    return asyncio.run(go())


def test_frames_gives_every_picture_once_and_in_order(tmp_path):
    res = run(tmp_path, App(), """
        got = [(t, int(a[0, 0, 2]), a.shape, a[0, 0].tolist()) for t, a in frames(10, 20, 30, 40, seconds=1.5)]
        n = [g[1] for g in got]
        print(len(got), got[0][2], got[0][3][:2], [b - a for a, b in zip(n, n[1:]) if b - a != 1])
        print(all(b[0] > a[0] for a, b in zip(got[1:], got[2:])))
    """)
    first, second = res.stdout.strip().splitlines()
    count, rest = first.split(" ", 1)
    assert int(count) > 15, res.stdout  # up to 90; a busy machine plays the app more slowly, but none may be missing
    assert rest == "(40, 30, 3) [9, 7] []"
    assert second == "True"


def test_a_slow_loop_skips_but_never_gets_a_torn_picture(tmp_path):
    res = run(tmp_path, App(fps=200), """
        bad = seen = 0
        for t, a in frames(seconds=1.5):
            seen += 1
            bad += len(np.unique(a[:, :, 2])) != 1
            time.sleep(.03)
        print(seen > 2, bad)
    """)
    assert res.stdout.split() == ["True", "0"], res.stdout + res.stderr


def test_a_still_screen_keeps_the_loop_alive_and_screen_is_fast(tmp_path):
    res = run(tmp_path, App(still_after=1), """
        print(len(list(frames(0, 0, 5, 5, seconds=1.1))))
        t = time.perf_counter()
        for _ in range(100): screen(5, 5, 50, 50)
        print((time.perf_counter() - t) * 10 < 3)
    """)
    n, fast = res.stdout.split()
    assert 2 <= int(n) <= 6 and fast == "True"


@pytest.mark.parametrize("app", [App(fail=True), App(deaf=True)])
def test_without_the_app_scripts_take_screenshots(tmp_path, app):
    res = run(tmp_path, app, """
        hands._grab = lambda rect: None
        t = time.perf_counter()
        try: screen()
        except SystemExit as e: print("fell back", time.perf_counter() - t < 1)
    """)
    assert res.stdout.strip() == "fell back True"


def test_the_memory_is_shared_by_scripts_and_goes_away(monkeypatch):
    import _posixshmem

    monkeypatch.setattr(screen_feed, "KEEP_S", 0.1)

    async def go():
        app, busy = App(), [True]
        feed = ScreenFeed(app.emit, busy=lambda: busy[0])
        name = await feed.start(W, H)
        assert await feed.start(W, H) == name and app.sent == ["feed.start"]
        busy[0] = False
        await asyncio.sleep(2.6)
        assert app.sent == ["feed.start", "feed.stop"] and not feed.name
        with pytest.raises(FileNotFoundError):
            _posixshmem.shm_open(name, os.O_RDONLY, mode=0)

    asyncio.run(go())


def test_a_screenshot_from_the_live_picture():
    async def go():
        import io

        from PIL import Image

        app = App(still_after=30)
        feed = ScreenFeed(app.emit, busy=lambda: True)
        assert await feed.settled(80) is None  # not running
        await feed.start(W, H)
        while feed.state != 1:
            await asyncio.sleep(0.01)
        t0 = time.time()
        jpeg, w, h = await feed.settled(90)  # it keeps changing: not later than 0.15 s, plus the encoding
        assert 0.05 < time.time() - t0 < 0.35 and (w, h) == (W, H)
        r, g, b = Image.open(io.BytesIO(jpeg)).getpixel((300, 200))
        assert abs(r - 9) < 6 and abs(g - 7) < 6 and 0 < b < 40
        while feed.published < 30:
            await asyncio.sleep(0.01)
        jpeg, *_ = await feed.settled(90)
        assert abs(Image.open(io.BytesIO(jpeg)).getpixel((300, 200))[2] - 30) < 6  # the last one
        await feed.stop()
        assert await feed.settled(80) is None

    asyncio.run(go())
