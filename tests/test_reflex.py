"""A reflex acts on a cue without a model, again each time, and ends with its goal."""
import asyncio
import re
import sys
import threading

import pytest

from skydive_agent.actions.scripts import ScriptTools, parse_tool_call, split_plan

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

from skydive_agent.actions.screen_feed import ScreenFeed
from test_screen_feed import H, W, App

LINE = "set_reflex verify when=300,200 is=#4285f4 tol=30: click 320 210 && press enter"


def test_the_library_survives_a_pythonpath_of_the_script(tmp_path):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "chessish.py").write_text("x = 7\n")

    async def go():
        tools = ScriptTools(tmp_path)
        for prefix, extra in (("PYTHONPATH=./mine ", "import chessish; print(chessish.x)"), ("", "print(7)")):
            script = await tools.begin(parse_tool_call(f"run_bash {prefix}$PY - a <<'PY'\nimport sys\nfrom hands import *\n{extra}\nprint(sys.argv[1])\nPY"))
            res = await tools.finish(script)
            assert res.stdout.split() == ["7", "a"], res

    asyncio.run(go())


def test_lines():
    calls, rest = split_plan(LINE + "\nSay \"Now look sad.\"")
    assert [c.kind for c in calls] == ["set_reflex"] and rest.startswith("Say")
    assert parse_tool_call("drop_reflex verify").kind == "stop"
    assert parse_tool_call("set_duty a every=0.1: click 1 1").every_s == 0.3


class Button(App):
    """Gray, and blue (#4285f4) while `on` is set."""

    def __init__(self):
        super().__init__()
        self.on = threading.Event()

    def run(self, name):
        import mmap, os, time
        import _posixshmem
        import numpy as np
        from skydive_agent.actions.screen_feed import HEADER, SLOTS

        fd = _posixshmem.shm_open(name, os.O_RDWR, mode=0)
        mem = mmap.mmap(fd, os.fstat(fd).st_size)
        os.close(fd)
        u32, u64, f64 = (np.frombuffer(mem, t, count=512) for t in (np.uint32, np.uint64, np.float64))
        pics = np.frombuffer(mem, np.uint8, offset=HEADER, count=SLOTS * H * W * 4).reshape(SLOTS, H, W, 4)
        n = 0
        while not self.stop.is_set():
            n += 1
            i = (n - 1) % SLOTS
            u64[8 + 2 * i] = 0
            pics[i] = (0xF4, 0x85, 0x42, 255) if self.on.is_set() else (0xA6, 0xA0, 0x9A, 255)
            f64[9 + 2 * i] = f64[4] = time.time()
            u64[8 + 2 * i] = u64[3] = n
            u32[1] = 1
            time.sleep(1 / 60)


def test_it_fires_at_once_and_every_time(tmp_path, monkeypatch):
    import skydive_agent.actions.scripts as scripts

    real = scripts.json.dumps
    monkeypatch.setattr(scripts.json, "dumps", lambda v, **k: real({**v, "dry": True} if "do" in v else v, **k))  # no real clicks

    async def go():
        app = Button()
        tools = ScriptTools(tmp_path)
        tools.screen, tools.feed = (W, H), ScreenFeed(app.emit, busy=lambda: True)
        res = await tools.begin(parse_tool_call(LINE))
        assert res.exit_code == 0 and "watching" in res.stdout, res
        await asyncio.sleep(1.5)
        assert "has not fired yet" in tools.runner.describe()
        for _ in range(3):
            app.on.set()
            await asyncio.sleep(0.4)
            app.on.clear()
            await asyncio.sleep(0.3)
        out = bytes(tools.runner.find("verify").out).decode()
        ms = [int(v) for v in re.findall(r"fired (\d+) ms", out)]
        print(ms)
        assert len(ms) == 3 and sorted(ms)[1] < 100, out
        await tools.runner.stop_task()
        assert tools.runner.running()  # the goal only waits
        await tools.runner.stop_task(reflexes=True)
        assert not tools.runner.running()
        bad = await tools.begin(parse_tool_call("set_reflex x when=1,2 is=#ffffff: open_app Safari"))
        assert bad.exit_code == 1
        await tools.feed.stop()

    asyncio.run(go())
