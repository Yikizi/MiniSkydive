"""The planner looks back: a film with a known story, and what the tools say about it."""
import asyncio
import io
import json
import sys
import time
from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from skydive_agent.actions.scripts import ScriptTools, parse_tool_call
from skydive_agent.agent.runtime import OpenGoal
from test_goals_and_scripts import Models, make, plan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
W, H, FPS = 640, 416, 30


def film(folder, start, seconds=16):
    """In files of 5 s: a red square goes right at 100 px/s for 3 s, then stands; something green flashes from 8.0 to 8.3 s."""
    folder.mkdir()
    for part in range(0, seconds, 5):
        t0 = start + part
        with av.open(str(folder / f"{round(t0 * 1000)}.mp4"), "w") as out:
            s = out.add_stream("libx264", rate=FPS, options={"crf": "12", "g": "30", "bf": "0"})
            c = s.codec_context
            c.width, c.height, c.pix_fmt = W, H, "yuv420p"
            for i in range(min(5, seconds - part) * FPS):
                t = part + i / FPS
                a = np.full((H, W, 3), 245, np.uint8)
                x = int(20 + 100 * min(t, 3))
                a[190:226, x : x + 36] = (224, 32, 32)
                if 8 <= t < 8.3:
                    a[40:100, 520:600] = (0, 160, 0)
                f = av.VideoFrame.from_ndarray(a, format="rgb24")
                f.pts, f.time_base = i, Fraction(1, FPS)
                out.mux(s.encode(f))
            out.mux(s.encode(None))


def run(tools, code):
    async def go():
        script = await tools.begin(parse_tool_call(f"run_bash $PY - <<'PY'\nfrom replay import *\n{code}\nPY"))
        return await tools.finish(script)

    return asyncio.run(go())


@pytest.fixture
def tools(tmp_path):
    start = int(time.time()) - 20  # fixture click is at a fixed .250 fraction
    film(tmp_path / "video", start)
    rows = [
        {"ts": start + 0.5, "kind": "user_input", "source": "voice", "text": "park the car"},
        {"ts": start + 1, "kind": "fast_action", "raw": "click 5 5", "results": [{"raw": "click 5 5", "ok": True, "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start + 1)) + ".250"}]},
        {"ts": start + 9, "kind": "bash", "command": "$PY - <<'PY'\nfrom hands import *\nclick(1,2)\nPY", "elapsed_ms": 1500, "exit_code": 0, "stdout": "ok\nsecond line"},
        {"ts": start + 300, "kind": "user_input", "source": "voice", "text": "later"},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    tools = ScriptTools(tmp_path)
    tools.recording, tools.start = tmp_path / "video", start
    return tools


def test_where_and_when(tools):
    s = tools.start
    res = run(tools, f"""
p = track("#e02020", {s}, {s} + 6)
print("LEN", len(p), round(p[-1][1]))
for a, b, box, share in changes({s} + 5, {s} + 12): print("CHANGE", round(a - {s}, 2), round(b - {s}, 2), box)
print("PIXEL", picture({s} + 8.1)[70, 560].tolist(), picture({s} + 9)[70, 560].tolist())
print("FPS", sum(1 for _ in video({s} + 1, {s} + 11, fps=5)), sum(1 for _ in video({s} + 1, {s} + 11)))
print("CUT", next(video({s} + 1, {s} + 2, box=(10, 20, 30, 40)))[1].shape)
""")
    assert res.exit_code == 0, res.stderr
    out = res.stdout
    speed = [float(line.split(" px/s x")[0].split()[-1]) for line in out.splitlines() if " px/s x" in line]
    assert abs(speed[0] - 100) < 4 and abs(speed[-1]) < 4, out
    assert "LEN 18" in out and "338" in out
    flash = [line for line in out.splitlines() if line.startswith("CHANGE")]
    a, b = (float(v) for v in flash[0].split()[1:3])
    assert abs(a - 8.0) < 0.05 and (abs(b - 8.0) < 0.05 or abs(b - 8.3) < 0.06), flash
    assert "PIXEL [" in out and "245, 245" in out
    five, all_ = (int(v) for v in out.split("FPS ")[1].split()[:2])
    assert 49 <= five <= 53 and 295 <= all_ <= 303
    assert "CUT (40, 30, 3)" in out


def test_progress_is_not_an_exit(tmp_path):
    tools = ScriptTools(tmp_path)
    t = time.time() - 12
    rows = [
        dict(ts=t, kind="bash", stdout="Still running as old; it goes on.", exit_code=0),
        dict(ts=t+1, kind="script_start", name="current"),
        dict(ts=t+2, kind="bash", tool_result=True, exit_code=None),
        dict(ts=t+3, kind="script_end", name="current", elapsed_ms=2000, exit_code=7),
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, rows)))
    res = run(tools, "timeline(-20, screen=False)")
    assert "in progress" in res.stdout
    assert res.stdout.count("SCRIPT ends") == 1
    assert "exit 7: current" in res.stdout


def test_it_shows_pictures_and_a_timeline(tools):
    s = tools.start
    res = run(tools, f"""
timeline({s}, {s} + 10)
sheet({s}, {s} + 12, n=6, pick="change")
look({s} + 8.1, box=(500, 20, 120, 100))
show(np.zeros((50, 60, 3), np.uint8), "mine")
save("cut.mp4", {s} + 1, {s} + 4)
""")
    assert res.exit_code == 0, res.stderr
    lines = res.stdout.splitlines()
    order = [next(i for i, line in enumerate(lines) if w in line) for w in ("USER: park the car", "TERRA: click 5 5", "SCRIPT starts: click(1,2)", "SCRIPT ends after 1.5s")]
    assert order == sorted(order) and "later" not in res.stdout and "screen moves" in res.stdout
    assert [label for label, _ in res.pictures][2] == "mine" and "6 moments" in res.pictures[0][0] and "enlarged" in res.pictures[1][0]
    close = Image.open(io.BytesIO(res.pictures[1][1]))
    r, g, b = close.getpixel((close.width // 2, close.height // 2))
    assert g > 120 and r < 60  # the flash
    with av.open(str(tools.cwd / "cut.mp4")) as f:
        assert abs(float(f.duration / av.time_base) - 3) < 0.2


def test_nothing_recorded(tmp_path):
    res = run(ScriptTools(tmp_path), "look(-3)")
    assert res.exit_code == 1 and "no recording" in res.stderr


def test_pictures_reach_the_planner_and_the_third_try_gets_a_hint(tmp_path):
    async def go():
        script = "run_bash[name=park] python3 -c 'print(1)'"
        llm = Models(['escalate "x"', 'done "ok"'], [plan(script), plan(script), plan(script), plan(done=True)])
        rt, _ = make(tmp_path, llm)
        rt.tools.recording = tmp_path
        await rt.submit_text("park it", wait=True)
        assert ["That was try 3 of park" in p for p in llm.slow_prompts].count(True) == 1
        goal = OpenGoal("x")
        rt.tools.recording = None
        for _ in range(3):
            rt._count_try(goal, "park")
        assert not any("try" in n for n in rt.tools.notices)  # nothing to look at

        from skydive_agent.actions.bash_tool import BashExecResult

        seen = []
        rt.reflector.llm = type("L", (), {"reflect_low_thinking": lambda self, m: seen.append(m) or llm.reflect_low_thinking(m)})()
        llm.slow = [plan(done=True)] if hasattr(llm, "slow") else None
        res = BashExecResult("x", 0, "", "", 5, pictures=[("sheet one", b"\xff\xd8a"), ("close", b"\xff\xd8b")])
        try:
            await rt.reflector.evaluate_with_bash(goal="g", step=1, memory=rt.memory, bash_result=res)
        except Exception:
            pass  # the fake model may have run out of answers; what it was sent is what counts
        content = seen[0][-1]["content"]
        assert sum(p["type"] == "image_url" for p in content) == 2 and "1. sheet one\n2. close" in content[0]["text"]
        await rt.aclose()

    asyncio.run(go())
