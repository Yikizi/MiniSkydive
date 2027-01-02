"""Reminders wake the models; a duty can ask a small model first; neither is lost in a restart."""
import asyncio
import io
import json
import time

from PIL import Image

from skydive_agent.actions.scripts import parse_tool_call, split_plan
from skydive_agent.agent.runtime import OpenGoal, _crop
from skydive_agent.types import ReflectionDecision, ScreenFrame
from test_goals_and_scripts import Models, begin, make, plan, until


def do(text):
    return ReflectionDecision.model_validate_json(plan(text))


def test_lines():
    c = parse_tool_call("remind paul in=2m every=5m: check the worms: 3 to 8")
    assert (c.kind, c.name, c.in_s, c.every_s, c.body) == ("remind", "paul", 120, 300, "check the worms: 3 to 8")
    c = parse_tool_call('set_duty feed every=20 at=1,2,30,40 look="Fewer than 4: yes?": click 1 1 && type "a: b"')
    assert (c.look, c.at, c.body, c.every_s) == ("Fewer than 4: yes?", (1, 2, 30, 40), 'click 1 1 && type "a: b"', 20)
    assert parse_tool_call('set_duty feed every=20: type "x"').look == ""
    calls, rest = split_plan("remind a in=60: look\ndrop_reminder b\nClick 1 1")
    assert [c.kind for c in calls] == ["remind", "drop_reminder"] and rest == "Click 1 1"


def test_a_reminder_wakes_a_quiet_agent_for_the_same_goal(tmp_path):
    async def run():
        llm = Models(['escalate "x"', "click 5 5", 'done "ok"'], [plan("remind dl in=3: see if the download is done", go=False), plan(done=True)])
        rt, did = make(tmp_path, llm)
        await rt.submit_text("install the thing", wait=True)
        assert rt.is_idle and rt._open_goal.status == "paused" and "dl" in rt.upkeep.reminders
        await until(lambda: "click 5 5" in did, timeout=8)
        woken = next(p for p in llm.fast_prompts if "reminder is due" in p)
        assert "see if the download is done" in woken
        await until(lambda: rt.is_idle)
        assert any("install the thing" in p and "(not the user)" in p for p in llm.slow_prompts + llm.fast_prompts)
        assert not rt.upkeep.reminders
        await rt.aclose()

    asyncio.run(run())


def test_a_busy_agent_is_told_once_and_not_interrupted(tmp_path):
    async def run():
        gate = asyncio.Event()

        async def slow():
            await gate.wait()
            return plan("1. Click 2 2")

        llm = Models(['escalate "x"', "click 2 2", 'escalate "y"', 'done "ok"'], [slow, plan("go on"), plan(done=True)])
        rt, did = make(tmp_path, llm)
        task = begin(rt, "a long job")
        await until(lambda: llm.slow_prompts)
        rt.upkeep.set(parse_tool_call("remind r in=3: look at the oven"), rt._open_goal)
        rt.upkeep.reminders["r"].due = time.time()
        await until(lambda: rt.upkeep.due)
        gate.set()
        await task
        assert sum("DUE NOW" in p and "look at the oven" in p for p in llm.slow_prompts) == 1
        assert any("A reminder is due" in p for p in llm.fast_prompts)
        assert rt.upkeep.due == []
        await rt.aclose()

    asyncio.run(run())


def test_esc_ends_reminders(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        await rt._quick(do("remind r in=60: x"), None)
        assert rt.upkeep.reminders and rt.upkeep.path.exists()
        await rt.stop_current(reason="user_esc")
        assert not rt.upkeep.reminders and not rt.upkeep.path.exists()
        await rt.aclose()

    asyncio.run(run())


def test_a_duty_that_looks_first(tmp_path, monkeypatch):
    monkeypatch.setattr("skydive_agent.agent.runtime._front_window", lambda: "Helium | Game")

    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(buf, "JPEG")
        llm = Models([], [])
        answers, asked = ["no worms missing, there are six => no", "only two left => yes", "this is a login page => help"], []

        async def look(question, jpeg):
            asked.append((question, Image.open(io.BytesIO(jpeg)).size))
            return answers.pop(0) if answers else "no"

        llm.look = look
        rt, did = make(tmp_path, llm, frames=lambda seq: ScreenFrame(jpeg_bytes=buf.getvalue(), width=400, height=300, seq=seq))
        await rt._quick(do('set_duty feed every=5 at=0,0,100,50 look="Fewer than 4 worms?": type "worm"'), None)
        duty = rt._open_goal.duties["feed"]

        async def hurry():
            duty.last = -1e9

        await hurry()
        await until(lambda: duty.answer.endswith("no"))
        assert did == []
        assert "Fewer than 4" in asked[0][0] and asked[0][1] == (300, 150)  # the cut-out, enlarged
        await hurry()
        await until(lambda: duty.runs == 1)
        assert 'type "worm"' in did and "only two left" in duty.describe()
        await hurry()
        await until(lambda: "login page" in duty.answer)
        await until(lambda: any("the duty needs you" in p for p in llm.fast_prompts))
        assert did.count('type "worm"') == 1
        await rt.aclose()

    asyncio.run(run())


def test_fast_look_acts_on_fresh_yes_only(tmp_path, monkeypatch):
    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (100, 100), "white").save(buf, "JPEG")
        model = Models([], [])
        async def look(question, jpeg):
            return "yes"
        model.look = look
        rt, did = make(tmp_path, model, frames=lambda seq: ScreenFrame(buf.getvalue(), 100, 100))
        goal = rt._open_goal = OpenGoal("test")
        monkeypatch.setattr(rt, "_ensure_duty_loop", lambda: None)
        monkeypatch.setattr("skydive_agent.agent.runtime._front_window", lambda: "test")
        rt._set_duty(parse_tool_call('set_duty test every=0.15 look="Ready?": click 1 1'), goal)
        duty = goal.duties["test"]
        rt._hands_free.clear()
        await rt._duty_look(duty)
        duty.yes_at -= 0.2
        rt._hands_free.set()
        await rt._run_due_duties()
        assert did == []
        await rt._duty_look(duty)
        assert did == ["click 1 1"]
        await rt.aclose()
    asyncio.run(run())


def test_a_restart_forgets_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("skydive_agent.agent.runtime._front_window", lambda: "Helium | Game")

    async def run():
        rt, _ = make(tmp_path, Models([], []))
        rt._open_goal = OpenGoal("beat the password game", status="paused", notes=["win it"])
        await rt._quick(do('set_duty feed every=1: type "worm"\nremind paul in=60: count the worms'), rt._open_goal)
        await rt.aclose()

        rt, did = make(tmp_path, Models([], []))
        said = await rt.upkeep.restore()
        assert "feed" in said and rt._open_goal.text == "beat the password game" and rt._open_goal.notes == ["win it"]
        assert rt.upkeep.reminders["paul"].text == "count the worms"
        await until(lambda: 'type "worm"' in did, timeout=4)
        await rt.aclose()

        # hours later: no typing by itself, but the reminder still counts
        state = json.loads(rt.upkeep.path.read_text())
        rt.upkeep.path.write_text(json.dumps({**state, "saved": time.time() - 7200}))
        rt, did = make(tmp_path, Models([], []))
        assert await rt.upkeep.restore() == "" and rt._open_goal is None and "paul" in rt.upkeep.reminders
        await rt.aclose()

    asyncio.run(run())


def test_crop_survives_nonsense():
    buf = io.BytesIO()
    Image.new("RGB", (40, 30)).save(buf, "JPEG")
    assert _crop(buf.getvalue(), (500, 500, 10, 10)) == buf.getvalue()
