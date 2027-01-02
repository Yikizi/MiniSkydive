import asyncio
import io
from dataclasses import replace

from PIL import Image

from skydive_agent.agent.runtime import OpenGoal
from skydive_agent.types import ReflectionDecision, ScreenFrame
from test_goals_and_scripts import Models, make, plan, until


def test_notify_compares_without_clicking_and_rearms(tmp_path, monkeypatch):
    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (200, 80), "white").save(buf, "JPEG")
        model = Models([], [])
        answers = iter(["no", "help", "yes", "yes", "help", "no", "yes"])
        seen = []

        async def look(question, jpeg):
            seen.append((question, Image.open(io.BytesIO(jpeg)).size))
            return next(answers)

        model.look = look
        frame = ScreenFrame(buf.getvalue(), 200, 80)
        rt, actions = make(tmp_path, model, frames=lambda seq: frame, allow_slow_bash=True)
        monkeypatch.setattr(rt.upkeep, "ensure", lambda: None)
        goal = rt._open_goal = OpenGoal("export")
        line = 'set_duty watch every=30 at=0,0,100,50 look="Has progress stalled?": notify "Inspect export"'
        await rt._quick(ReflectionDecision.model_validate_json(plan(line)), goal)
        duty = goal.duties["watch"]
        await until(lambda: duty.previous is not None)
        await rt._duty_look(duty)
        assert not seen and not rt.upkeep.due
        for expected in [0, 0, 1, 1, 1, 1, 2]:
            frame = replace(frame, ts=frame.ts + 30)
            await rt._duty_look(duty)
            assert len(rt.upkeep.due) == expected
        assert "30.0s" in seen[0][0] and seen[0][1] == (300, 308)
        assert not actions and duty.runs == 2
        assert "Inspect export" in rt.upkeep.note()
        await rt.aclose()

    asyncio.run(run())


def test_previous_frame_cannot_click_after_newer_decision(tmp_path, monkeypatch):
    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (200, 80), "white").save(buf, "JPEG")
        model = Models([], [])
        gate = asyncio.Event()
        started = asyncio.Event()

        async def look(q, jpeg):
            if not started.is_set():
                started.set()
                await gate.wait()
                return "yes"
            return "no"

        model.look = look
        rt, actions = make(tmp_path, model, frames=lambda seq: ScreenFrame(buf.getvalue(), 200, 80))
        goal = rt._open_goal = OpenGoal("test")
        monkeypatch.setattr(rt, "_ensure_duty_loop", lambda: None)
        line = 'set_duty watch every=0.1 look="Ready?": click 1 1'
        await rt._quick(ReflectionDecision.model_validate_json(plan(line)), goal)
        d = goal.duties["watch"]
        first = asyncio.create_task(rt._duty_look(d))
        await started.wait()
        await rt._duty_look(d)
        gate.set()
        await first
        assert d.answer == "no" and not actions
        await rt.aclose()
    asyncio.run(run())


def test_independent_looks_overlap_share_frame_and_bound_concurrency(tmp_path, monkeypatch):
    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (200, 80), "white").save(buf, "JPEG")
        model = Models([], [])
        calls = []
        gate = asyncio.Event()

        async def many(qs, jpeg):
            calls.append(qs)
            await gate.wait()
            return ["yes", "no"]

        model.look_many = many
        rt, actions = make(tmp_path, model, frames=lambda seq: ScreenFrame(buf.getvalue(), 200, 80))
        rt.cfg.llm.gemini_decisions = True
        monkeypatch.setattr("skydive_agent.agent.runtime._front_window", lambda: "Test")
        goal = rt._open_goal = OpenGoal("test")
        for i in range(2):
            line = f'set_duty watch{i} every=0.1 look="Ready {i}?": click {i} 1'
            await rt._quick(ReflectionDecision.model_validate_json(plan(line)), goal)
        await until(lambda: len(calls) >= 10)
        await asyncio.sleep(.2)
        assert len(calls) == 10 and all(len(q) == 2 for q in calls)
        gate.set()
        await until(lambda: bool(actions))
        await asyncio.sleep(.06)
        assert actions == ["click 0 1"]
        await rt.aclose()
    asyncio.run(run())
