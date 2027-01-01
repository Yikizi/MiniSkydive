"""Interruptions of an active Codex turn, without microphone or desktop access."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from skydive_agent.api.skydive_session import SkydiveAppSession
from test_goals_and_scripts import Models, make, until, forever


@pytest.mark.parametrize("route", ["HOLD", "SIDE", "ACK", "timeout", "esc", "TASK"])
def test_voice_route(tmp_path, route):
    async def run():
        model = Models([forever], [])
        model.agent = "codex"
        ready = asyncio.Event()
        release = asyncio.Event()

        async def route_voice(*args):
            ready.set()
            await release.wait()
            if route == "timeout":
                raise TimeoutError()
            return route, "Test answer"

        model.voice_intent = route_voice
        rt, did = make(tmp_path, model)
        await rt.submit_text("original", wait=False)
        await until(lambda: model.fast_prompts)
        before = rt._active_task
        goal = rt._open_goal
        rt.set_soft_pause(True)
        app = object.__new__(SkydiveAppSession)
        app._input_lock = asyncio.Lock()
        app.runtime = rt
        app.interrupt_tts = app.set_label = AsyncMock()
        if route == "TASK":
            task = asyncio.create_task(rt.submit_text("new command", source="voice"))
        else:
            task = asyncio.create_task(app._start_task("question", source="voice"))
        await asyncio.wait_for(ready.wait(), 2)
        assert not rt._voice_clear.is_set()
        if route == "esc":
            await rt.stop_current("user_esc")
        release.set()
        await task
        assert rt._voice_clear.is_set()
        if route in ("SIDE", "ACK"):
            assert rt._active_task is before and not before.done()
            assert rt._open_goal is goal
            assert bool(did) == (route == "SIDE")
        elif route in ("HOLD", "timeout"):
            assert before.done() and rt.is_idle
            assert rt._open_goal is goal and goal.waiting == "user"
            assert did and did[-1].startswith("say")
        elif route == "esc":
            assert rt._open_goal is None and not did
        else:
            assert before.done() and len(model.fast_prompts) == 2
        await rt.aclose()

    asyncio.run(run())


def test_hold_does_not_deadlock_with_pending_click(tmp_path):
    async def run():
        model = Models(['click 10 20'], [])
        model.agent = "codex"
        model.voice_intent = AsyncMock(return_value=("HOLD", "Paused"))
        rt, did = make(tmp_path, model)
        await rt.submit_text("work", wait=False)
        rt.set_soft_pause(True)
        await until(lambda: model.fast_prompts)
        await asyncio.sleep(.03)
        result = await asyncio.wait_for(rt.voice_interruption("wait why?"), 1)
        assert result == "HOLD" and rt.is_idle
        assert did == ['say "Paused"']
        assert rt._open_goal.waiting == "user"
        await rt.aclose()

    asyncio.run(run())
