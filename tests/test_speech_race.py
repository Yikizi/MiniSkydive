"""Race regressions using real session/driver code and deterministic ASR completions."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.llm.agent_cli import CodexLane
from test_goals_and_scripts import Models, make, until


def test_overlapping_starts_never_leave_an_unowned_driver(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        live = set()

        async def drive(goal, **kwargs):
            live.add(goal)
            try:
                await asyncio.Future()
            finally:
                live.remove(goal)

        rt._run_goal = drive
        await rt.submit_text("original", wait=False)
        await until(lambda: live)
        await asyncio.gather(*(rt.submit_text(str(i), wait=False) for i in range(12)))
        await asyncio.sleep(0)
        assert live == {"11"}
        await rt.stop_current("user_esc")
        assert not live
        await rt.aclose()

    asyncio.run(run())


def test_three_breaths_out_of_order_one_command(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        rt.cfg.context.runs_dir = str(tmp_path)
        app = SkydiveAppSession(None, rt)
        app.emit = AsyncMock()
        app._start_task = AsyncMock()
        texts = ["Your ultimate goal is to", "complete this game", "and play it well."]
        seen = []

        async def transcribe(pcm, rate):
            n = pcm[0]
            await asyncio.sleep([0.01, 0.06, 0.02][n])
            seen.append(n)
            return SimpleNamespace(text=texts[n], elapsed_ms=8)

        app.runtime.asr = SimpleNamespace(transcribe=transcribe)
        app.runtime.vad = SimpleNamespace(in_speech=True)
        app._spawn_asr_job(bytes([0]), continuous=True)
        await until(lambda: not app._asr_tasks)
        app._start_task.assert_not_called()
        app.runtime.vad.in_speech = False
        for n in (1, 2):
            app._spawn_asr_job(bytes([n]), continuous=True)
        await until(lambda: not app._asr_tasks)
        assert seen == [0, 2, 1]
        app._start_task.assert_awaited_once_with(" ".join(texts), source="voice")
        await app.runtime.aclose()
        await rt.aclose()

    asyncio.run(run())


def test_model_trace_does_not_repeat_last_usage(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        lane = CodexLane("codex", "smart", "test", "medium")
        lane.trace = rt.history.trace
        lane._ensure = AsyncMock(return_value=True)
        lane.begin = AsyncMock()
        lane.turn_id = "one"
        usage = {"inputTokens": 27, "cachedInputTokens": 15, "outputTokens": 9,
                 "reasoningOutputTokens": 3, "totalTokens": 36}
        events = [
            {"method": "thread/tokenUsage/updated", "params": {"turnId": "one", "tokenUsage": {"last": usage}}},
            {"method": "turn/completed", "params": {"turn": {"id": "one"}}},
            {"method": "turn/completed", "params": {"turn": {"id": "two"}}},
        ]
        lane.child = SimpleNamespace(queue=asyncio.Queue())
        for event in events:
            lane.child.queue.put_nowait(event)
        for turn in ("one", "two"):
            lane.turn_id = turn
            async with asyncio.timeout(2):
                assert not [s async for s in lane.turn([{"role": "user", "content": turn}])]
        rows = [json.loads(line) for line in rt.history.events_path.read_text("utf8").splitlines()]
        assert rows[-2]["usage"] == usage and rows[-1]["usage"] is None
        assert rows[-1]["queue_ms"] >= 0
        await rt.aclose()

    asyncio.run(run())
