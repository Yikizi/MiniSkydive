"""Regression cases for time-aware plans. The model and desktop are local fakes."""

import asyncio
import time

from skydive_agent.actions.scripts import parse_tool_call
from skydive_agent.agent.runtime import OpenGoal
from skydive_agent.agent.timing import Timing
from skydive_agent.types import ScreenFrame
from test_goals_and_scripts import Models, make, plan, until


def test_farm_turn_can_finish_without_losing_its_timer(tmp_path):
    async def run():
        model = Models(
            [
                'escalate "farm"',
                'done "scheduled"',
                'escalate "check"',
                'escalate "check"',
            ],
            [
                plan("remind farm_progress every=60: check 8x8 farm\nGo on"),
                plan(done=True),
                plan(done=True),
                plan("drop_reminder farm_progress", done=True),
            ],
        )
        rt, _ = make(tmp_path, model)
        try:
            result = await rt.submit_text("Monitor the farm")
            assert result["status"] == "paused"
            assert rt.status()["waiting_for"] == "scheduled"
            assert rt.status()["timing"]["next_event"] == "farm_progress"
            assert "farm_progress" in model.slow_prompts[-1]
            assert rt.status()["timing"]["in_s"] >= 0
            frame = ScreenFrame(jpeg_bytes=b"", width=1, height=1, seq=1)
            assert (await rt.submit_screen_watch(frame))["reason"] == "scheduled"
            for n in (3, 4):
                rt.upkeep.reminders["farm_progress"].due = time.time() - 1
                rt.last_action_finished_at = 0
                await until(lambda: len(model.slow_prompts) == n and rt.is_idle)
            assert not rt.upkeep.reminders and rt._open_goal is None
            assert sum("Your own reminder is due" in p for p in model.fast_prompts) >= 2
        finally:
            await rt.aclose()

    asyncio.run(run())


def test_latency_model_is_scoped_bounded_and_restored(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        t = rt.timing
        assert t.estimate("plan") is None
        for i in range(1, 101):
            t.record("plan", i * 100)
        t.record("plan", float("nan"))
        stats = t.estimate("plan")
        assert 0 < stats["n"] < 100
        assert 5 < stats["p50_s"] <= stats["p95_s"] <= 10
        t.save()
        fresh = Timing(rt.cfg.llm, rt.history.session_dir)
        assert fresh.estimate("plan") == t.estimate("plan")
        rt.cfg.llm.agent_smart_model = "another-model"
        assert fresh.estimate("plan") is None
        await rt.aclose()

    asyncio.run(run())


def test_eta_reserves_a_plan_and_never_extends_a_timer(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        g = rt._open_goal = OpenGoal("wood")
        rt.timing.record("plan", 7000)

        def observe(v):
            return rt.upkeep.set(
                parse_tool_call(f"remind wood in=60 progress={v}/500: check"), g
            )

        observe(300)
        g.progress["wood"] = (time.monotonic() - 10, 300, 500)
        observe(340)
        # 160 left at 4 per second. Wake no later than the 40-second ETA.
        timing = rt.status()["timing"]
        assert 0 < timing["spare_s"] < timing["in_s"] <= 40.1
        assert abs(timing["spare_s"] + timing["latency"]["plan"]["p95_s"] - timing["in_s"]) < .1
        observe(200)
        assert rt.status()["timing"]["in_s"] > 59
        await rt.aclose()

    asyncio.run(run())


def test_pause_has_a_bounded_recovery_or_a_user_blocker(tmp_path):
    async def run():
        model = Models(
            ['escalate "a"', 'escalate "b"'], [plan(go=False), plan(go=False)]
        )
        rt, did = make(tmp_path, model)
        await rt.submit_text("continue")
        assert len(rt.upkeep.reminders) == 1
        next(iter(rt.upkeep.reminders.values())).due = time.time()
        rt.last_action_finished_at = 0
        await until(lambda: rt.is_idle and rt.status()["waiting_for"] == "user")
        assert not rt.upkeep.reminders and any(x.startswith("say ") for x in did)
        await rt.aclose()
        rt, _ = make(
            tmp_path,
            Models(['escalate "x"'], [plan("await_user: pick an account", go=False)]),
        )
        await rt.submit_text("sign in")
        assert rt.status()["waiting_for"] == "user"
        assert not rt.upkeep.reminders
        await rt.aclose()

    asyncio.run(run())


def test_old_monitor_cannot_take_over_a_new_goal(tmp_path):
    async def run():
        rt, _ = make(
            tmp_path,
            Models(
                ['escalate "x"', '# goal: new\nescalate "y"'],
                [plan("remind monitor every=60: check", go=False), plan(done=True)],
            ),
        )
        await rt.submit_text("monitor")
        rt.upkeep.set(parse_tool_call("remind once in=10: verify"), rt._open_goal)
        await rt.submit_text("new task")
        assert not rt.upkeep.reminders and not rt.upkeep.due
        assert rt._open_goal is None
        await rt.aclose()

    asyncio.run(run())


def test_repeating_timer_restores_and_esc_cancels(tmp_path):
    async def run():
        rt, _ = make(
            tmp_path,
            Models(['escalate "x"'], [plan("remind farm every=60: check", done=True)]),
        )
        await rt.submit_text("monitor")
        await rt.aclose()
        rt, _ = make(tmp_path, Models(['escalate "check"'], [plan(done=True)]))
        await rt.upkeep.restore()
        assert rt._open_goal.waiting == "scheduled"
        rt.upkeep.reminders["farm"].due = time.time()
        await until(lambda: rt.llm.slow_prompts and rt.is_idle)
        assert rt._open_goal.text == "monitor"
        await rt.stop_current("user_esc")
        assert (
            not rt.upkeep.path.exists()
            and not rt.upkeep.due
            and not rt.upkeep.reminders
        )
        await rt.aclose()

    asyncio.run(run())


def test_reflex_exit_wakes_once_but_manual_drop_does_not(tmp_path):
    from skydive_agent.actions.scripts import Script

    async def run():
        rt, _ = make(tmp_path, Models(['escalate "verify"'], [plan(done=True)]))
        goal = rt._open_goal = OpenGoal("upgrade", status="paused")
        script = Script("speed", "", reflex="green")
        script.finished.set()
        script.exit_code = 1
        script.stopped = True
        rt.upkeep.watch_reflex(script, goal)
        assert not rt.upkeep.due
        script.stopped = False
        rt.upkeep.watch_reflex(script, goal)
        await until(lambda: rt.llm.slow_prompts and rt.is_idle)
        assert "failed or expired" in rt.llm.fast_prompts[0]
        assert not rt.upkeep.due
        await rt.aclose()

    asyncio.run(run())


def test_user_blocker_wins_over_auto_rechecks(tmp_path):
    async def run():
        rt, _ = make(
            tmp_path,
            Models(
                ['escalate "x"'],
                [
                    plan(
                        "remind farm every=60: check\nawait_user: choose a save",
                        go=False,
                    )
                ],
            ),
        )
        await rt.submit_text("monitor")
        rt.upkeep.reminders["farm"].due = time.time()
        rt.last_action_finished_at = 0
        await rt.upkeep._tick()
        assert rt.is_idle and rt.status()["waiting_for"] == "user"
        assert len(rt.llm.fast_prompts) == 1
        await rt.aclose()

    asyncio.run(run())
