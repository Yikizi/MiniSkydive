import asyncio
from skydive_agent.actions.scripts import split_plan
from skydive_agent.agent.runtime import OpenGoal
from test_goals_and_scripts import Models, make


def test_delegate_and_continue():
    calls, rest = split_plan('delegate "Which dependency is stale?"\nremind check in=60: progress\nzoom in')
    assert [c.kind for c in calls] == ["delegate", "remind"]
    assert calls[0].body == "Which dependency is stale?"
    assert rest == "zoom in"
    assert not split_plan('delegate ""')[0]


def test_fork_is_advice_and_dies_with_goal(tmp_path):
    async def run():
        model = Models([], [])
        model.agent = "codex"
        gate = asyncio.Event()

        async def delegate(q):
            await gate.wait()
            return 'delegate "recursive"', {"inputTokens": 123}

        model.delegate = delegate
        rt, _ = make(tmp_path, model, allow_slow_bash=True)
        goal = rt._open_goal = OpenGoal("test")
        assert "essential words" in rt._tools_note(planner=True)
        assert "essential words" not in rt._tools_note()
        rt.upkeep.delegate("why?", goal)
        assert rt.upkeep.has_work(goal)
        goal.waiting = "user"  # HOLD keeps results queued until the planner returns
        gate.set()
        await asyncio.gather(*rt.upkeep.delegates)
        assert 'delegate "recursive"' in rt.upkeep.note()
        assert not rt.upkeep.note()
        assert not rt.upkeep.delegates
        gate.clear()
        rt.upkeep.delegate("late?", goal)
        await asyncio.sleep(0)
        rt.upkeep.retire(goal)
        rt._open_goal = OpenGoal("test")
        await asyncio.gather(*rt.upkeep.delegates, return_exceptions=True)
        assert not rt.upkeep.due
        await rt.aclose()

    asyncio.run(run())
