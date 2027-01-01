import asyncio
import json

from skydive_agent.agent.runtime import OpenGoal
from test_goals_and_scripts import Models, make, plan


def test_task_memory_hard_caps_replace_and_forget():
    goal = OpenGoal("test")
    full = " ".join(["word"] * 120)
    assert goal.replace_memory(full)
    assert not goal.replace_memory(full + "\nextra")
    assert goal.task_memory == full
    assert "rejected" in goal.memory_context()
    assert not goal.replace_memory("a" * 1001)
    assert goal.task_memory == full
    assert goal.replace_memory("new")
    assert goal.task_memory == "new"
    assert goal.replace_memory("")
    assert goal.task_memory == ""


def test_astra_memory_survives_reminder_and_stays_in_scope(tmp_path):
    async def run():
        note = "Use clear names. Defer while running. Revisit at script switch."
        def update(text, value):
            return json.dumps(dict(json.loads(plan(text, go=False)), update_memory=value))

        model = Models(['escalate "start"'], [update("remind check every=60: check progress", note)])
        rt, _ = make(tmp_path, model)
        await rt.submit_text("work")
        assert rt._open_goal.task_memory == note
        assert "update_memory" in model.slow_prompts[0]
        await rt.aclose()
        oversized = "old " * 121
        model = Models(['escalate "check"', '# goal: new\nescalate "other"'],
                       [update("remind check every=60: check progress", oversized), plan(done=True)])
        rt, _ = make(tmp_path, model)
        await rt.upkeep.restore()
        assert rt._open_goal.task_memory == note
        await rt.submit_text("check progress", source="reminder")
        assert note in model.slow_prompts[0]
        assert rt._open_goal.task_memory == note and rt._open_goal.memory_rejected
        assert oversized not in str(rt.memory.messages())
        await rt.submit_text("different job")
        assert note not in model.slow_prompts[-1]
        assert rt._open_goal is None
        await rt.aclose()

    asyncio.run(run())


def test_old_hold_keeps_notes_and_never_resumes_on_due_timer(tmp_path):
    async def run():
        rt, did = make(tmp_path, Models([], []))
        rt.upkeep.path.write_text(json.dumps({
            "saved": 1, "goal": {"text": "edit", "waiting": "user", "task_memory": "Keep laugh"},
            "due": [["check render", "edit"]],
        }))
        await rt.upkeep.restore()
        await rt.upkeep._tick()
        assert rt._open_goal.task_memory == "Keep laugh"
        assert rt._open_goal.waiting == "user" and rt.upkeep.due and not did
        await rt.aclose()

    asyncio.run(run())
