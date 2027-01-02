"""A goal survives being talked to, tasks have no step limit, scripts stop when they should, and skills are kept."""
from __future__ import annotations

import asyncio
import io
import json
import sys

import pytest
from PIL import Image

from skydive_agent.actions.bash_tool import run_safe_bash
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.scripts import ScriptTools, parse_tool_call
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ReflectionDecision, ScreenFrame

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")


def plan(text: str = "", *, done: bool = False, go: bool = True) -> str:
    return json.dumps({"task_completed": done, "should_continue": go and not done, "next_action_plan": text})


class Models:
    """Fast and slow answers in order; a callable is awaited and may block, like a real model."""

    def __init__(self, fast, slow):
        self.fast, self.slow = list(fast), list(slow)
        self.fast_prompts, self.slow_prompts = [], []
        self.last_usage, self.last_ttft_ms = {}, 1.0

    @staticmethod
    async def _next(queue, last):
        item = queue.pop(0) if queue else last
        return await item() if callable(item) else item

    @staticmethod
    def _text(messages) -> str:
        content = messages[-1]["content"]
        return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content)

    async def stream_fast_action(self, messages):
        self.fast_prompts.append(self._text(messages))
        yield await self._next(self.fast, 'done "ok"')

    async def reflect_low_thinking(self, messages):
        self.slow_prompts.append(self._text(messages))
        return LLMCallResult(content=await self._next(self.slow, plan(done=True)), elapsed_ms=1.0)

    async def aclose(self):
        return None


def make(tmp_path, llm, *, frames=None, **agent):
    did: list[str] = []

    async def act(cmd, frame):
        did.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=True)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.reflect_mode = "always"
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.early_action_on_partial = False
    for k, v in agent.items():
        setattr(cfg.agent, k, v)
    rt = SkyDiveRuntime(
        cfg, llm=llm, asr=MockASR(), executor=CallbackExecutor(act),
        history=HistoryStore(tmp_path, session_id="t"), frame_provider=frames,
    )
    return rt, did


async def until(check, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.01)


async def forever():
    await asyncio.sleep(60)


async def say(rt, text):
    await rt.stop_current(reason="superseded_by_new_input")  # what the app session does before new input
    return await rt.submit_text(text, source="voice", wait=True)


def begin(rt, text):
    return asyncio.create_task(rt.submit_text(text, wait=True))


# ------------------------------------------------------------------ goals
def test_side_question_does_not_end_the_game(tmp_path):
    """13:08 on 25 December: a question about a color picker became the goal, and Paul starved."""
    async def run():
        llm = Models(
            ["click 1 1", 'done "burst"', forever, '# goal: keep\nsay "Yes, Digital Color Meter."\ndone "answered"', 'type "worms"', 'done "won"'],
            [plan("feed Paul, then fix the color"), plan(done=True)],
        )
        rt, did = make(tmp_path, llm)
        first = begin(rt, "beat this game")
        await until(lambda: len(llm.fast_prompts) == 3)
        res = await say(rt, "doesn't macOS have a color picker?")
        first.cancel()
        assert res["status"] == "completed"
        assert 'type "worms"' in did, "the work did not go on after the answer"
        assert "OPEN GOAL" in llm.fast_prompts[3] and "beat this game" in llm.fast_prompts[3]
        assert "feed Paul" in llm.fast_prompts[4]  # resumed from the plan, without asking the planner again
        assert "beat this game" in llm.slow_prompts[-1] and "color picker" in llm.slow_prompts[-1]
        assert rt._open_goal is None

    asyncio.run(run())


def test_interrupted_planner_is_asked_again(tmp_path):
    async def run():
        llm = Models(["click 1 1", 'done "x"', '# goal: keep\nsay "thanks"\ndone "a"', "click 2 2"], [forever, plan("go on"), plan(done=True)])
        rt, did = make(tmp_path, llm)
        first = begin(rt, "play")
        await until(lambda: len(llm.slow_prompts) == 1)
        assert (await say(rt, "nice!"))["status"] == "completed"
        first.cancel()
        assert "click 2 2" in did and "Goal: play" in llm.slow_prompts[1]

    asyncio.run(run())


@pytest.mark.parametrize("mark,goal_after", [("new", "open the next test"), ("stop", None)])
def test_new_task_and_stop_end_the_old_goal(tmp_path, mark, goal_after):
    async def run():
        llm = Models(["click 1 1", forever, f'# goal: {mark}\nsay "ok"\ndone "ok"'], [plan(go=False)])
        rt, _ = make(tmp_path, llm)
        first = begin(rt, "play")
        await until(lambda: len(llm.fast_prompts) == 2)
        await say(rt, "open the next test")
        first.cancel()
        assert (rt._open_goal.text if rt._open_goal else None) == goal_after

    asyncio.run(run())


def test_esc_forgets_the_goal(tmp_path):
    async def run():
        llm = Models(["click 1 1", forever], [])
        rt, _ = make(tmp_path, llm)
        first = begin(rt, "play")
        await until(lambda: len(llm.fast_prompts) == 2)
        await rt.stop_current(reason="user_esc")
        first.cancel()
        assert rt._open_goal is None
        await rt.submit_text("hello", wait=True)
        assert "OPEN GOAL" not in llm.fast_prompts[2]

    asyncio.run(run())


# ------------------------------------------------------------------ no step limit
def test_long_task_passes_step_36(tmp_path):
    """The old limit stopped the Password Game four times and Number Memory once, each time without a word."""
    async def run():
        llm = Models([f"click {i} 1" for i in range(1, 101)], [plan(f"part {i}") for i in range(8)] + [plan(done=True)])
        rt, did = make(tmp_path, llm)
        res = await rt.submit_text("long game", wait=True)
        assert res["status"] == "completed" and res["total_steps"] > 90 and len(did) > 90

    asyncio.run(run())


def _jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 40), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("moving", [False, True])
def test_stuck_task_says_so_and_a_moving_one_goes_on(tmp_path, moving):
    async def run():
        n = {"v": 0}

        def frames(seq):
            n["v"] += 1
            return ScreenFrame(jpeg_bytes=_jpeg((n["v"] * 37 % 256 if moving else 9, 9, 9)), width=64, height=40, seq=seq)

        class Same(Models):
            async def reflect_low_thinking(self, messages):
                self.slow_prompts.append("x")
                return LLMCallResult(content=plan("same", done=len(self.slow_prompts) >= 20), elapsed_ms=1.0)

            async def stream_fast_action(self, messages):
                self.fast_prompts.append("x")
                yield "click 5 5"

        llm = Same([], [])
        rt, did = make(tmp_path, llm, frames=frames, auto_capture_screen=True)
        res = await rt.submit_text("stuck", wait=True)
        if moving:
            assert res["status"] == "completed" and len(llm.slow_prompts) == 20
        else:
            assert res["status"] == "stalled" and len(llm.slow_prompts) < 10
            assert did[-1].startswith("say") and "stuck" in did[-1]
            assert rt._open_goal.status == "paused"

    asyncio.run(run())


# ------------------------------------------------------------------ scripts
TICK = "/bin/sh -c 'for i in $(seq 200); do echo x >> {f}; sleep 0.05; done'; true"


async def _quiet(path) -> bool:
    a = path.stat().st_size
    await asyncio.sleep(0.3)
    return path.stat().st_size == a


def _ticking(f):
    return lambda: f.exists() and f.stat().st_size > 4


@pytest.mark.parametrize("how", ["cancel", "timeout"])
def test_bash_ends_with_its_children(tmp_path, how):
    async def run():
        f = tmp_path / "ticks"
        t = asyncio.create_task(run_safe_bash(TICK.format(f=f), cwd=tmp_path, timeout_s=1.0 if how == "timeout" else 30))
        await until(_ticking(f))
        if how == "cancel":
            t.cancel()
            await asyncio.gather(t, return_exceptions=True)
        else:
            assert (await t).timed_out
        assert await _quiet(f)

    asyncio.run(run())


def test_script_outlives_a_remark_but_not_esc(tmp_path):
    async def run():
        f, g = tmp_path / "ticks", tmp_path / "ticks2"
        cmd = f"for i in 1 2 3 4 5 6 7 8 9 10 11 12; do echo x >> {f}; sleep 0.1; done; echo finished"
        llm = Models(['escalate "go"', '# goal: keep\nsay "hi"\ndone "a"'], [plan("run_bash " + cmd), plan(done=True)])
        rt, _ = make(tmp_path, llm)
        first = begin(rt, "play")
        await until(_ticking(f))
        await say(rt, "cool")
        first.cancel()
        assert len(f.read_text().split()) == 12, "a remark ended the script"
        assert "finished" in llm.slow_prompts[-1], "its result never reached the planner"

        llm.fast, llm.slow = ['escalate "go"'], [plan("run_bash " + TICK.format(f=g))]
        second = begin(rt, "again")
        await until(_ticking(g))
        await rt.stop_current(reason="user_esc")
        second.cancel()
        assert await _quiet(g)

    asyncio.run(run())


def test_new_task_ends_the_script(tmp_path):
    async def run():
        f = tmp_path / "ticks"
        llm = Models(['escalate "go"', '# goal: new\nsay "ok"\ndone "ok"'], [plan("run_bash " + TICK.format(f=f)), plan(done=True)])
        rt, _ = make(tmp_path, llm)
        first = begin(rt, "play")
        await until(_ticking(f))
        await say(rt, "I'm bored, next one")
        first.cancel()
        assert await _quiet(f)

    asyncio.run(run())


def test_only_kept_scripts_stay_after_the_task(tmp_path):
    async def run():
        kept, plain = tmp_path / "kept", tmp_path / "plain"

        async def finish_when_running():
            await until(_ticking(plain))
            await until(_ticking(kept))
            return plan(done=True)

        llm = Models(['escalate "go"'], [
            plan(f"run_bash[keep,name=watcher] {TICK.format(f=kept)}"),
            plan(f"run_bash[background,name=helper] {TICK.format(f=plain)}"),
            finish_when_running,
        ])
        rt, _ = make(tmp_path, llm)
        await rt.submit_text("watch", wait=True)
        assert "watcher: running" in llm.slow_prompts[1]
        assert await _quiet(plain) and not await _quiet(kept)
        await rt.stop_current(reason="user_esc")
        assert not await _quiet(kept), "a kept script survives a single Esc"
        assert "watcher" in rt.tools.note()
        await rt.tools.runner.stop_all()  # Esc twice, or quitting
        assert await _quiet(kept)

    asyncio.run(run())


# ------------------------------------------------------------------ skills
def test_skill_is_saved_without_retyping_and_run_with_arguments(tmp_path):
    async def run():
        tools = ScriptTools(tmp_path)

        async def do(text):
            got = await tools.begin(parse_tool_call(text))
            return await tools.finish(got) if hasattr(got, "proc") else got

        assert (await do("save_skill greet: nothing yet")).exit_code == 1
        await do("run_bash[name=greet] cat <<'E'\nhello\nE\necho \"to $1 in $SKILL_DIR\"")
        await do("run_bash echo unrelated check")
        assert (await do("save_skill greet: says hello; argument: a name")).exit_code == 0
        res = await do("run_skill greet 'Mr Paul; echo x'")
        assert res.stdout.startswith("hello\nto Mr Paul; echo x in ") and res.stdout.strip().endswith("skills/greet")
        assert "worked 1 of 1" in ScriptTools(tmp_path).note()  # still there after a restart
        assert "hello" in (await do("show_skill greet")).stdout
        await do("run_bash[name=greet] echo better")
        await do("save_skill greet: better")
        assert (tmp_path / "skills/greet/script.v1.sh").exists()
        assert (await do("run_skill greet")).stdout == "better\n"
        assert (await do("run_skill nope")).exit_code == 1
        assert parse_tool_call("save_skill ../outside: x") is None

    asyncio.run(run())


def test_terra_starts_a_skill_without_the_planner(tmp_path):
    async def run():
        llm = Models(['escalate "run_skill aim 30"'], [plan(done=True)])
        rt, _ = make(tmp_path, llm)
        rt.tools.skills.save("aim", "hits targets", 'echo "hit $1"')
        await rt.submit_text("aim trainer", wait=True)
        assert "aim: hits targets" in llm.fast_prompts[0]
        assert len(llm.slow_prompts) == 1 and "hit 30" in llm.slow_prompts[0]

    asyncio.run(run())


def test_skills_pass_the_same_safety_check(tmp_path):
    async def run():
        tools = ScriptTools(tmp_path)
        tools.skills.save("power", "x", "echo halt")  # matches the filter, harmless if it ever ran
        assert (await tools.begin(parse_tool_call("run_skill power"))).blocked

    asyncio.run(run())


def test_tool_call_grammar():
    c = parse_tool_call("run_bash[timeout=120, name=Big-Build] make -j [[ x ]]")
    assert (c.kind, c.body, c.name, c.limit_s, c.keep, c.background) == ("bash", "make -j [[ x ]]", "big-build", 120.0, False, False)
    k = parse_tool_call("run_skill[keep] paul 40")
    assert (k.kind, k.body, k.name, k.keep, k.background) == ("skill", "paul 40", "paul", True, True)
    assert parse_tool_call("run_bash [[ -f x ]] && echo y").body == "[[ -f x ]] && echo y"
    assert parse_tool_call("stop_script all").kind == "stop"
    assert parse_tool_call("1. Click the button") is None


def test_live_script_only_counts_once(tmp_path):
    async def run():
        from skydive_agent.agent.runtime import OpenGoal
        rt, _ = make(tmp_path, Models([], []))
        goal = rt._open_goal = OpenGoal("test")
        async def tool(line):
            return await rt._run_tool(parse_tool_call(line), step=1, tracked=goal)
        start = await tool("run_bash[background,name=long] sleep 0.3; echo late")
        assert start.exit_code is None
        assert rt.upkeep.pending(goal)
        assert (await tool("check_script long")).exit_code is None
        assert "late" in (await tool("wait_script long")).stdout
        await asyncio.sleep(0)
        assert goal.tries == {"long": 1}
        assert not rt.upkeep.pending(goal)
        await rt.aclose()
    asyncio.run(run())


def test_background_wakes_paused_goal(tmp_path):
    async def run():
        llm = Models(['escalate "go"'], [
            plan("run_bash[background,name=work] sleep 0.25; echo result42"),
            plan(go=False),
        ])
        rt, _ = make(tmp_path, llm)
        await rt.submit_text("work", wait=True)
        assert rt._open_goal.waiting == "scheduled"
        await until(lambda: any("result42" in p for p in llm.fast_prompts))
        await rt.aclose()
    asyncio.run(run())


def test_reminder_interrupts_wait_without_ending_script(tmp_path):
    async def run():
        from skydive_agent.agent.runtime import OpenGoal
        rt, _ = make(tmp_path, Models([], []))
        goal = rt._open_goal = OpenGoal("test")
        rt._state = "running"  # the active planner consumes queued events
        task = asyncio.create_task(rt._run_tool(
            parse_tool_call("run_bash[name=work] sleep 0.6; exit 7"), step=1, tracked=goal))
        await until(lambda: goal.script is not None)
        rt.upkeep.notify(("inspect progress", goal.text))
        assert (await task).exit_code is None
        assert rt.tools.runner.find("work").running
        rt.upkeep.note()
        await until(lambda: bool(rt.upkeep.due))
        assert "exit 7" in rt.upkeep.note()
        assert goal.tries == {"work": 1}
        events = [json.loads(l) for l in (rt.history.session_dir / "events.jsonl").read_text().splitlines()]
        assert [e["exit_code"] for e in events if e["kind"] == "script_end"] == [7]
        await rt.aclose()
    asyncio.run(run())


def test_fast_visual_interval():
    duty = parse_tool_call('set_duty chest every=0.15 look="Chest?": click 1 1')
    assert duty.every_s == 0.15



def test_duty_is_done_while_the_planner_thinks(tmp_path):
    """Paul has to be fed also when Astra needs 20 seconds for something else."""
    async def run():
        llm = Models(['escalate "help"', "click 9 9", 'done "x"'], [
            plan('set_duty paul every=2: press cmd+down && type "worm"\n1. Click 9 9'), forever,
        ])
        rt, did = make(tmp_path, llm)
        task = begin(rt, "keep Paul alive")
        await until(lambda: len(llm.slow_prompts) == 2)
        assert "click 9 9" in did
        assert "paul: every 2s" in llm.slow_prompts[1] and "Duty paul is set" in llm.slow_prompts[1]
        await until(lambda: did.count('type "worm"') >= 2, timeout=6)
        await rt.stop_current(reason="user_esc")
        task.cancel()
        n = len(did)
        await asyncio.sleep(2.3)
        assert len(did) == n, "a duty outlived its goal"
        await rt.aclose()

    asyncio.run(run())


def test_a_duty_set_while_only_watching_gets_a_goal(tmp_path):
    """After a restart in the middle of a game nothing has a goal yet, and Paul still has to eat."""
    async def run():
        rt, did = make(tmp_path, Models([], []))
        decision = ReflectionDecision.model_validate_json(plan('set_duty paul every=2: type "worm"\n1. Go on with the game'))
        rest = await rt._quick(decision, None)
        assert rest.next_action_plan == "1. Go on with the game"
        assert rt._open_goal is not None and rt._open_goal.status == "paused"
        await until(lambda: 'type "worm"' in did, timeout=4)
        await rt.aclose()

    asyncio.run(run())


def test_duty_waits_for_its_window(tmp_path, monkeypatch):
    async def run():
        front = {"w": "Helium | Game"}
        monkeypatch.setattr("skydive_agent.agent.runtime._front_window", lambda: front["w"])
        llm = Models(['escalate "x"'], [plan('set_duty paul every=2: type "worm"'), plan(go=False)])
        rt, did = make(tmp_path, llm)
        llm.fast = ['escalate "x"', 'escalate "y"']
        await rt.submit_text("play", wait=True)
        front["w"] = "Mail | New message"
        await asyncio.sleep(2.4)
        assert 'type "worm"' not in did and "NOT DONE" in rt._duty_note()
        front["w"] = "Helium | Game"
        await until(lambda: 'type "worm"' in did, timeout=1)
        await rt.aclose()

    asyncio.run(run())


def test_planner_checks_while_the_fast_model_works(tmp_path):
    async def run():
        gate = asyncio.Event()

        async def slow_plan():
            await gate.wait()
            return plan("prefer the left door")

        fast = [f"click {i} 1" for i in range(1, 9)]
        llm = Models(fast, [slow_plan])

        async def opened():
            gate.set()
            await asyncio.sleep(0.05)
            return "click 50 50"

        llm.fast += [opened, "click 60 60", 'done "x"']
        rt, did = make(tmp_path, llm, parallel_planner=True, fast_burst_max_steps=3)
        res = await rt.submit_text("doors", wait=True)
        assert res["status"] == "completed"
        assert "click 8 1" in did  # it never waited for the check that began at step 3
        assert "KEEPS WORKING" in llm.slow_prompts[0]
        assert "prefer the left door" in llm.fast_prompts[9]

    asyncio.run(run())


def test_script_from_a_background_check_is_run(tmp_path):
    async def run():
        async def pause():
            await asyncio.sleep(0.05)
            return "click 4 4"

        llm = Models(["click 1 1", "click 2 2", pause, 'done "x"'], [plan("run_bash echo from-check"), plan("go on"), plan(done=True)])
        rt, _ = make(tmp_path, llm, parallel_planner=True, fast_burst_max_steps=2)
        assert (await rt.submit_text("x", wait=True))["status"] == "completed"
        assert "from-check" in llm.slow_prompts[1]

    asyncio.run(run())


def test_repeating_the_same_kind_of_action_suggests_a_script(tmp_path):
    async def run():
        llm = Models([f"click {i} 1" for i in range(1, 7)] + ['done "x"'], [])
        rt, _ = make(tmp_path, llm)
        await rt.submit_text("aim trainer", wait=True)
        assert "5 turns of `click` in a row" in llm.fast_prompts[5] and "in a row" not in llm.fast_prompts[4]

    asyncio.run(run())


def test_several_actions_in_one_turn(tmp_path):
    async def run():
        llm = Models(['click 1 1\nclick 2 2\nhotkey cmd+a\ntype "x"', 'done "x"'], [])
        rt, did = make(tmp_path, llm)
        await rt.submit_text("tiles", wait=True)
        assert did[:4] == ["click 1 1", "click 2 2", "hotkey cmd+a", 'type "x"']

    asyncio.run(run())


def test_terra_background_skill_continues_before_planner(tmp_path):
    async def run():
        async def next_move():
            assert not llm.slow_prompts
            assert "Still running as render" in llm.fast_prompts[-1]
            assert rt.tools.runner.find("render").running
            return "window 42 key cmd+s"

        llm = Models(['escalate "run_skill[background] render"', next_move, 'done "ok"'], [plan(done=True)])
        rt, did = make(tmp_path, llm, auto_capture_screen=False)
        rt.tools.skills.save("render", "render a clip", "sleep 5")
        try:
            await rt.submit_text("render and save another document", wait=True)
            assert "window 42 key cmd+s" in did
            assert len(llm.slow_prompts) == 1
        finally:
            await rt.aclose()

    asyncio.run(run())


def test_terra_works_alongside_planner_script(tmp_path):
    async def run():
        async def save():
            assert rt.tools.runner.find("render").running
            assert "42" in llm.fast_prompts[-1]
            return "window 42 key cmd+s"

        async def act(cmd, frame):
            did.append(cmd.raw)
            return ActionResult(cmd, simulated=True, output='[[42,"Editor","Test",0,0,500,500]]'
                                if cmd.args.get("op") == "list" else "")

        start = json.loads(plan("run_bash[background,name=render,hands] sleep 5"))
        start["update_memory"] = "keep the original"
        llm = Models(['escalate "prepare render"', "window list", save, 'done "ok"'],
                     [json.dumps(start), plan("save another document"), plan(done=True)])
        rt, did = make(tmp_path, llm, auto_capture_screen=False)
        rt.executor = CallbackExecutor(act)
        try:
            await rt.submit_text("render and save", wait=True)
            assert "window 42 key cmd+s" in did
            assert any("keep the original" in t for t in llm.fast_prompts)
        finally:
            await rt.aclose()

    asyncio.run(run())


def test_fast_ui_script_still_gets_visual_feedback(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []), auto_capture_screen=False)
        async def capture(label, *, fresh_after):
            return "new pixels", True
        rt._capture_post_action_frame = capture
        result = await rt._run_tool(parse_tool_call("run_bash[hands] echo example"), step=1, tracked=None)
        result.elapsed_ms = 25
        assert await rt._frame_after(result) == "new pixels"
        result.blocked = True
        assert await rt._frame_after(result) is None
        await rt.aclose()

    asyncio.run(run())
