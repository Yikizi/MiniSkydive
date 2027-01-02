"""What has to happen later: reminders the planner sets for itself, and a note on disk so that a restart forgets nothing.

A duty repeats fixed commands. A reminder wakes the models instead, so that they look and decide: at the next step if they
are at work, by starting a run if everything is quiet.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from ..actions.scripts import Script, ToolCall, parse_tool_call

if TYPE_CHECKING:
    from .runtime import OpenGoal, SkyDiveRuntime

MAX_REMINDERS = 8
MAX_REPEATS = 30  # a repeating reminder cannot keep the models busy for ever
RESTORE_S = 300.0  # duties click and type, so they only go on by themselves after a short break


@dataclass
class Reminder:
    name: str
    text: str
    due: float  # wall clock: it has to survive a restart
    every_s: float = 0.0
    goal: str = ""
    left: int = MAX_REPEATS

    def describe(self) -> str:
        again = f", then every {self.every_s:g}s" if self.every_s else ""
        return f"- {self.name}: in {max(0.0, self.due - time.time()):.0f}s{again}: {self.text[:160]}"


class Upkeep:
    def __init__(self, rt: "SkyDiveRuntime"):
        self.rt = rt
        self.path = rt.history.session_dir / "upkeep.json"
        self.reminders: dict[str, Reminder] = {}
        self.due: list[tuple[str, str]] = []  # (text, goal) that no model has seen yet
        self._task: asyncio.Task[None] | None = None
        self._saved: str | None = None
        self._saved_at = 0.0
        self._closed = False
        self.scripts: dict[Script, OpenGoal] = {}
        self.arrived = asyncio.Event()
        self.delegates: dict[asyncio.Task, OpenGoal] = {}

    # ---------------------------------------------------------------- set and drop
    def set(self, call: ToolCall, goal: "OpenGoal | None") -> str:
        if call.name not in self.reminders and len(self.reminders) >= MAX_REMINDERS:
            return f"Reminder {call.name} NOT set: there are {MAX_REMINDERS} already. Drop one first."
        delay = call.in_s
        forecast = ""
        if goal and call.progress:
            value, target = call.progress
            now = time.monotonic()
            previous = goal.progress.get(call.name)
            goal.progress[call.name] = (now, value, target)
            if previous and previous[2] == target and previous[1] < value < target and now > previous[0]:
                rate = (value - previous[1]) / (now - previous[0])
                eta = (target - value) / rate
                if math.isfinite(eta):
                    reserve = (self.rt.timing.estimate("plan") or {}).get("p95_s", 0)
                    delay = max(3.0, min(delay, eta - reserve))
                    forecast = f" Estimated target in {eta:.1f}s at {rate:.2f}/s; verify before acting."
        self.reminders[call.name] = Reminder(
            call.name, call.body, time.time() + delay, call.every_s, goal.text if goal is not None else ""
        )
        self.ensure()
        self.save()
        return f"Reminder set. {self.reminders[call.name].describe()[2:]}{forecast}"

    def notify(self, item: tuple[str, str]) -> None:
        self.due.append(item)
        self.arrived.set()
        self.ensure()

    def watch_script(self, script: Script, goal: "OpenGoal") -> None:
        if script in self.scripts or script.keep:
            return
        self.scripts[script] = goal

        def finished(_):
            owner = self.scripts.pop(script, None)
            if owner is not goal or self._closed or self.rt._open_goal is not goal or script.stopped:
                return
            result = script.result()
            self.rt.tools.record_result(script, result)
            tail = (result.stdout or result.stderr).strip()[-300:]
            self.notify((f"Script {script.name} ended, exit {result.exit_code}. Output: {tail}", goal.text))

        if script.finished.is_set():
            finished(None)
        else:
            script.watcher.add_done_callback(finished)

    def watch_reflex(self, script, goal: "OpenGoal") -> None:
        """Deliver the outcome once, including a fast exit before begin() returned."""
        def finished(_):
            if self._closed or script.stopped or self.rt._open_goal is not goal:
                return
            result = "failed or expired" if script.exit_code else "ended"
            self.notify((f"Reflex {script.name} {result}. Verify the outcome before retrying.", goal.text))
        if not script.running:
            finished(None)
        elif script.watcher:
            script.watcher.add_done_callback(finished)

    def delegate(self, question: str, goal: "OpenGoal | None") -> str:
        if goal is None or goal is not self.rt._open_goal or getattr(self.rt.llm, "agent", None) != "codex":
            return "Delegation needs an active Codex goal."

        async def run():
            start = time.monotonic()
            usage = None
            try:
                async with asyncio.timeout(90):
                    answer, usage = await self.rt.llm.delegate(question)
                outcome = "ok"
            except asyncio.CancelledError:
                self.rt.history.trace("delegate_cancelled", question=question)
                raise
            except Exception as exc:
                answer, outcome = f"Unavailable ({type(exc).__name__}): {str(exc)[:180]}", "error"
            self.rt.history.trace("delegate_result", question=question, answer=answer, usage=usage,
                                  outcome=outcome, elapsed_ms=round((time.monotonic()-start)*1000))
            if goal is self.rt._open_goal and not self._closed:
                self.notify((f"Delegate advice for {question}: {answer}", goal.text))

        self.rt.history.trace("delegate_start", question=question, words=len(question.split()))
        task = asyncio.create_task(run())
        self.delegates[task] = goal
        task.add_done_callback(self.delegates.pop)
        return f"Delegated in background: {question}"

    def cancel_delegates(self, goal=None):
        for task, owner in self.delegates.items():
            if goal is None or goal is owner:
                task.cancel()

    def has_work(self, goal: "OpenGoal") -> bool:
        return bool(self.pending(goal) or goal.duties or any(
            s.reflex for s in self.rt.tools.runner.running()
        ))

    def pending(self, goal: "OpenGoal") -> bool:
        return (goal in self.scripts.values()
                or any(owner is goal and not t.done() for t, owner in self.delegates.items())
                or any(r.goal == goal.text for r in self.reminders.values())
                or any(g == goal.text for _, g in self.due))

    def retire(self, goal: "OpenGoal") -> None:
        """A replaced task must not wake the new one. Keep unrelated user alarms."""
        self.scripts = {s: g for s, g in self.scripts.items() if g is not goal}
        self.cancel_delegates(goal)
        self.reminders = {n: r for n, r in self.reminders.items()
                          if r.goal != goal.text}
        self.due = [(t, g) for t, g in self.due if g != goal.text]
        self.save()

    def park(self, goal: "OpenGoal", reason: str) -> str:
        # A first unexplained pause gets one opportunity to repair its plan.
        if reason:
            goal.waiting = "user"
        elif self.has_work(goal):
            goal.waiting = "scheduled"
            self.ensure()
        elif not goal.rechecked:
            goal.rechecked = True
            estimate = self.rt.timing.estimate("plan")
            delay = max(3.0, estimate["p95_s"] if estimate else 3.0)
            self.set(ToolCall("remind", name="_resume", in_s=delay,
                              body="Unfinished pause. Check progress, schedule the next event or explain the blocker."), goal)
            goal.waiting = "scheduled" if self.pending(goal) else "user"
        else:
            goal.waiting = "user"
        print(f"[TIME] waiting={goal.waiting} reason={reason[:100] or 'no plan'}", flush=True)
        return goal.waiting

    def drop(self, name: str) -> str:
        self.due = [(t, g) for t, g in self.due if name != "all" and not t.startswith(name + ": ")]
        had = list(self.reminders) if name == "all" else [name] if name in self.reminders else []
        for n in had:
            del self.reminders[n]
        self.save()
        return f"Reminder {name} dropped." if had else f"There is no reminder {name}."

    def clear(self) -> None:
        self.cancel_delegates()
        self.reminders.clear()
        self.scripts.clear()
        self.due.clear()
        self.save()

    def ensure(self) -> None:
        if not self._closed and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._loop())

    # ---------------------------------------------------------------- what the models see
    def note(self) -> str:
        """For the planner: what is due, once, and what is still to come."""
        due, self.due = self.due, []
        text = "".join(f"DUE NOW, your own reminder: {t}\n" for t, _ in due)
        if self.reminders:
            text += "Your reminders:\n" + "\n".join(r.describe() for r in self.reminders.values()) + "\n"
        return text

    def fast_note(self) -> str:
        """For the fast model, which hands it on. It stays until the planner has seen it."""
        return f'A reminder is due: {self.due[0][0][:200]}. If that needs planning, `escalate "reminder: ..."` now.\n' if self.due else ""

    # ---------------------------------------------------------------- time
    async def _loop(self) -> None:
        while not self._closed:
            goal = self.rt._open_goal
            if not (self.reminders or self.due or (goal and (goal.duties or goal.waiting == "scheduled"))):
                break
            try:
                await self._tick()
            except Exception as exc:
                print(f"[REMIND] {exc!r}", flush=True)
            await asyncio.sleep(0.25)
        self.save()

    async def _tick(self) -> None:
        goal, now = self.rt._open_goal, time.time()
        if goal is not None and goal.status == "paused" and (self.pending(goal) or goal.waiting == "scheduled" and not goal.duties):
            goal.touched = time.monotonic()  # it does not go stale while it waits for its own reminder
        for r in list(self.reminders.values()):
            if r.due > now:
                continue
            r.left -= 1
            if r.every_s and r.goal and goal is not None and goal.text != r.goal:
                del self.reminders[r.name]  # that goal is over
                continue
            if r.every_s and r.left > 0:
                r.due = now + r.every_s
            else:
                del self.reminders[r.name]
            if not any(t.startswith(f"{r.name}: ") for t, _ in self.due):
                self.notify((f"{r.name}: {r.text}", r.goal))
            print(f"[REMIND] {r.name} is due", flush=True)
        # A duty can expire or be dropped while the parent is asleep.
        if (goal and goal.status == "paused" and goal.waiting == "scheduled"
                and not self.has_work(goal)):
            self.park(goal, "")
        if (self.due and self.rt.is_idle and not self.rt.vad.in_speech
                and not (goal and goal.waiting == "user")
                and time.monotonic() - self.rt.last_action_finished_at > 1.0):
            await self._wake()
        duties = goal is not None and bool(goal.duties)
        self.save(force=duties and now - self._saved_at > 20)

    async def _wake(self) -> None:
        from .runtime import OpenGoal

        due, self.due = self.due, []
        goal = next((g for _, g in due if g), "")
        if self.rt._open_goal is None and goal:
            self.rt._open_goal = OpenGoal(goal, status="paused")
        if self.rt._open_goal is not None:
            self.rt._open_goal.touched = time.monotonic()
        try:
            await self.rt.submit_text("Your own reminder is due. " + " | ".join(t for t, _ in due), source="reminder", wait=False)
        except Exception:
            self.due[:0] = due
            raise

    # ---------------------------------------------------------------- restarts
    def _state(self) -> dict[str, Any]:
        goal = self.rt._open_goal
        state: dict[str, Any] = {"reminders": [asdict(r) for r in self.reminders.values()]}
        if self.due:
            state["due"] = list(self.due)
        if goal is not None and self.has_work(goal):
            state["goal"] = {
                "text": goal.text, "plan": goal.plan, "notes": goal.notes[-6:],
                "task_memory": goal.task_memory,
                "rechecked": goal.rechecked, "waiting": goal.waiting,
                "duties": [{"line": d.line, "window": d.window} for d in goal.duties.values() if d.line],
            }
        return state

    def save(self, *, force: bool = False) -> None:
        if self._closed:
            return
        state = self._state()
        key = json.dumps(state, ensure_ascii=False)
        if key == self._saved and not force:
            return
        self._saved, self._saved_at = key, time.time()
        with suppress(OSError):
            if state == {"reminders": []}:
                self.path.unlink(missing_ok=True)
                return
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"saved": self._saved_at, **state}, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)

    async def restore(self) -> str:
        """Take up what was under way before a restart. Returns what to tell the user, if anything goes on by itself."""
        from .runtime import OpenGoal

        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.reminders = {r["name"]: Reminder(**r) for r in state.get("reminders", [])}
            self.due = [(t, g) for t, g in state.get("due", [])]
            goal, fresh = state.get("goal"), time.time() - float(state.get("saved", 0)) < RESTORE_S
        except FileNotFoundError:
            return ""
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[REMIND] cannot read {self.path.name}: {exc!r}", flush=True)
            return ""
        going: list[str] = []
        if goal and (fresh or goal.get("waiting") == "user") and self.rt._open_goal is None:
            opened = OpenGoal(goal["text"], status="paused", plan=goal.get("plan", ""), notes=list(goal.get("notes", [])))
            for d in (goal.get("duties", []) if fresh and goal.get("waiting") != "user" else []):
                call = parse_tool_call(d["line"])
                if call is not None and call.kind == "set_duty":
                    self.rt._set_duty(call, opened)
                    if call.name in opened.duties:
                        opened.duties[call.name].window = d["window"]
                        going.append(call.name)
            if isinstance(goal.get("task_memory"), str):
                opened.replace_memory(goal["task_memory"])
            opened.waiting = goal.get("waiting") or "scheduled"
            opened.rechecked = goal.get("rechecked", False)
            self.rt._open_goal = opened
            self.rt._ensure_duty_loop()
            if opened.waiting != "user" and not self.has_work(opened):
                self.park(opened, "")
        if self.reminders or self.due or going:
            self.ensure()
        print(f"[REMIND] restored: {len(self.reminders)} reminders, duties {going or 'none'}", flush=True)
        return f"I'm back and still doing this by myself: {', '.join(going)}. Press Esc if I should stop." if going else ""

    async def close(self) -> None:
        if self._saved is not None or self.reminders or self.due or self.rt._open_goal:
            self.save(force=bool(self.rt._open_goal and self.rt._open_goal.duties))
        self._closed = True
        self.cancel_delegates()
        await asyncio.gather(*self.delegates, return_exceptions=True)
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
