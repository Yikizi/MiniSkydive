"""What has to happen later: reminders the planner sets for itself, and a note on disk so that a restart forgets nothing.

A duty repeats fixed commands. A reminder wakes the models instead, so that they look and decide: at the next step if they
are at work, by starting a run if everything is quiet.
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from ..actions.scripts import ToolCall, parse_tool_call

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

    # ---------------------------------------------------------------- set and drop
    def set(self, call: ToolCall, goal: "OpenGoal | None") -> str:
        if call.name not in self.reminders and len(self.reminders) >= MAX_REMINDERS:
            return f"Reminder {call.name} NOT set: there are {MAX_REMINDERS} already. Drop one first."
        self.reminders[call.name] = Reminder(
            call.name, call.body, time.time() + call.in_s, call.every_s, goal.text if goal is not None else ""
        )
        self.ensure()
        self.save()
        return f"Reminder set. {self.reminders[call.name].describe()[2:]}"

    def drop(self, name: str) -> str:
        had = list(self.reminders) if name == "all" else [name] if name in self.reminders else []
        for n in had:
            del self.reminders[n]
        self.save()
        return f"Reminder {name} dropped." if had else f"There is no reminder {name}."

    def clear(self) -> None:
        self.reminders.clear()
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
        while self.reminders or self.due or (self.rt._open_goal is not None and self.rt._open_goal.duties):
            try:
                await self._tick()
            except Exception as exc:
                print(f"[REMIND] {exc!r}", flush=True)
            await asyncio.sleep(0.25)
        self.save()

    async def _tick(self) -> None:
        goal, now = self.rt._open_goal, time.time()
        if goal is not None and goal.status == "paused" and any(r.goal == goal.text for r in self.reminders.values()):
            goal.touched = time.monotonic()  # it does not go stale while it waits for its own reminder
        for r in list(self.reminders.values()):
            if r.due > now:
                continue
            r.left -= 1
            if r.every_s and r.goal and (goal is None or goal.text != r.goal):
                del self.reminders[r.name]  # that goal is over
                continue
            if r.every_s and r.left > 0:
                r.due = now + r.every_s
            else:
                del self.reminders[r.name]
            if not any(t.startswith(f"{r.name}: ") for t, _ in self.due):
                self.due.append((f"{r.name}: {r.text}", r.goal))
            print(f"[REMIND] {r.name} is due", flush=True)
        if self.due and self.rt.is_idle and not self.rt.vad.in_speech and time.monotonic() - self.rt.last_action_finished_at > 1.0:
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
        await self.rt.submit_text("Your own reminder is due. " + " | ".join(t for t, _ in due), source="reminder", wait=False)

    # ---------------------------------------------------------------- restarts
    def _state(self) -> dict[str, Any]:
        goal = self.rt._open_goal
        state: dict[str, Any] = {"reminders": [asdict(r) for r in self.reminders.values()]}
        if goal is not None and (goal.duties or any(r.goal == goal.text for r in self.reminders.values())):
            state["goal"] = {
                "text": goal.text, "plan": goal.plan, "notes": goal.notes[-6:],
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
            goal, fresh = state.get("goal"), time.time() - float(state.get("saved", 0)) < RESTORE_S
        except FileNotFoundError:
            return ""
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[REMIND] cannot read {self.path.name}: {exc!r}", flush=True)
            return ""
        going: list[str] = []
        if goal and fresh and self.rt._open_goal is None:
            opened = OpenGoal(goal["text"], status="paused", plan=goal.get("plan", ""), notes=list(goal.get("notes", [])))
            for d in goal.get("duties", []):
                call = parse_tool_call(d["line"])
                if call is not None and call.kind == "set_duty":
                    self.rt._set_duty(call, opened)
                    if call.name in opened.duties:
                        opened.duties[call.name].window = d["window"]
                        going.append(call.name)
            self.rt._open_goal = opened
            self.rt._ensure_duty_loop()
        if self.reminders or going:
            self.ensure()
        print(f"[REMIND] restored: {len(self.reminders)} reminders, duties {going or 'none'}", flush=True)
        return f"I'm back and still doing this by myself: {', '.join(going)}. Press Esc if I should stop." if going else ""

    async def close(self) -> None:
        self.save(force=bool(self.rt._open_goal and self.rt._open_goal.duties))
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
