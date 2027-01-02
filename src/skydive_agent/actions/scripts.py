"""Scripts the planner runs, and the ones worth keeping.

`ScriptRunner` owns every process it starts, together with that process's children. A script belongs to the
task that started it unless it was started with `keep`; then only `stop_script`, Esc twice or quitting ends it.
`SkillStore` keeps scripts that have worked, so they can be run again by name instead of being written again.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bash_tool import (
    BashExecResult,
    check_bash_safety,
    decode_process_output,
    normalize_bash_command,
    parse_bash_directive,
)
from .screen_feed import ScreenFeed
from .warm_python import Spare, WarmPython

MAX_OUTPUT_BYTES = 64_000
KILL_GRACE_S = 0.4
REFLEX_LIMIT_S = 900.0
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


# ------------------------------------------------------------------ processes
@dataclass(eq=False)
class Script:
    name: str
    command: str
    keep: bool = False
    background: bool = False
    limit_s: float | None = None
    skill: str = ""
    hands: bool = False  # it moves the mouse or types
    reflex: str = ""  # what it waits for and does, if it is a reflex
    spare: Spare | None = None  # the loaded Python it was given
    shown: str = ""  # folder for the pictures it shows
    started: float = field(default_factory=time.perf_counter)
    proc: Any = None
    out: bytearray = field(default_factory=bytearray)
    err: bytearray = field(default_factory=bytearray)
    exit_code: int | None = None
    elapsed_ms: float = 0.0
    timed_out: bool = False
    stopped: bool = False
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    watcher: asyncio.Task[None] | None = None
    reported: bool = False
    recorded: bool = False
    window_input: bool = False

    @property
    def running(self) -> bool:
        return not self.finished.is_set()

    def result(self) -> BashExecResult:
        err = decode_process_output(bytes(self.err))
        if self.timed_out:
            err = f"{err}\nCommand timed out after {self.limit_s:.1f}s".strip()
        elif self.stopped:
            err = f"{err}\nStopped before it finished".strip()
        return BashExecResult(
            command=self.command,
            exit_code=-1 if self.exit_code is None else self.exit_code,
            stdout=decode_process_output(bytes(self.out)),
            stderr=err,
            elapsed_ms=self.elapsed_ms or (time.perf_counter() - self.started) * 1000.0,
            timed_out=self.timed_out,
        )


async def _pump(stream: asyncio.StreamReader, into: bytearray) -> None:
    while chunk := await stream.read(8192):
        into += chunk
        if len(into) > MAX_OUTPUT_BYTES:
            del into[: len(into) - MAX_OUTPUT_BYTES]


def _signal_group(pid: int, sig: int) -> bool:
    """Signal a process and its children. False when nothing is left."""
    if sys.platform == "win32":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
        return False
    try:
        os.killpg(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


class ScriptRunner:
    def __init__(self) -> None:
        self._scripts: list[Script] = []
        self.trace = None
        self._count = 0
        self.warm: WarmPython | None = None  # a Python that is already loaded, for scripts that use $PY
        self.winwarm = None
        self._leftover: set[int] = set()  # groups whose shell ended while a child it started did not

    async def start(
        self,
        command: str,
        *,
        cwd: str | Path,
        name: str = "",
        keep: bool = False,
        background: bool = False,
        limit_s: float | None = None,
        env: dict[str, str] | None = None,
        skill: str = "",
        hands: bool = False,
        reflex: str = "",
        uses_py: bool = False,
    ) -> Script:
        self._count += 1
        script = Script(name or f"script-{self._count}", command, keep, background, limit_s, skill, hands, reflex)
        if sys.platform=="win32" and env:
            from .win_warm import WinWarm,source
            code=json.loads(env.pop("REFLEX_SPEC")) if reflex else source(command)
            if code is not None:
                self.winwarm=self.winwarm or WinWarm()
                script.proc=await self.winwarm.run(code,env,cwd)
                return self._track(script)
        if self.warm is not None and env and uses_py:
            script.spare = self.warm.take(env)
            if script.spare is not None:
                env = {**env, "HANDS_SPARE": script.spare.path}
        group = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        script.proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **env} if env else None,
            **group,
        )
        return self._track(script)

    def _track(self, script: Script) -> Script:
        # Bound completed history only. A long-running helper must remain stoppable.
        recent = [s for s in self._scripts if not s.running and not s.reported][-20:]
        self._scripts = [s for s in self._scripts if s.running or s in recent]
        self._scripts.append(script)
        script.watcher = asyncio.create_task(self._watch(script))
        return script

    async def _watch(self, script: Script) -> None:
        proc = script.proc
        if self.trace:
            self.trace("script_start", name=script.name, skill=script.skill, background=script.background)
        pumps = [
            asyncio.create_task(_pump(proc.stdout, script.out)),
            asyncio.create_task(_pump(proc.stderr, script.err)),
        ]
        ended = asyncio.gather(proc.wait(), *pumps)
        try:
            await asyncio.wait_for(asyncio.shield(ended), timeout=script.limit_s)
        except TimeoutError:
            script.timed_out = True
            await self._kill(script)
        finally:
            for p in pumps:
                p.cancel()
            await asyncio.gather(ended, *pumps, return_exceptions=True)
            script.exit_code = -1 if script.timed_out or script.stopped else int(proc.returncode or 0)
            script.elapsed_ms = (time.perf_counter() - script.started) * 1000.0
            if sys.platform != "win32" and _signal_group(proc.pid, 0):
                self._leftover.add(proc.pid)
            if (spare := script.spare) is not None:
                if spare.untouched and self.warm is not None:
                    script.spare = None
                    self.warm.give_back(spare)
                else:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(spare.proc.wait(), timeout=0.3)
                    if _signal_group(spare.proc.pid, 0):
                        self._leftover.add(spare.proc.pid)  # something the script started and left running
            script.finished.set()
            if self.trace:
                self.trace("script_end", name=script.name, exit_code=script.exit_code, stopped=script.stopped,
                           timed_out=script.timed_out, elapsed_ms=round(script.elapsed_ms, 1))

    async def _kill(self, script: Script) -> None:
        pid = script.proc.pid
        _signal_group(pid, signal.SIGTERM)  # a Python from `warm` ends with it by itself
        deadline = time.perf_counter() + KILL_GRACE_S
        while time.perf_counter() < deadline:
            await asyncio.sleep(0.02)
            if script.proc.returncode is not None and not _signal_group(pid, 0):
                return
        _signal_group(pid, getattr(signal, "SIGKILL", signal.SIGTERM))

    async def wait(self, script: Script) -> BashExecResult:
        """Wait for the script. Being cancelled here does not stop it; that is the caller's decision."""
        await script.finished.wait()
        script.reported = True
        return script.result()

    async def stop(self, scripts: list[Script]) -> list[str]:
        live = [s for s in scripts if s.running]
        for s in live:
            s.stopped = True
        await asyncio.gather(*(self._kill(s) for s in live))
        for s in live:
            with suppress(TimeoutError):
                await asyncio.wait_for(s.finished.wait(), timeout=1.0)
        return [s.name for s in live]

    async def stop_task(self, *, reflexes: bool = False, preserve=()) -> list[str]:
        """End everything the current task started, except scripts that were explicitly kept. Reflexes also stay while
        the task only waits; they end with it."""
        for pid in self._leftover:
            _signal_group(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        self._leftover.clear()
        return await self.stop([s for s in self._scripts if s not in preserve and (reflexes if s.reflex else not s.keep)])

    async def stop_all(self) -> list[str]:
        await self.stop_task()
        names = await self.stop(list(self._scripts))
        if self.winwarm:
            await self.winwarm.close()
        if self.warm is not None:
            await self.warm.close()
        return names

    def find(self, name: str) -> Script | None:
        return next((s for s in reversed(self._scripts) if s.name == name), None)

    def running(self) -> list[Script]:
        return [s for s in self._scripts if s.running]

    def describe(self) -> str:
        """Background scripts the models should know about; one that has ended is mentioned once."""
        lines = []
        for s in self._scripts:
            if not s.background:
                continue
            if s.running and s.reflex:
                fired = decode_process_output(bytes(s.out)).strip().splitlines()
                done = f"fired {len(fired)} times, last: {fired[-1]}" if fired else "has not fired yet"
                lines.append(f"- {s.name}: reflex, {s.reflex}; {done}")
            elif s.running:
                kind = "kept running until stopped" if s.keep else "ends with this task"
                busy = "; it is using the mouse and keyboard, avoid competing global input, independent window-local work can continue" if s.hands else ""
                lines.append(f"- {s.name}: running for {time.perf_counter() - s.started:.0f}s ({kind}{busy})")
            elif not s.reported:
                s.reported = True
                tail = decode_process_output(bytes(s.out or s.err)).strip()[-300:]
                lines.append(f"- {s.name}: ended, exit_code={s.exit_code}, last output: {tail or '(none)'}")
        return "Background scripts:\n" + "\n".join(lines) + "\n" if lines else ""


# ------------------------------------------------------------------ skills
@dataclass
class Skill:
    name: str
    description: str
    path: Path
    runs: int = 0
    ok: int = 0
    last_ms: float = 0.0


class SkillStore:
    """One folder per skill: `script.sh`, `skill.json`, and earlier versions of the script."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _load(self, folder: Path) -> Skill | None:
        try:
            d = json.loads((folder / "skill.json").read_text(encoding="utf-8"))
            script = folder / "script.sh"
            if not script.is_file():
                return None
            return Skill(folder.name, str(d["description"]), script, int(d["runs"]), int(d["ok"]), float(d["last_ms"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write(self, s: Skill) -> None:
        data = {"description": s.description, "runs": s.runs, "ok": s.ok, "last_ms": round(s.last_ms, 1)}
        tmp = s.path.with_name("skill.json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(s.path.with_name("skill.json"))

    def all(self) -> list[Skill]:
        if not self.root.is_dir():
            return []
        found = [self._load(d) for d in sorted(self.root.iterdir()) if d.is_dir()]
        return [s for s in found if s is not None]

    def get(self, name: str) -> Skill | None:
        return self._load(self.root / name) if _NAME.match(name) else None

    def save(self, name: str, description: str, command: str) -> Skill:
        if not _NAME.match(name):
            raise ValueError("a skill name is lowercase letters, digits, - and _")
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "script.sh"
        body = command.rstrip() + "\n"
        old = self._load(folder)
        if path.is_file() and path.read_text(encoding="utf-8") != body:
            path.replace(folder / f"script.v{len(list(folder.glob('script.v*.sh'))) + 1}.sh")
            old = None  # the numbers belonged to the old script
        path.write_text(body, encoding="utf-8")
        skill = Skill(name, description or (old.description if old else ""), path)
        if old:
            skill.runs, skill.ok, skill.last_ms = old.runs, old.ok, old.last_ms
        self._write(skill)
        return skill

    def record(self, name: str, *, ok: bool, elapsed_ms: float) -> None:
        s = self.get(name)
        if s is not None:
            s.runs, s.ok, s.last_ms = s.runs + 1, s.ok + int(ok), elapsed_ms
            with suppress(OSError):
                self._write(s)

    def command(self, skill: Skill, args: str) -> str:
        if sys.platform == "win32":
            return skill.path.read_text(encoding="utf-8").strip()
        try:
            parts = shlex.split(args)
        except ValueError:
            parts = args.split()
        return " ".join(["/bin/sh", *(shlex.quote(p) for p in (str(skill.path), *parts))])

    def describe(self) -> str:
        skills = self.all()
        if not skills:
            return ""
        lines = [
            f"- {s.name}: {s.description[:160]} (worked {s.ok} of {s.runs} runs"
            + (f", {s.last_ms / 1000:.1f}s)" if s.runs else ")")
            for s in sorted(skills, key=lambda s: -s.runs)[:40]
        ]
        return "Saved skills (run_skill NAME ARGS):\n" + "\n".join(lines) + "\n"


# ------------------------------------------------------------------ what the planner can write
@dataclass(frozen=True)
class ToolCall:
    kind: str  # bash | skill | save | show | stop | check
    body: str = ""
    name: str = ""
    keep: bool = False
    background: bool = False
    limit_s: float | None = None
    hands: bool = False
    every_s: float = 0.0
    in_s: float = 0.0
    progress: tuple[float, float] | None = None
    look: str = ""  # a duty asks this about the screen first
    at: tuple[int, int, int, int] | None = None
    line: str = ""  # as the planner wrote it


_RUN = re.compile(r"^(run_bash|bash|run_skill)\[([^\]\n]*)\]\s+(.+)$", re.I | re.S)
_SKILL = re.compile(r"^run_skill\s+(.+)$", re.I | re.S)
_SAVE = re.compile(r"^save_skill\s+([\w-]+)\s*:?\s*(.*)$", re.I | re.S)
_DUTY = re.compile(
    r"^set_duty\s+([\w-]+)\s+every=(\d+(?:\.\d+)?)s?((?:\s+(?:at=\d+,\d+,\d+,\d+|look=\"[^\"]+\"))*)\s*:?\s*(.+)$", re.I | re.S
)
_REMIND = re.compile(r"^remind\s+([\w-]+)((?:\s+(?:(?:in|every)=\d+(?:\.\d+)?[smh]?|progress=\d+(?:\.\d+)?/\d+(?:\.\d+)?))+)\s*:\s*(.+)$", re.I | re.S)
_CUE = re.compile(r"^set_codeword\s+([\w-]+)\s+heard=\"([^\"]+)\"\s*:\s*(.+)$", re.I | re.S)
_REFLEX = re.compile(
    r"^set_reflex\s+([\w-]+)\s+when=(\d+)\s*,\s*(\d+)\s+(is|not)=(#[0-9a-f]{6})\b((?:\s+(?:tol=\d+|once))*)\s*:\s*(.+)$", re.I | re.S
)
_ONE = re.compile(r"^(show_skill|stop_script|check_script|wait_script|drop_duty|drop_reflex|drop_reminder|drop_codeword)\s+([\w-]+)\s*$", re.I)


def _options(text: str) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    for part in (p.strip() for p in text.split(",")):
        key, _, value = part.partition("=")
        key, value = key.strip().lower(), value.strip()
        if key == "keep":
            opts["keep"] = opts["background"] = True
        elif key == "background":
            opts["background"] = True
        elif key == "hands":
            opts["hands"] = True
        elif key == "name" and _NAME.match(value.lower()):
            opts["name"] = value.lower()
        elif key == "timeout":
            with suppress(ValueError):
                opts["limit_s"] = max(1.0, float(value.rstrip("s")))
    return opts


def parse_tool_call(plan: str) -> ToolCall | None:
    text = (plan or "").strip()
    opts: dict[str, Any] = {}
    if m := re.fullmatch(r'delegate\s+"(.+)"', text, re.I):
        return ToolCall("delegate", body=m[1].strip()) if m[1].strip() else None
    if m := _RUN.match(text):
        opts = _options(m.group(2))
        text = f"{m.group(1)} {m.group(3)}"
    if m := _SKILL.match(text):
        name, _, args = m.group(1).strip().partition(" ")
        opts.setdefault("name", name.lower())
        return ToolCall("skill", body=f"{name.lower()} {args.strip()}".strip(), **opts)
    if cmd := parse_bash_directive(text):
        return ToolCall("bash", body=cmd, **opts)
    if m := _SAVE.match(text):
        return ToolCall("save", body=m.group(2).strip().strip('"'), name=m.group(1).lower())
    if m := _DUTY.match(text):
        look = re.search(r'look="([^"]+)"', m.group(3), re.I)
        at = re.search(r"at=(\d+),(\d+),(\d+),(\d+)", m.group(3), re.I)
        return ToolCall(
            "set_duty", body=m.group(4).strip(), name=m.group(1).lower(), every_s=max(0.1 if look else 0.3, float(m.group(2))),
            look=look.group(1).strip() if look else "", at=tuple(int(v) for v in at.groups()) if at else None, line=text,  # type: ignore[arg-type]
        )
    if m := _REMIND.match(text):
        when = {k.lower(): float(v) * {"m": 60, "h": 3600}.get(u.lower(), 1) for k, v, u in
                re.findall(r"(in|every)=(\d+(?:\.\d+)?)([smh]?)", m.group(2), re.I)}
        every = max(15.0, when["every"]) if "every" in when else 0.0
        observed = re.search(r"progress=([\d.]+)/([\d.]+)", m[2], re.I)
        if not when:
            return None
        progress = (float(observed[1]), float(observed[2])) if observed else None
        return ToolCall("remind", body=m.group(3).strip(), name=m.group(1).lower(), every_s=every,
                        progress=progress, in_s=max(3.0, when.get("in", every)))
    if m := _CUE.match(text):
        return ToolCall("set_codeword", body=m.group(3).strip(), name=m.group(1).lower(), look=m.group(2).strip())
    if re.match(r"set_reflex\b", text, re.I):
        return ToolCall("set_reflex", body=text)
    if m := _ONE.match(text):
        if m.group(1).lower() == "drop_reflex":
            return ToolCall("stop", name=m.group(2).lower())
        if m.group(1).lower() == "drop_duty":
            return ToolCall("drop_duty", name=m.group(2).lower())
        if m.group(1).lower() == "drop_codeword":
            return ToolCall("drop_codeword", name=m.group(2).lower())
        if m.group(1).lower() == "drop_reminder":
            return ToolCall("drop_reminder", name=m.group(2).lower())
        return ToolCall(m.group(1).lower().split("_")[0], name=m.group(2).lower())
    return None


def split_plan(plan: str) -> tuple[list[ToolCall], str]:
    """Take bookkeeping lines (save, stop, duties) off the top of a plan. What is left is the plan itself."""
    lines = (plan or "").strip().splitlines()
    calls: list[ToolCall] = []
    while lines:
        call = parse_tool_call(lines[0]) if re.match(r"\s*(delegate|save_skill|stop_script|set_duty|drop_duty|set_reflex|drop_reflex|remind|drop_reminder|set_codeword|drop_codeword)\b", lines[0], re.I) else None
        if call is None:
            break
        calls.append(call)
        lines.pop(0)
    return calls, "\n".join(lines).strip()


def _shown_pictures(script: Script) -> list[tuple[str, bytes]]:
    """What the script showed with `show()`: the first six."""
    folder, script.shown = script.shown, ""
    if not folder:
        return []
    out = []
    for path in sorted(Path(folder).glob("shown-*.jpg"))[:6]:
        with suppress(OSError):
            out.append((path.with_suffix(".txt").read_text(encoding="utf-8"), path.read_bytes()))
    shutil.rmtree(folder, ignore_errors=True)
    return out


class ScriptTools:
    """Carries out the planner's tool calls."""

    def __init__(self, cwd: str | Path):
        self.cwd = Path(cwd)
        self.screen: tuple[int, int] = (0, 0)
        self.notices: list[str] = []
        self.runner = ScriptRunner()
        self.feed: ScreenFeed | None = None  # a live picture for scripts that use `hands`, if the Mac app is there
        self.input_pid = None
        self.skills = SkillStore(self.cwd / "skills")
        self._last_ok = ""
        self._ok: dict[str, str] = {}  # by the name the planner gave the script
        self.recording: Path | None = None  # where the app keeps the last minutes as video

    def note(self) -> str:
        news, self.notices = self.notices, []
        return "".join(f"{n}\n" for n in news) + self.runner.describe() + self.skills.describe()

    def warm_up(self) -> None:
        """Have a Python loaded before the first script asks for it."""
        env = self._env()
        if sys.platform=="win32":
            from .win_warm import WinWarm
            self.runner.winwarm=self.runner.winwarm or WinWarm()
            self.runner.winwarm.prepare()
        if sys.platform == "darwin" and "HANDS_LIB" in env:
            self.runner.warm = self.runner.warm or WarmPython()
            self.runner.warm.prepare(env)

    def _env(self) -> dict[str, str]:
        """`$PY` with `hands` importable, in the coordinates of the screenshots."""
        lib = str(Path(__file__).resolve().parent.parent / "script_lib")
        env = {"PY": sys.executable, "PYTHONPATH": lib, "PYTHONDONTWRITEBYTECODE": "1"}
        if sys.platform=="win32":
            env["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH","")
            env["PY"]=str(Path(sys.executable).with_name("python.exe"))
        elif os.access(f"{lib}/python", os.X_OK):
            env |= {"PY": f"{lib}/python", "HANDS_PYTHON": sys.executable, "HANDS_LIB": lib}
        if self.screen[0]:
            env["HANDS_W"], env["HANDS_H"] = str(self.screen[0]), str(self.screen[1])
        if self.input_pid and (pid := self.input_pid()):
            env["HANDS_INPUT_PID"] = str(pid)
        env["HANDS_EVENTS"] = str(self.cwd / "events.jsonl")
        if self.recording is not None:
            env["HANDS_VIDEO"] = str(self.recording)
        return env

    def _say(self, call: ToolCall, text: str, *, ok: bool = True) -> BashExecResult:
        what = f"{call.kind} {call.name or call.body}".strip()
        return BashExecResult(what, 0 if ok else 1, text if ok else "", "" if ok else text, 0.0)

    async def begin(self, call: ToolCall) -> Script | BashExecResult:
        """Start the call. Return the launched script or the immediate result of a control command."""
        if call.kind in ("bash", "skill"):
            return await self._run(call)
        if call.kind == "set_reflex":
            return await self._reflex(call)
        if call.kind == "save":
            source = self._ok.get(call.name) or self._last_ok
            if not source:
                return self._say(call, "Nothing to save: no script has succeeded yet.", ok=False)
            try:
                skill = self.skills.save(call.name, call.body, source)
            except (OSError, ValueError) as exc:
                return self._say(call, f"Not saved: {exc}", ok=False)
            first = source.strip().splitlines()[0][:80]
            return self._say(call, f"Saved as {skill.name}: {len(source.splitlines())} lines, starting with: {first}")
        if call.kind == "show":
            found = self.skills.get(call.name)
            return self._say(call, found.path.read_text(encoding="utf-8") if found else "No such skill.", ok=bool(found))
        if call.kind == "stop":
            targets = list(self.runner.running()) if call.name == "all" else [self.runner.find(call.name)]
            names = await self.runner.stop([s for s in targets if s is not None])
            return self._say(call, f"Stopped: {', '.join(names)}" if names else "No such script is running.", ok=bool(names))
        script = self.runner.find(call.name)
        if script is None:
            return self._say(call, "No such script.", ok=False)
        if call.kind == "wait":
            return script
        if script.running:
            return self.progress(script)
        script.reported = True
        res = script.result()
        state = f"ended, exit_code={script.exit_code}"
        return self._say(call, f"{state}\n{(res.stdout + res.stderr)[-4000:]}")

    async def _reflex(self, call: ToolCall) -> BashExecResult:
        m = _REFLEX.match(call.body)
        if m is None:
            return self._say(call, "Reflex NOT set. Write: set_reflex NAME when=X,Y is=#rrggbb: click X Y", ok=False)
        name, options, do = m.group(1).lower(), m.group(6).lower(), []
        for part in re.split(r"\s*&&\s*", m.group(7).strip()):
            if c := re.fullmatch(r"click\s+(\d+)\s+(\d+)", part, re.I):
                do.append(["click", int(c[1]), int(c[2])])
            elif c := re.fullmatch(r"(?:press|hotkey)\s+(\S+)", part, re.I):
                do.append(["press", c[1].lower()])
            else:
                return self._say(call, f"Reflex {name} NOT set: only click X Y and press KEY, not {part[:60]!r}.", ok=False)
        tol = re.search(r"tol=(\d+)", options)
        spec = {"x": int(m[2]), "y": int(m[3]), "gone": m[4].lower() == "not", "color": m[5].lower(),
                "tol": int(tol[1]) if tol else 40, "once": "once" in options, "do": do}
        if (old := self.runner.find(name)) is not None and old.running:
            await self.runner.stop([old])
        env = self._env()
        if self.feed and (feed := await self.feed.start(*self.screen)):
            env["HANDS_FEED"] = feed
        command = f"exec {shlex.quote(env['PY'])} {shlex.quote(env['PYTHONPATH'] + '/reflex.py')} {shlex.quote(json.dumps(spec))}"
        if sys.platform=="win32":
            env["REFLEX_SPEC"]=json.dumps(spec)
            command="set_reflex "+name
        what = f"when ({m[2]},{m[3]}) {'is no longer' if spec['gone'] else 'is'} {m[5]}: {m[7].strip()[:80]}"
        script = await self.runner.start(
            command, cwd=self.cwd, name=name, keep=True, background=True, limit_s=REFLEX_LIMIT_S, env=env, reflex=what, uses_py=True,
        )
        with suppress(TimeoutError):  # one that breaks at once should say so now
            await asyncio.wait_for(script.finished.wait(), timeout=0.6)
        if not script.running and script.exit_code:
            script.reported = True
            return self._say(call, f"Reflex {name} NOT set: {script.result().stderr[-200:]}", ok=False)
        return self._say(call, f"Reflex {name} is watching: {what}. It acts by itself, also while you wait.")

    async def _run(self, call: ToolCall) -> Script | BashExecResult:
        command, env, skill_name = normalize_bash_command(call.body), self._env(), ""
        checked = command
        if call.kind == "skill":
            skill_name, _, args = call.body.partition(" ")
            skill = self.skills.get(skill_name)
            if skill is None:
                return self._say(call, f"No skill named {skill_name}.", ok=False)
            command = self.skills.command(skill, args)
            env["SKILL_DIR"] = str(skill.path.parent)
            checked = f"{skill.path.read_text(encoding='utf-8')}\n{args}"
        if reason := check_bash_safety(checked):
            return BashExecResult(command, -1, "", reason, 0.0, blocked=True, block_reason=reason)
        if call.name and (old := self.runner.find(call.name)) is not None and old.running:
            return self._say(call, f"{call.name} is already running; stop it first or use another name.", ok=False)
        uses_hands = "from hands import" in checked or "import hands" in checked
        if (uses_hands or "window_hands" in checked) and self.feed and (name := await self.feed.start(*self.screen)):
            env["HANDS_FEED"] = name
        shown = ""
        if "replay" in checked:
            shown = env["HANDS_SHOW"] = tempfile.mkdtemp(prefix="miniskydive-shown-")
        script = await self.runner.start(
            command, cwd=self.cwd, name=call.name, keep=call.keep, background=call.background,
            limit_s=call.limit_s, env=env, skill=skill_name, hands=call.hands or uses_hands,
            uses_py="$PY" in checked or "${PY}" in checked,
        )
        script.window_input = "window_hands" in checked
        script.shown = shown
        return script

    @staticmethod
    def progress(script: Script) -> BashExecResult:
        partial = script.result()
        return BashExecResult(script.command, None,
                              f"Still running as {script.name} in the background. Output so far:\n{partial.stdout[-3000:]}",
                              partial.stderr[-1000:], partial.elapsed_ms)

    async def finish(self, script: Script) -> BashExecResult:
        res = await self.runner.wait(script)
        self.record_result(script, res)
        res.pictures = _shown_pictures(script)
        return res

    def record_result(self, script: Script, res: BashExecResult) -> None:
        if script.recorded:
            return
        script.recorded = True
        ok = res.exit_code == 0 and not res.timed_out
        if script.skill:
            if not script.stopped:
                self.skills.record(script.skill, ok=ok, elapsed_ms=res.elapsed_ms)
        elif ok:
            self._last_ok = self._ok[script.name] = script.command
