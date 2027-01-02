"""Codewords: a word the user says, or a clap, makes something happen: a fixed action at once, or a goal the models work out.

They are looked for in the recognition that already runs while the user speaks, so any word in any of its languages works. They
stay until they are dropped, also over restarts and new goals.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..actions.parser import parse_action_line
from ..actions.scripts import Script, ToolCall, parse_tool_call
from ..types import ActionCommand

if TYPE_CHECKING:
    from .runtime import SkyDiveRuntime

MAX_CUES = 20
GOAL = re.compile(r"(?:^|\s+else\s+)goal:\s*(.+)$", re.I | re.S)  # `goal: X`, or `run_skill Y else goal: X`
SOUNDS = {"clap": "clap", "double clap": "double clap", "clap clap": "double clap"}  # heard="[double clap]"
# Only explicit cues take the immediate path. Leave ordinary speech to the voice model.
FILLERS = {"ok", "okay", "okei", "palun", "please", "hey", "hei"}
QUICK = {"partial_min_ms": 240, "partial_interval_ms": 120, "partial_in_pause": True}


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", text))


@dataclass
class Cue:
    name: str
    word: str
    body: str
    commands: list[ActionCommand]
    tool: ToolCall | None
    goal: str = ""
    fired: int = 0
    problem: str = ""


class Cues:
    def __init__(self, rt: "SkyDiveRuntime"):
        self.rt = rt
        self.steering = False
        self.path = rt.history.session_dir / "cues.json"
        self.cues: dict[str, Cue] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._usual: dict[str, Any] | None = None
        with suppress(OSError, ValueError, TypeError, KeyError):
            for c in json.loads(self.path.read_text(encoding="utf-8")):
                self.set(c["name"], c["word"], c["body"], save=False)

    def set(self, name: str, word: str, body: str, *, save: bool = True) -> str:
        if sound := re.fullmatch(r"\s*[\[(*](.+?)[\])*]\s*", word):
            if _plain(sound.group(1)) not in SOUNDS:
                return f"Codeword {name} NOT set: the only sounds are [clap] and [double clap]."
            word = f"[{SOUNDS[_plain(sound.group(1))]}]"
        else:
            word = _plain(word)
        if len(word) < 3:
            return f"Codeword {name} NOT set: the word needs three letters or more."
        if name not in self.cues and len(self.cues) >= MAX_CUES:
            return f"Codeword {name} NOT set: there are {MAX_CUES} already."
        if taken := next((c.name for c in self.cues.values() if c.word == word and c.name != name), None):
            return f"Codeword {name} NOT set: {word!r} already belongs to {taken}."
        m = GOAL.search(body)
        goal, act = (m.group(1).strip(), body[: m.start()].strip()) if m else ("", body)
        tool, commands = parse_tool_call(act) if act else None, []
        if tool is None and act:
            for part in re.split(r"\s*&&\s*", act):
                cmd = parse_action_line(part)
                if cmd is None or cmd.verb in ("escalate", "done", "noop"):
                    return f"Codeword {name} NOT set: cannot read {part[:60]!r}."
                commands.append(cmd)
        elif tool is not None and tool.kind not in ("bash", "skill"):
            return f"Codeword {name} NOT set: it can do executor commands, one run_bash or one run_skill, or a `goal: ...`."
        self.cues[name] = Cue(name, word, body, commands, tool, goal)
        self._listen()
        if save:
            self._save()
        return f"Codeword set: on {word!r}{'' if goal and not act else ', at once'}: {body[:120]}"

    def drop(self, name: str) -> str:
        names = list(self.cues) if name == "all" else [name] if name in self.cues else []
        for n in names:
            del self.cues[n]
        self._listen()
        self._save()
        return f"Codeword {', '.join(names)} dropped." if names else f"There is no codeword {name}."

    def note(self) -> str:
        if not self.cues:
            return ""
        return "Codewords of the user (they act by themselves):\n" + "".join(
            f"- {c.name}: {c.word!r} -> {c.body.splitlines()[0][:100]} ({c.fired} times{'; last time: ' + c.problem if c.problem else ''})\n"
            for c in self.cues.values()
        )

    def _save(self) -> None:
        with suppress(OSError):
            if self.cues:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps([{"name": c.name, "word": c.word, "body": c.body} for c in self.cues.values()], ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(self.path)
            else:
                self.path.unlink(missing_ok=True)

    def _listen(self) -> None:
        """Recognise more often while there are codewords."""
        cfg = self.rt.cfg.vad
        if (self.cues or self.steering) and self._usual is None:
            self._usual = {k: getattr(cfg, k) for k in QUICK}
            for k, v in QUICK.items():
                setattr(cfg, k, v)
        elif not (self.cues or self.steering) and self._usual is not None:
            for k, v in self._usual.items():
                setattr(cfg, k, v)
            self._usual = None

    # ---------------------------------------------------------------- listening
    @property
    def sounds(self) -> bool:
        return any(c.word[0] == "[" for c in self.cues.values())

    def sound(self, heard: str) -> None:
        """A clap. With a codeword for the single clap, the first of two counts as well: it cannot wait to see."""
        for cue in self.cues.values():
            if cue.word == f"[{heard}]":
                self._go(cue)

    def _go(self, cue: Cue) -> None:
        task = asyncio.create_task(self._fire(cue, time.perf_counter()))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _match(self, text: str) -> tuple[list[Cue], bool]:
        """Read a command prefix in speech order, preferring the longest complete phrase."""
        words = _plain(text).split()
        choices = sorted(((c.word.split(), c) for c in self.cues.values() if not c.word.startswith("[")),
                         key=lambda item: -len(item[0]))
        found = []
        i = 0
        while i < len(words):
            for phrase, cue in choices:
                if words[i:i + len(phrase)] == phrase:
                    found.append(cue)
                    i += len(phrase)
                    break
            else:
                if words[i] not in FILLERS:
                    return found, False
                i += 1
        return found, bool(found)

    def hear(self, text: str, seen: dict[str, int]) -> bool:
        """ASR revises the whole utterance. Dispatch newly heard occurrences only."""
        matches, _ = self._match(text)
        counts: dict[str, int] = {}
        for cue in matches:
            counts[cue.name] = counts.get(cue.name, 0) + 1
            if counts[cue.name] > seen.get(cue.name, 0):
                seen[cue.name] = counts[cue.name]
                self._go(cue)
        return bool(matches)

    def only_codewords(self, text: str) -> bool:
        return self._match(text)[1]

    async def _fire(self, cue: Cue, t0: float) -> None:
        cue.fired += 1
        results = []
        try:
            if cue.tool is not None:
                begun = await self.rt.tools.begin(cue.tool)
                res = await self.rt.tools.finish(begun) if isinstance(begun, Script) else begun
                cue.problem = "" if res.exit_code == 0 else (res.stderr or "failed")[-120:]
            elif cue.commands:
                for cmd in cue.commands:
                    results.append(await self.rt.executor.execute(cmd, self.rt._latest_frame))
                    if cmd is not cue.commands[-1]:
                        await asyncio.sleep(0.03)
                cue.problem = next((r.error or "failed" for r in results if not r.ok), "")
        except Exception as exc:
            cue.problem = str(exc)[:120] or type(exc).__name__
        print(f"[CUE] {cue.name} ({cue.word}) done in {(time.perf_counter() - t0) * 1000:.0f} ms: {cue.problem or 'ok'}", flush=True)
        self.rt.history.trace("cue_result", name=cue.name, ok=not cue.problem,
                              dispatch_to_result_ms=round((time.perf_counter() - t0) * 1000, 1))
        self.rt.history.log_actions(0, f"# codeword {cue.word}: {cue.body}", results)
        if cue.goal and (cue.problem or not (cue.tool or cue.commands)):
            tried = f" The usual way for it failed just now ({cue.problem})." if cue.problem else ""
            cue.problem = ""
            await self.rt.submit_text(f'[codeword "{cue.word.strip("[]")}"] {cue.goal}{tried}', source="codeword", wait=False)
