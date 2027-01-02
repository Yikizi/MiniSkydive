"""Exact Minecraft commands in cumulative voice transcripts. Focus checks belong to the caller."""
from __future__ import annotations

import re
import unicodedata

from ..actions.parser import parse_action_line
from ..types import ActionCommand

_PHRASES: dict[tuple[str, ...], tuple[str, ...]] = {}


def _add(names: str, *lines: str) -> None:
    for phrase in names.split("|"):
        _PHRASES[tuple(phrase.split())] = lines
        ascii_phrase = unicodedata.normalize("NFD", phrase).encode("ascii", "ignore").decode()
        _PHRASES[tuple(ascii_phrase.split())] = lines


_add("edasi|otse|mine edasi|liigu edasi|forward|forwards|go forward|move forward", "release s", "hold w")
_add("tagasi|mine tagasi|liigu tagasi|tagurda|back|backward|backwards|go back|move back", "release w ctrl", "hold s")
_add("vasakule|liigu vasakule|mine vasakule|left|strafe left|move left|go left", "release d", "hold a")
_add("paremale|liigu paremale|mine paremale|right|strafe right|move right|go right", "release a", "hold d")
_add("jookse|jookse edasi|sprindi|sprint|run|run forward|sprint forward", "release s shift", "hold w ctrl")
_add("kõnni|kõnni edasi|walk|walk forward", "release s ctrl shift", "hold w")
_add("hüppa|jump", "press space")
_add("kükita|kükki|hiili|crouch|sneak", "release ctrl", "hold shift")
_add("püsti|tõuse|tõuse püsti|stand up|uncrouch", "release shift")
_add("parkuur|parkour", "release s shift", "hold w ctrl space")
_add("lõpeta hüppamine|stop jumping", "release space")
_add("lõpeta jooksmine|stop sprinting", "release ctrl")
_add("hoia rünnakut|hold attack|hold left mouse", "hold mouse_left")
_add("hoia kasutust|hold use|hold right mouse", "hold mouse_right")
_add("lõpeta kaevamine|lõpeta rünnak|release attack|stop mining|stop attacking", "release mouse_left")
_add("lõpeta ehitamine|lõpeta kasutus|release use|stop building", "release mouse_right")
_add("seisa|peatu|stopp|stop|seis|jää seisma|lase lahti|release all|halt", "release")
for et, en, delta in (
    ("vasakule", "left", "-120 0"), ("paremale", "right", "120 0"),
    ("üles", "up", "0 -80"), ("alla", "down", "0 80"),
):
    _add(f"vaata {et}|pööra {et}|keera {et}|look {en}|turn {en}", f"look {delta}")

_MAX_WORDS = max(map(len, _PHRASES))
_LINKS = {"ja", "siis", "and", "then"}


def match(text: str, seen: dict[str, int]) -> tuple[list[ActionCommand], bool]:
    """Pass a fresh seen dict per utterance. Only new occurrences of complete commands fire."""
    text = unicodedata.normalize("NFKC", text).casefold()
    words = tuple(re.sub(r"[.,;!]+", " ", text).split())
    counts: dict[str, int] = {}
    actions: list[ActionCommand] = []
    i = 0
    while i < len(words):
        if i and words[i] in _LINKS:
            i += 2 if words[i:i + 2] in (("ja", "siis"), ("and", "then")) else 1
        for end in range(min(i + _MAX_WORDS, len(words)), i, -1):
            lines = _PHRASES.get(words[i:end])
            if lines:
                i = end
                break
        else:
            return [], False

        key = "|".join(lines)
        counts[key] = counts.get(key, 0) + 1
        if counts[key] > seen.get(key, 0):
            for line in lines:
                command = parse_action_line(line)
                if command is None:
                    return [], False
                actions.append(command)

    for key, count in counts.items():
        seen[key] = max(count, seen.get(key, 0))
    return actions, bool(counts)


def is_game_window(front: str) -> bool:
    """The launcher and browser tabs about Minecraft are not the game."""
    owner, _, title = front.casefold().partition(" | ")
    return (owner in ("java", "javaw", "minecraft", "minecraft java edition")
            and title.startswith("minecraft") and "launcher" not in title)
