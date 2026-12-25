"""Codewords act by themselves, once for every time they are said, and only when they are meant."""
import asyncio

from skydive_agent.actions.scripts import parse_tool_call
from skydive_agent.audio.vad import EnergyVAD
from skydive_agent.config import VADConfig
from skydive_agent.types import ReflectionDecision
from test_goals_and_scripts import Models, make, plan, until


async def give(rt, text):
    await rt._quick(ReflectionDecision.model_validate_json(plan(text)), None)
    return rt.tools.notices[-1]


def test_line():
    c = parse_tool_call('set_codeword shot heard="Banana!": hotkey cmd+shift+4 && wait 100')
    assert (c.kind, c.name, c.look, c.body) == ("set_codeword", "shot", "Banana!", "hotkey cmd+shift+4 && wait 100")
    assert parse_tool_call("drop_codeword shot").kind == "drop_codeword"


def test_it_fires_once_per_word_and_not_when_talked_about(tmp_path):
    async def go():
        rt, did = make(tmp_path, Models([], []))
        assert "Codeword set" in await give(rt, 'set_codeword shot heard="Banana": hotkey cmd+1')
        await give(rt, 'set_codeword good heard="tere hommikust": hotkey cmd+2')

        async def utterance(*partials):
            did.clear()
            seen = {}
            for p in partials:
                rt.cues.hear(p, seen)
            await asyncio.sleep(0.05)
            return list(did)

        assert await utterance("Ban", "Banana.", "Banana.", "Banana!") == ["hotkey cmd+1"]
        assert await utterance("Okay, banana", "Okay, banana banana", "okay banana, banana") == ["hotkey cmd+1"] * 2
        assert await utterance("Banana", "Bandana", "Banana") == ["hotkey cmd+1"]  # the recognition wavers
        assert await utterance("Bandana in Havana", "bananas are nice") == []
        assert await utterance("Every time I say banana take a picture") == []
        assert await utterance("Tere hommikust!") == ["hotkey cmd+2"]
        assert rt.cues.only_codewords("Okay, banana.") and not rt.cues.only_codewords("Banana, and then open my mail")
        assert "'banana'" in rt.cues.note()
        await rt.aclose()

    asyncio.run(go())


def test_rules_restart_and_listening(tmp_path):
    async def go():
        rt, did = make(tmp_path, Models([], []))
        usual = rt.cfg.vad.partial_interval_ms
        assert "NOT set" in await give(rt, 'set_codeword a heard="ok": hotkey cmd+1')
        assert "NOT set" in await give(rt, 'set_codeword a heard="banana": dance wildly')
        await give(rt, 'set_codeword a heard="banana": run_bash echo hi > said.txt')
        assert "already belongs" in await give(rt, 'set_codeword b heard="BANANA": hotkey cmd+1')
        assert rt.vad.cfg.partial_interval_ms == 120 and rt.vad.cfg.partial_in_pause
        await rt.stop_current(reason="user_esc")
        await rt.aclose()

        rt, did = make(tmp_path, Models([], []))
        assert rt.cues.hear("banana", {})
        await until(lambda: (tmp_path / "t" / "said.txt").exists() or any(tmp_path.rglob("said.txt")))
        await give(rt, "drop_codeword a")
        assert not rt.cues.hear("banana", {}) and not rt.cues.path.exists()
        assert rt.vad.cfg.partial_interval_ms == usual and not rt.vad.cfg.partial_in_pause
        await rt.aclose()

    asyncio.run(go())


def test_recognition_goes_on_in_the_pause():
    import numpy as np

    loud = (np.sin(np.arange(16000 * 0.5) * 0.3) * 12000).astype(np.int16).tobytes()
    for pause, least in ((False, 0), (True, 3)):
        vad = EnergyVAD(VADConfig(backend="energy", partial_min_ms=240, partial_interval_ms=120, partial_in_pause=pause, hangover_ms=500))
        for i in range(0, len(loud), 960):
            vad.feed(loud[i : i + 960])
        after = [e.kind for _ in range(15) for e in vad.feed(bytes(960))]
        assert after.count("speech_partial") >= least and (pause or not after.count("speech_partial"))
