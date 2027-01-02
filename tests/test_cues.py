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


def test_a_codeword_can_hand_over_a_goal(tmp_path):
    async def go():
        rt, did = make(tmp_path, Models([], []))
        asked = []

        async def submit(text, *, source, wait):
            asked.append((text, source))

        rt.submit_text = submit
        assert "at once" not in await give(rt, 'set_codeword next heard="bazinga": goal: move the game on to its next level')
        rt.cues.hear("Bazinga!", {})
        await until(lambda: asked)
        assert asked == [('[codeword "bazinga"] move the game on to its next level', "codeword")]
        await give(rt, 'set_codeword next heard="bazinga": run_bash exit 3 else goal: move on')
        rt.cues.hear("bazinga", {})
        await until(lambda: len(asked) == 2)
        assert "move on" in asked[1][0] and "failed just now" in asked[1][0]
        await give(rt, 'set_codeword next heard="bazinga": run_bash echo fine else goal: move on')
        rt.cues.hear("bazinga", {})
        await asyncio.sleep(1)
        assert len(asked) == 2  # the quick way worked

        assert "only sounds" in await give(rt, 'set_codeword c heard="[whistle]": hotkey cmd+3')
        assert not rt.cues.sounds
        await give(rt, 'set_codeword c heard="[clap clap]": hotkey cmd+3')
        assert rt.cues.sounds and not rt.cues.hear("clap", {})
        rt.cues.sound("clap")
        rt.cues.sound("double clap")
        await until(lambda: did)
        assert did == ["hotkey cmd+3"]
        await rt.aclose()

    asyncio.run(go())


def test_claps():
    import numpy as np

    from skydive_agent.audio.clap import ClapDetector

    rng = np.random.default_rng(1)

    def hear(*sounds, seconds=2.0):
        x = rng.normal(0, 0.002, int(16000 * seconds))
        for at, s in sounds:
            x[int(at * 16000) :][: len(s)] += s
        pcm, d, out = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), ClapDetector(), []
        for i in range(0, len(pcm), 682):
            out += d.feed(pcm[i : i + 682])
        return out

    t = np.arange(4800) / 16000
    clap = rng.normal(0, 0.3, 4800) * np.exp(-t / 0.012)
    echo = clap + rng.normal(0, 0.03, 4800) * np.exp(-t / 0.08)  # a room
    assert hear((0.5, clap)) == ["clap"] and hear((0.5, echo)) == ["clap"]
    assert hear((0.5, echo), (0.85, echo)) == ["clap", "double clap"]
    assert hear((0.5, echo), (1.5, echo)) == ["clap", "clap"]
    thump = 0.4 * np.sin(2 * np.pi * 90 * t) * np.exp(-t / 0.03)
    noise = rng.normal(0, 0.2, 4800)  # starts sharply, but stays
    voice = 0.2 * np.sign(np.sin(2 * np.pi * 140 * t)) * np.minimum(1, t / 0.03)
    assert hear((0.5, thump)) == [] and hear((0.5, noise)) == [] and hear((0.5, voice), (0.8, voice)) == []


def test_command_order_across_live_transcript_updates(tmp_path):
    async def go():
        rt, did = make(tmp_path, Models([], []))
        for word, key in [("edasi", "w"), ("vasakule", "a"), ("hüppa", "space"), ("stopp", "s")]:
            rt.cues.set(key, word, f"press {key}", save=False)
        seen = {}
        phrase = "edasi hüppa vasakule stopp"
        for text in ("edasi hüppa", phrase, phrase):
            assert rt.cues.hear(text, seen)
        await asyncio.gather(*rt.cues._tasks)
        assert did == ["press w", "press space", "press a", "press s"]
        assert rt.cues.only_codewords(phrase)
        for text in ("ära hüppa", "don't stopp", "miks edasi", "palun ära hüppa"):
            assert not rt.cues.hear(text, {})
            assert not rt.cues.only_codewords(text)
        assert not rt.cues.only_codewords("edasi mis toimub")
        await rt.aclose()

    asyncio.run(go())
