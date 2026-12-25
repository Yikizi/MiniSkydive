"""Subscription providers: what a thread is sent, live switching, dropped turns, and Parakeet's helper protocol."""
import asyncio
import json
import sys

import pytest

from skydive_agent.audio.asr import ParakeetANEASR
from skydive_agent.config import ASRConfig, LLMConfig, VADConfig
from skydive_agent.audio.vad import SileroVAD
from skydive_agent.llm import agent_cli
from skydive_agent.llm.agent_cli import AgentAwareLLM, ClaudeLane, Seen
from skydive_agent.api.skydive_session import _is_voice_filler


def user(text, *images):
    return {"role": "user", "content": [{"type": "text", "text": text}, *({"type": "image_url", "image_url": {"url": u}} for u in images)]}


def bot(text):
    return {"role": "assistant", "content": text}


def told(seen, messages, fresh=False):
    parts, keys = seen.delta(messages, fresh=fresh)
    seen.keys |= keys
    return parts


def test_a_thread_is_sent_only_what_it_has_not_seen():
    seen, msgs = Seen(), [{"role": "system", "content": "S"}, user("one", "img1")]
    assert told(seen, msgs, fresh=True) == [("one", ["img1"])]
    seen.answered(msgs, "click 1 2")
    msgs += [bot("click 1 2"), user("two", "img2")]
    assert told(seen, msgs) == [("two", ["img2"])]
    # The other lane answered this one, so its reply is news here.
    msgs += [bot('{"task_completed": true}'), user("three")]
    assert told(seen, msgs) == [('[Already answered and carried out]\n{"task_completed": true}', []), ("three", [])]


def test_identical_replies_to_different_messages_are_not_confused():
    seen, msgs = Seen(), [user("a"), bot("noop"), user("b")]
    told(seen, msgs)
    msgs += [bot("noop"), user("c")]
    assert [t for t, _ in told(seen, msgs)] == ["[Already answered and carried out]\nnoop", "c"]


def test_pruned_pictures_do_not_make_a_message_new():
    seen = Seen()
    told(seen, [user("look", "img")])
    assert told(seen, [{"role": "user", "content": "look\n[archived img seq=4 in history.txt]"}, user("next")]) == [("next", [])]


def test_a_new_thread_gets_recent_text_and_only_the_newest_pictures():
    msgs = [m for i in range(40) for m in (user(f"{i} " + "x" * 2000, f"img{i}"), bot(f"r{i}"))] + [user("now", "imgA", "imgB", "imgC")]
    parts = told(Seen(), msgs, fresh=True)
    assert parts[-1] == ("now", ["imgA", "imgB", "imgC"])
    assert sum(len(t) for t, _ in parts) <= agent_cli.CARRY_CHARS + 100
    assert sum(len(i) for _, i in parts) == 3


FAKE_CLAUDE = r"""
import json, sys, threading, time
stop = threading.Event()
def out(d): print(json.dumps(d), flush=True)
def answer(n):
    out({"type": "stream_event", "event": {"type": "message_start", "message": {"usage": {"input_tokens": 10}}}})
    for w in (["slow "] * 200 if "slow" in n else ["click ", "1 2"]):
        if stop.is_set(): break
        out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": w}}})
        if "slow" in n: time.sleep(.02)
    out({"type": "result", "subtype": "success", "usage": {"output_tokens": 3}})
for line in sys.stdin:
    d = json.loads(line)
    if d["type"] == "control_request": stop.set(); continue
    stop.clear()
    threading.Thread(target=answer, args=(d["message"]["content"][-1]["text"],)).start()
"""


@pytest.fixture
def fake_claude(monkeypatch, tmp_path):
    script = tmp_path / "claude.py"
    script.write_text(FAKE_CLAUDE)
    monkeypatch.setattr(agent_cli, "find_binary", lambda provider: sys.executable)
    monkeypatch.setattr(ClaudeLane, "argv", lambda self, exe: [exe, str(script)])


def test_a_dropped_turn_never_leaks_into_the_next_one(fake_claude):
    async def run():
        llm = AgentAwareLLM(LLMConfig(dialect="claude_code"))
        sys_msg = {"role": "system", "content": "S"}
        got = []
        stream = llm.stream_fast_action([sys_msg, user("slow please")])
        async for text in stream:
            got.append(text)
            if len(got) == 3:
                break
        await stream.aclose()
        lane = llm._lanes["fast"]
        reply = "".join([t async for t in llm.stream_fast_action([sys_msg, user("slow please"), bot("# interrupted"), user("go")])])
        threads = lane.threads
        await llm.aclose()
        return reply, threads, lane.child

    reply, threads, child = asyncio.run(run())
    assert reply == "click 1 2"
    assert threads == 1  # stopped in place, not restarted
    assert child is None


def test_switching_provider_or_model_takes_effect_on_the_next_turn(fake_claude):
    async def run():
        cfg = LLMConfig(dialect="claude_code")
        llm = AgentAwareLLM(cfg)
        msgs = [{"role": "system", "content": "S"}, user("go")]
        _ = [t async for t in llm.stream_fast_action(msgs)]
        first = llm._lanes["fast"]
        cfg.agent_fast_model = "claude-haiku-5-5"
        _ = [t async for t in llm.stream_fast_action(msgs)]
        second = llm._lanes["fast"]
        await llm.aclose()
        return first, second

    first, second = asyncio.run(run())
    assert first is not second and second.model == "claude-haiku-5-5" and first.child is None


def test_child_processes_get_no_api_keys(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "SKYDIVE_API_TOKEN"):
        monkeypatch.setenv(k, "secret")
    assert "secret" not in agent_cli.child_env().values()


def test_parakeet_pairs_answers_with_requests_even_when_a_partial_is_cancelled(monkeypatch, tmp_path):
    helper = tmp_path / "helper"
    helper.write_text(f"""#!{sys.executable}
import json, struct, sys, time
print(json.dumps({{"ready": True}}), flush=True)
while head := sys.stdin.buffer.read(4):
    n = struct.unpack("<I", head)[0]; sys.stdin.buffer.read(n); time.sleep(.1)
    print(json.dumps({{"text": str(n)}}), flush=True)
""")
    helper.chmod(0o755)
    monkeypatch.setenv("SKYDIVE_PARAKEET_HELPER", str(helper))

    async def run():
        asr = ParakeetANEASR(ASRConfig(mode="parakeet"))
        partial = asyncio.create_task(asr.transcribe(b"\0" * 4000, 16000))
        await asyncio.sleep(0.4)
        partial.cancel()
        partial2 = asyncio.create_task(asr.transcribe(b"\0" * 5000, 16000))
        await asyncio.sleep(0.02)
        partial2.cancel()
        final = await asr.transcribe(b"\0" * 8000, 16000)
        await asr.aclose()
        return final.text

    assert asyncio.run(run()) == "8000"


def test_audio_before_speech_is_kept():
    win = 1024
    probs = iter([0.0] * 20 + [0.9] * 10)
    vad = SileroVAD(VADConfig(pre_roll_ms=256, start_ms=90), prob_fn=lambda _: next(probs))
    events = vad.feed(b"\1\0" * (win // 2) * 30)
    start = next(e for e in events if e.kind == "speech_start")
    assert start.duration_ms == pytest.approx(256 + 96)


def test_yes_counts_only_as_an_answer():
    assert _is_voice_filler("Yes.")
    assert not _is_voice_filler("Yes.", answering=True)
    assert _is_voice_filler("Hmm.", answering=True)


@pytest.mark.skipif(sys.platform == "win32", reason="uses links")
def test_codex_gets_a_bare_profile_that_shares_only_the_sign_in(tmp_path, monkeypatch):
    from skydive_agent.llm import agent_cli

    monkeypatch.setattr(agent_cli.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert agent_cli.codex_home() is None  # not signed in with a file: leave Codex alone
    real = tmp_path / ".codex"
    real.mkdir()
    (real / "auth.json").write_text("one")
    (real / "AGENTS.md").write_text("use the other computer")
    home = agent_cli.codex_home()
    assert agent_cli.child_env()["CODEX_HOME"] == str(home)
    assert not (home / "AGENTS.md").exists() and "include_instructions = false" in (home / "config.toml").read_text()
    (home / "auth.json").write_text("renewed")
    assert (real / "auth.json").read_text() == "renewed"
    (home / "auth.json").unlink()
    (home / "auth.json").write_text("stray copy")
    agent_cli.codex_home()
    assert (home / "auth.json").is_symlink() and (real / "auth.json").read_text() == "renewed"
