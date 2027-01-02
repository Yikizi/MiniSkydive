"""Simulate app utterances without audio hardware or any OS input."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from skydive_agent.agent.steering import is_game_window
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.types import ActionResult
from test_goals_and_scripts import Models, make, until


def test_window_identity():
    assert is_game_window("java | Minecraft 26.4.1 - Singleplayer")
    assert is_game_window("Minecraft | Minecraft 26.4.1")
    assert not is_game_window("Chrome | Minecraft 26.4.1")
    assert not is_game_window("java | Minecraft Launcher")
    assert not is_game_window("java | IDE")


def test_game_voice_partial_final_and_open_goal(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        rt.cfg.context.runs_dir = str(tmp_path)
        app = SkydiveAppSession(None, rt)
        app.emit = AsyncMock()
        app._start_task = AsyncMock()
        app._in_game = Mock(return_value=True)
        sent = []
        async def execute(cmd, frame):
            sent.append(cmd.raw)
            return ActionResult(cmd, simulated=True)
        native = app._wire_executor._local_macos
        native.execute = execute
        native.release_inputs = Mock()
        app.runtime.asr = SimpleNamespace(transcribe=AsyncMock(return_value=SimpleNamespace(
            text="Edasi, hüppa!", elapsed_ms=42)))
        app.runtime.vad = SimpleNamespace(in_speech=True, reset=Mock())
        app._steer_started = 1.0
        await app._steer("right", app._steer_seen, 1, 25, partial=True)
        assert not sent
        for _ in range(2):
            app._spawn_partial_asr_job(bytes(128), app._utterance_gen)
            await app._partial_asr_task
        await app._partial_asr_task
        assert sent == ["release s", "hold w", "press space"]
        app.runtime.vad.in_speech = False
        app._spawn_asr_job(bytes(128), continuous=True)
        await until(lambda: not app._asr_tasks)
        app._start_task.assert_not_called()
        assert len(sent) == 3
        for text in ("ehita maja", "tee siia aken", "ära hüppa"):
            app.runtime.asr.transcribe.return_value.text = text
            app._spawn_asr_job(bytes(128))
            await until(lambda: not app._asr_tasks)
            app._start_task.assert_awaited_with(text, source="voice")
        assert len(sent) == 3
        await app._steer("stopp", {}, 3, 10, partial=True)
        await app._steer("edasi", {}, 2, 20, partial=False)
        assert sent[3:] == ["release"]
        app._in_game.return_value = False
        await app._steer("edasi", {}, 4, 20, partial=False)
        assert sent[3:] == ["release"]
        native.release_inputs.assert_called()
        native.release_inputs.reset_mock()
        await app.runtime.stop_current("user_esc")
        native.release_inputs.assert_called()
        await app.runtime.aclose()
        await rt.aclose()
    asyncio.run(run())


def test_text_steering_while_muted(tmp_path):
    async def run():
        rt, _ = make(tmp_path, Models([], []))
        rt.cfg.context.runs_dir = str(tmp_path)
        app = SkydiveAppSession(None, rt)
        app.live_on = False
        app._in_game = Mock(return_value=True)
        app._start_task = AsyncMock()
        sent = []
        async def execute(cmd, frame):
            sent.append(cmd.raw)
            return ActionResult(cmd, simulated=True)
        app._wire_executor._local_macos.execute = execute
        for word in ("edasi", "jump", "stop"):
            await app.handle_json('{"type":"input.text.append","data":{"text":"' + word + '"}}')
        assert sent == ["release s", "hold w", "press space", "release"]
        app._start_task.assert_not_called()
        await app.handle_json('{"type":"input.text.append","data":{"text":"tee siia aken"}}')
        app._start_task.assert_awaited_once_with("tee siia aken", source="text")
        app._in_game.return_value = False
        await app.handle_json('{"type":"input.text.append","data":{"text":"jump"}}')
        app._start_task.assert_awaited_with("jump", source="text")
        assert not app.live_on
        await app.runtime.aclose()
        await rt.aclose()
    asyncio.run(run())
