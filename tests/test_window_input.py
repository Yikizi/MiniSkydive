"""Terra window commands, with all native event posting intercepted."""
import asyncio
import json
import sys

import pytest

from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.actions.window_input import execute_window, window_targets


def test_window_commands_stream_with_foreground_commands():
    parser = LineActionParser()
    assert parser.feed("window 51 cli") == []
    commands = parser.feed("ck 1024 2\nclick 5 6\nwindow 51 key cmd+s\nwindow list\n")
    assert [c.verb for c in commands] == ["window", "click", "window", "window"]
    assert commands[0].args == {"op": "click", "id": 51, "x": 1024, "y": 2}
    assert commands[2].args == {"op": "key", "id": 51, "combo": "cmd+s"}
    assert commands[3].args == {"op": "list"}


@pytest.mark.parametrize("body", ["", "list key x", "Test key s", "0 key s", "2 click -1 5",
                                  "2 click 0.1 0.5", "2 key cmd s", "2 click 3 4 right"])
def test_invalid_window_commands(body):
    assert parse_action_line("window " + body) is None


def test_window_dry_run(monkeypatch):
    monkeypatch.setattr("skydive_agent.actions.window_input._dispatch", lambda _: pytest.fail("posted"))
    result = asyncio.run(execute_window(parse_action_line("window 12 key space"), dry_run=True))
    assert result.simulated and result.ok


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz")
def test_window_dispatch(monkeypatch):
    from skydive_agent.script_lib import window_hands as wh

    wins = [dict(id=51, pid=42, app="52", title="Test", bounds=dict(X=10, Y=20, Width=300, Height=200))]
    monkeypatch.setattr(wh, "windows", lambda: wins)
    assert json.loads(window_targets()) == [[51, "52", "Test", 10, 20, 300, 200]]
    posted = []
    monkeypatch.setattr(wh.Q, "CGEventPost", lambda *_: pytest.fail("desktop fallback"))
    monkeypatch.setattr(wh.Q, "CGEventPostToPid", lambda pid, event: posted.append(pid))
    monkeypatch.setattr(wh, "_local", lambda *args: None)

    def run(line):
        return asyncio.run(execute_window(parse_action_line(line)))

    assert run("window 51 click 10 20").ok
    assert run("window 51 key cmd+s").ok
    assert not run("window 52 key s").ok  # owner name cannot substitute for an ID
    assert not run('{"verb":"window","id":"52","op":"key","combo":"s"}').ok
    assert not run("window 51 click 300 20").ok
    wins.append(dict(wins[0], id=53))
    assert "single visible" in run("window 51 key cmd+s").error
    wins.clear()
    assert not run("window 51 click 10 20").ok
    assert posted == [42] * 4


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS executor")
def test_app_routes_window_actions_locally(monkeypatch):
    from types import SimpleNamespace
    from skydive_agent.api.skydive_session import _SkydiveWireExecutor
    from skydive_agent.config import AppConfig
    from skydive_agent.actions import window_input

    seen = []
    monkeypatch.setattr(window_input, "window_targets", lambda: "[[42]]")
    monkeypatch.setattr(window_input, "_dispatch", seen.append)
    rt = SimpleNamespace(cfg=AppConfig())
    session = SimpleNamespace(runtime=rt, base_runtime=rt, mode="live", _resolved_target=lambda: "macos")
    ex = _SkydiveWireExecutor(session)
    assert asyncio.run(ex.execute(parse_action_line("window list"), None)).output == "[[42]]"
    cmd = parse_action_line("window 42 key cmd+s")
    assert asyncio.run(ex.execute(cmd, None)).ok
    session.mode = "dry-run"
    assert asyncio.run(ex.execute(cmd, None)).simulated
    session._resolved_target = lambda: "android"
    assert not asyncio.run(ex.execute(cmd, None)).ok
    assert seen == [cmd.args]
