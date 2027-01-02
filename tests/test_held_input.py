"""Inspect real Quartz events without sending them to any application."""
import asyncio
import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

import Quartz as Q
from skydive_agent.actions import executor, held_input
from skydive_agent.types import ActionCommand


@pytest.fixture
def rig(monkeypatch):
    posted = []
    focus = [(42, 1)]
    monkeypatch.setattr(held_input, "_front", lambda: focus[0])
    monkeypatch.setattr(executor, "check_macos_permissions", lambda: dict(quartz_available=True, accessibility=True))
    monkeypatch.setattr(Q, "CGEventPost", lambda tap, ev: posted.append(ev))
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda *_: pytest.fail("unexpected targeted post"))
    runner = executor.MacOSExecutor()

    async def send(verb, *keys, **args):
        return await runner.execute(ActionCommand(verb, args or {"keys": list(keys)}, verb), None)
    return send, posted, focus


def test_hold_and_selective_release(rig):
    send, posted, _ = rig

    async def scenario():
        assert not (await send("hold", "w", "badkey")).ok
        assert not posted
        assert (await send("hold", "w", "control", "w")).ok
        assert (await send("hold", "ctrl")).ok
        assert (await send("release", "s")).ok
        assert len(posted) == 2
        assert (await send("release", "w")).ok
        assert (await send("release")).ok
        assert (await send("release")).ok
    asyncio.run(scenario())
    assert [Q.CGEventGetIntegerValueField(e, Q.kCGKeyboardEventKeycode) for e in posted] == [59, 13, 13, 59]
    assert [bool(Q.CGEventGetFlags(e) & Q.kCGEventFlagMaskControl) for e in posted] == [True, True, True, False]


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_relative_mouse_and_focus_watch(rig, side):
    send, posted, focus = rig

    async def scenario():
        assert (await send("look", dx=7, dy=-4)).ok
        assert (await send("hold", "mouse_" + side.lower())).ok
        assert (await send("look", dx=-17, dy=9)).ok
        focus[0] = 2
        async with asyncio.timeout(1):
            while len(posted) < 4:
                await asyncio.sleep(.01)
    asyncio.run(scenario())
    assert [Q.CGEventGetType(e) for e in posted] == [Q.kCGEventMouseMoved] + [
        getattr(Q, f"kCGEvent{side}Mouse{op}") for op in ("Down", "Dragged", "Up")]
    assert Q.CGEventGetIntegerValueField(posted[2], Q.kCGMouseEventDeltaX) == -17
    assert Q.CGEventGetIntegerValueField(posted[2], Q.kCGMouseEventDeltaY) == 9
    assert all(Q.CGEventGetIntegerValueField(e, Q.kCGEventSourceUserData) == executor.SYNTHETIC_EVENT_TAG for e in posted)


def test_focus_change_blocks_pending_look(rig):
    send, posted, focus = rig

    async def scenario():
        assert (await send("hold", "w")).ok
        focus[0] = 3
        assert not (await send("look", dx=5, dy=1)).ok
    asyncio.run(scenario())
    assert [Q.CGEventGetType(e) for e in posted] == [Q.kCGEventKeyDown, Q.kCGEventKeyUp]


def test_loop_shutdown_releases_owned_keys(rig):
    send, posted, _ = rig
    assert asyncio.run(send("hold", "w")).ok
    assert [Q.CGEventGetType(e) for e in posted] == [Q.kCGEventKeyDown, Q.kCGEventKeyUp]


@pytest.mark.parametrize("verb", ["hold", "press", "hotkey"])
def test_ctrl_space_bypasses_global_shortcuts(rig, monkeypatch, verb):
    send, posted, focus = rig
    targeted = []
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda pid, event: targeted.append((pid, event)))
    monkeypatch.setattr(executor, "get_macos_logical_bounds", lambda *a, **k: (0, 0, 800, 600))

    async def scenario():
        if verb == "hotkey":
            assert (await send("hotkey", "ctrl", "space")).ok
        else:
            assert (await send("hold", "ctrl")).ok
            assert (await send(verb, "space")).ok
            assert (await send("release", "ctrl")).ok
            focus[0] = (53, 2)
            assert (await send("release")).ok
    asyncio.run(scenario())
    assert [pid for pid, _ in targeted] == [42, 42]
    assert [Q.CGEventGetType(e) for _, e in targeted] == [Q.kCGEventKeyDown, Q.kCGEventKeyUp]
    assert Q.CGEventGetFlags(targeted[0][1]) & Q.kCGEventFlagMaskControl
    assert all(Q.CGEventGetIntegerValueField(e, Q.kCGKeyboardEventKeycode) == 49 for _, e in targeted)
    assert all(Q.CGEventGetIntegerValueField(e, Q.kCGKeyboardEventKeycode) != 49 for e in posted)


def test_game_input_never_reaches_floating_bar(monkeypatch):
    targeted = []
    monkeypatch.setattr(held_input, "_front", lambda: (42, 1))
    monkeypatch.setattr(executor, "check_macos_permissions", lambda: dict(quartz_available=True, accessibility=True))
    monkeypatch.setattr(Q, "CGEventPost", lambda *_: pytest.fail("global event"))
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda pid, ev: targeted.append((pid, Q.CGEventGetType(ev))))
    runner = executor.MacOSExecutor()
    runner.input_pid = lambda: 42

    async def run():
        for verb, args in [
            ("hold", dict(keys=["w"])), ("press", dict(keys=["space"])), ("type", dict(text="hi")),
            ("look", dict(dx=5, dy=1)), ("click", dict(x=200,y=50)),
        ]:
            result = await runner.execute(ActionCommand(verb, args, verb), None)
            assert result.ok, result.error
        runner.input_pid = lambda: None
        runner.release_inputs()

    asyncio.run(run())
    assert len(targeted) == 12
    assert {pid for pid, _ in targeted} == {42}
    assert targeted[-1][1] == Q.kCGEventKeyUp


def test_captured_camera_moves_by_delta_without_warping(monkeypatch):
    monkeypatch.setattr(held_input, "_front", lambda: (42, 1))
    monkeypatch.setattr(Q, "CGEventPost", lambda *_: pytest.fail("unexpected desktop event"))
    location = Q.CGEventGetLocation
    monkeypatch.setattr(Q, "CGEventGetLocation", lambda e: Q.CGPointMake(855, 575))
    sent = []
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda pid, event: sent.append((pid, event)))
    held_input.HeldInput().execute("look", {"dx": 37, "dy": -160}, pid=42)
    pid, event = sent[0]
    assert pid == 42
    assert tuple(location(event)) == (855, 575)
    assert Q.CGEventGetIntegerValueField(event, Q.kCGMouseEventDeltaX) == 37
    assert Q.CGEventGetIntegerValueField(event, Q.kCGMouseEventDeltaY) == -160
