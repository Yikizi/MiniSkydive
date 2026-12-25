"""Typed text must not turn into shortcuts, and pasting must give the user's clipboard back."""
import sys
import time

import pytest

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

import Quartz as Q
from AppKit import NSPasteboard

from skydive_agent.actions.executor import ClipboardPaste, MacOSExecutor

MODS = Q.kCGEventFlagMaskCommand | Q.kCGEventFlagMaskControl | Q.kCGEventFlagMaskAlternate | Q.kCGEventFlagMaskShift


@pytest.fixture
def posted(monkeypatch):
    """Events the executor would post, made as if macOS thinks Cmd is held. Nothing reaches the system."""
    out, create = [], Q.CGEventCreateKeyboardEvent

    def stuck(source, code, down):
        ev = create(source, code, down)
        Q.CGEventSetFlags(ev, Q.CGEventGetFlags(ev) | Q.kCGEventFlagMaskCommand)
        return ev

    monkeypatch.setattr(Q, "CGEventCreateKeyboardEvent", stuck)
    monkeypatch.setattr(Q, "CGEventPost", lambda tap, ev: out.append((Q.CGEventGetType(ev), Q.CGEventGetFlags(ev))))
    return out


def test_typed_text_ignores_a_stuck_cmd(posted):
    MacOSExecutor()._type_text_sync("Save")
    assert len(posted) == 8 and all(not flags & MODS for _, flags in posted)


def test_plain_keys_ignore_a_stuck_cmd_and_keep_their_fn_bits(posted):
    MacOSExecutor()._press_keys_sync(["left"])
    assert all(not flags & MODS and flags & Q.kCGEventFlagMaskSecondaryFn for _, flags in posted)


def test_a_shortcut_does_not_leave_its_modifier_held(posted):
    MacOSExecutor()._press_keys_sync(["cmd", "shift", "a"])
    (_, down), (_, up) = posted
    assert down & MODS == Q.kCGEventFlagMaskCommand | Q.kCGEventFlagMaskShift
    assert up & MODS == 0


@pytest.fixture
def board():
    pb = NSPasteboard.pasteboardWithUniqueName()  # never the user's own clipboard
    yield pb
    pb.releaseGlobally()


def read(pb):
    return pb.stringForType_("public.utf8-plain-text")


def make(pb, delay=0.2):
    clip = ClipboardPaste(pb)
    clip.RESTORE_AFTER_S = delay
    return clip


def test_a_slow_app_still_gets_the_text_and_the_old_clipboard_returns_with_every_type(board):
    board.clearContents()
    board.setString_forType_("old", "public.utf8-plain-text")
    board.setData_forType_(b"\x89PNG", "public.png")
    make(board).paste("new text", lambda: None)
    time.sleep(0.12)
    assert read(board) == "new text"
    time.sleep(0.25)
    assert read(board) == "old" and bytes(board.dataForType_("public.png")) == b"\x89PNG"


def test_two_quick_pastes_restore_the_users_clipboard_not_our_first_text(board):
    board.clearContents()
    board.setString_forType_("old", "public.utf8-plain-text")
    clip = make(board)
    clip.paste("one", lambda: None)
    clip.paste("two", lambda: None)
    assert read(board) == "two"
    time.sleep(0.4)
    assert read(board) == "old"


def test_something_the_user_copies_meanwhile_is_kept(board):
    make(board).paste("ours", lambda: None)
    board.clearContents()
    board.setString_forType_("the user's", "public.utf8-plain-text")
    time.sleep(0.4)
    assert read(board) == "the user's"
