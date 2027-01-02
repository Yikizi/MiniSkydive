"""The script library: colors as in CSS, coordinates as in the screenshots, and no key left held."""
from __future__ import annotations

import threading
import sys
import time
from pathlib import Path

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("macOS only", allow_module_level=True)

import Quartz as Q

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "skydive_agent" / "script_lib"))
import hands  # noqa: E402


@pytest.fixture
def posted(monkeypatch):
    events = []
    monkeypatch.setattr(hands.Q, "CGEventPost", lambda tap, e: events.append(e))
    monkeypatch.setattr(hands, "front", lambda: (hands._app, ""))
    return events


@pytest.fixture
def display(monkeypatch):
    """A Retina Display P3 screen: blue, with a #dbdaf0 swatch and three yellow dots given in screenshot pixels."""
    pw, ph = hands.W * 2, hands.H * 2
    p3, srgb = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceDisplayP3), Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    ctx = Q.CGBitmapContextCreate(None, pw, ph, 8, 0, p3, Q.kCGImageAlphaNoneSkipLast)

    def fill(color, shape, x, y, w, h):
        Q.CGContextSetFillColorWithColor(ctx, Q.CGColorCreate(srgb, [c / 255 for c in hands.rgb(color)] + [1]))
        shape(ctx, Q.CGRectMake(x * 2, ph - (y + h) * 2, w * 2, h * 2))

    fill("#4687c9", Q.CGContextFillRect, 0, 0, hands.W, hands.H)
    fill("#dbdaf0", Q.CGContextFillRect, 500, 600, 260, 100)
    for x, y in ((100, 200), (400, 250), (900, 300)):
        fill("#ffcc00", Q.CGContextFillEllipseInRect, x - 20, y - 20, 40, 40)
    image = Q.CGBitmapContextCreateImage(ctx)

    def grab(rect):
        sx, sy = hands._sx / 2, hands._sy / 2
        return Q.CGImageCreateWithImageInRect(
            image, Q.CGRectMake(rect.origin.x / sx, rect.origin.y / sy, rect.size.width / sx, rect.size.height / sy)
        )

    monkeypatch.setattr(hands, "_grab", None)
    monkeypatch.setattr(hands, "_grab_direct", grab)
    return grab


def test_colors_are_css_colors(display):
    """The Password Game wanted #dbdaf0-like exact hex; the old script mixed up color spaces."""
    assert hands.near(hands.pixel(630, 650), "#dbdaf0", tol=1)
    assert hands.near(hands.pixel(10, 10), "#4687c9", tol=1)


def test_find_gives_places_to_click(display):
    dots = sorted((d["x"], d["y"]) for d in hands.find("#ffcc00", tol=20))
    assert len(dots) == 3
    assert all(abs(a - x) <= 2 and abs(b - y) <= 2 for (a, b), (x, y) in zip(dots, ((100, 200), (400, 250), (900, 300))))
    inside = hands.find("#ffcc00", box=(300, 150, 300, 200), tol=20)
    assert [(abs(d["x"] - 400) <= 2, abs(d["y"] - 250) <= 2) for d in inside] == [(True, True)]


def test_a_hanging_capture_falls_back_to_the_screenshot_tool(display, monkeypatch):
    direct = hands.screen(380, 230, 41, 43)

    def tool(argv, **_):  # what `screencapture -R x,y,w,h file` does: whole points in, a Retina picture out
        x, y, w, h = (int(v) for v in argv[2][2:].split(","))
        url = Q.CFURLCreateWithFileSystemPath(None, argv[3], Q.kCFURLPOSIXPathStyle, False)
        dest = Q.CGImageDestinationCreateWithURL(url, "public.png", 1, None)
        Q.CGImageDestinationAddImage(dest, display(Q.CGRectMake(x, y, w, h)), None)
        assert Q.CGImageDestinationFinalize(dest)

    monkeypatch.setattr(hands, "_grab", None)
    monkeypatch.setattr(hands, "_grab_direct", lambda rect: time.sleep(3))
    monkeypatch.setattr(hands.subprocess, "run", tool)
    t0 = time.perf_counter()
    first, second = hands.screen(380, 230, 41, 43), hands.screen(380, 230, 41, 43)
    assert time.perf_counter() - t0 < 1.5  # it waits for the hanging call once, not every time
    assert hands._grab is hands._grab_tool
    assert np.abs(first.astype(int) - direct).mean() < 6 and (first == second).all()
    assert hands.find("#ffcc00", (300, 150, 200, 200))[0]["x"] in range(398, 403)


def test_wait_color(display):
    assert hands.wait_color(630, 650, "#dbdaf0", tol=3, timeout=0.5)
    assert not hands.wait_color(630, 650, "#00ff00", timeout=0.05)


def test_click_lands_on_the_screenshot_point(posted):
    hands.click(640, 400)
    p = Q.CGEventGetLocation(posted[0])
    assert len(posted) == 2 and abs(p.x / hands._sx - 640) < 1 and abs(p.y / hands._sy - 400) < 1


def test_everything_is_marked_as_the_agents(posted):
    from skydive_agent.actions.esc_monitor import APP_EVENT_TAG

    hands.key("esc")
    hands.click(100, 100)
    hands.write("a")
    hands.scroll(10)
    assert len(posted) == 7
    assert {Q.CGEventGetIntegerValueField(e, Q.kCGEventSourceUserData) for e in posted} == {APP_EVENT_TAG}


def test_keys_leave_no_modifier_held(posted):
    hands.key("cmd+a")
    hands.write("õ 🐛")
    flags = [bool(Q.CGEventGetFlags(e) & Q.kCGEventFlagMaskCommand) for e in posted]
    assert flags[:2] == [True, False] and not any(flags[2:])


def test_focus_change_waits_without_misdirecting_click(posted, monkeypatch):
    monkeypatch.setattr(hands, "_app", "Helium")
    front = ["Mail"]
    monkeypatch.setattr(hands, "front", lambda: (front[0], ""))

    def resume(_):
        if front[0] == "Helium":
            return
        assert not posted
        front[0] = "Helium"

    monkeypatch.setattr(hands, "_sleep", resume)
    hands.click(1, 1)
    assert [Q.CGEventGetType(e) for e in posted] == [Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp]


def test_two_window_targets_never_use_global_input(posted, monkeypatch):
    import window_hands as wh
    wins = [dict(id=i, pid=42, app="Test", title=str(i), bounds=dict(X=i, Y=10, Width=300, Height=200))
            for i in [51, 52]]
    monkeypatch.setattr(wh, "windows", lambda: wins)
    got = []
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda pid,e: got.append((pid,Q.CGEventGetIntegerValueField(e,51))))
    monkeypatch.setattr(wh, "_local", lambda *args: None)
    a, b = wh.window(51), wh.window("Test","52")
    a.click(10,20)
    b.click(20,30)
    assert got == [(42,51)]*2 + [(42,52)]*2
    with pytest.raises(LookupError):
        a.key("space")
    wins.pop()
    with pytest.raises(LookupError):
        b.click(20,30)
    assert not posted


def test_visible_window_uses_feed_but_covered_target_never_reads_occluder(monkeypatch):
    import window_hands as wh
    from types import SimpleNamespace
    w = wh.Window(dict(id=9,pid=6))
    box = dict(X=20,Y=30,Width=40,Height=50)
    monkeypatch.setattr(w, "_bounds", lambda: box)
    feed = SimpleNamespace(newest=lambda: 1, read=lambda *args: (1, np.full((30,30,3), 117, np.uint8)))
    monkeypatch.setattr(hands, "_feed", lambda: feed)
    above = []
    monkeypatch.setattr(Q, "CGWindowListCopyWindowInfo", lambda *args: above)
    monkeypatch.setattr(Q, "CGWindowListCreateImage", lambda *args: None)
    img = w.screen()
    assert img.shape == (50,40,3) and np.all(img==117)
    above.append({"kCGWindowBounds":box})
    with pytest.raises(RuntimeError):
        w.screen()


def test_clip_waits_for_the_copy(monkeypatch):
    class Board:
        count, text = 7, "old"

        def changeCount(self):
            return self.count

        def stringForType_(self, kind):
            return self.text

    board = Board()
    monkeypatch.setattr(hands, "_pasteboard", lambda: board)
    monkeypatch.setattr(hands, "_check", lambda: None)
    monkeypatch.setattr(hands, "_key", lambda *a: None)

    def arrive():
        time.sleep(0.05)
        board.text = "new"
        board.count += 1

    hands.key("cmd+c")
    threading.Thread(target=arrive).start()
    t0 = time.monotonic()
    assert hands.clip()[0] == "new" and time.monotonic() - t0 < 0.3
    t0 = time.monotonic()
    assert hands.clip()[0] == "new" and time.monotonic() - t0 < 0.02  # no copy under way: at once


def test_two_keys_at_once_and_none_left_down(posted):
    code = lambda e: (Q.CGEventGetIntegerValueField(e, Q.kCGKeyboardEventKeycode), Q.CGEventGetType(e) == Q.kCGEventKeyDown)
    hands.press("Q", "p")
    hands.press("q")  # is down already
    hands.release("q")
    hands.release("o")
    assert [code(e) for e in posted] == [(12, True), (35, True), (12, False)]
    hands.let_go()
    assert code(posted[-1]) == (35, False) and not hands._pressed
    posted.clear()
    hands.down(10, 10)
    hands.let_go()
    assert Q.CGEventGetType(posted[-1]) == Q.kCGEventLeftMouseUp
    hands._holding = 0


def test_read(monkeypatch):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (hands.W, hands.H), "#87a5c0")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    d.text((560, 100), "12.7 metres", fill="white", font=font)
    d.text((300, 400), "Press Space to restart", fill="black", font=font)
    pixels = np.asarray(im)
    monkeypatch.setattr(hands, "screen", lambda x, y, w, h: pixels[y : y + h, x : x + w])
    got = hands.read(500, 80, 260, 60)
    assert [t for t, _, _ in got] == ["12.7 metres"] and abs(got[0][1] - 615) < 12 and abs(got[0][2] - 112) < 8
    assert [t for t, _, _ in hands.read()] == ["12.7 metres", "Press Space to restart"]


def test_script_targets_game_without_typing_in_bar(monkeypatch, posted):
    target = []
    monkeypatch.setenv("HANDS_INPUT_PID", "42")
    monkeypatch.setattr(Q, "CGEventPostToPid", lambda pid, ev: target.append(pid))
    hands.key("w")
    assert target == [42, 42] and not posted


def test_shift_survives_tapping_a_movement_key(posted):
    hands.press("shift")
    try:
        hands.key("s", hold=0.01)
    finally:
        hands.release("shift")
    assert [bool(Q.CGEventGetFlags(e) & Q.kCGEventFlagMaskShift) for e in posted] == [True, True, True, False]
    with pytest.raises(KeyError):
        hands.press("not-a-key")
    assert not hands._pressed
