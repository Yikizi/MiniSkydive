"""Eyes and hands for the planner's scripts (macOS).

    $PY - <<'PY'
    from hands import *
    wait_color(640, 400, "#4bdb6a"); click(640, 400)
    PY

All coordinates are screenshot pixels, the same ones the models see. Colors are sRGB, as in CSS.
Global input waits for the original app. Use window_hands for background work.
"""
from __future__ import annotations

import atexit
import math
import mmap
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress

import numpy as np
import Quartz as Q

import calm

_sleep = getattr(time.sleep, "real", time.sleep)

_display = Q.CGMainDisplayID()
_bounds = Q.CGDisplayBounds(_display)
W = int(os.environ.get("HANDS_W") or 1280)
H = int(os.environ.get("HANDS_H") or round(W * _bounds.size.height / _bounds.size.width))
_sx, _sy = _bounds.size.width / W, _bounds.size.height / H
_srgb = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
_MODS = {"cmd": Q.kCGEventFlagMaskCommand, "command": Q.kCGEventFlagMaskCommand, "ctrl": Q.kCGEventFlagMaskControl,
         "control": Q.kCGEventFlagMaskControl, "alt": Q.kCGEventFlagMaskAlternate, "option": Q.kCGEventFlagMaskAlternate,
         "opt": Q.kCGEventFlagMaskAlternate, "shift": Q.kCGEventFlagMaskShift}
_KEYS = dict(zip("asdfhgzxcv", range(10))) | dict(zip("bqweryt123465=97-80]ou[ip", range(11, 36))) | {
    "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "`": 50,
    "enter": 36, "return": 36, "tab": 48, "space": 49, " ": 49, "backspace": 51, "delete": 51, "esc": 53, "escape": 53,
    "home": 115, "pageup": 116, "forwarddelete": 117, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
}


# ---------------------------------------------------------------- seeing
def _grab_direct(rect):
    return Q.CGWindowListCreateImage(rect, Q.kCGWindowListOptionOnScreenOnly, Q.kCGNullWindowID, Q.kCGWindowImageDefault)


def _grab_tool(rect):
    """macOS's own screenshot tool: about 0.1 s a picture."""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        x, y = math.floor(rect.origin.x), math.floor(rect.origin.y)  # it takes whole points only
        w = math.ceil(rect.origin.x + rect.size.width) - x
        h = math.ceil(rect.origin.y + rect.size.height) - y
        subprocess.run(["/usr/sbin/screencapture", "-x", f"-R{x},{y},{w},{h}", path], check=True, timeout=5, capture_output=True)
        src = Q.CGImageSourceCreateWithURL(Q.CFURLCreateWithFileSystemPath(None, path, Q.kCFURLPOSIXPathStyle, False), None)
        img = Q.CGImageSourceCreateImageAtIndex(src, 0, {Q.kCGImageSourceShouldCacheImmediately: True}) if src else None
        if img is None:
            return None
        k = Q.CGImageGetWidth(img) / w  # pixels per point
        return Q.CGImageCreateWithImageInRect(
            img, Q.CGRectMake((rect.origin.x - x) * k, (rect.origin.y - y) * k, rect.size.width * k, rect.size.height * k))
    except (subprocess.SubprocessError, OSError):
        return None
    finally:
        os.unlink(path)


_grab = None  # the way that works in this process


def _choose(rect):
    """The direct call takes a few ms, but in some processes macOS lets it hang for 5 s and gives nothing. Try it once,
    with a short limit, and keep what works."""
    global _grab
    got = []
    t = threading.Thread(target=lambda: got.append(_grab_direct(rect)), daemon=True)
    t.start()
    t.join(0.4)
    if got and got[0] is not None:
        _grab = _grab_direct
        return got[0]
    _grab = _grab_tool
    return _grab_tool(rect)


class _Feed:
    """The live picture the app keeps in shared memory; ScreenFeed.swift describes the layout."""

    def __init__(self, name):
        import _posixshmem

        fd = _posixshmem.shm_open(name, os.O_RDONLY, mode=0)
        try:
            self.mem = mmap.mmap(fd, os.fstat(fd).st_size, prot=mmap.PROT_READ)
        finally:
            os.close(fd)
        # Views, not struct: struct reads byte by byte and could catch a number that is only half changed.
        self.u32, self.u64, self.f64 = (np.frombuffer(self.mem, t, count=n) for t, n in ((np.uint32, 1024), (np.uint64, 512), (np.float64, 512)))
        self.name, self._ring = name, None
        magic, _, w, h, self.slots = (int(v) for v in self.u32[:5])
        if magic != 0x4B534D46 or (w, h) != (W, H):
            raise OSError("another picture size")
        self.pictures = np.frombuffer(self.mem, np.uint8, offset=4096, count=self.slots * h * w * 4).reshape(self.slots, h, w, 4)

    def ring(self):
        """The same pictures for calm.settle."""
        if self._ring is None:
            self._ring = calm.Pictures(self.mem, W, H, self.slots, self.name)
        return self._ring

    def alive(self) -> bool:
        return self.u32[1] == 1 and time.time() - self.f64[4] < 3

    def ready(self) -> bool:
        """Wait for the first picture. An app that does not know the feed never gives a sign of life."""
        t0 = time.perf_counter()
        while (waited := time.perf_counter() - t0) < 2.0:
            if self.alive():
                return True
            if self.u32[1] == 2 or (not self.f64[4] and waited > 0.5):
                break
            _sleep(0.005)
        return False

    def newest(self) -> int:
        return int(self.u64[3])

    def read(self, n, x, y, w, h):
        """(time, picture) of picture n, or None if it has been written over."""
        i = (n - 1) % self.slots
        number, t = int(self.u64[8 + 2 * i]), float(self.f64[9 + 2 * i])
        a = self.pictures[i, y : y + h, x : x + w, 2::-1].copy()
        return (t, a) if number == n == int(self.u64[8 + 2 * i]) else None


_live = None  # None = not tried yet, False = there is none


def _feed():
    global _live
    if _live is None:
        _live = False
        if name := os.environ.get("HANDS_FEED"):
            try:
                feed = _Feed(name)
                _live = feed if feed.ready() else False
            except (OSError, ValueError, ImportError):
                pass
    elif _live and not _live.alive():
        _live = False
    return _live


def _region(x, y, w, h):
    x, y = min(max(0, int(x)), W - 1), min(max(0, int(y)), H - 1)
    return x, y, int(min(w or W, W - x)), int(min(h or H, H - y))


def frames(x=0, y=0, w=None, h=None, seconds=10.0):
    """Every new picture of a region, in order: (time.time() when it was on the screen, pixels as from screen()).

    Up to 60 a second. While nothing changes, the last one comes again every 0.25 s, so that a loop can look at the clock.
    """
    box = _region(x, y, w, h)
    end = time.time() + seconds
    n = 0
    last, given = None, 0.0
    while time.time() < end:
        if not (feed := _feed()):
            t0 = time.time()
            a = screen(*box)
            yield (t0 + time.time()) / 2, a
            continue
        newest = feed.newest()
        if newest > n:
            n = newest if last is None else max(n + 1, newest - feed.slots + 3)
            if got := feed.read(n, *box):
                t, a = got
                yield (time.time() if last is None else t), a
                last, given = a, time.time()
            continue
        if last is not None and time.time() - given > 0.25:
            given = time.time()
            yield given, last
        feed.ring().wait(0.05)


def screen(x=0, y=0, w=None, h=None) -> np.ndarray:
    """Pixels of a region as an array [row, column, rgb]. A small region is much faster than the whole screen."""
    x, y, w, h = _region(x, y, w, h)
    if _patient and _acted:
        settle()
    while feed := _feed():
        if got := feed.read(feed.newest(), x, y, w, h):
            return got[1]
    o = _bounds.origin
    img = (_grab or _choose)(Q.CGRectMake(o.x + x * _sx, o.y + y * _sy, w * _sx, h * _sy))
    if img is None:
        sys.exit("hands: no picture of the screen (Screen Recording permission?)")
    buf = bytearray(w * h * 4)
    ctx = Q.CGBitmapContextCreate(buf, w, h, 8, w * 4, _srgb, Q.kCGImageAlphaNoneSkipLast)
    Q.CGContextDrawImage(ctx, Q.CGRectMake(0, 0, w, h), img)
    return np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 4)[:, :, :3]


def rgb(color) -> tuple[int, int, int]:
    if isinstance(color, str):
        c = color.lstrip("#")
        c = "".join(ch * 2 for ch in c) if len(c) == 3 else c
        return int(c[:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return tuple(int(v) for v in color)  # type: ignore[return-value]


def pixel(x, y) -> tuple[int, int, int]:
    return tuple(int(v) for v in screen(x - 1, y - 1, 3, 3)[1, 1])  # type: ignore[return-value]


def hexat(x, y) -> str:
    return "#%02x%02x%02x" % pixel(x, y)


def near(a, b, tol=30) -> bool:
    return max(abs(p - q) for p, q in zip(rgb(a), rgb(b))) <= tol


def mask(color, box=None, tol=30) -> np.ndarray:
    x, y, w, h = box or (0, 0, W, H)
    return (np.abs(screen(x, y, w, h).astype(np.int16) - np.array(rgb(color), np.int16)).max(axis=2)) <= tol


def find(color, box=None, tol=30, min_size=8) -> list[dict]:
    """Separate areas of a color, biggest first: x, y (center), w, h, n (pixels). box = (x, y, w, h)."""
    ox, oy = (box or (0, 0))[:2]
    m = mask(color, box, tol)
    seen, out = np.zeros_like(m), []
    for r, c in zip(*np.nonzero(m[::2, ::2])):
        r, c = r * 2, c * 2
        if seen[r, c]:
            continue
        stack, rows, cols = [(r, c)], [], []
        seen[r, c] = True
        while stack:
            a, b = stack.pop()
            rows.append(a)
            cols.append(b)
            for p, q in ((a + 2, b), (a - 2, b), (a, b + 2), (a, b - 2)):
                if 0 <= p < m.shape[0] and 0 <= q < m.shape[1] and m[p, q] and not seen[p, q]:
                    seen[p, q] = True
                    stack.append((p, q))
        w, h = max(cols) - min(cols) + 2, max(rows) - min(rows) + 2
        if min(w, h) >= min_size:
            out.append({"x": int(ox + np.mean(cols)), "y": int(oy + np.mean(rows)), "w": int(w), "h": int(h), "n": len(rows) * 4})
    return sorted(out, key=lambda d: -d["n"])


def wait_until(check, timeout=30.0, every=0.004):
    """Call check() until it gives something true; that value, or None when time is up."""
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if got := check():
            return got
        _sleep(every)
    return None


def wait_color(x, y, color, tol=30, timeout=30.0, gone=False) -> bool:
    """Wait until a point has a color (or, with gone=True, no longer has it)."""
    return bool(wait_until(lambda: near(pixel(x, y), color, tol) != gone, timeout))


def wait_change(x, y, w, h, timeout=30.0, amount=0.02) -> bool:
    before = screen(x, y, w, h).astype(np.int16)
    return bool(wait_until(lambda: (np.abs(screen(x, y, w, h) - before).max(axis=2) > 25).mean() > amount, timeout))


def front() -> tuple[str, str]:
    """App and window title in front, not counting floating panels."""
    opts = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
    for w in Q.CGWindowListCopyWindowInfo(opts, Q.kCGNullWindowID) or []:
        if w.get("kCGWindowLayer") == 0 and w.get("kCGWindowAlpha", 1) > 0:
            return str(w.get("kCGWindowOwnerName") or ""), str(w.get("kCGWindowName") or "")
    return "", ""


# ---------------------------------------------------------------- acting
_app = front()[0]


def follow() -> str:
    """Accept the app that is in front now."""
    global _app
    _app = front()[0]
    return _app


def _check() -> None:
    if _patient and _acted:
        settle()
    if front()[0] != _app:
        let_go()
        print(f"[hands] input paused until {_app!r} returns", flush=True)
        while front()[0] != _app:
            _sleep(0.05)


# ---------------------------------------------------------------- waiting for the result
_acted = 0.0  # time.time() of the last input whose result nobody has waited for
_pointer = None
_typing = False
_holding = 0
_patient = False
_slept: list[tuple[float, float]] = []  # (length of a fixed sleep after an input, how much of it was needed)


def _did(pointer=None, typing=False) -> None:
    global _acted, _pointer, _typing
    _acted, _pointer, _typing = time.time(), pointer, typing


def settle(at=None, react=0.3, most=3.0) -> bool:
    """Wait until the last click or key has had its result: the screen has changed and is calm again. True if it changed.
    What moved before does not count, nor does a button that only lights up. at=(x, y, w, h): only a change there counts."""
    global _acted
    since, _acted = _acted or time.time(), 0.0
    if not (feed := _feed()):
        _sleep(0.3)
        return True
    return calm.settle(feed.ring(), since, pointer=_pointer, typing=_typing, at=at, react=react, most=most).reacted


def patient(on=True) -> None:
    """From now on every click, key and look first waits until the one before has had its result. For menus, forms, pages."""
    global _patient
    _patient = on


def _watched_sleep(seconds) -> None:
    """time.sleep, which also measures how much of a sleep after an input was needed."""
    global _acted
    end = time.time() + seconds
    if seconds >= 0.08 and _acted and not _holding and threading.current_thread() is threading.main_thread() and (feed := _live or None):
        since, _acted = _acted, 0.0
        try:
            r = calm.settle(feed.ring(), since, pointer=_pointer, typing=_typing, most=seconds)
            if len(_slept) < 200 and r.why != "no picture":
                _slept.append((seconds, min(seconds, r.took) if r.calm else seconds))
        except (ValueError, OSError):
            pass
    _sleep(max(0.0, end - time.time()))


_watched_sleep.real = _sleep
time.sleep = _watched_sleep


def _report() -> None:
    total, needed = sum(s for s, _ in _slept), sum(n for _, n in _slept)
    if total - needed > 0.4:
        print(f"[hands] {len(_slept)} fixed sleeps after clicks and keys took {total:.1f} s; the results were there after {needed:.1f} s. "
              "settle() waits for exactly that, patient() does it by itself.", file=sys.stderr)
    _slept.clear()


atexit.unregister(globals().get("_report_registered") or _report)
_report_registered = _report
atexit.register(_report)

_TAG = 0x05C7D1FE  # MiniSkydiveConstants.syntheticEventTag: this came from the agent, so an Esc is not the user's


def _post(e) -> None:
    Q.CGEventSetIntegerValueField(e, Q.kCGEventSourceUserData, _TAG)
    if pid := os.environ.get("HANDS_INPUT_PID"):
        Q.CGEventPostToPid(int(pid), e)
    else:
        Q.CGEventPost(Q.kCGHIDEventTap, e)


def _mouse(kind, x, y, button=Q.kCGMouseButtonLeft, n=1) -> None:
    e = Q.CGEventCreateMouseEvent(None, kind, (x * _sx, y * _sy), button)
    Q.CGEventSetIntegerValueField(e, Q.kCGMouseEventClickState, n)
    Q.CGEventSetFlags(e, 0)
    _post(e)


def move(x, y) -> None:
    _check()
    _mouse(Q.kCGEventMouseMoved, x, y)


def down(x, y) -> None:
    global _holding
    _check()
    _did((x, y))
    _holding += 1
    _mouse(Q.kCGEventLeftMouseDown, x, y)


def up(x, y) -> None:
    global _holding
    _holding = max(0, _holding - 1)
    _did((x, y))
    _mouse(Q.kCGEventLeftMouseUp, x, y)


def click(x, y, times=1, right=False, hold=0.003) -> None:
    _check()
    a, b, button = (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight) if right else (
        Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft)
    _did((x, y))
    for n in range(1, times + 1):
        _mouse(a, x, y, button, n)
        _sleep(hold)
        _mouse(b, x, y, button, n)


def drag(points, seconds=0.3, *end) -> None:
    """Drag through [(x, y), ...]."""
    if end:
        if len(end) != 2:
            raise TypeError("drag(points, seconds=0.3) or drag(x1, y1, x2, y2)")
        points, seconds = [(points, seconds), end], 0.3
    _check()
    _did(points[-1])
    (x, y), steps = points[0], max(2, int(seconds / 0.008))
    _mouse(Q.kCGEventLeftMouseDown, x, y)
    try:
        for i in range(1, steps + 1):
            t = i / steps * (len(points) - 1)
            k = min(int(t), len(points) - 2)
            (ax, ay), (bx, by) = points[k], points[k + 1]
            x, y = ax + (bx - ax) * (t - k), ay + (by - ay) * (t - k)
            _mouse(Q.kCGEventLeftMouseDragged, x, y)
            _sleep(seconds / steps)
    finally:
        _did((x, y))
        _mouse(Q.kCGEventLeftMouseUp, x, y)


def scroll(dy, dx=0) -> None:
    """Pixels; positive dy scrolls down."""
    _check()
    _did()
    _post(Q.CGEventCreateScrollWheelEvent(None, Q.kCGScrollEventUnitPixel, 2, int(-dy), int(-dx)))


def _key(code, is_down, flags) -> None:
    e = Q.CGEventCreateKeyboardEvent(None, code, is_down)
    keep = Q.CGEventGetFlags(e) & ~(_MODS["cmd"] | _MODS["ctrl"] | _MODS["alt"] | _MODS["shift"])
    Q.CGEventSetFlags(e, keep | flags)
    _post(e)


_pressed: list[str] = []  # keys that are down now
_copied = None  # the clipboard's change count from before the last Cmd+C


def _pasteboard():
    from AppKit import NSPasteboard

    return NSPasteboard.generalPasteboard()


def key(combo, hold=0.005) -> None:
    """key("cmd+a"), key("left"), key("w", hold=0.8)"""
    global _copied
    _check()
    if combo.lower() in ("cmd+c", "cmd+x", "command+c", "command+x"):
        _copied = _pasteboard().changeCount()
    *mods, name = combo.lower().split("+") if combo != "+" else ["shift", "="]
    flags = 0
    for m in mods:
        flags |= _MODS[m]
    _did(typing=True)
    _pressed.append(name)
    _key(_KEYS[name], True, flags)
    try:
        _sleep(hold)
    finally:
        if name in _pressed:
            _pressed.remove(name)
        _key(_KEYS[name], False, 0)  # a key up that carries Cmd would leave Cmd held


def press(*names) -> None:
    """Hold these keys down, several at once, until release(): press("q", "p"); time.sleep(0.4); release("q")."""
    _check()
    if not _pressed and threading.current_thread() is threading.main_thread():
        with suppress(ValueError):  # stopped from outside: leave no key down
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    for name in names:
        if name.lower() not in _pressed:
            _pressed.append(name.lower())
            _did(typing=True)
            _key(_KEYS[name.lower()], True, 0)


def release(*names) -> None:
    """Let go of these keys, or of all. Happens by itself when the script ends."""
    for name in [n.lower() for n in names] or list(_pressed):
        if name in _pressed:
            _pressed.remove(name)
            _key(_KEYS[name], False, 0)


def let_go() -> None:
    """The script is about to be killed: leave no key and no mouse button down."""
    release()
    if _holding:
        _mouse(Q.kCGEventLeftMouseUp, *(_pointer or (0, 0)))


atexit.register(let_go)


def read(x=0, y=0, w=None, h=None) -> list[tuple[str, int, int]]:
    """The text in a region, top to bottom: [(text, x, y of its middle), ...]. Made by macOS, so it can misread; takes 0.1 to 0.5 s."""
    global _vision
    x, y, w, h = _region(x, y, w, h)
    a = screen(x, y, w, h)
    k = 1 if w > 700 else 2 if w > 350 else 3  # small text is read better enlarged
    a = np.dstack([a.repeat(k, 0).repeat(k, 1), np.full((h * k, w * k), 255, np.uint8)])
    import objc

    if not _vision:
        _vision = {}
        objc.loadBundle("Vision", _vision, bundle_path="/System/Library/Frameworks/Vision.framework", scan_classes=False)
    with objc.autorelease_pool():
        provider = Q.CGDataProviderCreateWithCFData(a.tobytes())
        image = Q.CGImageCreate(w * k, h * k, 8, 32, w * k * 4, Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB),
                                Q.kCGImageAlphaNoneSkipLast, provider, None, False, Q.kCGRenderingIntentDefault)
        request = objc.lookUpClass("VNRecognizeTextRequest").alloc().init()
        request.setUsesLanguageCorrection_(False)
        objc.lookUpClass("VNImageRequestHandler").alloc().initWithCGImage_options_(image, {}).performRequests_error_([request], None)
        out = []
        for r in request.results() or []:
            b = r.boundingBox()
            out.append((str(r.topCandidates_(1)[0].string()), round(x + (b.origin.x + b.size.width / 2) * w),
                        round(y + (1 - b.origin.y - b.size.height / 2) * h)))
    return sorted(out, key=lambda t: (t[2] // 8, t[1]))


_vision = None


def write(text, pause=0.004) -> None:
    """Type text, any characters."""
    _check()
    _did(typing=True)
    for i in range(0, len(text), 12):
        part = text[i : i + 12]
        for is_down in (True, False):
            e = Q.CGEventCreateKeyboardEvent(None, 0, is_down)
            Q.CGEventKeyboardSetUnicodeString(e, len(part.encode("utf-16-le")) // 2, part)
            Q.CGEventSetFlags(e, 0)
            _post(e)
        _sleep(pause)


def clip(text=None, html=None):
    """Read the clipboard as (text, html), or set it. After key("cmd+c") it waits by itself until the copy is there."""
    global _copied
    p = _pasteboard()
    if text is None and html is None:
        before, _copied, end = _copied, None, time.monotonic() + 0.8
        while before is not None and p.changeCount() == before and time.monotonic() < end:
            _sleep(0.005)  # nothing was selected: it gives up and returns what is there
        return p.stringForType_("public.utf8-plain-text"), p.stringForType_("public.html")
    p.clearContents()
    if text is not None:
        p.setString_forType_(text, "public.utf8-plain-text")
    if html is not None:
        p.setString_forType_(html, "public.html")
    return None


__all__ = [
    "W", "H", "screen", "frames", "pixel", "hexat", "rgb", "near", "mask", "find", "wait_until", "wait_color", "wait_change", "front",
    "follow", "settle", "patient", "move", "down", "up", "click", "drag", "scroll", "key", "press", "release", "read", "write", "clip", "time", "np",
]
