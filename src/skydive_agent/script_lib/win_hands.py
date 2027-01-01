"""Windows backend for screenshot-coordinate scripts."""

import ctypes as C, os, time, atexit, threading
from ctypes import wintypes as T
import numpy as np
import mss
from PIL import Image
from skydive_agent.actions import windows_executor as win

win.enable_windows_dpi_awareness()
u = C.WinDLL("user32")
u.GetForegroundWindow.restype = T.HWND
u.GetWindowThreadProcessId.argtypes = [T.HWND, C.POINTER(T.DWORD)]
u.GetWindowTextW.argtypes = [T.HWND, T.LPWSTR, C.c_int]
u.WindowFromPoint.argtypes = [T.POINT]
u.WindowFromPoint.restype = T.HWND
u.GetAncestor.argtypes = [T.HWND, T.UINT]
u.GetAncestor.restype = T.HWND
e = win.WindowsExecutor()
_tls = threading.local()
_sleep = time.sleep


def front():
    hwnd = u.GetForegroundWindow()
    pid = T.DWORD()
    title = C.create_unicode_buffer(512)
    u.GetWindowThreadProcessId(hwnd, C.byref(pid))
    u.GetWindowTextW(hwnd, title, 512)
    return str(pid.value), title.value


def follow():
    global _home
    _home = u.GetForegroundWindow()
    return front()[0]


def configure():
    global W, H, _sx, _sy, L, T0, _home
    m = win.resolve_windows_display("auto")
    L, T0 = m["left"], m["top"]
    W, H = (
        int(os.getenv("HANDS_W") or m["width"]),
        int(os.getenv("HANDS_H") or m["height"]),
    )
    _sx, _sy = m["width"] / W, m["height"] / H
    _home = int(os.environ.get("HANDS_HWND", "0")) or u.GetForegroundWindow()


def active():
    return bool(_home and u.GetForegroundWindow() == _home)


def _check():
    if not active():
        raise SystemExit("Foreground window changed")


def pt(x, y):
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError("Outside display")
    return L + int((x + 0.5) * _sx), T0 + int((y + 0.5) * _sy)


def screen(x=0, y=0, w=None, h=None):
    w, h = int(w or W), int(h or H)
    x, y = max(0, min(W - w, int(x))), max(0, min(H - h, int(y)))
    if not hasattr(_tls, "cap"):
        _tls.cap = mss.mss()
    a, b = L + round(x * _sx), T0 + round(y * _sy)
    frame = _tls.cap.grab((a, b, L + round((x + w) * _sx), T0 + round((y + h) * _sy)))
    img = Image.frombytes("RGB", frame.size, frame.bgra, "raw", "BGRX")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(img)


def frames(x=0, y=0, w=None, h=None, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        start = time.monotonic()
        yield time.time(), screen(x, y, w, h)
        _sleep(max(0.001, 0.016 - (time.monotonic() - start)))


def move(x, y):
    _check()
    e._move_abs(*pt(x, y))


def _btn(flag):
    e._send_inputs([e._mouse_input(flag)])


def _guard(x, y):
    _check()
    if u.GetAncestor(u.WindowFromPoint(T.POINT(*pt(x, y))), 2) != _home:
        raise SystemExit("Target obscured")


def down(x, y):
    _guard(x, y)
    move(x, y)
    _btn(2)


def up(x, y):
    try:
        move(x, y)
    finally:
        _btn(4)


def click(x, y, times=1, right=False, hold=0.003):
    for i in range(times):
        _guard(x, y)
        move(x, y)
        _guard(x, y)
        _btn(8 if right else 2)
        try:
            _sleep(hold)
        finally:
            _btn(16 if right else 4)
        if i + 1 < times:
            _sleep(0.04)


def reflex_click(x, y):
    back = T.POINT()
    u.GetCursorPos(C.byref(back))
    click(x, y, hold=0.02)
    now = T.POINT()
    u.GetCursorPos(C.byref(now))
    if active() and abs(now.x - pt(x, y)[0]) <= 1 and abs(now.y - pt(x, y)[1]) <= 1:
        e._move_abs(back.x, back.y)


def drag(points, seconds=0.3, *end):
    if end:
        if len(end) != 2:
            raise TypeError("drag(points, seconds=0.3) or drag(x1, y1, x2, y2)")
        points, seconds = [(points, seconds), end], 0.3
    _guard(*points[0])
    move(*points[0])

    def button(flag):
        if flag == win.MOUSEEVENTF_LEFTDOWN:
            _guard(*points[0])
        _btn(flag)

    win.drag_gesture(points, move, button, seconds)


def scroll(dy, dx=0):
    _check()
    for flag, v in [(2048, dy), (4096, dx)]:
        if v:
            e._send_inputs([e._mouse_input(flag, data=int(120 * v))])


_held = []


def _vk(k):
    v = win.resolve_windows_vk(
        {"cmd": "ctrl", "command": "ctrl"}.get(k.lower(), k.lower()), in_combo=True
    )
    if not v:
        raise ValueError(k)
    return v


def press(*names):
    keys = list(map(_vk, names))
    _check()
    for v in keys:
        e._send_inputs([e._vk_input(v)])
        _held.append(v)


def release(*names):
    if not names:
        return let_go()
    for v in map(_vk, reversed(names)):
        e._send_inputs([e._vk_input(v, up=True)])
        if v in _held:
            _held.remove(v)


def let_go():
    while _held:
        e._send_inputs([e._vk_input(_held.pop(), up=True)])


atexit.register(let_go)


def key(combo, hold=0.005):
    names = combo.split("+")
    press(*names)
    try:
        _sleep(hold)
    finally:
        release(*names)


def write(text, pause=0.004):
    for c in text:
        _check()
        e._send_inputs(e._unicode_inputs(c))
        _sleep(pause)


def settle(at=None, react=0.3, most=3.0):
    end = time.monotonic() + most
    a = screen()
    _sleep(min(react, most))
    while time.monotonic() < end:
        b = screen()
        if np.mean(a != b) < 0.002:
            return True
        a = b
        _sleep(0.035)
    return False


configure()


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
    return (
        np.abs(
            screen(x, y, w, h).astype(np.int16) - np.array(rgb(color), np.int16)
        ).max(axis=2)
    ) <= tol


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
                if (
                    0 <= p < m.shape[0]
                    and 0 <= q < m.shape[1]
                    and m[p, q]
                    and not seen[p, q]
                ):
                    seen[p, q] = True
                    stack.append((p, q))
        w, h = max(cols) - min(cols) + 2, max(rows) - min(rows) + 2
        if min(w, h) >= min_size:
            out.append(
                {
                    "x": int(ox + np.mean(cols)),
                    "y": int(oy + np.mean(rows)),
                    "w": int(w),
                    "h": int(h),
                    "n": len(rows) * 4,
                }
            )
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
    return bool(
        wait_until(
            lambda: (
                (np.abs(screen(x, y, w, h) - before).max(axis=2) > 25).mean() > amount
            ),
            timeout,
        )
    )
