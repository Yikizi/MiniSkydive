"""macOS window-local input. Never fall back to desktop clicks or activate a target."""

import ctypes

import Quartz as Q
import objc
import numpy as np

if __package__:
    # The agent must not import standalone hands: it patches time.sleep globally.
    from ..actions.esc_monitor import APP_EVENT_TAG as _TAG
    from ..actions.executor import MAC_KEYCODES as _KEYS, MODIFIER_ALIASES

    _flags = {"cmd": Q.kCGEventFlagMaskCommand, "ctrl": Q.kCGEventFlagMaskControl,
              "alt": Q.kCGEventFlagMaskAlternate, "shift": Q.kCGEventFlagMaskShift}
    _MODS = {alias: _flags[name] for alias, name in MODIFIER_ALIASES.items()}
    _srgb = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    hands = None
else:
    import hands
    from hands import _KEYS, _MODS, _TAG, _srgb


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


# AppKit also consumes the local position (top left), independently of the global point.
_local = getattr(ctypes.CDLL(None), "CGEventSetWindowLocation", None)
if _local:
    _local.argtypes = [ctypes.c_void_p, _Point]
    _local.restype = None


def windows():
    """Normal on-screen windows, including partially or completely covered ones."""
    opts = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
    return [dict(id=int(w["kCGWindowNumber"]), pid=int(w["kCGWindowOwnerPID"]),
                 app=str(w.get("kCGWindowOwnerName", "")), title=str(w.get("kCGWindowName", "")),
                 bounds=dict(w["kCGWindowBounds"]))
            for w in Q.CGWindowListCopyWindowInfo(opts, 0) or []
            if w.get("kCGWindowLayer") == 0 and w.get("kCGWindowAlpha", 1) > 0]


def window(target, title=None):
    """Select by window ID or unambiguous owner name and optional title substring."""
    matches = [w for w in windows()
               if (w["id"] == target or (isinstance(target, str) and w["app"].casefold() == target.casefold()))
               and (not title or title.casefold() in w["title"].casefold())]
    if len(matches) != 1:
        raise LookupError(f"Expected one window, got {len(matches)}. Choose an ID from windows().")
    return Window(matches[0])


class Window:
    def __init__(self, info):
        self.id, self.pid = info["id"], info["pid"]

    def _bounds(self):
        for w in windows():
            if w["id"] == self.id and w["pid"] == self.pid:
                return w["bounds"]
        raise LookupError("Window closed, hidden or minimized")

    def screen(self):
        """RGB pixels at one per window point, origin top left, no shadows."""
        b = self._bounds()
        w, h = int(b["Width"]), int(b["Height"])
        # For a fully visible window reuse the authorized display feed. Never substitute
        # pixels from another window when this target is covered.
        if hands and (feed := hands._feed()):
            x, y = b["X"], b["Y"]
            on_display = 0 <= x < x+w <= hands.W*hands._sx and 0 <= y < y+h <= hands.H*hands._sy
            if on_display:
                rect = Q.CGRectMake(x, y, w, h)
                above = Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenAboveWindow, self.id)
                if above is not None and not any(
                    Q.CGRectIntersectsRect(rect, Q.CGRectMake(r["X"], r["Y"], r["Width"], r["Height"]))
                    for item in above if item.get("kCGWindowAlpha", 1) > 0
                    if (r := item.get("kCGWindowBounds"))
                ):
                    from PIL import Image
                    area = tuple(round(v/k) for v,k in zip((x,y,w,h), (hands._sx,hands._sy)*2))
                    got = feed.read(feed.newest(), *area)
                    if got and self._bounds() == b:
                        return np.asarray(Image.fromarray(got[1]).resize((w,h)))
        img = Q.CGWindowListCreateImage(Q.CGRectNull, Q.kCGWindowListOptionIncludingWindow,
                                        self.id, Q.kCGWindowImageBoundsIgnoreFraming)
        if img is None or Q.CGImageGetWidth(img) < w or Q.CGImageGetHeight(img) < h:
            raise RuntimeError("Window capture unavailable. Check Screen Recording access.")
        buf = bytearray(w * h * 4)
        ctx = Q.CGBitmapContextCreate(buf, w, h, 8, w * 4, _srgb, Q.kCGImageAlphaNoneSkipLast)
        Q.CGContextDrawImage(ctx, Q.CGRectMake(0, 0, w, h), img)
        return np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 4)[:, :, :3]

    def _post(self, event, flags=0):
        Q.CGEventSetIntegerValueField(event, Q.kCGEventSourceUserData, _TAG)
        Q.CGEventSetFlags(event, flags)
        Q.CGEventPostToPid(self.pid, event)

    def click(self, x, y, right=False):
        b = self._bounds()
        if not (0 <= x < b["Width"] and 0 <= y < b["Height"]):
            raise ValueError("Point outside window")
        if not _local:
            raise RuntimeError("This macOS lacks window-local event delivery")
        point = (b["X"] + x, b["Y"] + y)
        down, up, button = ((Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight)
                            if right else (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft))
        for kind in (down, up):
            event = Q.CGEventCreateMouseEvent(None, kind, point, button)
            Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, 1)
            # Same routing as Freefall EventPoster: PID delivery bypasses WindowServer hit testing.
            for field in (51, Q.kCGMouseEventWindowUnderMousePointer,
                          Q.kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent):
                Q.CGEventSetIntegerValueField(event, field, self.id)
            _local(objc.pyobjc_id(event), _Point(x, y))
            self._post(event)

    def key(self, combo):
        """Keyboard delivery is process-scoped. Refuse ambiguous multi-window apps."""
        if [w["id"] for w in windows() if w["pid"] == self.pid] != [self.id]:
            raise LookupError("Keyboard requires a single visible target window in this process")
        *mods, key = combo.lower().split("+")
        flags = 0
        for mod in mods:
            flags |= _MODS[mod]
        code = _KEYS[key]
        self._post(Q.CGEventCreateKeyboardEvent(None, code, True), flags)
        self._post(Q.CGEventCreateKeyboardEvent(None, code, False))
