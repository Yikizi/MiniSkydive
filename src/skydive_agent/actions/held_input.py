"""macOS held input. The executor's event loop owns state and posts transitions."""
import asyncio

import Quartz as Q

from .esc_monitor import SYNTHETIC_EVENT_TAG
from ..script_lib.mac_keys import ALL_KEYS as _CODES

_MODS = {
    55: Q.kCGEventFlagMaskCommand, 56: Q.kCGEventFlagMaskShift,
    58: Q.kCGEventFlagMaskAlternate, 59: Q.kCGEventFlagMaskControl,
}
_MOUSE = {
    "mouse_left": (Q.kCGMouseButtonLeft, Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGEventLeftMouseDragged),
    "mouse_right": (Q.kCGMouseButtonRight, Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGEventRightMouseDragged),
}


def _front():
    opts = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
    for w in Q.CGWindowListCopyWindowInfo(opts, 0) or ():
        if w.get("kCGWindowLayer") == 0 and w.get("kCGWindowAlpha", 1) > 0:
            return w["kCGWindowOwnerPID"], w["kCGWindowNumber"]
    return None


def _code(key):
    key = key.strip().lower()
    if key in _MOUSE:
        return key
    return _CODES[key]


class HeldInput:
    def __init__(self):
        self.down = []
        self.owner = None
        self.pid = None
        self.space_pid = None
        self.watcher = None

    @property
    def flags(self):
        return sum(_MODS.get(k, 0) for k in self.down)

    def _post(self, event, flags, pid=None):
        Q.CGEventSetFlags(event, (Q.CGEventGetFlags(event) & ~sum(_MODS.values())) | flags)
        Q.CGEventSetIntegerValueField(event, Q.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
        pid = self.pid or pid
        if pid is not None:
            Q.CGEventPostToPid(pid, event)
        else:
            Q.CGEventPost(Q.kCGHIDEventTap, event)

    def _change(self, key, down):
        if key in _MOUSE:
            button, press, release, _ = _MOUSE[key]
            point = Q.CGEventGetLocation(Q.CGEventCreate(None))
            event = Q.CGEventCreateMouseEvent(None, press if down else release, point, button)
        else:
            event = Q.CGEventCreateKeyboardEvent(None, key, down)
        # Ctrl+Space is a global shortcut. Pair both edges even if Ctrl is released first.
        if key == _CODES["space"] and down and self.flags & Q.kCGEventFlagMaskControl:
            self.space_pid = self.owner[0]
        self._post(event, self.flags ^ _MODS.get(key, 0), self.space_pid if key == _CODES["space"] else None)
        if key == _CODES["space"] and not down:
            self.space_pid = None
        if down:
            self.down.append(key)
        else:
            self.down.remove(key)

    def release(self, keys):
        selected = {_code(k) for k in keys}
        for key in reversed(self.down.copy()):
            if not selected or key in selected:
                self._change(key, False)

    async def _watch(self):
        try:
            while self.down:
                await asyncio.sleep(0.1)
                if self.down and _front() != self.owner:
                    break
        finally:
            self.release([])
            self.watcher = None

    def execute(self, verb, args, *, pid=None):
        if verb == "release":
            self.release(args.get("keys", []))
            return
        front = _front()
        if self.down and front != self.owner:
            self.release([])
            raise RuntimeError("Focus changed; released held input")
        if not front:
            raise RuntimeError("No foreground window")
        if pid is not None and front[0] != pid:
            raise RuntimeError("Game focus changed before input")
        if not self.down:
            self.pid = pid
        if verb == "hold":
            # Validate the full chord first, then press modifiers before other keys.
            keys = sorted((_code(k) for k in args["keys"]), key=lambda k: k not in _MODS)
            if not keys:
                raise ValueError("hold requires keys")
            self.owner = front
            if self.watcher is None:
                self.watcher = asyncio.create_task(self._watch())
            for key in keys:
                if key not in self.down:
                    self._change(key, True)
            return
        dx, dy = int(args["dx"]), int(args["dy"])
        p = Q.CGEventGetLocation(Q.CGEventCreate(None))
        button, kind = Q.kCGMouseButtonLeft, Q.kCGEventMouseMoved
        for key in reversed(self.down):
            if key in _MOUSE:
                button, _, _, kind = _MOUSE[key]
                break
        # A captured Minecraft cursor stays anchored. Send only the relative deltas to GLFW.
        point = p if pid is not None else (p.x + dx, p.y + dy)
        event = Q.CGEventCreateMouseEvent(None, kind, point, button)
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventDeltaX, dx)
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventDeltaY, dy)
        self._post(event, self.flags)
