"""One reflex: do something the moment a point on the screen gets (or loses) a color. No model is asked.

Started by `set_reflex`; the argument is JSON: x, y, color, gone, tol, once, do = [["click", x, y], ["press", "enter"], ...].
"""
import json
import sys
import threading
import time

if sys.platform == "win32":
    import win_hands as hands
    sys.modules["hands"] = hands
else:
    import hands
    import Quartz as Q
from hands import frames, front, near

r = json.loads(sys.argv[1])
home = front()
at_home = threading.Event()
at_home.set()


def watch_front():
    """Asking for the front window can take a while, so it is not done at the moment of the cue."""
    while True:
        (at_home.set if front() == home else at_home.clear)()
        time.sleep(0.15)


def act():
    if r.get("dry"):
        return
    for verb, *args in r["do"]:
        if sys.platform=="win32":
            if not hands.active(): return
            if verb=="click": hands.reflex_click(*args)
            else: hands.key(args[0],hold=.02)
        elif verb == "click":
            back = Q.CGEventGetLocation(Q.CGEventCreate(None))
            hands._mouse(Q.kCGEventLeftMouseDown, *args)
            time.sleep(0.02)
            hands._mouse(Q.kCGEventLeftMouseUp, *args)
            hands._mouse(Q.kCGEventMouseMoved, back.x / hands._sx, back.y / hands._sy)  # the user may be using the mouse
        elif verb == "press":
            hands._check = lambda: None
            hands.key(args[0], hold=0.02)


threading.Thread(target=watch_front, daemon=True).start()
x, y = r["x"], r["y"]
armed, last = True, 0.0
while True:
    try:
        for t, a in frames(x - 2, y - 2, 5, 5, seconds=3600):
            hit = near(hands.np.median(a.reshape(-1, 3), axis=0), r["color"], r["tol"]) != r["gone"]
            if not hit:
                armed = True
            elif (hands.active() if sys.platform=="win32" else at_home.is_set()) and (armed or time.time() - last > 0.8):  # still there: the page may not have been ready
                act()
                last = time.time()
                print(f"fired {'again' if not armed else f'{1000 * (last - t):.0f} ms after the cue'}", flush=True)
                armed = False
                if r["once"]:
                    sys.exit(0)
    except SystemExit as e:
        if not e.code:
            raise
        time.sleep(0.2)  # one failed screenshot must not end the watch
