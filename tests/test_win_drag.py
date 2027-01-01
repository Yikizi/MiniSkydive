def test_drag_is_sampled_on_title_bar(monkeypatch):
    from skydive_agent.actions import windows_executor as w
    from types import SimpleNamespace
    now = [0.0]
    events = []
    pos = [(640, 378)]
    def sleep(seconds):
        now[0] += seconds
    def move(x, y):
        pos[0] = (x, y)
        events.append((now[0], pos[0]))
    def button(flag):
        events.append((now[0], flag))
    monkeypatch.setattr(w, "time", SimpleNamespace(sleep=sleep))
    w.drag_gesture([pos[0], (300, 550)], move, button)
    assert events[0][1] == w.MOUSEEVENTF_LEFTDOWN
    assert events[-1][1] == w.MOUSEEVENTF_LEFTUP
    assert pos[0] == (300, 550)
    for fps in (24, 30, 60, 120, 144):
        for phase in range(100):
            delay = phase / (100 * fps)
            assert events[0][0] + delay < events[1][0]
            assert events[-2][0] + delay < events[-1][0]


def test_drag_releases_on_interruption(monkeypatch):
    import pytest
    from skydive_agent.actions import windows_executor as w
    buttons = []
    def fail(*args):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        w.drag_gesture([(1, 2), (30, 40)], fail, buttons.append)
    assert buttons == [w.MOUSEEVENTF_LEFTDOWN, w.MOUSEEVENTF_LEFTUP]
