import base64
import io

import numpy as np
from PIL import Image

from skydive_agent.llm.screen_diff import Canvas, mark

W, H = 1280, 832


def url(a, m=False):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(mark(buf.getvalue()) if m else buf.getvalue()).decode()


def opened(u):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))))


def scene():
    a = np.full((H, W, 3), 230, np.uint8)
    a[100:140, 100:900:7] = 20
    return a


def test_only_what_changed_goes_out():
    c, a = Canvas(99), scene()
    assert c.pieces(url(a)) == [("", url(a))]
    ((text, picture),) = c.pieces(url(a))
    assert "exactly as" in text and not picture
    a[400:420, 600:640] = (200, 0, 0)
    a[800:832, 1250:1280] = (0, 0, 200)
    head, *parts = c.pieces(url(a))
    assert "2 new parts" in head[0] and not head[1] and len(parts) == 2
    assert parts[0][0] == "Part 1: x from 544 to 672, y from 352 to 480"
    crop = opened(parts[0][1])
    assert crop.shape == (128, 128, 3) and crop[58, 70, 0] > 180 and crop[58, 70, 1] < 30
    assert parts[1][0].endswith("y from 768 to 832")
    assert "exactly as" in c.pieces(url(a))[0][0]


def test_when_the_whole_screen_goes_out():
    c, a = Canvas(3), scene()
    kinds = []
    for i in range(7):
        a[500:520, 100 + 40 * i :][:, :20] = 0
        kinds.append(len(c.pieces(url(a))))
    assert kinds == [1, 2, 2, 1, 2, 2, 1]
    b = 255 - a
    assert c.pieces(url(b)) == [("", url(b))]
    c.reset()
    assert c.pieces(url(b)) == [("", url(b))]


def test_other_pictures_do_not_count_as_the_screen():
    c, a = Canvas(99), scene()
    c.pieces(url(a))
    b = 255 - a
    assert c.pieces(url(b, m=True)) == [("", url(b, m=True))]  # a script showed it
    small = b[:600, :900]
    assert c.pieces(url(small)) == [("", url(small))]
    assert "exactly as" in c.pieces(url(a))[0][0]


def test_slow_drift_is_not_lost():
    c, a, sent = Canvas(99), scene(), 0
    c.pieces(url(a))
    for i in range(1, 12):  # each step alone is too little to notice
        a[300:360, 300:360] = 230 - 8 * i
        sent += len(c.pieces(url(a))) > 1
    assert sent >= 2
