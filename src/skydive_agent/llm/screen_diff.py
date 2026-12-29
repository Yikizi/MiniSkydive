"""Send a model only the parts of the screen that it has not seen yet.

A thread keeps every picture it was sent, so a new screenshot that is mostly the old one says little for its price. `Canvas`
holds the screen as this thread knows it. A new screenshot is compared with that, not with the previous screenshot, so small
changes cannot add up unseen. What differs goes out as crops with their place; now and then the whole screen goes out again.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

TILE = 32  # px; also the size of the pieces in which the models look at a picture
MAX_PARTS = 8
MAX_AREA = 0.4  # of the screen; from there a whole screenshot is as good
MIN_WIDTH = 1000  # smaller pictures are not the screen as it is now (a film of a movement, a detail)
NOT_SCREEN = b"\xff\xfe\x00\x0cnot-screen"  # a JPEG comment, put in front of what a script showed


def mark(jpeg: bytes) -> bytes:
    """Say that this picture is not the current screen, whatever its size."""
    return jpeg[:2] + NOT_SCREEN + jpeg[2:] if jpeg[:2] == b"\xff\xd8" else jpeg


def _tiles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Three fixed channels: avoid a generic per-pixel max reduction over RGB.
    delta = np.maximum(a, b) - np.minimum(a, b)
    d = (delta[..., 0] > 28) | (delta[..., 1] > 28) | (delta[..., 2] > 28)
    h, w = d.shape
    out = np.zeros((-(-h // TILE), -(-w // TILE)), bool)
    for y in range(out.shape[0]):  # the last row and column may be cut off
        row = d[y * TILE : (y + 1) * TILE].sum(axis=0)
        out[y] = np.add.reduceat(row, np.arange(0, w, TILE)) >= 5
    return out


def _boxes(tiles: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes around the changed tiles with one tile of surroundings; those that touch become one."""
    boxes = [[int(x) - 1, int(y) - 1, int(x) + 2, int(y) + 2] for y, x in np.argwhere(tiles)]
    merged = True
    while merged:
        merged, out = False, []
        for b in boxes:
            for o in out:
                if b[0] <= o[2] and o[0] <= b[2] and b[1] <= o[3] and o[1] <= b[3]:
                    o[:] = [min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])]
                    merged = True
                    break
            else:
                out.append(list(b))
        boxes = out
    h, w = tiles.shape
    return sorted((max(0, x0), max(0, y0), min(w, x1), min(h, y1)) for x0, y0, x1, y1 in boxes)


class Canvas:
    def __init__(self, full_every: int):
        self.full_every = full_every
        self.pixels: np.ndarray | None = None
        self._last_url: str | None = None
        self.updates = 0
        self.saved = 0  # pixels that were not sent

    def reset(self) -> None:
        self.pixels = None
        self._last_url = None

    def pieces(self, url: str) -> list[tuple[str, str]]:
        """What to send for this picture: (text before it, picture), either may be empty."""
        # After a crop update every changed tile was copied into pixels.
        # An identical input therefore cannot trigger another crop.
        if self.pixels is not None and self.updates < self.full_every - 1 and url == self._last_url:
            h, w = self.pixels.shape[:2]
            return self._unchanged(f"{w}x{h}")
        head, _, data = url.partition(",")
        if not head.startswith("data:image/jpeg"):
            return [("", url)]
        jpeg = base64.b64decode(data)
        if jpeg[2 : 2 + len(NOT_SCREEN)] == NOT_SCREEN:
            return [("", url)]
        img = Image.open(io.BytesIO(jpeg))
        if img.width < MIN_WIDTH:
            return [("", url)]
        new = np.asarray(img.convert("RGB"))
        old, size = self.pixels, f"{img.width}x{img.height}"
        if old is None or old.shape != new.shape or self.updates >= self.full_every - 1:
            return self._full(new, url)
        tiles = _tiles(old, new)
        if not tiles.any():
            self._last_url = url
            return self._unchanged(size)
        boxes = _boxes(tiles)
        area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes) / tiles.size
        if len(boxes) > MAX_PARTS or area > MAX_AREA:
            return self._full(new, url)
        self.updates += 1
        self.saved += int(new.shape[0] * new.shape[1] * (1 - area))
        out = [(f"[Screen update] The current {size} screenshot is the one you know with {len(boxes)} new part{'s' * (len(boxes) > 1)}; what was "
                "there before is gone, everything else is unchanged. All coordinates are still those of the whole screen.", "")]
        for n, (x0, y0, x1, y1) in enumerate(boxes, 1):
            l, t, r, b = x0 * TILE, y0 * TILE, min(new.shape[1], x1 * TILE), min(new.shape[0], y1 * TILE)
            part = new[t:b, l:r]
            old[t:b, l:r] = part
            buf = io.BytesIO()
            Image.fromarray(part).save(buf, "JPEG", quality=92, subsampling=0)
            out.append((f"Part {n}: x from {l} to {r}, y from {t} to {b}", "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()))
        self._last_url = url
        return out

    @staticmethod
    def _unchanged(size: str) -> list[tuple[str, str]]:
        return [(f"[Screen update] The {size} screen looks exactly as in the screenshots you already have.", "")]

    def _full(self, new: np.ndarray, url: str) -> list[tuple[str, str]]:
        self._last_url = url
        self.pixels, self.updates = new.copy(), 0
        return [("", url)]
