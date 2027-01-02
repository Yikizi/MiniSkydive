"""Look back at the screen: the last minutes as video, with what was done when.

    $PY - <<'PY'
    from replay import *
    timeline(-30)                      # what happened in the last 30 s, with times
    sheet(-30, n=12)                   # 12 moments on one picture, labelled; it is shown to you
    look(-12.4, box=(400,200,300,200)) # one moment, enlarged
    PY

Times: seconds before now (-12.5), a clock time ("15:32:10.5") or time.time(). A box is (x, y, w, h) in screenshot pixels.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import time
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NOW = time.time()
_dir = Path(os.environ.get("HANDS_VIDEO") or "video")
_events = Path(os.environ.get("HANDS_EVENTS") or "events.jsonl")
_flushed = False
_shown = 0


def at(t) -> float:
    """Any of the ways to write a time, as time.time()."""
    if isinstance(t, str):
        h, m, s = (t.split(":") + ["0"])[:3]
        day = datetime.datetime.fromtimestamp(NOW).replace(hour=int(h), minute=int(m), second=0, microsecond=0)
        x = day.timestamp() + float(s)
        return x - 86400 if x > NOW + 60 else x
    return NOW + t if t <= 0 else float(t)


def clock(t) -> str:
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-4]


def _segments(t0, t1):
    """(start, file) of the pieces that cover the time, after the recorder has closed the current one."""
    global _flushed
    if not _flushed and _dir.is_dir():
        _flushed = True
        if any(_dir.glob("*.part")):
            flush, end = _dir / "flush", time.time() + 2
            flush.touch()
            while flush.exists() and time.time() < end:
                time.sleep(0.005)
            flush.unlink(missing_ok=True)
    files = sorted((int(f.stem) / 1000, f) for f in _dir.glob("*.mp4") if f.stem.isdigit())
    if not files:
        raise SystemExit("replay: there is no recording")
    first = max(0, bisect_right([s for s, _ in files], t0) - 1)
    return [f for f in files[first:] if f[0] <= t1]


def _cut(a, box):
    if box is None:
        return a
    x, y, w, h = (int(v) for v in box)
    return a[max(0, y) : max(0, y) + h, max(0, x) : max(0, x) + w]


def video(t0=-10, t1=0, box=None, fps=None):
    """Every stored picture in order: (time, rows x columns x rgb). The first is the one that was on the screen at t0.
    A picture is stored when the screen changes, up to 60 a second, and once a second while it is still."""
    t0, t1 = at(t0), at(t1)
    held, next_t = None, t0
    for start, path in _segments(t0, t1):
        try:
            film = av.open(str(path))
        except (av.error.FFmpegError, OSError):
            continue  # deleted just now
        with film:
            track = film.streams.video[0]
            track.thread_type = "AUTO"
            if t0 - start > 2.5:
                film.seek(int((t0 - start) / track.time_base), stream=track)
            for f in film.decode(track):
                t = start + (f.time or 0)
                if t <= t0:
                    held = (t, f)
                    continue
                if t > t1:
                    break
                if held:
                    yield held[0], _cut(held[1].to_ndarray(format="rgb24"), box)
                    held, next_t = None, t0 + (1 / fps if fps else 0)
                if fps and t < next_t:
                    continue
                next_t = max(next_t + 1 / fps, t) if fps else t
                yield t, _cut(f.to_ndarray(format="rgb24"), box)
    if held:
        yield held[0], _cut(held[1].to_ndarray(format="rgb24"), box)


def picture(t, box=None):
    """The screen at one moment, as an array."""
    got = next(iter(video(at(t), at(t) + 0.001, box)), None)
    if got is None:
        raise SystemExit(f"replay: nothing recorded at {clock(at(t))}")
    return got[1]


# ---------------------------------------------------------------- what was done
def _ts(value, otherwise: float) -> float:
    """A time from the log: a number, or "2026-12-25 18:13:05.585"."""
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return otherwise


def events(t0=-30, t1=0) -> list[tuple[float, str]]:
    """(time, what) of everything the agent and the user did."""
    t0, t1, out = at(t0), at(t1), []
    with _events.open("rb") as f:
        f.seek(max(0, _events.stat().st_size - 6_000_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in lines:
        try:
            e = json.loads(line)
            t, kind = float(e["ts"]), e["kind"]
        except (ValueError, KeyError, TypeError):
            continue
        took = float(e.get("elapsed_ms") or 0) / 1000
        if t < t0 or t - took > t1:
            continue
        if kind == "user_input" and "partial" not in e.get("source", ""):
            out.append((t, f"USER: {e.get('text', '')[:120]}"))
        elif kind == "fast_action":
            for r in e.get("results") or []:
                raw = str(r.get("raw") or r.get("command") or r.get("verb") or "")
                out.append((_ts(r.get("ts"), t), f"TERRA: {raw[:120]}" + ("" if r.get("ok", True) else " FAILED")))
            if not e.get("results") and str(e.get("raw", "")).startswith("# duty"):
                out.append((t, f"DUTY: {e['raw'][7:120]}"))
        elif kind == "script_start":
            out.append((t, f"SCRIPT starts: {e['name']} {e.get('skill', '')}"))
        elif kind == "script_end":
            out.append((t, f"SCRIPT ends after {took:.1f}s, exit {e['exit_code']}: {e['name']}"))
        elif kind == "bash":
            # A tool reply may be a progress check. New runs record actual process boundaries.
            if e.get("tool_result"):
                continue
            if str(e.get("stdout", "")).startswith("Still running as "):
                out.append((t, f"SCRIPT in progress: {e['stdout'].split(';')[0]}"))
                continue
            code = [s for s in str(e.get("command", "")).splitlines() if s.strip() and not re.match(r"\s*(from|import|run_bash|\$PY|PY$|#)", s)]
            out.append((t - took, f"SCRIPT starts: {' ; '.join(code)[:140] or str(e.get('command'))[:100]}"))
            out.append((t, f"SCRIPT ends after {took:.1f}s, exit {e.get('exit_code')}: {str(e.get('stdout') or e.get('stderr') or '').strip()[-100:]}"))
        elif kind == "reflection":
            d = e.get("decision") or {}
            out.append((t, f"ASTRA decides: {str(d.get('next_action_plan') or ('done' if d.get('task_completed') else ''))[:120]}".replace("\n", " ")))
    return sorted((t, " ".join(what.split())) for t, what in out if t0 <= t <= t1)  # one line each: they become labels


def changes(t0=-30, t1=0, box=None, amount=0.002) -> list[tuple[float, float, tuple[int, int, int, int], float]]:
    """When and where the screen moved: (from, to, box around it, largest share of the area). Pauses under 0.25 s are joined."""
    out, before = [], None
    ox, oy = (box or (0, 0))[:2]
    for t, a in video(t0, t1, box):
        small = a[::4, ::4].astype(np.int16)
        if before is not None:
            d = np.abs(small - before).max(2) > 24
            share = float(d.mean())
            if share > amount:
                y, x = np.nonzero(d)
                here = (int(x.min()) * 4, int(y.min()) * 4, int(x.max()) * 4 + 4, int(y.max()) * 4 + 4)
                if out and t - out[-1][1] < 0.25:
                    b = out[-1]
                    out[-1] = [b[0], t, (min(b[2][0], here[0]), min(b[2][1], here[1]), max(b[2][2], here[2]), max(b[2][3], here[3])), max(b[3], share)]
                else:
                    out.append([t, t, here, share])
        before = small
    return [(s, e, (ox + b[0], oy + b[1], b[2] - b[0], b[3] - b[1]), m) for s, e, b, m in out]


def timeline(t0=-30, t1=0, screen=True) -> None:
    """Print what happened: actions, scripts, decisions, words, and when the screen moved."""
    t0, t1 = at(t0), at(t1)
    rows = events(t0, t1)
    if screen:
        rows += [(s, f"  screen moves for {e - s:.1f}s in {b}, up to {m:.0%}") for s, e, b, m in changes(t0, t1)]
    rows.sort()
    for t, what in rows[:120]:
        print(f"{clock(t)} {t - NOW:7.1f}  {what}")
    if len(rows) > 120:
        print(f"... {len(rows) - 120} more; take a shorter time")


# ---------------------------------------------------------------- looking
def _font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default(size)


def show(image, label="") -> None:
    """Show a picture (array, PIL image or file) to yourself, with the result of this script. Up to 6."""
    global _shown
    im = Image.fromarray(image) if isinstance(image, np.ndarray) else image if isinstance(image, Image.Image) else Image.open(image)
    im = im.convert("RGB")
    im.thumbnail((1600, 1600))
    _shown += 1
    folder = Path(os.environ.get("HANDS_SHOW") or ".")
    path = folder / f"shown-{_shown:02d}.jpg"
    im.save(path, quality=82)
    path.with_suffix(".txt").write_text(label or f"picture {_shown}", encoding="utf-8")
    if "HANDS_SHOW" not in os.environ:
        print(path)


def look(t, box=None, zoom=None) -> None:
    """Show one moment, or a part of it enlarged."""
    a = picture(t, box)
    k = zoom or max(1, min(6, round(900 / max(a.shape[:2]))))
    im = Image.fromarray(a)
    if k > 1:
        im = im.resize((im.width * k, im.height * k), Image.Resampling.LANCZOS)
    where = f", x={int(box[0])}..{int(box[0] + box[2])} y={int(box[1])}..{int(box[1] + box[3])}, enlarged {k}x" if box else ""
    show(im, f"{clock(at(t))} ({at(t) - NOW:.1f}s){where}")


def sheet(t0=-30, t1=0, n=12, box=None, pick="even") -> None:
    """Several moments on one picture, in order, each with its time and what was done just before it.
    pick="change" takes the moments when the screen changed most instead of even steps."""
    t0, t1 = at(t0), at(t1)
    n = max(2, min(24, n))
    if pick == "change":
        found, before = [], None
        for t, a in video(t0, t1, box, fps=15):
            small = a[::8, ::8].astype(np.int16)
            found.append((0.0 if before is None else float((np.abs(small - before).max(2) > 24).mean()), t))
            before = small
        times = sorted(t for _, t in sorted(found, reverse=True)[:n])
    else:
        times = [t0 + (t1 - t0) * i / (n - 1) for i in range(n)]
    tiles, held, want = [], None, list(times)
    for t, a in video(t0, t1, box):  # one pass over the film
        while want and t > want[0] and held is not None:
            tiles.append((want.pop(0), held))
        held = a
        if not want:
            break
    tiles += [(t, held) for t in want if held is not None]
    if not tiles:
        raise SystemExit("replay: nothing recorded then")
    h, w = tiles[0][1].shape[:2]
    cols = max(1, min(n, round((n * 1.35 * h / w) ** 0.5))) if n > 1 else 1
    cols = max(cols, 2)
    tw = 1560 // cols
    th = max(1, round(tw * h / w))
    done = events(t0 - 5, t1)
    bar, rows = 34, -(-len(tiles) // cols)
    out = Image.new("RGB", (tw * cols, (th + bar) * rows), "black")
    d, font = ImageDraw.Draw(out), _font(13)
    last = t0 - 5
    for i, (t, a) in enumerate(tiles):
        x, y = i % cols * tw, i // cols * (th + bar)
        out.paste(Image.fromarray(a).resize((tw - 4, th), Image.Resampling.LANCZOS), (x + 2, y + bar))
        did = [what for when, what in done if last < when <= t]
        d.text((x + 5, y + 2), f"{i + 1}.  {clock(t)}  ({t - NOW:.1f}s)", font=font, fill="#ffd54a")
        text = did[-1] if did else ""
        while text and d.textlength(text, font=font) > tw - 12:
            text = text[:-2]
        d.text((x + 5, y + 18), text, font=font, fill="#9fd8ff")
        last = t
    show(out, f"{len(tiles)} moments from {clock(times[0])} to {clock(times[-1])}" + (f", part {tuple(box)}" if box else ""))


def _legs(points, off=4.0):
    """Cut a path at the points where it turns, stops or speeds up: no picture is further than `off` px from its leg."""
    todo, ends = [(0, len(points) - 1)], []
    while todo:
        i, k = todo.pop()
        if k - i > 1:
            p = np.array(points[i : k + 1])
            f = ((p[:, 0] - p[0, 0]) / max(1e-6, p[-1, 0] - p[0, 0]))[:, None]
            d = np.abs(p[:, 1:] - (p[0, 1:] + (p[-1, 1:] - p[0, 1:]) * f)).max(1)
            m = int(d.argmax())
            if d[m] > off:
                todo += [(i, i + m), (i + m, k)]
                continue
        ends.append((points[i], points[k]))
    return [e for e in sorted(ends) if e[1][0] - e[0][0] >= 0.05]


def track(color, t0=-10, t1=0, box=None, tol=40, min_pixels=12) -> list[tuple[float, float, float]]:
    """Where things of a color were: (time, x, y) of their middle in every picture. Prints how fast and which way they went."""
    want = np.array([int(color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]) if isinstance(color, str) else np.array(color)
    ox, oy = (box or (0, 0))[:2]
    out = []
    for t, a in video(t0, t1, box):
        y, x = np.nonzero(np.abs(a.astype(np.int16) - want).max(2) <= tol)
        if len(x) >= min_pixels:
            out.append((t, float(x.mean() + ox), float(y.mean() + oy)))
    if len(out) < 2:
        print(f"track: {color} seen in {len(out)} pictures")
        return out
    for a, b in _legs(out)[:40]:
        dt = b[0] - a[0]
        print(f"{clock(a[0])} {a[0] - NOW:7.2f}  ({a[1]:.0f},{a[2]:.0f}) -> ({b[1]:.0f},{b[2]:.0f}) in {dt:.2f}s: {(b[1] - a[1]) / dt:+.0f} px/s x, {(b[2] - a[2]) / dt:+.0f} px/s y")
    return out


def save(path, t0=-30, t1=0, box=None, fps=30) -> str:
    """Write a stretch as an ordinary .mp4 file, at its real speed."""
    t0, t1 = at(t0), at(t1)
    with av.open(str(path), "w") as film:
        track = None
        for t, a in video(t0, t1, box, fps=fps):
            a = np.ascontiguousarray(a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2])
            if track is None:
                track = film.add_stream("libx264", rate=fps, options={"crf": "20", "preset": "veryfast"})
                c = track.codec_context
                c.width, c.height, c.pix_fmt = a.shape[1], a.shape[0], "yuv420p"
                c.time_base = Fraction(1, 1000)
                last = -1
            f = av.VideoFrame.from_ndarray(a, format="rgb24")
            last = max(last + 1, int((max(t, t0) - t0) * 1000))
            f.pts, f.time_base = last, c.time_base
            film.mux(track.encode(f))
        if track is not None:
            film.mux(track.encode(None))
    return str(path)


__all__ = ["NOW", "at", "clock", "video", "picture", "events", "changes", "timeline", "show", "look", "sheet", "track", "save", "np"]
