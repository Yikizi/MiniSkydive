"""Simulate the Mac ring and on-demand fallback without capturing a real display."""
import asyncio
import struct
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

from skydive_agent.actions.screen_feed import HEADER, SLOTS, ScreenFeed
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.types import ScreenFrame


def session():
    feed = ScreenFeed(AsyncMock(), lambda: True)
    feed._size = (2, 2)
    mem = feed._mem = bytearray(HEADER + SLOTS * 16)
    struct.pack_into("<I", mem, 4, 1)
    struct.pack_into("<Qd", mem, 24, SLOTS + 2, time.time())
    feed._settle = AsyncMock()
    api = SimpleNamespace(
        runtime=SimpleNamespace(cfg=SimpleNamespace(agent=SimpleNamespace(dry_run=False, jpeg_quality=85)),
                                tools=SimpleNamespace(feed=feed)),
        client_capabilities={"fresh_frame"}, _resolved_target=lambda: "mac", _on_main_display=lambda: True,
        _fresh_frame_futures={}, emit=AsyncMock(),
    )
    return api, feed, mem


def test_confirm_preserves_wrapped_slot_display_time():
    api, feed, mem = session()

    def publish():
        struct.pack_into("<Qd", mem, 80, SLOTS + 2, time.time())

    feed._settle.side_effect = publish
    frame = asyncio.run(SkydiveAppSession._capture_fresh_frame(api, 7))
    assert frame.ts == struct.unpack_from("<d", mem, 88)[0]
    assert frame.seq == 7 and frame.jpeg_bytes.startswith(b"\xff\xd8")
    assert api.emit.await_count == 1 and api.emit.await_args.kwargs["request_id"] == "feed"


def test_live_heartbeat_with_stale_pixels_requests_app_pull():
    api, feed, mem = session()
    struct.pack_into("<Qd", mem, 80, SLOTS + 2, time.time() - 2)
    pulled = ScreenFrame(jpeg_bytes=b"pulled", width=2, height=2, seq=9)

    async def answer(kind, request_id, **kwargs):
        if kind == "media.frame.request":
            api._fresh_frame_futures[request_id].set_result(pulled)

    api.emit.side_effect = answer
    assert feed.live
    assert asyncio.run(SkydiveAppSession._capture_fresh_frame(api, 9)) is pulled
    assert not api._fresh_frame_futures


def test_slot_being_overwritten_is_rejected():
    _, feed, mem = session()
    struct.pack_into("<Qd", mem, 80, 0, time.time())
    assert asyncio.run(feed.settled_frame(85)) is None
