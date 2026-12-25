"""The model's own Escape must not count as the user's."""
import re
from pathlib import Path

from skydive_agent.actions import esc_monitor


def test_backend_knows_the_tag_of_the_app():
    root = Path(__file__).resolve().parents[1]
    swift = (root / "app/Sources/MiniSkydiveKit/Core/MiniSkydiveTypes.swift").read_text(encoding="utf-8")
    tag = re.search(r"syntheticEventTag: Int64 = (0x[0-9A-Fa-f_]+)", swift)
    assert tag and int(tag[1], 16) == esc_monitor.APP_EVENT_TAG
    source = Path(esc_monitor.__file__).read_text(encoding="utf-8")
    assert "tag in (SYNTHETIC_EVENT_TAG, APP_EVENT_TAG)" in source
