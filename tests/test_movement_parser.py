"""Terra movement commands, parsed without live input."""
import pytest

from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.agent.prompts import build_system_prompt


def test_streamed_movement_waits_for_complete_lines():
    stream = LineActionParser()
    assert not stream.feed("hold W ct")
    actions = stream.feed("rl\nlook -12 +4\nrelease")
    assert [(a.verb, a.args) for a in actions] == [
        ("hold", {"keys": ["w", "ctrl"]}),
        ("look", {"dx": -12, "dy": 4}),
    ]
    # A partial release must not lift other held keys.
    selective, = stream.feed(" w\nrelease")
    assert (selective.verb, selective.args) == ("release", {"keys": ["w"]})
    all_up, = stream.flush()
    assert (all_up.verb, all_up.args) == ("release", {"keys": []})


@pytest.mark.parametrize("verb", ["hold", "release"])
def test_mouse_buttons_are_held_inputs(verb):
    cmd = parse_action_line(f"{verb} mouse_left mouse_right")
    assert cmd.verb == verb
    assert cmd.args == {"keys": ["mouse_left", "mouse_right"]}


@pytest.mark.parametrize("line", [
    "hold", "hold w+ctrl", 'release ""', "look 5", "look 2.5 0", "look 2 3 4",
    "look 2 x", '<|DSML|invoke name="release">',
])
def test_bad_movement_lines_are_inert(line):
    assert parse_action_line(line) is None


def test_taps_keep_existing_semantics():
    assert parse_action_line("press w").args == {"keys": ["w"]}
    assert parse_action_line("click 12 34 right").args == {"x": 12, "y": 34, "button": "right"}


@pytest.mark.parametrize("space", ["pixel", "normalized"])
def test_macos_movement_hints_fit_fast_prefix(space):
    prompt = build_system_prompt("macos", coord_space=space)
    fast, _ = prompt.split("[MODE: LOW_THINK_REFLECT]")
    assert len(fast) <= 8000
    for command in ("hold w ctrl", "release w", "look DX DY"):
        assert command in fast
        for target in ("windows", "linux", "android"):
            assert command not in build_system_prompt(target, coord_space=space)
