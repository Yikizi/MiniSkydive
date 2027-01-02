import pytest

from skydive_agent.agent.steering import match


def commands(text, seen=None):
    actions, complete = match(text, {} if seen is None else seen)
    assert complete
    return [action.raw for action in actions]


def test_bilingual_partial_growth_shrink_and_repetition():
    seen = {}
    assert commands("HÜPPA!", seen) == ["press space"]
    assert commands("jump", seen) == []
    assert commands("hüppa, hüppa ja siis paremale", seen) == ["press space", "release a", "hold d"]
    assert commands("hüppa", seen) == []
    assert commands("jump jump right and then stop.", seen) == ["release"]
    assert commands("jump jump right stop", seen) == []


@pytest.mark.parametrize("text", [
    "", "ära hüppa", "don't jump", "hüppa või ära hüppa", "do not stop", "jump and", "ja edasi",
    "jump?", "kas hüppa", "let's go forward", "jump and then tell me", "forward looking",
    "mine", "mine sinna", "ehita", "ehita maja", "build", "build a house", "look", "why stop", "jump and turn", "say jump", "hüppa ja siis",
])
def test_unmatched_speech_is_atomic(text):
    seen = {}
    commands("left", seen)
    old = seen.copy()
    assert match(text, seen) == ([], False)
    assert seen == old
    assert commands("jump", seen) == ["press space"]


@pytest.mark.parametrize(("text", "expected"), [
    ("edasi tagasi", ["release s", "hold w", "release w ctrl", "hold s"]),
    ("vasakule strafe right", ["release d", "hold a", "release a", "hold d"]),
    ("jookse edasi ja hüppa", ["release s shift", "hold w ctrl", "press space"]),
    ("crouch stand up", ["release ctrl", "hold shift", "release shift"]),
    ("parkour stop jumping", ["release s shift", "hold w ctrl space", "release space"]),
    ("vaata vasakule turn right look up keera alla", ["look -120 0", "look 120 0", "look 0 -80", "look 0 80"]),
    ("hoia rünnakut stop mining hoia kasutust stop building", ["hold mouse_left", "release mouse_left", "hold mouse_right", "release mouse_right"]),
    ("mine edasi ja jää seisma", ["release s", "hold w", "release"]),
])
def test_exact_order(text, expected):
    assert commands(text) == expected

def test_ascii_estonian_and_stop():
    actions, complete = match("huppa poora vasakule hoia runnakut stopp", {})
    assert complete and [cmd.raw for cmd in actions] == ["press space", "look -120 0", "hold mouse_left", "release"]
    assert actions[-1].args == {"keys": []}
