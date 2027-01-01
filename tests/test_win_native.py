from skydive_agent.actions.win_warm import source
from windows.miniskydive_win import select_microphone


def test_python_command():
    assert source(r"""$PY -c "print('\n'.join(lines))" """) == r"print('\n'.join(lines))"
    assert source(r'''python -c "print(\"abc\")"''') == 'print("abc")'
    assert source("$PY - <<'PY'\nfrom hands import *\nPY") == "from hands import *"
    assert source('python -c "print(1)" && echo more') is None
    assert source('powershell -Command "echo test"') is None


def test_mic_selection(monkeypatch):
    class Audio:
        default = 'Oculus Virtual Audio'
        def query_devices(self, kind=None):
            if kind:
                return dict(name=self.default)
            return [dict(name='HyperX output', max_input_channels=0),
                    dict(name='HyperX headset', max_input_channels=1)]
    sd = Audio()
    monkeypatch.delenv("MINISKYDIVE_MIC", raising=False)
    assert select_microphone(sd) == 1
    sd.default = 'USB mic'
    assert select_microphone(sd) is None
    monkeypatch.setenv("MINISKYDIVE_MIC", "hyperx")
    assert select_microphone(sd) == 1
