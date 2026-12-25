"""A script handed to a Python that was already loaded behaves like one that was started normally."""
import asyncio
import os
import sys
import time

import pytest

from skydive_agent.actions.scripts import ScriptTools, parse_tool_call

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="hands is for macOS")


async def ready(tools):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        spare = tools.runner.warm._spare
        if spare is not None and spare.untouched:
            return spare
        await asyncio.sleep(0.02)
    raise AssertionError("no Python got ready")


async def run(tools, command):
    script = await tools.begin(parse_tool_call(f"run_bash {command}"))
    return script, await tools.finish(script)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


async def ended(*pids):
    end = time.monotonic() + 1
    while any(alive(p) for p in pids) and time.monotonic() < end:
        await asyncio.sleep(0.01)
    return not any(alive(p) for p in pids)


def test_same_as_a_normal_start(tmp_path):
    async def go():
        cold, warm = ScriptTools(tmp_path), ScriptTools(tmp_path)
        warm.warm_up()
        (tmp_path / "mine.py").write_text("import sys\nprint('file', sys.argv, __name__, __file__)\nsys.exit(3)\n")
        (tmp_path / "helper.py").write_text("def f(): return 'helped'\n")
        cases = [
            "$PY - a '' 'b c' <<'PY'\nfrom hands import *\nimport sys, helper\nprint(sys.argv, W, H, helper.f(), __name__, os.getcwd() if 'os' in globals() else '')\nPY",
            "$PY -c 'import sys; print(sys.argv, \"ä🐛\"); sys.exit(\"that went wrong\")' x",
            "$PY mine.py 1 2",
            "$PY - <<'PY'\ndef g():\n    return 1/0\ng()\nPY",
            "FOO=bar $PY -c 'import os; print(os.environ[\"FOO\"])' | tr a-z A-Z",
            "$PY - <<'PY'\nimport threading, time\nthreading.Thread(target=lambda: (time.sleep(.2), print('late'))).start()\nprint('early')\nPY",
            "$PY -c 'print(1)'; $PY -c 'print(2)'; $PY -V",
            "$PY - <<'PY'\nimport subprocess, os\nprint(subprocess.run('$PY -c \"print(7)\"', shell=True, capture_output=True, text=True).stdout)\nPY",
        ]
        for command in cases:
            spare = await ready(warm)
            _, a = await run(cold, command)
            script, b = await run(warm, command)
            assert script.spare is spare and not os.path.exists(spare.path), command
            assert (b.stdout, b.exit_code) == (a.stdout, a.exit_code), command
            assert b.stderr.splitlines()[-1:] == a.stderr.splitlines()[-1:], command
        await warm.runner.stop_all()
        await cold.runner.stop_all()

    asyncio.run(go())


def test_stopping_and_what_is_left_running(tmp_path):
    async def go():
        tools = ScriptTools(tmp_path)
        tools.warm_up()
        spare = await ready(tools)
        script = await tools.begin(parse_tool_call(
            "run_bash $PY -u - <<'PY'\nimport subprocess, time\np = subprocess.Popen(['sleep', '60'])\nprint(p.pid, flush=True)\ntime.sleep(60)\nPY"))
        while not script.out.strip():
            await asyncio.sleep(0.02)
        child = int(script.out)
        await tools.runner.stop([script])
        assert await ended(child, spare.proc.pid)

        await ready(tools)
        script, res = await run(tools, "$PY - <<'PY'\nimport subprocess\np = subprocess.Popen(['sleep', '60'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\nprint(p.pid)\nPY")
        child = int(res.stdout)
        assert res.exit_code == 0 and alive(child)  # it may go on while the task does
        await tools.runner.stop_task()
        assert await ended(child)

        spare = await ready(tools)
        await run(tools, "test -n \"$PY\" && echo no python")
        assert tools.runner.warm._spare is spare  # not needed, so it waits for the next one
        await tools.runner.stop_all()
        assert await ended(spare.proc.pid)

    asyncio.run(go())


def test_stopping_lets_go_of_the_keys(tmp_path):
    async def go():
        tools = ScriptTools(tmp_path)
        tools.warm_up()
        await ready(tools)
        code = (
            "import hands, time\nhands.front = lambda: (hands._app, '')\n"
            "hands._post = lambda e: open('keys.txt', 'a').write(str(hands.Q.CGEventGetType(e)) + ' ')\n"
            "hands.press('q', 'p')\ntime.sleep(20)"
        )
        script = await tools.begin(parse_tool_call(f"run_bash[background] $PY - <<'PY'\n{code}\nPY"))
        out, end = tmp_path / "keys.txt", time.monotonic() + 5
        while (not out.exists() or len(out.read_text().split()) < 2) and time.monotonic() < end:
            await asyncio.sleep(0.02)
        await tools.runner.stop([tools.runner.running()[0]])
        assert out.read_text().split() == ["10", "10", "11", "11"], script
        await tools.runner.stop_task()

    asyncio.run(go())
