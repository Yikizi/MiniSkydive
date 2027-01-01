import sys, json, os, runpy
from pathlib import Path
import win_hands as hands

sys.modules["hands"] = hands
line = sys.stdin.buffer.readline()
if not line:
    sys.exit(0)
code, env, cwd = json.loads(line)
os.environ.update(env)
os.chdir(cwd)
hands.configure()
sys.path.insert(0, cwd)
if isinstance(code, dict):
    sys.argv = ["reflex.py", json.dumps(code)]
    runpy.run_path(str(Path(__file__).with_name("reflex.py")), run_name="__main__")
else:
    sys.argv = ["-c"]
    exec(compile(code, "<hands>", "exec"), {"__name__": "__main__"})
