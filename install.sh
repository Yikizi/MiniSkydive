#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$(pwd -P)"
case "${1:-}" in ""|--build-only) ;; *) echo "Usage: ./install.sh [--build-only]" >&2; exit 2;; esac
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo "Requires Apple Silicon"; exit 1; }
xcrun --find swift >/dev/null
command -v uv >/dev/null || { echo "Install uv first (brew install uv)"; exit 1; }
if [[ ! -x .venv/bin/python ]]; then uv --no-config venv --python 3.12 .venv; fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2]==(3,12), "Use a fresh checkout with Python 3.12"'
uv --no-config pip install --no-deps -r requirements-mac.lock --python .venv/bin/python --require-hashes --only-binary :all: --default-index https://pypi.org/simple
.venv/bin/python - <<'PY'
from pathlib import Path
import site
(Path(site.getsitepackages()[0])/'miniskydive.pth').write_text(str(Path('src').resolve())+'\n')
PY
.venv/bin/python -c 'from skydive_agent.api import server; from skydive_agent.audio.vad import _locate_silero_onnx; print(_locate_silero_onnx())'
.venv/bin/python helpers/parakeet/prepare.py
swift build --package-path helpers/parakeet -c release -j 4 --force-resolved-versions
helpers/parakeet/.build/release/parakeet-helper </dev/null | grep '"ready".*true'
SKYDIVE_SKIP_BRAIN_JSON=1 SKYDIVE_BUNDLE_OUT=build.noindex bash app/scripts/bundle.sh
app="$root/app/build.noindex/MiniSkydive.app"
codesign --verify --strict "$app"
if [[ ${1:-} == --build-only ]]; then echo "Built $app"; exit; fi
support="$HOME/Library/Application Support/Skydive-Agent"
mkdir -p "$support" "$HOME/Applications"
dest="$HOME/Applications/MiniSkydive.app"
if [[ -d /Applications/MiniSkydive.app ]]; then dest=/Applications/MiniSkydive.app; fi
if pgrep -x MiniSkydive >/dev/null; then echo "Quit MiniSkydive before installing"; exit 1; fi
backup=$(mktemp -d "$support/backup.XXXXXXXX")
if [[ -f "$support/brain.json" ]]; then cp "$support/brain.json" "$backup/"; fi
stage=$(mktemp -d "$(dirname "$dest")/.miniskydive.XXXXXXXX")
ditto "$app" "$stage/MiniSkydive.app"
codesign --verify --strict "$stage/MiniSkydive.app"
.venv/bin/python - "$root" "$support" <<'PY'
import sys,json,pathlib
root,support=map(pathlib.Path,sys.argv[1:])
(support/'brain.json.new').write_text(json.dumps(dict(root=str(root), python=str(root/'.venv/bin/python'))))
PY
if [[ -d "$dest" ]]; then mv "$dest" "$backup/MiniSkydive.app"; fi
if ! mv "$stage/MiniSkydive.app" "$dest" || ! mv "$support/brain.json.new" "$support/brain.json"; then
  if [[ -d "$dest" ]]; then mv "$dest" "$stage/failed.app"; fi
  if [[ -d "$backup/MiniSkydive.app" ]]; then mv "$backup/MiniSkydive.app" "$dest"; fi
  exit 1
fi
rmdir "$stage"
echo "Installed $dest (backup $backup). Keep $root in place."
echo "Before opening: replay captures the main screen even with mic off. History keeps up to 4000 screenshots / 1 GiB per session and prunes old frames on startup. Text logs persist. Selected cloud providers receive task content and images."
if ! command -v codex >/dev/null; then echo "Install Codex CLI and sign in or choose another provider in Settings."; fi
