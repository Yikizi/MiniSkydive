#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../app"
args=()
frameworks=/Library/Developer/CommandLineTools/Library/Developer/Frameworks
if [[ -d "$frameworks/Testing.framework" && $(xcode-select -p) == /Library/Developer/CommandLineTools ]]; then
  args=(-Xswiftc -F -Xswiftc "$frameworks" -Xswiftc -Xfrontend -Xswiftc -disable-cross-import-overlays)
fi
log=$(mktemp)
trap 'rm -f "$log"' EXIT
swift test --enable-swift-testing "${args[@]}" 2>&1 | tee "$log"
grep -Eq 'Test run with [1-9][0-9]* tests? .*passed' "$log" || { echo "No successful Swift Testing suite detected"; exit 1; }
