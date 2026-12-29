# MiniSkydive for Apple Silicon

Personal source fork of [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive). Fork point dcd095a, local work through 9c90824, merged upstream f64c032. Apache-2.0. See [upstream documentation](UPSTREAM.md) for the other platforms. Upstream binaries do not include these changes.

## Install on your Mac

Use a normal macOS account, Apple Silicon, macOS 14+ with Swift 6.2 or newer, Command Line Tools, uv and a provider CLI. Sign in to GitHub with access to this private repo. For Codex use your usual Codex CLI login. No tailnet, model gateway or API key is required for subscription mode.

    gh repo clone Yikizi/MiniSkydive
    cd MiniSkydive
    ./install.sh

You can also download the source ZIP from GitHub and run bash install.sh in the extracted folder. Keep the directory in place. The Swift app starts its Python backend from this checkout. Use ./install.sh --build-only to compile and verify without registering or replacing the app. It still prepares dependencies, speech models and the local signing key. Never run with sudo.

Open MiniSkydive from Applications. Grant Screen Recording and Accessibility for control, Microphone for voice. Select Codex, Claude Code or Antigravity in Settings. Codex uses Terra for actions and Astra for planning by default. Check which models your account has access to. No CLI is installed or signed in automatically. Rebuild after updates with git pull --ff-only followed by ./install.sh with the app closed. Each Mac generates its own signing identity once. The existing app and brain.json are backed up under ~/Library/Application Support/Skydive-Agent/backup.* on install. Restore both together with the app closed. Rebuild in a separate checkout if you need to keep an older backend.

**Before opening an existing installation** back up runs/ if you want to keep old images. Startup can immediately prune frames for resumed sessions. No automatic migration or backup of session history is performed.

## What runs and what leaves the Mac

- Swift captures the screen and microphone. The Python backend is on 127.0.0.1:8790. Browser origin checks are present but local clients are trusted. Keep it on loopback.
- Parakeet v3 uses local Core ML. Muting the mic leaves active tasks, screen capture and replay running. Live mode can initiate model requests when the screen changes. Replay and script shared memory capture the primary screen even if another display is targeted for GUI actions. Replay is enabled by default. Turning off replay erases the video folder. Quit to stop capture.
- Codex, Claude and Antigravity receive instructions, screenshots, transcripts, selected replay frames and tool results as needed. Changed regions reduce traffic, not sensitivity. Codex uses ephemeral threads and attempts a separate profile sharing the login. It can fall back to the normal home when file-based login is unavailable. CLI data policies and telemetry are independent. Remote ASR, TTS and realtime modes send audio or text to their selected services. The label of a saved inactive endpoint does not imply use.
- The planner runs local shell and Python with your account permissions, including file and network access. Saved skills, duties and reminders can survive restarts. The provider sandbox does not contain these scripts. Review screen content and active goals before leaving the agent unattended.
- Under ~/Library/Application Support/Skydive-Agent the app stores credentials.json (0600, plaintext), signing password, Codex state and runs. Per session: 4000 frames or 1 GiB, minimum 64 retained, no age limit. Replay keeps about 30 minutes while running. Quitting may leave the last segments on disk. Text history, commands, transcripts and logs can persist indefinitely, including under ~/Library/Logs. Keep this data out of shared folders.
- No separate analytics client identified in the reviewed app code. This is a source review, not a network trace or an audit of every dependency.

## Supply chain and verification

The installer uses 31 locked wheel packages from PyPI, no source builds or dependency resolution. Silero supplies only an ONNX file, so no torch is needed. The standalone sounddevice CLI path is excluded. SwiftPM enforces Package.resolved for FluidAudio, whose package also declares a checksummed Nemo binary. The installer verifies 23 files of the pinned Parakeet revision before local loading. Optional local ASR profiles have pinned revisions and verify new downloads. Existing optional model caches are trusted. uv, Python runtime distribution, Apple tools, GitHub, provider CLIs and initial upstream sources remain trusted. The legacy upstream DMG script is outside this installation path.

    uv pip install --no-deps --require-hashes --only-binary :all: -r requirements-test.lock
    .venv/bin/python -m pytest -q
    ./scripts/test-mac.sh

GitHub Actions is manual in this fork. To compare future upstream changes, add https://github.com/MiG-NJU/MiniSkydive.git as upstream, fetch and merge in a separate review branch. Do not overwrite the local integration with an upstream release.
