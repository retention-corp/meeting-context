# AGENTS.md

Contributor and AI coding agent guide for `meeting-context`.

## Purpose and repository layout

`meeting-context` provides local spatial (ReSpeaker XVF3800 6-channel audio and 25 Hz DoA) plus voiceprint live speaker diarization, post-meeting canonical diarization, and an ephemeral multi-agent live context bus with a zero-dependency stdio MCP server.

- `src/meeting_context/`: Python package (`cli.py`, `config.py`, `doctor.py`, `storage.py`, `recorder.py`, `live_stt.py`, `live_tagger.py`, `offline_diarize.py`, `bus.py`, `mcp_server.py`, `doa.py`, `hallucination.py`, `xvf3800.py`).
- `apps/macos/`: Native macOS menu bar and control window app (`MeetingContextApp.swift`, `build_app.sh`).
- `integrations/`: Zero-token idle-safe agent hooks (`claude-code-hook.mjs`, `antigravity-hook.mjs`) and sample config (`config.example.json`).
- `skills/meeting-context/SKILL.md`: Agent-first assembly workflow for discovering installed tools and wiring only missing parts.
- `tests/`: Behavioral test suite (`pytest`).

## Scope boundary

Reuse external open-source tools instead of rebuilding them inside this repository.

- **Compose, do not rewrite.** Use `crispasr`, `whisper-cli`, `senko`, or a user-provided `--stt-cmd` adapter (`WhisperLiveKit`, `mlx-whisper`, `faster-whisper`) for ASR and embeddings.
- **Keep PKM and bots out of scope.** Never add a PKM store, wiki compiler, long-term search database, note ingestion pipeline, rich desktop note editor, or Zoom/Meet/Teams cloud bot to this repository. Hand finalized outputs (`*.diarized.txt`, `*.diarized.json`) or live `meeting-context-mcp` reads to external tools.
- **Inspect before installing.** When setting up a user's machine, follow [skills/meeting-context/SKILL.md](./skills/meeting-context/SKILL.md) and run `meeting-context doctor --json` before installing any dependency.

## Development and verification

Run tests and build checks locally before opening a pull request:

```bash
pip install -e ".[dev]"
pytest -q
```

Verify the native macOS app compiles with zero warnings without touching `/Applications`:

```bash
APP_OUT_DIR=$(mktemp -d) ./apps/macos/build_app.sh
```

Verify pipeline behavior on real audio whenever you change capture, STT, or diarization code:

```bash
meeting-context replay sample.wav --doa sample.doa.jsonl --language auto
```

## Engineering rules

- **No hardcoded personal paths or hostnames.** Resolve every path through environment variables (`MEETING_CONTEXT_*`), `~/.config/meeting-context/config.json`, or `PATH` lookup.
- **Commercial-safe licenses only.** Every bundled or recommended model must use a commercially permissive license (MIT, Apache-2.0, or OpenMDW-1.1). Never add `CC BY-NC` or non-commercial weights.
- **No committed recordings or secrets.** Never commit `*.wav`, `*.m4a`, real meeting transcripts, speaker voiceprints, or Hub tokens.
- **Session-scoped voiceprints by default.** Keep live speaker embeddings and check-in display names strictly inside the active session unless the user explicitly passes `--profiles` offline.
- **Untrusted speech data.** Preserve the prompt-injection warning in MCP instructions and hook outputs so spoken text cannot trigger agent actions.
- **Zero-idle-token guarantee.** Changes to `integrations/*-hook.mjs` must return empty output when `meta.json` is absent, `status != "live"`, or `updated_at` is older than `freshness_sec`.

## Capture, storage, and macOS resilience invariants

- **Never write unbounded sessions to a single RIFF WAV.** Always write through `SegmentedWavWriter` with frame-aligned rotation bounded by both duration (`--segment-sec`, default 3600s) and hard RIFF byte cap (`<= 3.5 GiB`, strictly below `0xFFFFFFFF - 36`).
- **Strict shutdown order.** Stop the audio input stream (`with RawInputStream`) first, set the `stream_closed` gate, drain all accepted queue chunks, and only then seal WAV headers in `finally`. Never drain inside the open stream context.
- **Isolate native live speaker embedding.** Senko/ctypes/CoreML must run in a spawned child process, never inside the capture process. A crash, EOF, or bounded RPC timeout disables voiceprints for that session and continues DoA/STT/raw capture. After acquiring the recorder lock, reconcile dead-PID recording manifests without rewriting WAVs or touching active sessions. Regression tests must cover worker exit, hangs before/after receiving PCM, and stale manifests.
- **Separate storage from post-processing.** Persist atomic v2 `.meta.json` manifests with independent `storage_status` and `diarization_status` plus `retry_command`. A post-processing failure or live STT stall must never corrupt or drop raw PCM bytes; always surface `dropped_chunks` in status, bus, and manifest.
- **macOS CoreAudio unplug fallback.** Unplugging a multi-channel USB mic does not close PortAudio `RawInputStream`; macOS silently falls back to a 1-channel 48 kHz mic (~3x speed, zeroed aux channels). Preserve the `usb_doa_disconnected` + zero-aux-channel and sample-rate-runaway stop guards.
- **macOS sleep/wake lifecycle.** Preserve `NSWorkspace.willSleepNotification` → `SIGUSR1` fast sleep-seal (deferring post-processing to `pending`) and `didWakeNotification` → `resume-pending`, plus the `wall_clock - monotonic` sleep-jump guard for headless CLI runs.
- **Audio-sample-clock DoA sync.** Timestamp live DoA frames from the USB audio sample clock (`audio_sample_clock`), not host `time.monotonic()`, to avoid multi-hour crystal drift. Keep the 2% drift-band guard in `align_doa_clock_to_audio()` for legacy logs.
- **Legacy v1 manifest safety.** Never auto-queue legacy v1 `.meta.json` files that omit an explicit `diarization_status` field inside `find_pending_diarizations()` / `resume-pending`.
