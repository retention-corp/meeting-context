# Contributing to meeting-context

Contributions are welcome under the MIT license ([LICENSE](./LICENSE)). By opening a pull request, you agree that your changes are licensed under MIT.

## Scope and design principles

Before writing code, check that your change fits the project boundary in [ARCHITECTURE.md](./ARCHITECTURE.md):

- **In scope:** hardware capture (ReSpeaker XVF3800 and standard microphones), live and offline speaker diarization, pluggable `--stt-cmd` adapters, multilingual support, the ephemeral live context bus, `meeting-context-mcp`, zero-token client hooks, `doctor` probes, and the native macOS control app.
- **Out of scope:** PKM databases, wiki compilers, note ingestion pipelines, desktop rich-text note editors, and online cloud meeting bots. Keep those integrations in separate downstream tools that read `*.diarized.txt`, `*.diarized.json`, or `meeting-context-mcp`.

## Commercial-safe model policy

`meeting-context` recommends and integrates only commercially permissive models.

- **Allowed:** MIT, Apache-2.0, BSD, and OpenMDW-1.1 weights and runtimes (for example, Whisper, Senko CoreML, Cohere Transcribe 2 Nano, NVIDIA Nemotron).
- **Not allowed:** `CC BY-NC` or other non-commercial model weights, datasets, or binaries in code defaults, `doctor` recommendations, or documentation examples.

## Local setup

1. Create a virtual environment with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install editable dependencies:

```bash
pip install -e ".[audio,diarize,dev]"
```

3. Run the test suite:

```bash
pytest -q
```

4. If you edit `apps/macos/MeetingContextApp.swift` or `apps/macos/build_app.sh` on macOS 14 or newer, compile-verify into a temporary directory so `/Applications` stays untouched:

```bash
APP_OUT_DIR=$(mktemp -d) ./apps/macos/build_app.sh
```

Verify both English and Korean UI strings by launching with `MEETING_CONTEXT_UI_LANG=en` and `MEETING_CONTEXT_UI_LANG=ko`.

## Adding custom STT adapters

You can connect any local streaming ASR engine through `--stt-cmd` without modifying core diarization code.

Follow the Unix pipe contract documented in [ARCHITECTURE.md](./ARCHITECTURE.md):

1. Read raw 16 kHz mono signed 16-bit little-endian (`s16le`) PCM bytes from `stdin`.
2. Flush one UTF-8 JSON object per line to `stdout` using `{"type": "partial"|"final", "utterance_id": <int>, "t0": <float>, "t1": <float>, "text": "..."}` or `{"type": "silence", "t": <float>}`.
3. Respect `--language auto` when auto-detection is supported.
4. Add a unit test covering JSONL parsing and edge cases (empty lines, partial updates, silence markers).

## Pull request checklist

- Keep pull requests focused on one change.
- Add or update behavioral tests in `tests/` for every code change.
- Confirm zero personal file paths, hostnames, IP addresses, transcripts, or tokens appear in your diff.
- Update [README.md](./README.md), [README.ko.md](./README.ko.md), or [ARCHITECTURE.md](./ARCHITECTURE.md) when CLI flags, config keys, or schemas change.
- Run `pytest -q` and, for macOS app changes, `APP_OUT_DIR=$(mktemp -d) ./apps/macos/build_app.sh` before submitting.
