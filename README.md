# meeting-context

[한국어 문서 (README.ko.md)](./README.ko.md) | [Architecture](./ARCHITECTURE.md) | [Agent assembly skill](./skills/meeting-context/SKILL.md) | [Contributing](./CONTRIBUTING.md)

Local-first spatial and voiceprint live speaker diarization paired with an ephemeral live meeting context bus and stdio MCP server for AI coding agents.

All audio capture, speaker clustering, and transcription run on your machine under the MIT license. Local AI agents (Claude Code, Antigravity, Codex, OpenCode, Cursor) read live speaker-attributed utterances during the meeting and combine them with your local repositories and docs.

## What problem this solves

Standard macOS meeting tools treat USB microphone arrays as one mono channel. In a multi-speaker conference room, similar voices and short backchannels cause speaker swaps.

`meeting-context` solves three gaps:

- **Spatial and voiceprint diarization.** Combines ReSpeaker XVF3800 6-channel audio and 25 Hz Direction-of-Arrival (DoA) with on-device CAM++ 192-dimensional voiceprints from Senko CoreML. When participants move or walk (`R < 0.65`), the motion-drift guard drops DoA weight and switches cleanly to voiceprints. Without a ReSpeaker, `--allow-any-mic` runs CAM++ voiceprint clustering on any macOS microphone.
- **Unlimited speakers by default.** Auto mode (`--speakers 0`) tracks any number of speakers (`1..20+`) dynamically without a hard 6-speaker cap. Pass `--speakers N` (`1..30`) to lock an exact count when you know the room size.
- **Zero-idle-cost multi-agent live bus.** Writes finalized speaker turns to a local directory (`meta.json`, `current.jsonl`, `current-summary.md`) and mirrors them over an optional authenticated HTTP Hub. Agent hooks inject context only when `status == "live"` and `updated_at` is within 60 seconds, adding 0 tokens when no meeting is active.
- **Two-track quality and local archival.** Track 1 streams live captions and online speaker labels during the meeting and saves every recording permanently to disk (`*.wav`, `*.doa.jsonl`, `*.live.jsonl`, `*.meta.json`). Track 2 runs full-file 6-channel and DoA canonical diarization plus Whisper transcription on stop, and also accepts `--transcript-json` so you can re-align higher-accuracy external transcripts (Soniox, Deepgram, WhisperX, or larger Whisper models) against the saved audio and DoA logs later.

## Non-goals and out of scope

`meeting-context` is a focused capture, diarization, and live context layer. It intentionally excludes the following:

- **No PKM store or wiki database.** It does not maintain a long-term note database, search index, or wiki compiler. Pass finalized `*.diarized.txt` and `*.diarized.json` files or `live_meeting_read` output to the external note or memory tool you already use.
- **No desktop note editor.** It provides a compact capture and live caption control window, not a rich text workspace.
- **No cloud meeting bots.** It does not join Zoom, Google Meet, or Microsoft Teams calls as a remote participant.

This project composes existing open-source building blocks instead of rewriting them:

- [CrispASR](https://github.com/CrispStrobe/CrispASR) for local streaming speech-to-text across multiple GGUF backends (`cohere_v2`, `whisper`, `parakeet`, `nemotron`, `qwen3`).
- [Senko](https://github.com/narcotic-sh/senko) for CoreML CAM++ speaker embeddings and neural segmentation on Apple Silicon.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for high-accuracy offline post-meeting transcription (`whisper-cli`).
- [ReSpeaker XVF3800](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY) for 6-channel USB audio and 25 Hz DoA telemetry.

If you need online video-call notes or a standalone meeting bot instead of room-mic spatial diarization, use a complementary open-source project directly:

- [Muesli](https://github.com/Muesli-HQ/muesli) for local macOS online meeting notes.
- [Anarlog](https://github.com/fastrepl/anarlog) for local meeting recording and summaries.
- [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) for standalone real-time Whisper streaming servers (also usable as a `--stt-cmd` backend).
- [Vexa](https://github.com/Vexa-ai/vexa) for self-hosted cloud meeting bots.

## Assemble with your AI agent

You do not need to configure every binary by hand. Point Claude Code, Antigravity, Codex, OpenCode, or Cursor at [skills/meeting-context/SKILL.md](./skills/meeting-context/SKILL.md).

The skill instructs the agent to run `meeting-context doctor --json` first, detect installed tools (`ffmpeg`, `crispasr`, `whisper-cli`, `whisperlivekit`, `muesli-cli`, `anarlog`, `senko`, and audio hardware), install only what is missing, wire MCP and hooks, and verify the pipeline on real audio.

Example prompt to paste into your coding agent:

```text
Read skills/meeting-context/SKILL.md and run `meeting-context doctor --json`.
Assemble only the missing parts for live speaker-attributed transcripts on this machine, connect meeting-context-mcp, and verify with a 10-second test recording.
```

## Quick start

These commands target macOS on Apple Silicon (macOS 14 or newer, Python 3.10 or newer).

1. Install the package with audio and diarization extras:

```bash
pip install -e ".[audio,diarize]"
```

2. Inspect installed hardware, speech engines, and complementary tools:

```bash
meeting-context doctor --json
meeting-context check
```

3. Record with live speaker diarization, multilingual auto-detection, and Track 2 post-processing:

```bash
meeting-context record --name design-sync --language auto --auto-diarize --transcribe
```

4. Record without a ReSpeaker using the default Mac microphone and CAM++ voiceprints:

```bash
meeting-context record --name quick-call --allow-any-mic --language auto
```

5. Replay an existing recording through the live pipeline to test latency and speaker tags:

```bash
meeting-context replay recording.wav --doa recording.doa.jsonl --language auto
```

## Multilingual support

Live and offline transcription default to `--language auto` for automatic language detection. Pass an explicit ISO 639-1 code (`en`, `ko`, `ja`, `zh`, `de`, `fr`, `es`) to pin a language on `record`, `diarize`, or `replay`, or set `"language"` in `~/.config/meeting-context/config.json`.

The native macOS app (`MeetingContext.app`) switches automatically between English and Korean based on your macOS language settings (defaulting to English on non-Korean systems). Set `MEETING_CONTEXT_UI_LANG=en` or `MEETING_CONTEXT_UI_LANG=ko` to override the UI language, and use the in-window **Language** selector to choose `Auto (Detect)` or a pinned transcription language.

## Custom STT adapter contract

By default, Track 1 live speech-to-text uses `crispasr`. You can replace it with any local streaming ASR engine (`WhisperLiveKit`, `mlx-whisper`, `faster-whisper`, or your own script) by passing `--stt-cmd "<command>"`.

The adapter communicates over standard Unix pipes:

- **stdin:** raw 16 kHz mono signed 16-bit little-endian (`s16le`) PCM audio bytes.
- **stdout:** UTF-8 JSON Lines (one JSON object per line, flushed immediately).

Supported stdout event objects:

```json
{"type": "partial", "utterance_id": 1, "t0": 1.2, "t1": 2.4, "text": "Draft utterance"}
{"type": "final", "utterance_id": 1, "t0": 1.2, "t1": 3.1, "text": "Finalized sentence."}
{"type": "silence", "t": 3.8}
```

Run a custom adapter with:

```bash
meeting-context record --name sync --language auto --stt-cmd "python3 /path/to/my_stt_adapter.py"
```

See [skills/meeting-context/SKILL.md](./skills/meeting-context/SKILL.md) for a complete 10-line Python wrapper example.

## Native macOS app

Build and sign `MeetingContext.app` locally:

```bash
chmod +x apps/macos/build_app.sh
./apps/macos/build_app.sh
open /Applications/MeetingContext.app
```

Pass `APP_OUT_DIR=/tmp` to test compilation without modifying `/Applications`.

App capabilities:

- Automatic English and Korean UI localization with a built-in **Language** selector (`Auto (Detect)`, `English`, `한국어`, `日本語`, `中文`, `Deutsch`, `Français`, `Español`).
- Unlimited speaker auto-detection default (`Auto (Unlimited)`) plus a `Fixed` stepper for 1 to 30 speakers.
- Live audio level meter, clipping warning, DoA angle display, and scrolling speaker-attributed caption preview.
- One-click clipboard copy of live meeting context and quick access to finalized transcripts.
- Zero hardcoded user paths. Configure paths and Hub settings in `~/.config/meeting-context/config.json` (see [integrations/config.example.json](./integrations/config.example.json)).

## Connecting AI agents

### Standalone MCP server

`meeting-context-mcp` runs over stdio JSON-RPC with zero external dependencies and exposes four tools: `live_meeting_status`, `live_meeting_read`, `live_meeting_search`, and `live_meeting_rename_speaker`.

```json
{
  "mcpServers": {
    "meeting-context": {
      "command": "meeting-context-mcp"
    }
  }
}
```

### Zero-token idle-safe hooks

Register the hook script for your client:

- Claude Code (`UserPromptSubmit`): [integrations/claude-code-hook.mjs](./integrations/claude-code-hook.mjs)
- Antigravity (`PreInvocation`): [integrations/antigravity-hook.mjs](./integrations/antigravity-hook.mjs)

Both scripts check `meta.json` and return empty output when no meeting is live or `updated_at` is older than `freshness_sec` (60 seconds by default).

### Two-machine Hub

Run the HTTP receiver on an always-on workstation (for example, over Tailscale) while a laptop captures audio in the conference room:

```bash
MEETING_CONTEXT_HUB_TOKEN="replace-with-random-secret" \
  meeting-context hub --host 0.0.0.0 --port 18765
```

On the recording laptop, set `"hub_url": "http://<private-host>:18765"` and `"hub_token": "replace-with-random-secret"` in `~/.config/meeting-context/config.json`. Capture always writes to the local bus first so recording keeps working offline, and mirrors live events to the Hub in under 10 ms on a local network.

## Privacy and licensing

- **Code license:** MIT ([LICENSE](./LICENSE)).
- **Commercial-safe model policy:** Recommended and default model integrations use commercially permissive licenses only (Senko CoreML MIT and Apache-2.0, Whisper MIT, Cohere Transcribe 2 Nano and NVIDIA Nemotron OpenMDW-1.1). Non-commercial (`CC BY-NC`) weights are not supported.
- **Session-scoped voiceprints:** Speaker clusters and check-in display names stay in the current session by default and are not saved as a permanent biometric database unless you explicitly pass `--profiles` offline.
- **Prompt-injection boundary:** MCP instructions and hook headers mark all transcript text as untrusted speech data so spoken words cannot trigger agent actions.

## Architecture and development

Read [ARCHITECTURE.md](./ARCHITECTURE.md) for the data contract, [AGENTS.md](./AGENTS.md) for repo guidelines, and [CONTRIBUTING.md](./CONTRIBUTING.md) for testing and pull request instructions.

## Recording resilience

Live speaker embeddings run in a spawned process. If native embedding crashes, disconnects, or times out during an RPC, the recorder disables voiceprints for that session and continues raw audio, direction-of-arrival tagging (where available), and live transcription. A failure in the audio capture process itself can still interrupt capture. On the next recording start, valid WAV segments from dead recorder PIDs are reconciled without rewriting the audio or touching live sessions. Run `meeting-context repair` to reconcile earlier interrupted recordings explicitly.

The synthetic regression suite exercises worker failure, stalls during PCM transfer, and stale-manifest recovery. Physical multi-hour capture and native model behavior still need hardware verification.
