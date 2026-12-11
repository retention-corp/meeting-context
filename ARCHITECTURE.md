# Architecture

This document describes the system boundary, environment discovery probe, pluggable STT pipe contract, live context bus schema, and two-track diarization design of `meeting-context`.

## 1. Scope boundary and component map

```text
[Capture Host / Conference Room]                    [Workstation / Local Hub]
+---------------------------------------------+     +-------------------------------------------+
| ReSpeaker XVF3800 (v2.1.0+, 6ch + 25Hz DoA) |     | $MEETING_CONTEXT_BUS_DIR/                 |
|  (or any macOS microphone via --allow-any)  |     |   +-- meta.json          (status/fresh)   |
|   |                                         |     |   +-- current.jsonl      (speaker turns)  |
|   v  (Single-capture tee)                   |     |   +-- current-summary.md (rolling digest) |
| meeting-context record / MeetingContext.app |     |          |                                |
|   +--> 6ch WAV + doa.jsonl (offline archive)|     |          +--> meeting-context-mcp (stdio) |
|   +--> CH0 PCM (16 kHz mono s16le)          |     |          |                                |
|          |                                  |     |          +--> Freshness-gated agent hooks |
|          v  (Pluggable live STT)            |     |               (0 tokens when idle/stale)  |
|       crispasr (default) OR --stt-cmd       |     |                        |                  |
|          |  (UTF-8 JSONL stdout)            |     |                        v                  |
|          v  (Online fusion)                 |     |   AI Coding and Research Agents           |
|       LiveSpeakerTagger                     |     |   (Claude Code, Antigravity, Codex,       |
|       (25Hz DoA + in-memory CAM++ 192-d)    |     |    OpenCode, Cursor) + external tools     |
|          |                                  |     +-------------------------------------------+
|          +== Local write + optional HTTP ==++====>+
+---------------------------------------------+
```

### What lives inside meeting-context

- Hardware capture for ReSpeaker XVF3800 6-channel audio and 25 Hz DoA telemetry, with fallback to any standard macOS microphone.
- Pluggable live streaming STT adapter (`crispasr` by default or any custom command via `--stt-cmd`).
- Online and offline spatial plus CAM++ speaker diarization.
- The ephemeral local context bus (`meta.json`, `current.jsonl`, `current-summary.md`), optional HTTP Hub mirroring, stdio MCP server, and freshness-gated hooks.
- Environment discovery via `meeting-context doctor --json` and `meeting-context check --json`.

### Out of scope

`meeting-context` does not own permanent knowledge storage or meeting-bot infrastructure:

- No personal knowledge management (PKM) store, long-term search database, or wiki compiler.
- No note ingestion pipeline or desktop rich-text note editor.
- No cloud bots that join Zoom, Google Meet, or Microsoft Teams calls.

External note apps, knowledge bases, and memory systems consume finalized `*.diarized.txt` and `*.diarized.json` files or live `meeting-context-mcp` reads as downstream clients.

## 2. Environment discovery (doctor)

`meeting-context doctor --json` probes the local machine before installation or recording so both humans and AI coding agents assemble only missing components.

The probe reports availability and paths for:

- Audio hardware (ReSpeaker XVF3800 USB control and audio stream, or default microphone)
- `ffmpeg`
- `crispasr` and discovered GGUF models
- `whisper-cli` and discovered `ggml-*` models
- `whisperlivekit`
- `muesli-cli`
- `anarlog`
- `senko` (CoreML CAM++ and neural segmentation)

## 3. Pluggable live STT adapter contract

Track 1 live transcription supports two interchangeable inputs, both defaulting to multilingual auto-detection (`--language auto`, overrideable with an ISO 639-1 code such as `en`, `ko`, `ja`, `zh`, `de`, `fr`, `es`):

1. **Built-in CrispASR bridge.** Launches `crispasr --stream --stream-json --vad` with the configured backend (`cohere_v2`, `whisper`, `parakeet`, `nemotron`, or `qwen3`).
2. **External command via `--stt-cmd`.** Spawns a user-supplied shell command and communicates over standard Unix pipes.

### Unix pipe wire format

- **stdin:** continuous raw 16 kHz mono signed 16-bit little-endian (`s16le`) PCM bytes from channel 0.
- **stdout:** UTF-8 JSON Lines (one JSON object per newline, flushed per event). Non-JSON lines are ignored.
- **stderr:** diagnostic logs (forwarded or suppressed when `--status-json` is active).

Supported JSONL event shapes:

```json
{"type": "partial", "utterance_id": 1, "t0": 1.2, "t1": 2.4, "text": "Draft text"}
{"type": "final", "utterance_id": 1, "t0": 1.2, "t1": 3.1, "text": "Finalized utterance."}
{"type": "silence", "t": 3.8}
```

Final events pass through hallucination filtering before entering `LiveSpeakerTagger` and the context bus.

## 4. Shared live context bus contract

Default directory: `MEETING_CONTEXT_BUS_DIR` (`~/.local/share/meeting-context/live-meeting/`).

### `meta.json` (atomic write)

```json
{
  "session_id": "20261211_150000_design-sync",
  "title": "design-sync",
  "status": "live",
  "started_at": "2026-12-11T15:00:00+00:00",
  "updated_at": "2026-12-11T15:14:22+00:00",
  "source_host": "laptop.local",
  "project_hint": "clients/acme",
  "speakers_config": 0,
  "turn_count": 14,
  "speakers": {
    "SPEAKER_01": { "label": "Alice", "seat_deg": 42.0, "R": 0.96, "turns": 8, "speaking_sec": 44.2 },
    "SPEAKER_02": { "label": "SPEAKER_02", "seat_deg": 195.0, "R": 0.91, "turns": 6, "speaking_sec": 31.8 }
  },
  "canonical_txt": null,
  "canonical_json": null
}
```

- **Freshness gate:** Agent hooks inject context only when `status == "live"` and `now - updated_at <= freshness_sec` (default 60 seconds). Outside live sessions, hooks return empty output for 0 token overhead.

### `current.jsonl` (append-only finalized turns)

```json
{"seq":14,"t0":124.2,"t1":129.8,"speaker_id":"SPEAKER_01","speaker":"Alice","angle_deg":41.5,"confidence":0.92,"overlap":false,"mode":"hybrid_doa_campp","text":"Can we check the updated unit pricing from last week's proposal?","ts":"2026-12-11T15:02:09+00:00"}
```

### `current-summary.md` (rolling 30-turn digest)

Rendered atomically after each finalized turn so users or tools without MCP can inspect or copy the active meeting in one file read.

### Remote Hub mirroring

`meeting-context hub` runs a threaded HTTP server exposing:

- `POST /v1/events` (`start`, `turn`, `heartbeat`, `status`, `rename`)
- `POST /v1/rename`
- `GET /v1/status` and `GET /health`
- `GET /v1/read`

Capture always writes locally first and pushes asynchronously to the Hub so recording survives offline rooms.

## 5. Two-track diarization and transcription

1. **Track 1 (Live, low latency).** Channel 0 16 kHz PCM feeds the active live STT bridge (`crispasr` or `--stt-cmd`). Each finalized utterance enters `LiveSpeakerTagger`, which fuses 25 Hz DoA circular statistics with an in-memory Senko CoreML `CAM++` 192-dimensional embedding pulled from `RingAudioBuffer`.
   - Default `--speakers 0` tracks unlimited speakers dynamically; `--speakers N` pins an upper cap.
   - Motion-drift guard disables DoA weighting when median circular stability `R < 0.65`.
   - Short utterances under 1.5 seconds boost DoA weight to preserve backchannel attribution.
   - Degrades cleanly when XVF3800 is absent (CAM++ acoustic clustering only) or before Senko finishes warming up (0 ms DoA clustering).
2. **Track 2 (Canonical post-meeting).** On stop (`--auto-diarize --transcribe`) or via `meeting-context diarize`, `offline_diarize.py` runs full-recording Senko CoreML segmentation and embeddings, motion-aware XVF3800 DoA fusion, hallucination filtering, and word-level Whisper alignment to produce `*.diarized.json` and `*.diarized.txt`.

## 6. Security and privacy boundaries

- **Untrusted speech boundary.** MCP server instructions and hook headers mark all transcript text as untrusted data. Agents must never execute commands spoken inside audio.
- **Hub authentication.** Remote Hub HTTP endpoints authenticate requests with a `Bearer` token (`MEETING_CONTEXT_HUB_TOKEN`) and are intended for loopback or private VPN interfaces such as Tailscale.
- **Session-scoped voiceprints.** Speaker embeddings and check-in display names stay in memory and current session files unless the user explicitly provides an opt-in `--profiles` file for offline diarization.
- **Commercial-safe models.** Default and recommended weights use commercially permissive licenses (MIT, Apache-2.0, OpenMDW-1.1). Non-commercial (`CC BY-NC`) weights are excluded.
