# Live context evaluation and follow-up PR draft

## Pre-mortem

A plausible caption can implicate the wrong person if a quotation renames a seat, a sensor disappears or two voices overlap. A broken adapter row can stop later captions while the bus still looks fresh. One damaged manifest can block recovery of all later sessions. Treat the capture path and any running recordings as off limits.

Use three independent changes at most. Keep each only if it fixes its labeled failure without losing clear turns, changing PCM, hiding the untrusted-speech notice or breaking earlier checks. Compare the same workload, including wall time and traced allocations. Investigate a sustained cost increase before adoption. Reject a failed change in isolation and record the result. Real accuracy, latency and continuity require a separate hardware gate.

## Proposed follow-up

**Keep live captions anonymous under uncertainty and isolate malformed STT and recovery records.**
Base this branch on draft PR #1 (`c0eedbd`, main `d5cb616`). Review the incremental diff only. The capture loop, callback, PCM writer, embedding worker and deployment stay unchanged. This is a local draft pending hardware observation and hosted validation.

## Reproduce

From the follow-up checkout with the existing project test dependencies, Node and FFmpeg, use a temporary bus and no hub. The benchmark itself uses only NumPy and the standard library. The existing full suite also exercises doctor, synthetic input streams, loopback HTTP, hook subprocesses and the CLI. Use a test environment without attached capture devices.

```bash
export PYTHONPATH="$PWD/src" MEETING_CONTEXT_CONFIG=/dev/null
unset MEETING_CONTEXT_HUB_URL MEETING_CONTEXT_HUB_TOKEN MEETING_CONTEXT_STT_CMD
python3 -m pytest -q
python3 tests/test_closed_loop.py
out="$(mktemp -d)" && APP_OUT_DIR="$out" bash apps/macos/build_app.sh
```

To compare old sources with exactly the same scorer, use a fresh temporary directory on a scratch volume. Keep the current working directory for the test script. Repeat the loop five times, rotating the starting revision each time, and report the median of the five values for each metric.

```bash
scratch="$(mktemp -d)"
for rev in d5cb616 c0eedbd 85d6823 492c138 cfdf90c; do
  mkdir -p "$scratch/$rev"
  git archive "$rev" src | tar -xf - -C "$scratch/$rev"
  echo "$rev"
  PYTHONPATH="$scratch/$rev/src" python3 tests/test_closed_loop.py
done
```

## Corpus and measured results

- Storage uses 16,000 frames of distinct interleaved 6-channel signed 16-bit samples at 16 kHz. Rotate after 6,400 frames. Compare all 192,000 PCM bytes after reassembly and all 32,000 channel-zero bytes after extraction. A malformed PID sorts before a dead recorder's three files. A successful recovery requires exact frame count, unchanged malformed file and a retryable session. Separate tests check repeat repair, active PIDs, locks, stale jobs, legacy exclusions and stalled STT.
- Spatial inputs use 25 Hz speech flags, paired angles around 359°, 120° and 1°, orthogonal synthetic 192-element vectors for the two seats and a short DoA-only return. The required ID order is 01, 02, 01. A quote containing a first-person name has no confirmed identity. Missing evidence, overlapping speech, opposing directions and a third voice outside the two-seat cap each require abstention. A false tag means any specific ID in those four cases. The measure tests a policy, with no human speaker ground truth.
- The production JSONL reader sees two good finals separated by a null timestamp. A separate subprocess emits seven invalid events before a valid one. Search and hook checks use an isolated bus. The untrusted-speech warning must survive, every turn must remain visible, and a shared rename of UNKNOWN must fail.
- Each benchmark process warms once, then times 30 complete fixture runs including temporary file creation and removal. A separate run measures the peak traced Python allocation. Timing excludes model loading, live inference, USB, real STT and subprocess tests. Traced memory excludes untracked native allocations and is not process RSS.

| Source | Clear IDs | False partial / final (each of 4) | Unconfirmed labels / 7 | Good finals / 2 | Recovered frames | Median / p95 ms | Peak KiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main d5cb616 | 3/3 | 4 / 4 | 4 | 1 | 0 | 4.09 / 4.73 | 648.9 |
| PR #1 c0eedbd | 3/3 | 4 / 4 | 4 | 1 | 0 | 4.07 / 4.65 | 648.9 |
| 1 · 85d6823 | 3/3 | 0 / 0 | 0 | 1 | 0 | 4.32 / 4.84 | 648.9 |
| 2 · 492c138 | 3/3 | 0 / 0 | 0 | 2 | 0 | 4.17 / 5.98 | 649.0 |
| 3 · cfdf90c | 3/3 | 0 / 0 | 0 | 2 | 16,000 | 4.55 / 5.23 | 652.1 |

Every revision retained exact PCM and channel zero, 0° maximum error on the three constructed circular means, all seven turns and the warning. Zero recovered frames means the scan stopped before updating the manifest. The audio was still intact. The final complete workload took an additional 0.48 ms median, 0.58 ms p95 and 3.2 KiB peak versus PR #1. It now processes the later caption and scans and rewrites a legitimate manifest. Tail times vary. No speedup claim.

Local arm64 macOS, Python 3.13.12 and NumPy 2.5.2. Main passed 29/29 and the original PR passed 33/33. The follow-up passed 41/41 in 13.59 s and again in 13.53 s. The temporary macOS app compiled and signed without warnings. PR #1 hosted run 51883747376 attempt 2 passed Linux but failed 3 of 33 macOS tests. The hub was inactive, a resume event was absent, and 1.2 of 2.0 simulated seconds arrived. The harness now waits for loopback bind and shutdown, uses an ephemeral port and gives simulated callbacks scheduling slack. Assertions on audio content, drift and events remain. Hosted macOS cause and resolution remain unverified.

### Optional local speech smoke

No project or configured recording sample was available. On macOS with an existing local CrispASR Whisper backend (`ggml-large-v3-turbo.bin`), synthesize to a file only and use a fresh temporary bus. This sentence pair checks wiring. Duplicated channels contain no physical spatial information.

```bash
d="$(mktemp -d)"
say -o "$d/sample.aiff" "Please review the budget on Friday. The team will review the schedule on Monday."
ffmpeg -nostdin -v error -i "$d/sample.aiff" -ar 16000 -af "apad=pad_dur=1,pan=6c|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0" "$d/sample.wav"
python3 -c 'import json; [print(json.dumps(dict(t_sec=k/25, doa_deg=59+2*(k%2), speech=True))) for k in range(140)]' > "$d/sample.doa.jsonl"
python3 -m meeting_context.cli replay "$d/sample.wav" --bus-dir "$d/bus" --no-live-embedder --language en --realtime
python3 -m meeting_context.cli replay "$d/sample.wav" --bus-dir "$d/bus" --no-live-embedder --language en --realtime --doa "$d/sample.doa.jsonl"
```

The local model returned the supplied text in one 0–4.6 s turn in each run. Without DoA the PR baseline guessed SPEAKER_01 (11.94 s replay), the follow-up abstained (8.47 s). With synthetic DoA the follow-up returned SPEAKER_01 at 60° (7.06 s). Single runs include warm-cache effects and pacing. These are replay durations. No real-meeting DER, WER, name precision or speech-to-caption latency was measured.

## Postmortem and acceptance

1. **Accepted.** The tagger used the last seat for partials and could select the first zero-score candidate for finals. Speech could also rename a seat. Unsupported turns now keep the text and a reason with zero confidence, leave clusters unchanged and cannot be renamed as a group. Session check-in extraction is Python opt-in only. Explicit names require user confirmation. This also applies to single-speaker mode. Conservative abstention can lower coverage during motion, sensor changes and noisy speech. UNKNOWN is never a shared person.
2. **Accepted.** JSON parsing succeeded but timestamp conversion could terminate the reader thread. Invalid rows are skipped at the conversion boundary without swallowing callback errors. This does not restart a crashed STT process or repair missing words.
3. **Accepted.** A malformed PID raised before later recovery candidates were inspected. Repair requires a positive dead PID, matching manifest stem and usable metadata. Missing or malformed owners require manual inspection. Legacy sessions without explicit diarization status stay out of automatic retries. Recovery reconciles files on disk and cannot restore uncaptured time. No specific library has been identified as the cause of the native crash.

All three targeted checks passed. No candidate was rolled back. Before rollout, revert any failing change in an isolated branch, newest first if dependent, then repeat this corpus and record the failing input class. Never test crash handling against a live meeting.

## One event-driven improvement queue

| Trigger | Evidence and next decision |
| --- | --- |
| Authorized follow-up PR or main change | Use the existing event-driven regression workflow. Require both OS jobs and the temporary app build. Preserve failed logs and investigate any timing failure before promotion. |
| Operator starts a separate consented hardware test after all meetings | Observe two marked seats, a 0° crossover, a short response, movement, overlap, physical mute and resume. Compare expected speaker turns, abstention coverage, false names, angle error, per-channel continuity, DoA drift and first partial/final latency against a labeled reference. Reject any unexplained PCM gap, false confirmed name or persistent stall. |
| Isolated worker fault or stale-session fixture | Confirm uninterrupted PCM and captions during worker loss, then idempotent recovery after simulated recorder loss. Report the uncaptured interval separately. Keep audio, identity maps, crash reports and transcripts local. |
| Confirmed user correction or opt-in labeled replay | Add a minimized anonymous synthetic regression and compare before changing a threshold. Check RSS and tail latency on the same device. Flag loss of clear IDs or coverage for review. |

No timer, background agent, paid API or continuous polling. Idle, ended and stale sessions inject no meeting text. Hardware observation and a new hosted run remain open.

## Follow-up: make missing live captions visible without stopping capture

A live bus heartbeat describes capture/session freshness, not the health of the speech-to-text subprocess. A missing adapter, spawn failure, or exited adapter/reader/writer previously could leave the raw recording active while the UI/hooks appeared to be waiting for captions. Expose `live_stt_status` independently in the recorder manifest, events, live bus, MCP response and hooks; show a persistent caption-unavailable warning in the macOS recording window. Keep the raw recording and existing post-processing path independent. Do not automatically restart a model process or invent a speaker name.

Synthetic cases: unavailable adapter, simulated spawn failure, and adapter exits after accepting a PCM chunk. All three retained 12,800 accepted 6-channel frames exactly, emitted one unavailable warning, saved a manifest with distinct capture/caption status, and exposed the warning in the bus. Claude and Antigravity hook checks verified the incomplete-transcript notice and unchanged zero-output idle/stale behavior. The full local suite passed 43/43 in 17.04 s; offline evaluator retained all prior invariants (PCM and channel zero exact, 3/3 clear IDs, 0/4 false IDs, 2/2 good captions, 16,000 recovered frames). Temporary macOS build succeeded. This does not prove long-running real-device accuracy or detect every hung-but-alive adapter; existing backpressure detection remains in place. No live microphone or production installation was touched.
