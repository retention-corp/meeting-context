"""Small offline regression corpus. Run directly to score older source trees too."""
from __future__ import annotations

import io
import json
import tempfile
import time
import tracemalloc
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from meeting_context.bus import LiveMeetingBus, read_live_meeting, rename_live_speaker
from meeting_context.doa import circular_distance_deg
from meeting_context.live_stt import SubprocessSTTBridge
from meeting_context.live_tagger import LiveSpeakerTagger
from meeting_context.recorder import extract_ch0_s16le
from meeting_context.storage import SegmentedWavWriter, reconcile_interrupted_recordings


def attribution(root: Path):
    # Two known seats, one short return across north, then four abstentions.
    a, b, c = np.eye(3, 192, dtype=np.float32)
    cases = [
        ((358, 0), a, False, "The example says I'm Alice.", "SPEAKER_01"),
        ((118, 122), b, False, "Second seat", "SPEAKER_02"),
        ((0, 2), None, False, "Yes", "SPEAKER_01"),
        ((), None, False, "Telemetry missing", "UNKNOWN"),
        ((120, 120), b, True, "Two voices", "UNKNOWN"),
        ((0, 180), None, False, "Opposing directions", "UNKNOWN"),
        ((240, 240), c, False, "Outside cap", "UNKNOWN"),
    ]
    tagger = LiveSpeakerTagger(max_speakers=2)
    bus = LiveMeetingBus(root)
    bus.start_session(session_id="synthetic", source_host="fixture")
    false_hints = 0
    for index, (angles, emb, overlap, text, expected) in enumerate(cases):
        start = 2 * index
        length = 0.4 if index == 2 else 1.6
        if angles:
            for k in range(round(25 * length)):
                tagger.add_doa_frame(dict(t_sec=start + k / 25, doa_deg=angles[k % 2],
                                          speech=True, overlap=overlap))
        if expected == "UNKNOWN":
            hint = tagger.tag_partial_doa(start, start + length)
            false_hints += hint["speaker_id"] != "UNKNOWN"
        result = tagger.tag_utterance(start, start + length, text, embedding=emb)
        bus.append_turn(t0=start, t1=start + length, text=text,
                        speakers_meta=tagger.speakers_meta(),
                        **{k: result[k] for k in ("speaker_id", "speaker", "mode",
                                                  "confidence", "angle_deg", "overlap")})
    bus.close()
    read = read_live_meeting(root, last_minutes=0)
    turns = read["turns"]
    return dict(turns=len(turns), correct_clear=sum(
        t["speaker_id"] == case[-1] for t, case in zip(turns[:3], cases)),
        false_finals=sum(t["speaker_id"] != "UNKNOWN" for t in turns[3:]),
        false_partials=false_hints,
        unconfirmed_labels=sum(t["speaker"] != t["speaker_id"] for t in turns),
        max_angle_error=max(circular_distance_deg(t["angle_deg"], truth)
                            for t, truth in zip(turns, [359, 120, 1])),
        cluster_updates=sum(s["turns"] for s in read["speakers"].values()),
        notice="untrusted" in read["notice"])


def stream():
    # Drive the production reader synchronously so an older reader's exception
    # is measurable and never escapes a background thread.
    received = []
    bridge = SubprocessSTTBridge(on_event=received.append)
    rows = [dict(type="final", text="Before", t0=0, t1=1),
            dict(type="final", text="Invalid", t0=None),
            dict(type="final", text="After", t0=2, t1=3)]
    bridge._proc = SimpleNamespace(stdout=io.BytesIO(
        b"".join((json.dumps(r) + "\n").encode() for r in rows)))
    try:
        bridge._reader_loop()
    except (ValueError, TypeError, OverflowError):
        pass
    return [ev.text for ev in received]


def recovery(root: Path):
    samples = np.arange(16000 * 6, dtype=np.int32).astype("<i2").reshape(-1, 6)
    pcm = samples.tobytes()
    mono, _, _ = extract_ch0_s16le(pcm, 6)
    with SegmentedWavWriter(root, "z", channels=6, sample_rate=16000,
                            max_segment_sec=0.4) as writer:
        writer.write_frames(pcm)
    bad = root / "a.meta.json"
    bad.write_text(json.dumps(dict(storage_status="recording", recorder_pid="broken")))
    prior = bad.read_bytes()
    good = root / "z.meta.json"
    good.write_text(json.dumps(dict(session_id="z", storage_status="recording",
                                    recorder_pid=42, sample_rate=16000,
                                    diarization_status="pending")))
    try:
        reconcile_interrupted_recordings(root, pid_alive_fn=lambda pid: False)
    except (TypeError, ValueError, OverflowError):
        pass
    data = json.loads(good.read_text())
    result = bytearray()
    for part in sorted(root.glob("z.part*.wav")):
        with wave.open(str(part)) as f:
            result.extend(f.readframes(f.getnframes()))
    return dict(recovered=data["storage_status"] == "recovered_after_crash",
                recovered_frames=data.get("total_frames", 0), bad_unchanged=bad.read_bytes() == prior,
                pcm_exact=result == pcm, mono_exact=mono == samples[:, 0].tobytes())


def benchmark():
    def score():
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            return dict(**attribution(root), caption_texts=stream(), **recovery(root))

    result = score()
    durations = []
    for _ in range(30):
        start = time.perf_counter_ns()
        assert score() == result
        durations.append((time.perf_counter_ns() - start) / 1e6)
    tracemalloc.start()
    score()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps(dict(result, median_ms=round(float(np.median(durations)), 2),
                          p95_ms=round(float(np.percentile(durations, 95)), 2),
                          traced_peak_kib=round(peak / 1024, 1)), indent=2))


if __name__ == "__main__":
    benchmark()
