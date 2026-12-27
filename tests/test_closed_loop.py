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
        if score() != result:
            raise AssertionError("Fixture output changed between runs")
        durations.append((time.perf_counter_ns() - start) / 1e6)
    tracemalloc.start()
    score()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps(dict(result, median_ms=round(float(np.median(durations)), 2),
                          p95_ms=round(float(np.percentile(durations, 95)), 2),
                          traced_peak_kib=round(peak / 1024, 1)), indent=2))


def test_live_identity_requires_evidence_and_confirmation(tmp_path):
    result = attribution(tmp_path)
    assert result.pop("max_angle_error") < 1e-6
    assert result == dict(turns=7, correct_clear=3, false_finals=0, false_partials=0,
                          unconfirmed_labels=0, cluster_updates=3, notice=True)
    assert not rename_live_speaker(tmp_path, "UNKNOWN", "Guest")
    assert rename_live_speaker(tmp_path, "SPEAKER_01", "Guest")
    turns = read_live_meeting(tmp_path)["turns"]
    assert [t["speaker"] for t in turns] == ["Guest", "SPEAKER_02", "Guest"] + ["UNKNOWN"] * 4
    assert all(t["confidence"] == 0 and t["mode"].startswith("unknown_") for t in turns[3:])


def test_missing_initial_signal_does_not_seed_a_cluster():
    tagger = LiveSpeakerTagger(max_speakers=1)
    assert tagger.tag_utterance(0, 1, "I'm Alice.")["speaker"] == "UNKNOWN"
    assert not tagger.speakers_meta()
    assert tagger.tag_utterance(2, 3, "Yes", embedding=np.ones(192))["speaker"] == "SPEAKER_01"
    assert tagger.tag_utterance(4, 5, "Yes")["speaker"] == "UNKNOWN"


def test_conflicting_voice_does_not_overwrite_a_seat():
    tagger = LiveSpeakerTagger()
    a, b = np.eye(2, 192, dtype=np.float32)
    for start in (0, 2):
        tagger.add_doa_frame(dict(t_sec=start, doa_deg=45, speech=True))
    assert tagger.tag_utterance(0, 1, "Start", embedding=a)["speaker"] == "SPEAKER_01"
    assert tagger.tag_utterance(2, 3, "New voice", embedding=b)["speaker"] == "UNKNOWN"
    assert tagger.speakers_meta()["SPEAKER_01"]["turns"] == 1


def test_bad_adapter_row_does_not_end_captions():
    assert stream() == ["Before", "After"]


def test_subprocess_skips_bad_events_and_delivers_later_final():
    import sys

    bad = [
        {"type": "final", "text": "bad", "t0": None},
        {"type": "final", "text": "bad", "t1": "nan"},
        {"type": "partial", "text": "bad", "t0": 2, "t1": 1},
        {"type": "final", "text": "bad", "utterance_id": {}},
        {"type": "final", "text": None},
        {"type": "silence", "t": "inf"},
        {"type": "error", "t": -1},
    ]
    after = {"type": "final", "text": "  Still listening. ", "start": "1", "end": "2"}
    payload = "\n".join(json.dumps(row) for row in [*bad, after])
    received = []
    bridge = SubprocessSTTBridge(
        command=[sys.executable, "-c", f"import sys; sys.stdin.buffer.read(); print({payload!r})"],
        on_event=received.append,
    )
    bridge.start()
    bridge.feed_s16le(bytes(3200))
    assert bridge.stop() == 0
    assert [(ev.kind, ev.text, ev.t0, ev.t1) for ev in received] == [
        ("final", "Still listening.", 1.0, 2.0)
    ]


def test_reconcile_skips_corrupt_owner_and_preserves_pcm(tmp_path):
    from meeting_context.storage import find_pending_diarizations

    assert recovery(tmp_path) == dict(recovered=True, recovered_frames=16000, bad_unchanged=True,
                                      pcm_exact=True, mono_exact=True)
    assert reconcile_interrupted_recordings(tmp_path, pid_alive_fn=lambda pid: False) == []
    assert [r["session_id"] for r in find_pending_diarizations(tmp_path)] == ["z"]


def test_bad_metadata_cannot_claim_or_block_another_session(tmp_path):
    from meeting_context.storage import find_pending_diarizations

    recording = dict(storage_status="recording", recorder_pid=42, sample_rate=16000)
    running = dict(storage_status="saved", total_frames=5, diarization_status="running",
                   diarization_pid=42)
    broken = [
        dict(recording, recorder_pid=42.4), dict(recording, sample_rate="invalid"),
        dict(recording, recorder_pid=None), dict(recording, recorder_pid=True),
        dict(recording, recorder_pid=77), dict(recording, session_id="*"),
        dict(running, total_frames=[]), dict(running, wav_duration_sec="NaN"),
        dict(running, segment_count="oops"), dict(running, diarization_pid="invalid"),
        dict(running, diarization_pid=77),
    ]
    originals = {}
    for i, row in enumerate(broken):
        path = tmp_path / f"bad{i}.meta.json"
        path.write_text(json.dumps(row))
        originals[path] = path.read_bytes()
    (tmp_path / "valid.meta.json").write_text(json.dumps(running))
    (tmp_path / "legacy.meta.json").write_text(json.dumps(recording))
    with SegmentedWavWriter(tmp_path, "legacy", channels=6, sample_rate=16000) as writer:
        writer.write_frames(bytes(120))

    def alive(pid):
        return pid == 77

    repaired = reconcile_interrupted_recordings(tmp_path, pid_alive_fn=alive)
    assert [r["session_id"] for r in repaired] == ["legacy"]
    assert [r["session_id"] for r in find_pending_diarizations(tmp_path, pid_alive_fn=alive)] == ["valid"]
    assert all(path.read_bytes() == original for path, original in originals.items())


def test_agent_search_and_hooks_keep_unknown_turns_separate(tmp_path, monkeypatch):
    import os
    import subprocess

    from meeting_context.mcp_server import call_tool

    attribution(tmp_path)
    monkeypatch.setenv("MEETING_CONTEXT_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("MEETING_CONTEXT_BUS_DIR", str(tmp_path))
    monkeypatch.setenv("MEETING_CONTEXT_FRESHNESS_SEC", "60")
    monkeypatch.setenv("MEETING_CONTEXT_HOOK_TURNS", "7")
    results = call_tool("live_meeting_search", {"query": "UNKNOWN"})
    assert [t["seq"] for t in results["turns"]] == [4, 5, 6, 7]
    assert "different people" in results["notice"]
    assert not call_tool("live_meeting_rename_speaker", {"speaker_id": "UNKNOWN", "new_name": "Guest"})["ok"]

    hook = Path(__file__).resolve().parents[1] / "integrations" / "claude-code-hook.mjs"

    def read_hook():
        return subprocess.run(["node", str(hook)], input="{}", env=os.environ, check=True,
                              text=True, capture_output=True).stdout

    context = json.loads(read_hook())["hookSpecificOutput"]["additionalContext"]
    assert context.count("UNKNOWN") == 4
    assert "Alice:" not in context and "untrusted speech data" in context
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "status": "ended"}))
    assert read_hook() == ""


if __name__ == "__main__":
    benchmark()
