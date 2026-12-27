"""Opt-in recorder continuity checks. Only synthetic audio, never a physical device.

PYTHONPATH=src python3 tests/verify_continuity.py --scratch /path/to/scratch [--long]
The long case writes and reads 4.32 GB once inside a temporary directory.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import shlex
import shutil
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meeting_context import recorder
from meeting_context.bus import read_live_meeting
from meeting_context.config import AppConfig
from meeting_context.live_tagger import SenkoCoreMLEmbedder
from meeting_context.storage import (
    SegmentedWavWriter,
    find_pending_diarizations,
    reconcile_interrupted_recordings,
)

RATE = 16_000
FRAME_BYTES = 12
LONG_FRAMES = 22_500 * RATE
BLOCK = 7 * RATE  # straddles hourly rotation boundaries


def _abrupt_worker(conn):
    conn.send(("ready", None))
    conn.recv()
    conn.send(("embedding", np.ones(192, dtype=np.float32)))
    conn.recv()
    os._exit(11)  # only this synthetic worker, no real signal


class _Direction:
    def read(self, key):
        return "synthetic"

    def read_gain_telemetry(self):
        return {}

    def poll_frame(self, t):
        return dict(t_sec=t, doa_deg=42 if t < 2 else 162, speech=t < 3 and t % 1 > 0.08, overlap=False)

    def close(self):
        pass


def worker_loss(root: Path):
    samples = np.random.default_rng(42).integers(-15000, 15000, (4 * RATE, 6), dtype="<i2")

    class Input:
        def __init__(self, callback, **kwargs):
            self.callback = callback

        def __enter__(self):
            def run():
                start = time.monotonic()
                for k, chunk in enumerate(np.split(samples, 40), 1):
                    time.sleep(max(0, start + k / 10 - time.monotonic()))
                    self.callback(chunk.tobytes(), len(chunk), None, None)

            self.thread = threading.Thread(target=run)
            self.thread.start()
            return self

        def __exit__(self, *args):
            self.thread.join(5)

    adapter = root / "adapter.py"
    adapter.write_text("""import json, sys
for n in range(4):
    assert len(sys.stdin.buffer.read(32000)) == 32000
    print(json.dumps(dict(type="final", utterance_id=n, t0=n+.1, t1=n+.95,
                          text=f"Fixture segment number {n}.")), flush=True)
sys.stdin.buffer.read()
""")
    cfg = AppConfig(
        bus_dir=root / "bus", recordings_dir=root / "rec", hub_url=None, hub_token=None,
        crispasr_bin=None, crispasr_model=None, crispasr_backend="whisper", language="en",
        whisper_cli=None, whisper_model=None, freshness_sec=60, stt_cmd=None,
    )
    model = SenkoCoreMLEmbedder(worker_target=_abrupt_worker)
    try:
        assert model.warmup()
        with patch.object(recorder, "SenkoCoreMLEmbedder", return_value=model), contextlib.redirect_stdout(io.StringIO()):
            rc = recorder.run_record(
                cfg=cfg, name="probe", duration=4.4, status_json=True, segment_sec=1.5,
                stt_cmd=shlex.join([sys.executable, str(adapter)]), input_stream_factory=Input,
                ctrl_factory=_Direction,
                find_device_fn=lambda *a, **kw: (0, dict(name="synthetic", max_input_channels=6), True),
            )
        assert rc == 0 and model._failed
    finally:
        model.close()
    meta = json.loads(next(cfg.recordings_dir.glob("*.meta.json")).read_text())
    turns = read_live_meeting(cfg.bus_dir)["turns"]
    pcm = bytearray()
    for part in meta["segments"]:
        with wave.open(part["path"]) as f:
            pcm.extend(f.readframes(f.getnframes()))
    assert pcm == samples.tobytes()
    assert meta["accepted_frames"] == meta["total_frames"] == len(samples)
    assert meta["storage_status"] == "saved" and meta["segment_count"] == 3
    assert meta["live_stt_dropped_chunks"] == meta["doa_errors"] == 0
    assert [t["text"] for t in turns] == [f"Fixture segment number {n}." for n in range(4)]
    assert [t["speaker_id"] for t in turns] == ["SPEAKER_01", "SPEAKER_01", "SPEAKER_02", "UNKNOWN"]
    assert [t["mode"] for t in turns] == ["first_speaker", "doa_only", "new_speaker_doa", "unknown_no_evidence"]
    return dict(exact_bytes=len(pcm), turns=len(turns), doa_frames=meta["doa_frames"],
                drift_sec=meta["clock_drift_sec"], segments=meta["segment_count"])


def _blocks():
    rng = np.random.default_rng(892)
    for start in range(0, LONG_FRAMES, BLOCK):
        yield rng.bytes(min(LONG_FRAMES - start, BLOCK) * FRAME_BYTES)


def _abrupt_recorder(root: Path):
    meta = dict(storage_status="recording", session_id="long", schema_version=2,
                recorder_pid=os.getpid(), sample_rate=RATE, diarization_status="pending")
    (root / "long.meta.json").write_text(json.dumps(meta))
    writer = SegmentedWavWriter(root, "long", channels=6, sample_rate=RATE)
    for block in _blocks():
        writer.write_frames(block)
    assert writer.total_frames == LONG_FRAMES
    os._exit(11)  # skip close and manifest finalization in this child only


def _read_blocks(paths):
    queued = bytearray()
    size = BLOCK * FRAME_BYTES
    for path in paths:
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 6, 2)
            while raw := wav.readframes(BLOCK):
                queued.extend(raw)
                if len(queued) >= size:
                    yield bytes(queued[:size])
                    del queued[:size]
    if queued:
        yield bytes(queued)


def recorder_loss(root: Path):
    if shutil.disk_usage(root).free < 12 * 1024**3:
        raise RuntimeError("Select a scratch volume with at least 12 GiB free for the long probe")
    child = multiprocessing.get_context("spawn").Process(target=_abrupt_recorder, args=(root,))
    child.start()
    child.join(timeout=300)
    if child.is_alive():
        child.kill()
        child.join()
        raise TimeoutError("Synthetic writer did not exit")
    assert child.exitcode == 11
    paths = sorted(root.glob("long.part*.wav"))
    before = [p.stat().st_mtime_ns for p in paths]
    start = time.monotonic()
    out = reconcile_interrupted_recordings(root)
    elapsed_ms = (time.monotonic() - start) * 1000
    data = json.loads((root / "long.meta.json").read_text())
    assert len(out) == 1 and data["storage_status"] == "recovered_after_crash"
    assert data["total_frames"] == LONG_FRAMES and len(paths) == 7
    assert not reconcile_interrupted_recordings(root)
    assert len(find_pending_diarizations(root)) == 1
    assert before == [p.stat().st_mtime_ns for p in paths]
    checked = 0
    for expected, actual in zip(_blocks(), _read_blocks(paths), strict=True):
        assert expected == actual
        checked += len(actual)
    assert checked == LONG_FRAMES * FRAME_BYTES
    return dict(frames=LONG_FRAMES, exact_bytes=checked, segments=len(paths),
                repair_ms=round(elapsed_ms, 2), idempotent=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--long", action="store_true", help="also verify 6h15 of accelerated storage")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        print(json.dumps({"worker_loss": worker_loss(Path(temp))}), flush=True)
    if args.long:
        with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
            print(json.dumps({"recorder_loss": recorder_loss(Path(temp))}))
