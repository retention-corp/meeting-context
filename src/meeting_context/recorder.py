"""Unified single-capture recorder: segmented 6ch WAV + 25Hz DoA + live STT adapter + LiveSpeakerTagger + Bus."""
from __future__ import annotations

import json
import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .bus import LiveMeetingBus
from .config import AppConfig, load_config
from .live_stt import LiveTranscriptEvent, SubprocessSTTBridge, create_stt_bridge
from .live_tagger import LiveSpeakerTagger, RingAudioBuffer, SenkoCoreMLEmbedder
from .offline_diarize import run_offline_diarization
from .storage import (
    DEFAULT_MAX_SEGMENT_BYTES,
    DEFAULT_MAX_SEGMENT_SEC,
    DEFAULT_MIN_FREE_BYTES,
    DEFAULT_WARN_FREE_BYTES,
    RecorderAlreadyRunningError,
    RecorderLock,
    SegmentRecord,
    SegmentedWavWriter,
    allocate_unique_stem,
    atomic_write_json,
    build_retry_diarize_command,
    check_disk_space,
    probe_writable_dir,
    reconcile_interrupted_recordings,
    sanitize_session_name,
)
from .xvf3800 import XVF3800Control, find_audio_input_device


def inspect_system(device: str | None = None, cfg: AppConfig | None = None) -> dict[str, Any]:
    """Check XVF3800 audio/USB hardware, gain telemetry, live STT, and bus status."""
    cfg = cfg or load_config()
    audio_info = None
    audio_err = None
    is_respeaker = False
    try:
        idx, info, is_respeaker = find_audio_input_device(device, allow_fallback_default=False)
        audio_info = {
            "index": idx,
            "name": info["name"],
            "channels": int(info["max_input_channels"]),
            "sample_rate": int(info["default_samplerate"]),
            "is_respeaker": is_respeaker,
        }
    except Exception as exc:
        audio_err = str(exc)

    ctrl = XVF3800Control.connect()
    usb_info = None
    if ctrl is not None:
        try:
            ver = list(ctrl.read("VERSION"))
            bld = ctrl.read("BLD_MSG")
            mics = list(ctrl.read("AEC_NUM_MICS"))
            op_l = list(ctrl.read("AUDIO_MGR_OP_L"))
            op_r = list(ctrl.read("AUDIO_MGR_OP_R"))
            frame = ctrl.poll_frame(0.0)
            gain = ctrl.read_gain_telemetry()
            usb_info = {
                "version": ver,
                "build": bld,
                "mics": mics[0] if mics else 4,
                "op_l": op_l,
                "op_r": op_r,
                "gain": gain,
                "frame": frame,
            }
        finally:
            ctrl.close()

    return {
        "connected": bool(audio_info and usb_info),
        "audio": audio_info,
        "audio_error": audio_err,
        "usb": usb_info,
        "live_stt_ready": bool(cfg.stt_cmd or (cfg.crispasr_bin and cfg.crispasr_model)),
        "stt_cmd": cfg.stt_cmd,
        "crispasr_bin": cfg.crispasr_bin,
        "crispasr_model": cfg.crispasr_model,
        "bus_dir": str(cfg.bus_dir),
        "hub_url": cfg.hub_url,
    }


def extract_ch0_s16le(chunk: bytes, channels: int) -> tuple[bytes, float, float]:
    """Extract channel 0 (clean DSP beam on XVF3800) s16le bytes + (rms, peak) in float32."""
    arr = np.frombuffer(chunk, dtype="<i2")
    if arr.size == 0:
        return b"", 0.0, 0.0
    if channels > 1:
        ch0 = arr.reshape(-1, channels)[:, 0]
        ch0_bytes = np.ascontiguousarray(ch0, dtype="<i2").tobytes()
    else:
        ch0 = arr
        ch0_bytes = chunk
    f32 = ch0.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(f32 * f32)))
    peak = float(np.max(np.abs(f32)))
    return ch0_bytes, rms, peak


def run_record(
    *,
    name: str = "meeting",
    out_dir: Path | None = None,
    device: str | None = None,
    allow_any_mic: bool = False,
    channels: int = 0,
    sample_rate: int = 16000,
    doa_hz: int = 25,
    duration: float = 0.0,
    speakers: int = 0,
    project_hint: str | None = None,
    live_stt: bool = True,
    stt_cmd: str | None = None,
    live_embedder: bool = True,
    auto_diarize: bool = False,
    transcribe: bool = False,
    language: str | None = None,
    status_json: bool = False,
    segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    warn_free_bytes: int = DEFAULT_WARN_FREE_BYTES,
    audio_stall_sec: float = 15.0,
    disk_check_interval_sec: float = 10.0,
    sustained_silence_sec: float = 30.0,
    sleep_jump_sec: float = 5.0,
    manifest_checkpoint_sec: float = 60.0,
    max_realtime_rate_ratio: float | None = None,
    cfg: AppConfig | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    wall_time_fn: Callable[[], float] | None = None,
    find_device_fn: Callable[..., tuple[int, dict[str, Any], bool]] | None = None,
    input_stream_factory: Callable[..., Any] | None = None,
    diarize_fn: Callable[..., dict[str, Any]] | None = None,
    writer_factory: Callable[..., SegmentedWavWriter] | None = None,
    ctrl_factory: Callable[[], Any] | None = None,
) -> int:
    """Record segmented multi-channel WAV + 25Hz DoA while streaming live turns to the bus."""
    cfg = cfg or load_config()
    lang = language or cfg.language

    def emit(obj: dict[str, Any]) -> None:
        if status_json:
            print(json.dumps(obj, ensure_ascii=False), flush=True)

    target_dir = (out_dir or cfg.recordings_dir).expanduser()
    try:
        probe_writable_dir(target_dir)
    except OSError as exc:
        msg = f"Recording directory is not writable ({target_dir}): {exc}"
        emit({"event": "error", "code": "storage_unwritable", "message": msg})
        if not status_json:
            print(f"[ERROR] {msg}", file=sys.stderr)
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = sanitize_session_name(name)
    stem = allocate_unique_stem(target_dir, stamp, safe_name)
    doa_path = target_dir / f"{stem}.doa.jsonl"
    live_jsonl_path = target_dir / f"{stem}.live.jsonl"
    meta_path = target_dir / f"{stem}.meta.json"

    lock = RecorderLock(cfg.bus_dir / "recorder.lock", session_id=stem)
    try:
        lock.acquire()
    except RecorderAlreadyRunningError as exc:
        emit({"event": "error", "code": "already_running", "message": str(exc)})
        if not status_json:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    try:
        # The recorder lock now belongs to the new session. Reconcile only
        # dead-PID manifests before starting another capture; never rewrite WAVs.
        try:
            recovered = reconcile_interrupted_recordings(
                target_dir, active_lock_path=cfg.bus_dir / "recorder.lock",
            )
            if recovered:
                print(f"[INFO] Reconciled {len(recovered)} interrupted recording(s).",
                      file=sys.stderr, flush=True)
        except Exception as exc:
            # A damaged old manifest must not prevent the new recording.
            print(f"[WARN] Previous recording repair failed: {exc}",
                  file=sys.stderr, flush=True)
        disk_status = check_disk_space(
            target_dir,
            min_free_bytes=min_free_bytes,
            warn_free_bytes=warn_free_bytes,
            disk_usage_fn=disk_usage_fn,
        )
        if disk_status.status == "critical":
            free_mb = round(disk_status.free_bytes / (1024 * 1024), 1)
            msg = f"Insufficient free disk space in {target_dir} ({free_mb} MiB available)."
            emit({"event": "error", "code": "low_disk", "free_mb": free_mb, "message": msg})
            if not status_json:
                print(f"[ERROR] {msg}", file=sys.stderr)
            return 1

        if find_device_fn is not None:
            dev_idx, dev_info, is_respeaker = find_device_fn(device, allow_fallback_default=allow_any_mic)
        else:
            dev_idx, dev_info, is_respeaker = find_audio_input_device(device, allow_fallback_default=allow_any_mic)
        max_ch = int(dev_info["max_input_channels"])
        rec_channels = channels or max_ch
        if rec_channels > max_ch:
            raise RuntimeError(f"Requested {rec_channels} channels > device max {max_ch}")
        sr = sample_rate

        if input_stream_factory is None:
            import sounddevice as sd

            stream_cls = sd.RawInputStream
        else:
            stream_cls = input_stream_factory

        if ctrl_factory is not None:
            ctrl = ctrl_factory()
        else:
            ctrl = XVF3800Control.connect() if is_respeaker else None
        gain_telemetry = None
        if ctrl is None:
            if not status_json:
                print("[INFO] XVF3800 USB control channel not found — recording in audio-only mode.", file=sys.stderr)
        else:
            ver = ctrl.read("VERSION")
            bld = ctrl.read("BLD_MSG")
            gain_telemetry = ctrl.read_gain_telemetry()
            if not status_json:
                print(f"[XVF3800] VERSION={ver} BUILD={bld} | Audio='{dev_info['name']}' ch={rec_channels} sr={sr}")

        bus = LiveMeetingBus(cfg.bus_dir, hub_url=cfg.hub_url, hub_token=cfg.hub_token)
        bus.start_session(
            session_id=stem,
            title=safe_name,
            device=dev_info["name"],
            channels=rec_channels,
            speakers_config=speakers,
            project_hint=project_hint,
        )

        ring_buf = RingAudioBuffer(sample_rate=sr, max_seconds=180.0)
        embedder = SenkoCoreMLEmbedder(lazy=True) if live_embedder else None
        if embedder is not None:
            embedder.warmup_async()

        tagger = LiveSpeakerTagger(
            max_speakers=speakers,
            embed_fn=(embedder.embed if embedder is not None else None),
            audio_buffer=ring_buf,
        )

        stt_bridge: SubprocessSTTBridge | None = None
        live_turns_count = 0

        def on_stt_event(ev: LiveTranscriptEvent) -> None:
            nonlocal live_turns_count
            if ev.kind == "partial":
                hint = tagger.tag_partial_doa(ev.t0, ev.t1)
                emit(
                    {
                        "event": "live_partial",
                        "utterance_id": ev.utterance_id,
                        "t0": round(ev.t0, 2),
                        "t1": round(ev.t1, 2),
                        "speaker_id": hint["speaker_id"],
                        "speaker": hint["speaker"],
                        "angle_deg": hint["angle_deg"],
                        "overlap": hint["overlap"],
                        "text": ev.text,
                    }
                )
            elif ev.kind == "final":
                tag = tagger.tag_utterance(ev.t0, ev.t1, ev.text)
                turn = bus.append_turn(
                    t0=ev.t0,
                    t1=ev.t1,
                    speaker_id=tag["speaker_id"],
                    speaker=tag["speaker"],
                    text=ev.text,
                    angle_deg=tag["angle_deg"],
                    confidence=tag["confidence"],
                    overlap=tag["overlap"],
                    mode=tag["mode"],
                    speakers_meta=tagger.speakers_meta(),
                )
                if tag.get("renamed_to"):
                    bus.rename_speaker(tag["speaker_id"], tag["renamed_to"])
                with live_jsonl_path.open("a", encoding="utf-8") as lfp:
                    lfp.write(json.dumps(turn, ensure_ascii=False) + "\n")
                    lfp.flush()
                live_turns_count += 1
                emit({"event": "live_turn", **turn})
                if not status_json:
                    ang = f" ({tag['angle_deg']}°)" if tag["angle_deg"] is not None else ""
                    print(f"\n  [{turn['t0']:5.1f}s] {turn['speaker']}{ang}: {turn['text']}", flush=True)

        def on_stt_stderr(line: str) -> None:
            print(f"[STT] {line}", file=sys.stderr, flush=True)

        live_stt_status = "disabled"
        stt_failure: str | None = None
        if live_stt:
            try:
                stt_bridge = create_stt_bridge(
                    cfg, stt_cmd=stt_cmd, language=lang,
                    on_event=on_stt_event, on_stderr=on_stt_stderr,
                )
                if stt_bridge is not None:
                    stt_bridge.start()
                    live_stt_status = "running"
                else:
                    live_stt_status = "unavailable"
            except (OSError, ValueError):
                live_stt_status = "failed"
                stt_failure = "adapter_start_failed"
                stt_bridge = None
        live_stt_active = live_stt_status == "running"
        stt_adapter = stt_bridge.adapter if stt_bridge is not None else None
        def publish_stt_state() -> None:
            # A failed status mirror must not interrupt PCM capture/cleanup.
            try:
                bus.heartbeat(live_stt_status=live_stt_status)
            except OSError:
                print("[WARNING] Could not write live caption status to the context bus.", file=sys.stderr, flush=True)

        publish_stt_state()
        if live_stt_status in ("failed", "unavailable"):
            emit({"event": "warning", "code": "stt_unavailable", "live_stt_status": live_stt_status,
                  "message": "Live captions unavailable; recording audio without live captions."})
            if not status_json:
                print("[WARNING] Live captions unavailable; recording audio without live captions.", file=sys.stderr, flush=True)

        def check_stt_health() -> None:
            nonlocal live_stt_status, stt_failure
            if live_stt_status != "running" or stt_bridge is None:
                return
            reason = stt_bridge.failure_reason()
            if reason is None:
                return
            stt_failure = reason
            live_stt_status = "failed"
            publish_stt_state()
            emit({"event": "warning", "code": "stt_unavailable", "live_stt_status": live_stt_status,
                  "message": "Live captions stopped unexpectedly; audio recording continues."})
            if not status_json:
                print("[WARNING] Live captions stopped unexpectedly; audio recording continues.", file=sys.stderr, flush=True)

        stop_event = threading.Event()
        defer_postprocess = False
        prev_sigint = None
        prev_sigterm = None
        prev_sigusr1 = None
        has_sigusr1 = hasattr(signal, "SIGUSR1")
        in_main_thread = threading.current_thread() is threading.main_thread()

        def _handle_sig(_sig, _frame):
            stop_event.set()

        def _handle_sleep_seal(_sig, _frame):
            nonlocal defer_postprocess, stop_reason
            defer_postprocess = True
            stop_reason = "system_sleep"
            stop_event.set()

        if in_main_thread:
            prev_sigint = signal.signal(signal.SIGINT, _handle_sig)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
            if has_sigusr1:
                prev_sigusr1 = signal.signal(signal.SIGUSR1, _handle_sleep_seal)

        audio_q: queue.Queue[bytes] = queue.Queue()
        stream_closed = threading.Event()
        accepted_frames = 0
        late_callbacks = 0
        audio_input_overflows = 0
        clock_lock = threading.Lock()
        clock_frames = 0
        clock_mono = time.monotonic()
        started_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        wall_fn = wall_time_fn or time.time
        t_start = time.monotonic()
        last_audio_ts = t_start
        doa_count = 0
        doa_errors = 0
        last_frame: dict[str, Any] = {}
        last_rms = 0.0
        max_peak = 0.0
        clipped_chunks = 0
        zero_warned = False
        silent_since: float | None = None
        silence_warned = False
        disk_warned = disk_status.status == "warn"
        stt_drop_warned = False
        usb_doa_lost = threading.Event()
        aux_dead_since: float | None = None
        rate_win_mono = t_start
        rate_win_frames = 0
        rate_runaway_since: float | None = None
        eff_max_rate = (
            max_realtime_rate_ratio
            if max_realtime_rate_ratio is not None
            else (1.45 if input_stream_factory is None else 0.0)
        )
        sleep_gap_sec: float | None = None
        storage_error: str | None = None
        stop_reason: str = "normal"

        def _stt_dropped() -> int:
            return stt_bridge.dropped_chunks if stt_bridge is not None else 0

        retry_cmd = build_retry_diarize_command(
            meta_path,
            doa_path=(doa_path if ctrl is not None else None),
            speakers=speakers,
            transcribe=(transcribe or True),
            language=lang,
        )

        def _build_manifest(
            writer_obj: SegmentedWavWriter,
            *,
            storage_status: str,
            diarization_status: str,
            error_msg: str | None = None,
            diar_error: str | None = None,
            json_out: str | None = None,
            txt_out: str | None = None,
        ) -> dict[str, Any]:
            segs = writer_obj.segments
            wav_dur = writer_obj.total_frames / sr
            last_doa_t = last_frame.get("t_sec", 0.0) if last_frame else 0.0
            drift = abs(wav_dur - last_doa_t) if doa_count else None
            now_str = datetime.now().astimezone().isoformat(timespec="seconds")
            return {
                "schema_version": 2,
                "session_id": stem,
                "title": safe_name,
                "language": lang,
                "storage_status": storage_status,
                "diarization_status": diarization_status,
                "recorder_pid": os.getpid() if storage_status == "recording" else None,
                "diarization_pid": os.getpid() if diarization_status == "running" else None,
                "stop_reason": stop_reason,
                "sleep_gap_sec": sleep_gap_sec,
                "error": error_msg,
                "diarization_error": diar_error,
                "retry_command": retry_cmd,
                "wav": segs[0].path if segs else None,
                "segments": [s.to_dict() for s in segs],
                "segment_count": len(segs),
                "total_frames": writer_obj.total_frames,
                "accepted_frames": accepted_frames,
                "late_audio_callbacks": late_callbacks,
                "audio_input_overflows": audio_input_overflows,
                "wav_duration_sec": round(wav_dur, 3),
                "channels": rec_channels,
                "sample_rate": sr,
                "sample_width": 2,
                "max_segment_sec": float(segment_sec),
                "max_segment_bytes": int(writer_obj.max_segment_bytes),
                "doa_jsonl": str(doa_path) if (doa_count or ctrl is not None) else None,
                "live_jsonl": str(live_jsonl_path) if live_turns_count else None,
                "diarized_json": json_out,
                "diarized_txt": txt_out,
                "device": dev_info["name"],
                "audio_peak": round(max_peak, 5),
                "clipped_chunks": clipped_chunks,
                "gain_telemetry": gain_telemetry,
                "doa_frames": doa_count,
                "doa_errors": doa_errors,
                "doa_clock_source": "audio_sample_clock",
                "clock_drift_sec": round(drift, 3) if drift is not None else None,
                "live_stt": live_stt_active,
                "live_stt_status": live_stt_status,
                "live_stt_failure": stt_failure,
                "stt_adapter": stt_adapter,
                "live_stt_dropped_chunks": _stt_dropped(),
                "live_turns": live_turns_count,
                "live_speakers": tagger.speakers_meta(),
                "started_at": started_iso,
                "updated_at": now_str,
                "recorded_at": now_str,
            }

        writer_holder: list[SegmentedWavWriter] = []

        def _on_segment_rotate(closed_seg: SegmentRecord, new_seg: SegmentRecord) -> None:
            if writer_holder:
                atomic_write_json(
                    meta_path,
                    _build_manifest(
                        writer_holder[0],
                        storage_status="recording",
                        diarization_status="pending" if auto_diarize else "skipped",
                    ),
                )
            emit(
                {
                    "event": "segment_rotated",
                    "session_id": stem,
                    "closed_segment": closed_seg.to_dict(),
                    "active_segment": new_seg.to_dict(),
                    "segment_index": new_seg.index,
                }
            )
            if not status_json:
                print(
                    f"\n[SEGMENT] Closed part {closed_seg.index:03d} ({closed_seg.frames / sr:.1f}s) -> opened part {new_seg.index:03d}",
                    file=sys.stderr,
                    flush=True,
                )

        make_writer = writer_factory or SegmentedWavWriter
        writer = make_writer(
            target_dir,
            stem,
            channels=rec_channels,
            sample_rate=sr,
            sample_width=2,
            max_segment_sec=segment_sec,
            max_segment_bytes=max_segment_bytes,
            on_rotate=_on_segment_rotate,
        )
        writer_holder.append(writer)
        first_wav = writer.segments[0].path

        atomic_write_json(
            meta_path,
            _build_manifest(
                writer,
                storage_status="recording",
                diarization_status="pending" if auto_diarize else "skipped",
            ),
        )

        if disk_warned:
            free_mb = round(disk_status.free_bytes / (1024 * 1024), 1)
            emit({"event": "warning", "code": "low_disk", "free_mb": free_mb, "message": f"Low disk space: {free_mb} MiB free."})

        def _audio_clock_sec(now_mono: float) -> float:
            with clock_lock:
                frames_snap = clock_frames
                anchor_mono = clock_mono
            if frames_snap <= 0:
                return max(0.0, now_mono - t_start)
            interp = max(0.0, min(0.25, now_mono - anchor_mono))
            return (frames_snap / sr) + interp

        def audio_cb(indata, frames, _time_info, status):
            nonlocal accepted_frames, late_callbacks, audio_input_overflows, clock_frames, clock_mono
            if status:
                audio_input_overflows += 1
                if not status_json:
                    print(f"\n[AUDIO STATUS] {status}", file=sys.stderr)
            if stream_closed.is_set():
                late_callbacks += 1
                return
            raw = bytes(indata)
            accepted_frames += len(raw) // (2 * rec_channels)
            with clock_lock:
                clock_frames = accepted_frames
                clock_mono = time.monotonic()
            audio_q.put(raw)

        def doa_loop():
            nonlocal doa_count, doa_errors, last_frame
            if ctrl is None:
                return
            base_interval = 1.0 / doa_hz
            consec_errors = 0
            usb_warned = False
            with doa_path.open("w", encoding="utf-8") as fp:
                while not stop_event.is_set():
                    t0 = time.monotonic()
                    try:
                        fr = ctrl.poll_frame(_audio_clock_sec(t0))
                        fp.write(json.dumps(fr, ensure_ascii=False) + "\n")
                        tagger.add_doa_frame(fr)
                        doa_count += 1
                        consec_errors = 0
                        usb_doa_lost.clear()
                        last_frame = fr
                        if doa_count % doa_hz == 0:
                            fp.flush()
                    except Exception as exc:
                        doa_errors += 1
                        consec_errors += 1
                        if doa_errors <= 5 and not status_json:
                            print(f"\n[DOA WARN] {exc}", file=sys.stderr)
                        if consec_errors >= doa_hz and not usb_warned:
                            usb_warned = True
                            usb_doa_lost.set()
                            emit(
                                {
                                    "event": "warning",
                                    "code": "usb_doa_disconnected",
                                    "doa_errors": doa_errors,
                                    "message": "USB DoA telemetry disconnected; checking audio device integrity.",
                                }
                            )
                    cur_interval = 1.0 if consec_errors >= doa_hz else base_interval
                    sleep_s = cur_interval - (time.monotonic() - t0)
                    if sleep_s > 0:
                        stop_event.wait(timeout=sleep_s)

        doa_thread = threading.Thread(target=doa_loop, daemon=True)
        if not status_json:
            print(
                f"Recording started: {first_wav} "
                f"(segment_sec={segment_sec:.0f}s, live_stt={'ON' if live_stt_active else 'OFF'}, "
                f"speakers={'auto' if speakers == 0 else speakers})"
            )
            print(f"Session manifest: {meta_path}")
            print(f"Live context bus: {cfg.bus_dir}")
            print("Press Ctrl+C to stop.")

        emit(
            {
                "event": "started",
                "session_id": stem,
                "meta": str(meta_path),
                "wav": str(first_wav),
                "doa_jsonl": str(doa_path) if ctrl is not None else None,
                "bus_dir": str(cfg.bus_dir),
                "channels": rec_channels,
                "sample_rate": sr,
                "max_segment_sec": float(segment_sec),
                "max_segment_bytes": int(writer.max_segment_bytes),
                "device": dev_info["name"],
                "live_stt": live_stt_active,
                "live_stt_status": live_stt_status,
                "live_stt_failure": stt_failure,
                "stt_adapter": stt_adapter,
                "speakers_config": speakers,
            }
        )

        try:
            with stream_cls(
                samplerate=sr,
                channels=rec_channels,
                dtype="int16",
                device=dev_idx,
                blocksize=int(sr * 0.1),
                callback=audio_cb,
            ) as stream:
                t_start = time.monotonic()
                prev_mono = t_start
                prev_wall = wall_fn()
                rate_win_mono = t_start
                rate_win_frames = 0
                last_audio_ts = t_start
                doa_thread.start()
                last_hud = 0.0
                last_hb = 0.0
                last_disk_check = t_start
                last_ckpt = t_start
                while not stop_event.is_set():
                    try:
                        chunk = audio_q.get(timeout=0.2)
                        chunk_ts = time.monotonic()
                        last_audio_ts = chunk_ts
                        ch0_bytes, last_rms, pk = extract_ch0_s16le(chunk, rec_channels)

                        # Detect silent macOS CoreAudio fallback after USB unplug:
                        # when a multi-ch USB device is pulled, CoreAudio may reroute to a 1ch 48kHz mic
                        # (aux channels 1..N-1 become all-zero while sample rate jumps ~3x real-time).
                        if usb_doa_lost.is_set() and rec_channels > 1:
                            arr_all = np.frombuffer(chunk, dtype="<i2").reshape(-1, rec_channels)
                            if int(np.max(np.abs(arr_all[:, 1:]))) == 0:
                                if aux_dead_since is None:
                                    aux_dead_since = chunk_ts
                                elif (chunk_ts - aux_dead_since) >= 1.5:
                                    storage_error = (
                                        "USB microphone disconnected (CoreAudio fell back to mono/silent aux channels); "
                                        "recording sealed safely before corruption."
                                    )
                                    stop_reason = "audio_device_disconnected"
                                    stop_event.set()
                                    break
                            else:
                                aux_dead_since = None

                        if eff_max_rate > 0.0:
                            rate_win_frames += len(chunk) // (2 * rec_channels)
                            win_dt = chunk_ts - rate_win_mono
                            if win_dt >= 1.0:
                                rate_ratio = (rate_win_frames / sr) / win_dt
                                rate_win_mono = chunk_ts
                                rate_win_frames = 0
                                if rate_ratio >= eff_max_rate:
                                    if rate_runaway_since is None:
                                        rate_runaway_since = chunk_ts
                                    elif (chunk_ts - rate_runaway_since) >= 2.0:
                                        storage_error = (
                                            f"Audio clock runaway detected ({rate_ratio:.2f}x real-time, "
                                            "likely CoreAudio device fallback after unplug); recording sealed safely."
                                        )
                                        stop_reason = "audio_device_disconnected"
                                        stop_event.set()
                                        break
                                else:
                                    rate_runaway_since = None

                        writer.write_frames(chunk)
                        if pk > max_peak:
                            max_peak = pk
                        if pk >= 0.995:
                            clipped_chunks += 1
                        if pk < 1e-4:
                            if silent_since is None:
                                silent_since = chunk_ts
                            elif (
                                sustained_silence_sec > 0
                                and not silence_warned
                                and (chunk_ts - silent_since) >= sustained_silence_sec
                            ):
                                silence_warned = True
                                emit(
                                    {
                                        "event": "warning",
                                        "code": "sustained_silence",
                                        "silent_sec": round(chunk_ts - silent_since, 1),
                                        "message": "Sustained silence detected; check physical Mute button or microphone input.",
                                    }
                                )
                        else:
                            silent_since = None
                            if silence_warned:
                                silence_warned = False
                                emit(
                                    {
                                        "event": "info",
                                        "code": "audio_resumed",
                                        "message": "Audio input signal resumed.",
                                    }
                                )
                        if ch0_bytes:
                            ring_buf.append_s16le(ch0_bytes)
                            if stt_bridge is not None and live_stt_status == "running":
                                stt_bridge.feed_s16le(ch0_bytes)
                                dropped = stt_bridge.dropped_chunks
                                if dropped > 0 and not stt_drop_warned:
                                    stt_drop_warned = True
                                    emit(
                                        {
                                            "event": "warning",
                                            "code": "stt_backpressure",
                                            "stt_dropped_chunks": dropped,
                                            "message": f"Live STT lagged and dropped {dropped} caption chunk(s); raw WAV recording is unaffected.",
                                        }
                                    )
                    except queue.Empty:
                        pass
                    except Exception as exc:
                        storage_error = f"WAV write failed: {exc}"
                        stop_reason = "storage_error"
                        stop_event.set()
                        break

                    now = time.monotonic()
                    check_stt_health()
                    now_wall = wall_fn()
                    wall_jump = (now_wall - prev_wall) - (now - prev_mono)
                    prev_wall = now_wall
                    prev_mono = now
                    if sleep_jump_sec > 0 and wall_jump >= sleep_jump_sec:
                        sleep_gap_sec = round(wall_jump, 1)
                        stop_reason = "system_sleep_wake"
                        defer_postprocess = True
                        storage_error = (
                            f"System sleep detected ({sleep_gap_sec}s wall-clock jump); "
                            "recording sealed safely up to sleep."
                        )
                        emit(
                            {
                                "event": "warning",
                                "code": "system_sleep_wake",
                                "sleep_gap_sec": sleep_gap_sec,
                                "message": storage_error,
                            }
                        )
                        stop_event.set()
                        break

                    elapsed = now - t_start
                    if not zero_warned and elapsed >= 2.5 and max_peak == 0.0:
                        zero_warned = True
                        if not status_json:
                            print(
                                "\n[WARN] Audio input is completely silent (0.0). Check microphone permissions.",
                                file=sys.stderr,
                            )

                    if audio_stall_sec > 0 and (now - last_audio_ts) >= audio_stall_sec:
                        storage_error = (
                            f"Audio stream stalled for {now - last_audio_ts:.1f}s "
                            "(device disconnected or system slept)."
                        )
                        stop_reason = "audio_device_disconnected"
                        stop_event.set()
                        break

                    if hasattr(stream, "active") and stream.active is False and not stop_event.is_set():
                        storage_error = "Audio input stream became inactive unexpectedly."
                        stop_reason = "audio_device_disconnected"
                        stop_event.set()
                        break

                    if now - last_disk_check >= disk_check_interval_sec:
                        last_disk_check = now
                        ds = check_disk_space(
                            target_dir,
                            min_free_bytes=min_free_bytes,
                            warn_free_bytes=warn_free_bytes,
                            disk_usage_fn=disk_usage_fn,
                        )
                        free_mb = round(ds.free_bytes / (1024 * 1024), 1)
                        if ds.status == "critical":
                            stop_reason = "low_disk"
                            storage_error = f"Stopped early due to low disk space ({free_mb} MiB remaining)."
                            emit({"event": "warning", "code": "low_disk_stop", "free_mb": free_mb, "message": storage_error})
                            stop_event.set()
                            break
                        if ds.status == "warn" and not disk_warned:
                            disk_warned = True
                            emit({"event": "warning", "code": "low_disk", "free_mb": free_mb, "message": f"Low disk space: {free_mb} MiB free."})

                    if manifest_checkpoint_sec > 0 and (now - last_ckpt) >= manifest_checkpoint_sec:
                        last_ckpt = now
                        atomic_write_json(
                            meta_path,
                            _build_manifest(
                                writer,
                                storage_status="recording",
                                diarization_status="pending" if auto_diarize else "skipped",
                            ),
                        )

                    if duration and elapsed >= duration:
                        stop_event.set()
                    if now - last_hb >= 5.0:
                        last_hb = now
                        bus.heartbeat(
                            speakers=tagger.speakers_meta(),
                            doa_deg=last_frame.get("doa_deg") if last_frame else None,
                            stt_dropped_chunks=_stt_dropped(),
                        )
                    if now - last_hud >= 0.5:
                        last_hud = now
                        stt_dropped = _stt_dropped()
                        if status_json:
                            emit(
                                {
                                    "event": "tick",
                                    "elapsed": round(elapsed, 1),
                                    "rms": round(last_rms, 4),
                                    "peak": round(max_peak, 4),
                                    "clip_warning": clipped_chunks >= 5,
                                    "doa_deg": last_frame.get("doa_deg") if last_frame else None,
                                    "speech": bool(last_frame.get("speech")) if last_frame else False,
                                    "overlap": bool(last_frame.get("overlap")) if last_frame else False,
                                    "doa_rows": doa_count,
                                    "live_turns": live_turns_count,
                                    "detected_speakers": len(tagger.speakers_meta()),
                                    "zero_warning": zero_warned,
                                    "silence_warning": silence_warned,
                                    "segment_index": writer.current_segment_index,
                                    "disk_warning": disk_warned,
                                    "stt_dropped_chunks": stt_dropped,
                                    "live_stt_status": live_stt_status,
                                    "audio_input_overflows": audio_input_overflows,
                                }
                            )
                        else:
                            doa_str = (
                                f"DoA={last_frame.get('doa_deg', '-'):>3}° "
                                f"VAD={'ON ' if last_frame.get('speech') else 'off'} "
                                f"OVL={'YES' if last_frame.get('overlap') else 'no '}"
                                if last_frame
                                else "DoA=none"
                            )
                            drop_str = f" | stt_drop={stt_dropped}" if stt_dropped else ""
                            print(
                                f"\r  [REC {elapsed:6.1f}s P{writer.current_segment_index:02d}] RMS={last_rms:.4f} | {doa_str} | turns={live_turns_count}{drop_str}",
                                end="",
                                flush=True,
                            )

            # Input stream is now stopped (all callbacks completed); reject any late callback,
            # then drain every accepted chunk before sealing the WAV in finally.
            stream_closed.set()
            if storage_error is None:
                while True:
                    try:
                        chunk = audio_q.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        writer.write_frames(chunk)
                    except Exception as exc:
                        storage_error = f"WAV drain write failed: {exc}"
                        stop_reason = "storage_error"
                        break
                    ch0_bytes, _, _ = extract_ch0_s16le(chunk, rec_channels)
                    if ch0_bytes:
                        ring_buf.append_s16le(ch0_bytes)
                        if stt_bridge is not None and live_stt_status == "running":
                            stt_bridge.feed_s16le(ch0_bytes)
        except Exception as exc:
            if storage_error is None:
                storage_error = f"Audio capture failed: {exc}"
                stop_reason = "audio_error"
        finally:
            stop_event.set()
            stream_closed.set()
            if in_main_thread:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if has_sigusr1 and prev_sigusr1 is not None:
                    signal.signal(signal.SIGUSR1, prev_sigusr1)
            try:
                writer.close(status="partial_error" if stop_reason == "storage_error" else "closed")
            except Exception as exc:
                if storage_error is None:
                    storage_error = f"WAV close failed: {exc}"
                    stop_reason = "storage_error"
            if doa_thread.is_alive():
                doa_thread.join(timeout=2.0)
            if ctrl is not None:
                ctrl.close()
            check_stt_health()
            if stt_bridge is not None:
                stt_bridge.stop(drain_timeout_sec=6.0)
            if live_stt_status == "running":
                live_stt_status = "ended"
                publish_stt_state()
            if embedder is not None:
                embedder.close()

        wav_dur = writer.total_frames / sr
        final_storage_status = "partial_error" if stop_reason == "storage_error" else "saved"
        initial_diar_status = "pending" if auto_diarize else "skipped"
        meta = _build_manifest(
            writer,
            storage_status=final_storage_status,
            diarization_status=initial_diar_status,
            error_msg=storage_error,
        )
        atomic_write_json(meta_path, meta)

        if storage_error is not None:
            bus.set_status("error", error=storage_error, stt_dropped_chunks=_stt_dropped())
            bus.close()
            emit(
                {
                    "event": "error",
                    "code": stop_reason,
                    "storage_status": final_storage_status,
                    "storage_saved": final_storage_status == "saved",
                    "session_id": stem,
                    "meta": str(meta_path),
                    "wav": str(first_wav),
                    "segment_count": len(writer.segments),
                    "wav_duration_sec": round(wav_dur, 1),
                    "stt_dropped_chunks": _stt_dropped(),
                    "retry_command": retry_cmd,
                    "message": storage_error,
                }
            )
            if not status_json:
                print(f"\n[ERROR] {storage_error}\nSaved manifest: {meta_path}\nRetry: {retry_cmd}", file=sys.stderr)
            return 1

        txt_out = None
        json_out = None
        if auto_diarize and not defer_postprocess:
            atomic_write_json(
                meta_path,
                _build_manifest(
                    writer,
                    storage_status="saved",
                    diarization_status="running",
                ),
            )
            bus.set_status("postprocessing")
            emit(
                {
                    "event": "diarizing",
                    "session_id": stem,
                    "meta": str(meta_path),
                    "wav": str(first_wav),
                    "segment_count": len(writer.segments),
                    "wav_duration_sec": round(wav_dur, 1),
                }
            )
            try:
                run_diarize = diarize_fn or run_offline_diarization
                res = run_diarize(
                    meta_path,
                    doa_path=doa_path if doa_count else None,
                    channel=0,
                    speakers=speakers,
                    transcribe=transcribe,
                    language=lang,
                    cfg=cfg,
                )
                json_out = res.get("json_out")
                txt_out = res.get("txt_out")
                atomic_write_json(
                    meta_path,
                    _build_manifest(
                        writer,
                        storage_status="saved",
                        diarization_status="completed",
                        json_out=json_out,
                        txt_out=txt_out,
                    ),
                )
            except Exception as exc:
                atomic_write_json(
                    meta_path,
                    _build_manifest(
                        writer,
                        storage_status="saved",
                        diarization_status="failed",
                        diar_error=str(exc),
                    ),
                )
                bus.set_status("ended", error=f"Postprocessing failed: {exc}")
                bus.close()
                emit(
                    {
                        "event": "error",
                        "code": "postprocess_failed",
                        "storage_status": "saved",
                        "storage_saved": True,
                        "session_id": stem,
                        "meta": str(meta_path),
                        "wav": str(first_wav),
                        "retry_command": retry_cmd,
                        "message": f"Postprocessing failed (audio saved): {exc}",
                    }
                )
                if not status_json:
                    print(
                        f"\n[ERROR] Postprocessing failed (audio saved safely): {exc}\nRetry: {retry_cmd}",
                        file=sys.stderr,
                    )
                return 1

        bus.set_status(
            "ended",
            canonical_txt=txt_out,
            canonical_json=json_out,
            stt_dropped_chunks=_stt_dropped(),
        )
        bus.close()
        final_diar_status = (
            "pending"
            if (auto_diarize and defer_postprocess)
            else ("completed" if auto_diarize else "skipped")
        )
        emit(
            {
                "event": "done",
                "session_id": stem,
                "meta": str(meta_path),
                "wav": str(first_wav),
                "segment_count": len(writer.segments),
                "segments": [s.to_dict() for s in writer.segments],
                "storage_status": "saved",
                "diarization_status": final_diar_status,
                "stop_reason": stop_reason,
                "deferred_postprocess": defer_postprocess,
                "retry_command": retry_cmd if defer_postprocess else None,
                "doa_jsonl": str(doa_path) if doa_count else None,
                "live_jsonl": str(live_jsonl_path) if live_turns_count else None,
                "diarized_json": json_out,
                "diarized_txt": txt_out,
                "wav_duration_sec": round(wav_dur, 1),
                "audio_peak": round(max_peak, 5),
                "clipped_chunks": clipped_chunks,
                "doa_frames": doa_count,
                "live_turns": live_turns_count,
                "live_stt_status": live_stt_status,
                "stt_dropped_chunks": _stt_dropped(),
                "audio_input_overflows": audio_input_overflows,
            }
        )
        return 0
    finally:
        lock.release()
