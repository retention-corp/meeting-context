"""Unified single-capture recorder: XVF3800 6ch WAV + 25Hz DoA + live STT adapter + LiveSpeakerTagger + Bus."""
from __future__ import annotations

import json
import queue
import signal
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .bus import LiveMeetingBus
from .config import AppConfig, load_config
from .live_stt import LiveTranscriptEvent, SubprocessSTTBridge, create_stt_bridge
from .live_tagger import LiveSpeakerTagger, RingAudioBuffer, SenkoCoreMLEmbedder
from .offline_diarize import run_offline_diarization
from .xvf3800 import XVF3800Control, find_audio_input_device


def inspect_system(device: str | None = None, cfg: AppConfig | None = None) -> dict[str, Any]:
    """Check XVF3800 audio/USB hardware, gain telemetry, CrispASR live STT, and bus status."""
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
    cfg: AppConfig | None = None,
) -> int:
    """Record multi-channel WAV + 25Hz DoA while streaming live speaker-tagged turns to the bus."""
    import sounddevice as sd

    cfg = cfg or load_config()
    lang = language or cfg.language

    dev_idx, dev_info, is_respeaker = find_audio_input_device(device, allow_fallback_default=allow_any_mic)
    max_ch = int(dev_info["max_input_channels"])
    rec_channels = channels or max_ch
    if rec_channels > max_ch:
        raise RuntimeError(f"Requested {rec_channels} channels > device max {max_ch}")
    sr = sample_rate

    target_dir = (out_dir or cfg.recordings_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = name.replace("/", "-").replace(" ", "-").strip() or "meeting"
    stem = f"{stamp}_{safe_name}"
    wav_path = target_dir / f"{stem}.wav"
    doa_path = target_dir / f"{stem}.doa.jsonl"
    live_jsonl_path = target_dir / f"{stem}.live.jsonl"
    meta_path = target_dir / f"{stem}.meta.json"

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

    def emit(obj: dict[str, Any]) -> None:
        if status_json:
            print(json.dumps(obj, ensure_ascii=False), flush=True)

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

    if live_stt:
        stt_bridge = create_stt_bridge(
            cfg,
            stt_cmd=stt_cmd,
            language=lang,
            on_event=on_stt_event,
            on_stderr=on_stt_stderr,
        )
    live_stt_active = stt_bridge is not None
    stt_adapter = stt_bridge.adapter if stt_bridge is not None else None
    if stt_bridge is not None:
        stt_bridge.start()
    elif live_stt and not status_json:
        print(
            "[INFO] No live STT command or CrispASR model found; live captions disabled (audio + DoA still recording).",
            file=sys.stderr,
        )

    stop_event = threading.Event()

    def _handle_sig(_sig, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    audio_q: queue.Queue[bytes] = queue.Queue()
    t_start = time.monotonic()
    frames_written = 0
    doa_count = 0
    doa_errors = 0
    last_frame: dict[str, Any] = {}
    last_rms = 0.0
    max_peak = 0.0
    clipped_chunks = 0
    zero_warned = False

    def audio_cb(indata, frames, _time_info, status):
        if status and not status_json:
            print(f"\n[AUDIO STATUS] {status}", file=sys.stderr)
        audio_q.put(bytes(indata))

    def doa_loop():
        nonlocal doa_count, doa_errors, last_frame
        if ctrl is None:
            return
        interval = 1.0 / doa_hz
        with doa_path.open("w", encoding="utf-8") as fp:
            while not stop_event.is_set():
                t0 = time.monotonic()
                try:
                    fr = ctrl.poll_frame(t0 - t_start)
                    fp.write(json.dumps(fr, ensure_ascii=False) + "\n")
                    tagger.add_doa_frame(fr)
                    doa_count += 1
                    last_frame = fr
                    if doa_count % doa_hz == 0:
                        fp.flush()
                except Exception as exc:
                    doa_errors += 1
                    if doa_errors <= 5 and not status_json:
                        print(f"\n[DOA WARN] {exc}", file=sys.stderr)
                sleep_s = interval - (time.monotonic() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)

    doa_thread = threading.Thread(target=doa_loop, daemon=True)
    if not status_json:
        print(
            f"Recording started: {wav_path} "
            f"(live_stt={'ON' if live_stt_active else 'OFF'}, "
            f"speakers={'auto' if speakers == 0 else speakers})"
        )
        print(f"Live context bus: {cfg.bus_dir}")
        print("Press Ctrl+C to stop.")

    emit(
        {
            "event": "started",
            "session_id": stem,
            "wav": str(wav_path),
            "doa_jsonl": str(doa_path) if ctrl is not None else None,
            "bus_dir": str(cfg.bus_dir),
            "channels": rec_channels,
            "sample_rate": sr,
            "device": dev_info["name"],
            "live_stt": live_stt_active,
            "stt_adapter": stt_adapter,
            "speakers_config": speakers,
        }
    )

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(rec_channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        with sd.RawInputStream(
            samplerate=sr,
            channels=rec_channels,
            dtype="int16",
            device=dev_idx,
            blocksize=int(sr * 0.1),
            callback=audio_cb,
        ):
            t_start = time.monotonic()
            doa_thread.start()
            last_hud = 0.0
            last_hb = 0.0
            while not stop_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.2)
                    wf.writeframes(chunk)
                    frames_written += len(chunk) // (2 * rec_channels)
                    ch0_bytes, last_rms, pk = extract_ch0_s16le(chunk, rec_channels)
                    if pk > max_peak:
                        max_peak = pk
                    if pk >= 0.995:
                        clipped_chunks += 1
                    if ch0_bytes:
                        ring_buf.append_s16le(ch0_bytes)
                        if stt_bridge is not None:
                            stt_bridge.feed_s16le(ch0_bytes)
                except queue.Empty:
                    pass

                now = time.monotonic()
                elapsed = now - t_start
                if not zero_warned and elapsed >= 2.5 and max_peak == 0.0:
                    zero_warned = True
                    if not status_json:
                        print(
                            "\n[WARN] Audio input is completely silent (0.0). Check microphone permissions.",
                            file=sys.stderr,
                        )
                if duration and elapsed >= duration:
                    stop_event.set()
                if now - last_hb >= 5.0:
                    last_hb = now
                    bus.heartbeat(
                        speakers=tagger.speakers_meta(),
                        doa_deg=last_frame.get("doa_deg") if last_frame else None,
                    )
                if now - last_hud >= 0.5:
                    last_hud = now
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
                        print(
                            f"\r  [REC {elapsed:6.1f}s] RMS={last_rms:.4f} | {doa_str} | turns={live_turns_count}",
                            end="",
                            flush=True,
                        )
            while not audio_q.empty():
                chunk = audio_q.get_nowait()
                wf.writeframes(chunk)
                frames_written += len(chunk) // (2 * rec_channels)
                ch0_bytes, _, _ = extract_ch0_s16le(chunk, rec_channels)
                if ch0_bytes:
                    ring_buf.append_s16le(ch0_bytes)
                    if stt_bridge is not None:
                        stt_bridge.feed_s16le(ch0_bytes)

    doa_thread.join(timeout=2.0)
    if ctrl is not None:
        ctrl.close()
    if stt_bridge is not None:
        stt_bridge.stop(drain_timeout_sec=6.0)

    wav_dur = frames_written / sr
    last_doa_t = last_frame.get("t_sec", 0.0) if last_frame else 0.0
    drift = abs(wav_dur - last_doa_t) if doa_count else None
    meta = {
        "session_id": stem,
        "wav": str(wav_path),
        "doa_jsonl": str(doa_path) if doa_count else None,
        "live_jsonl": str(live_jsonl_path) if live_turns_count else None,
        "device": dev_info["name"],
        "channels": rec_channels,
        "sample_rate": sr,
        "wav_duration_sec": round(wav_dur, 3),
        "audio_peak": round(max_peak, 5),
        "clipped_chunks": clipped_chunks,
        "gain_telemetry": gain_telemetry,
        "doa_frames": doa_count,
        "doa_errors": doa_errors,
        "clock_drift_sec": round(drift, 3) if drift is not None else None,
        "live_stt": live_stt_active,
        "stt_adapter": stt_adapter,
        "live_turns": live_turns_count,
        "live_speakers": tagger.speakers_meta(),
        "recorded_at": datetime.now().isoformat(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    txt_out = None
    json_out = None
    if auto_diarize:
        bus.set_status("postprocessing")
        emit({"event": "diarizing", "wav": str(wav_path), "wav_duration_sec": round(wav_dur, 1)})
        try:
            res = run_offline_diarization(
                wav_path,
                doa_path=doa_path if doa_count else None,
                channel=0,
                speakers=speakers,
                transcribe=transcribe,
                language=lang,
                cfg=cfg,
            )
            json_out = res.get("json_out")
            txt_out = res.get("txt_out")
        except Exception as exc:
            bus.set_status("ended")
            bus.close()
            emit({"event": "error", "message": f"Postprocessing failed: {exc}", "wav": str(wav_path)})
            return 1

    bus.set_status("ended", canonical_txt=txt_out, canonical_json=json_out)
    bus.close()
    emit(
        {
            "event": "done",
            "session_id": stem,
            "wav": str(wav_path),
            "doa_jsonl": str(doa_path) if doa_count else None,
            "live_jsonl": str(live_jsonl_path) if live_turns_count else None,
            "diarized_json": json_out,
            "diarized_txt": txt_out,
            "wav_duration_sec": round(wav_dur, 1),
            "audio_peak": round(max_peak, 5),
            "clipped_chunks": clipped_chunks,
            "doa_frames": doa_count,
            "live_turns": live_turns_count,
        }
    )
    return 0
