#!/usr/bin/env python3
"""Unified CLI for meeting-context: doctor, check, route-6ch, headroom, record, diarize, replay, hub, status, read, rename, mcp."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .bus import LiveMeetingBus, get_live_status, read_live_meeting, rename_live_speaker, serve_hub
from .config import load_config
from .doa import load_doa_frames
from .doctor import format_doctor_text, run_doctor
from .live_stt import LiveTranscriptEvent, create_stt_bridge
from .live_tagger import LiveSpeakerTagger, RingAudioBuffer, SenkoCoreMLEmbedder
from .mcp_server import main as mcp_main
from .offline_diarize import resume_pending_diarizations, run_offline_diarization
from .recorder import inspect_system, run_record
from .storage import (
    DEFAULT_MAX_SEGMENT_BYTES,
    DEFAULT_MAX_SEGMENT_SEC,
    DEFAULT_MIN_FREE_BYTES,
    list_sessions,
    reconcile_interrupted_recordings,
    recover_raw_pcm_wav,
)
from .xvf3800 import XVF3800Control


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config()
    report = run_doctor(cfg=cfg)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_doctor_text(report))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config()
    info = inspect_system(device=args.device, cfg=cfg)
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
        return 0 if info["connected"] else 1
    print("=== 1. Audio Input ===")
    if info["audio"]:
        a = info["audio"]
        print(f"  [OK] #{a['index']} {a['name']} | ch={a['channels']} sr={a['sample_rate']}")
    else:
        print(f"  [MISS] {info['audio_error']}")
    print("\n=== 2. XVF3800 USB Control ===")
    if info["usb"]:
        u = info["usb"]
        print(f"  [OK] VERSION={tuple(u['version'])} BUILD={u['build']} MICS={u['mics']}")
        print(f"  [OK] GAIN={json.dumps(u['gain'])}")
        print(f"  [OK] FRAME={json.dumps(u['frame'], ensure_ascii=False)}")
    else:
        print("  [MISS] XVF3800 USB control interface (2886:001a) not detected.")
    print("\n=== 3. Live STT & Context Bus ===")
    print(
        f"  live_stt_ready={info['live_stt_ready']} | stt_cmd={info.get('stt_cmd')} | "
        f"crispasr_bin={info['crispasr_bin']} | model={info['crispasr_model']}"
    )
    print(f"  bus_dir={info['bus_dir']} | hub_url={info['hub_url']}")
    return 0 if info["connected"] else 1


def cmd_route_6ch(args: argparse.Namespace) -> int:
    ctrl = XVF3800Control.connect()
    if ctrl is None:
        print("ERROR: XVF3800 USB device not connected.", file=sys.stderr)
        return 1
    try:
        ver = ctrl.read("VERSION")
        if tuple(ver) < (2, 1, 0):
            print(f"ERROR: 6ch routing requires v2.1.0+ firmware (found {ver}).", file=sys.stderr)
            return 2
        if args.preset == "beams-and-raw":
            mapping = {
                "AUDIO_MGR_OP_L": [6, 3],
                "AUDIO_MGR_OP_R": [6, 0],
                "AUDIO_MGR_OP_CH3": [6, 1],
                "AUDIO_MGR_OP_CH4": [1, 0],
                "AUDIO_MGR_OP_CH5": [1, 1],
                "AUDIO_MGR_OP_CH6": [1, 2],
            }
        else:
            mapping = {
                "AUDIO_MGR_OP_L": [6, 3],
                "AUDIO_MGR_OP_R": [6, 3],
                "AUDIO_MGR_OP_CH3": [1, 0],
                "AUDIO_MGR_OP_CH4": [1, 1],
                "AUDIO_MGR_OP_CH5": [1, 2],
                "AUDIO_MGR_OP_CH6": [1, 3],
            }
        for reg, vals in mapping.items():
            ctrl.write(reg, vals)
        if args.save:
            ctrl.write("SAVE_CONFIGURATION", [1])
        print(f"Applied 6ch preset '{args.preset}' (saved={args.save}).")
        return 0
    finally:
        ctrl.close()


def cmd_headroom(args: argparse.Namespace) -> int:
    ctrl = XVF3800Control.connect()
    if ctrl is None:
        print("ERROR: XVF3800 USB device not connected.", file=sys.stderr)
        return 1
    try:
        if args.apply:
            telemetry = ctrl.apply_headroom_preset(
                desired_level=args.desired_level,
                max_gain=args.max_gain,
                save=args.save,
            )
            print("Applied AGC headroom preset:", json.dumps(telemetry))
        else:
            print("Current AGC/gain telemetry:", json.dumps(ctrl.read_gain_telemetry()))
        return 0
    finally:
        ctrl.close()


def cmd_record(args: argparse.Namespace) -> int:
    cfg = load_config()
    return run_record(
        name=args.name,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        device=args.device,
        allow_any_mic=args.allow_any_mic,
        channels=args.channels,
        sample_rate=args.sample_rate,
        doa_hz=args.doa_hz,
        duration=args.duration,
        speakers=args.speakers,
        project_hint=args.project,
        live_stt=not args.no_live_stt,
        stt_cmd=args.stt_cmd,
        live_embedder=not args.no_live_embedder,
        auto_diarize=args.auto_diarize,
        transcribe=args.transcribe,
        language=args.language,
        status_json=args.status_json,
        segment_sec=args.segment_sec,
        max_segment_bytes=args.max_segment_bytes,
        min_free_bytes=int(args.min_free_mb * 1024 * 1024),
        cfg=cfg,
    )


def cmd_diarize(args: argparse.Namespace) -> int:
    cfg = load_config()
    res = run_offline_diarization(
        Path(args.audio),
        doa_path=Path(args.doa) if args.doa else None,
        channel=args.channel,
        speakers=args.speakers,
        doa_weight=args.doa_weight,
        profiles_path=Path(args.profiles) if args.profiles else None,
        transcribe=args.transcribe,
        transcript_json=Path(args.transcript_json) if args.transcript_json else None,
        language=args.language or cfg.language,
        out_prefix=Path(args.out_prefix) if args.out_prefix else None,
        resume=not args.no_resume,
        stitch_threshold=args.stitch_threshold,
        cfg=cfg,
    )
    print(
        f"Saved: {res['json_out']} ({res['speakers']} speakers, {res['segment_count']} part(s), "
        f"{res['elapsed_seconds']}s, method={res['method']}, dropped_hallucinations={res['dropped_hallucinations']})"
    )
    if res.get("txt_out"):
        print(f"Saved: {res['txt_out']} ({len(res.get('turns') or [])} turns)")
    return 0


def cmd_recover(args: argparse.Namespace) -> int:
    cfg = load_config()
    manifest = recover_raw_pcm_wav(
        Path(args.wav),
        Path(args.out_dir),
        stem=args.stem,
        doa_path=Path(args.doa) if args.doa else None,
        segment_sec=args.segment_sec,
        max_segment_bytes=args.max_segment_bytes,
        channels=args.channels,
        sample_rate=args.sample_rate,
        sample_width=args.sample_width,
        verify_sha256=not args.no_verify_sha256,
        language=args.language or cfg.language,
    )
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        rec = manifest["recovery"]
        print(
            f"Recovered {manifest['segment_count']} valid WAV part(s) "
            f"({manifest['wav_duration_sec']}s, {rec['recovered_frames']} frames, verified={rec['verified']})"
        )
        print(f"Manifest: {manifest['manifest_path']}")
        print(f"Next: {manifest['retry_command']}")
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    cfg = load_config()
    rec_dir = Path(args.recordings_dir).expanduser() if args.recordings_dir else cfg.recordings_dir
    items = list_sessions(rec_dir)
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0
    if not items:
        print(f"No sessions found in {rec_dir}")
        return 0
    for s in items:
        err_tag = f" | ERROR: {s['error']}" if s.get("error") else ""
        print(
            f"{s['session_id']} | storage={s['storage_status']} | diarization={s['diarization_status']} "
            f"| parts={s['segment_count']} | dur={s['wav_duration_sec']:.1f}s{err_tag}"
        )
    return 0


def cmd_resume_pending(args: argparse.Namespace) -> int:
    cfg = load_config()
    rec_dir = Path(args.recordings_dir).expanduser() if args.recordings_dir else cfg.recordings_dir
    report = resume_pending_diarizations(
        rec_dir,
        transcribe=not args.no_transcribe,
        language=args.language,
        dry_run=args.dry_run,
        cfg=cfg,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"Reconciled={len(report['reconciled'])} | Pending={report['pending_count']} "
            f"| Completed={len(report['completed'])} | Failed={len(report['failed'])} "
            f"| Busy={len(report['skipped_busy'])}"
        )
        for item in report["pending"]:
            print(
                f"  - {item['session_id']} ({item['storage_status']} / {item['diarization_status']}, "
                f"{item['segment_count']} part(s), {item['wav_duration_sec']:.1f}s)"
            )
    return 1 if report["failed"] else 0


def cmd_repair(args: argparse.Namespace) -> int:
    cfg = load_config()
    rec_dir = Path(args.recordings_dir).expanduser() if args.recordings_dir else cfg.recordings_dir
    reconciled = reconcile_interrupted_recordings(
        rec_dir,
        active_lock_path=cfg.bus_dir / "recorder.lock",
    )
    if args.json:
        print(json.dumps({"recordings_dir": str(rec_dir), "reconciled": reconciled}, ensure_ascii=False, indent=2))
    else:
        if not reconciled:
            print(f"No interrupted recording manifests found in {rec_dir}")
        else:
            print(f"Reconciled {len(reconciled)} interrupted recording(s):")
            for r in reconciled:
                print(f"  - {r['session_id']}: {r['storage_status']} ({r['segment_count']} part(s), {r['wav_duration_sec']:.1f}s)")
    return 0


REPLAY_SAMPLE_RATE = 16000
REPLAY_SAMPLE_WIDTH_BYTES = 2
REPLAY_CHUNK_MS = 100
REPLAY_CHUNK_BYTES = REPLAY_SAMPLE_RATE * REPLAY_SAMPLE_WIDTH_BYTES * REPLAY_CHUNK_MS // 1000


def cmd_replay(args: argparse.Namespace) -> int:
    """Replay an audio file (+ optional .doa.jsonl) through the exact live STT + LiveSpeakerTagger + Bus pipeline."""
    cfg = load_config()

    audio_path = Path(args.audio).expanduser().resolve()
    bus_dir = Path(args.bus_dir).expanduser() if args.bus_dir else cfg.bus_dir
    turns_out: list[dict] = []

    def on_ev(ev: LiveTranscriptEvent) -> None:
        if ev.kind == "final":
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
            turns_out.append(turn)
            ang = f" ({tag['angle_deg']}°)" if tag["angle_deg"] is not None else ""
            print(f"[{turn['t0']:5.1f}–{turn['t1']:5.1f}s] {turn['speaker']}{ang} [{tag['mode']}]: {turn['text']}", flush=True)

    bridge = create_stt_bridge(
        cfg,
        stt_cmd=args.stt_cmd,
        language=args.language or cfg.language,
        on_event=on_ev,
    )
    if bridge is None:
        print(
            "ERROR: No live STT adapter configured. Pass --stt-cmd (or MEETING_CONTEXT_STT_CMD) "
            "or set CRISPASR_BIN and CRISPASR_MODEL.",
            file=sys.stderr,
        )
        return 1

    bus = LiveMeetingBus(bus_dir, hub_url=(cfg.hub_url if args.push_hub else None), hub_token=cfg.hub_token)
    session_id = f"replay_{audio_path.stem}"
    bus.start_session(
        session_id=session_id,
        title=args.title or audio_path.stem,
        device="replay",
        channels=1,
        speakers_config=args.speakers,
        project_hint=args.project,
    )

    ring_buf = RingAudioBuffer(sample_rate=REPLAY_SAMPLE_RATE, max_seconds=300.0)
    embedder = None
    if not args.no_live_embedder:
        embedder = SenkoCoreMLEmbedder(lazy=True)
        embedder.warmup()

    tagger = LiveSpeakerTagger(
        max_speakers=args.speakers,
        embed_fn=(embedder.embed if embedder is not None and embedder.is_ready else None),
        audio_buffer=ring_buf,
    )
    if args.doa:
        for fr in load_doa_frames(Path(args.doa).expanduser()):
            tagger.add_doa_frame(fr)

    bridge.start()

    ff_cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
    ]
    if args.start_sec > 0:
        ff_cmd.extend(["-ss", str(args.start_sec)])
    ff_cmd.extend(["-i", str(audio_path)])
    if args.max_sec > 0:
        ff_cmd.extend(["-t", str(args.max_sec)])
    af = f"pan=mono|c0=c{args.channel},highpass=f=80"
    if args.normalize:
        af += ",dynaudnorm=f=150:g=15:p=0.9:m=15"
    ff_cmd.extend([
        "-af", af,
        "-f", "s16le", "-ar", str(REPLAY_SAMPLE_RATE), "-ac", "1", "pipe:1",
    ])
    t0 = time.monotonic()
    ff = subprocess.Popen(ff_cmd, stdout=subprocess.PIPE)
    if ff.stdout is None:
        bridge.stop()
        bus.close()
        raise RuntimeError("Failed to open ffmpeg stdout pipe.")
    while True:
        chunk = ff.stdout.read(REPLAY_CHUNK_BYTES)
        if not chunk:
            break
        ring_buf.append_s16le(chunk)
        bridge.feed_s16le(chunk, block=True)
        if args.realtime:
            time.sleep(REPLAY_CHUNK_MS / 1000.0)
    ff.wait()
    bridge.stop(drain_timeout_sec=15.0)
    if embedder is not None:
        embedder.close()
    if not args.keep_live:
        bus.set_status("ended")
    bus.close()
    elapsed = round(time.monotonic() - t0, 2)
    print(f"\nReplay finished in {elapsed}s | turns={len(turns_out)} | speakers={json.dumps(tagger.speakers_meta(), ensure_ascii=False)}")
    return 0


def cmd_hub(args: argparse.Namespace) -> int:
    cfg = load_config()
    bus_dir = Path(args.bus_dir).expanduser() if args.bus_dir else cfg.bus_dir
    token = args.token if args.token is not None else cfg.hub_token
    print(f"Serving meeting-context hub on http://{args.host}:{args.port} -> {bus_dir}", flush=True)
    serve_hub(bus_dir, host=args.host, port=args.port, token=token, freshness_sec=cfg.freshness_sec)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config()
    bus_dir = Path(args.bus_dir).expanduser() if args.bus_dir else cfg.bus_dir
    print(json.dumps(get_live_status(bus_dir, freshness_sec=cfg.freshness_sec), ensure_ascii=False, indent=2))
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    cfg = load_config()
    bus_dir = Path(args.bus_dir).expanduser() if args.bus_dir else cfg.bus_dir
    res = read_live_meeting(
        bus_dir,
        last_minutes=args.last_minutes,
        max_turns=args.max_turns,
        freshness_sec=cfg.freshness_sec,
        include_ended=not args.live_only,
        query=args.query,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_rename(args: argparse.Namespace) -> int:
    cfg = load_config()
    bus_dir = Path(args.bus_dir).expanduser() if args.bus_dir else cfg.bus_dir
    ok = rename_live_speaker(bus_dir, args.speaker_id, args.new_name)
    print(json.dumps({"ok": ok, "speaker_id": args.speaker_id, "new_name": args.new_name}, ensure_ascii=False))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="meeting-context", description="Spatial+voiceprint live diarization & multi-agent context bus")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect hardware, installed OSS tools, packages, capabilities, and assembly plan")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_chk = sub.add_parser("check", help="Inspect XVF3800 hardware, AGC telemetry, live STT, and bus")
    p_chk.add_argument("--device", default=None)
    p_chk.add_argument("--json", action="store_true")
    p_chk.set_defaults(func=cmd_check)

    p_r6 = sub.add_parser("route-6ch", help="Configure v2.1.0+ 6ch output channel routing")
    p_r6.add_argument("--preset", choices=["default-raw4", "beams-and-raw"], default="default-raw4")
    p_r6.add_argument("--save", action="store_true")
    p_r6.set_defaults(func=cmd_route_6ch)

    p_hr = sub.add_parser("headroom", help="Read or apply conservative XVF3800 AGC headroom")
    p_hr.add_argument("--apply", action="store_true")
    p_hr.add_argument("--desired-level", type=float, default=0.005)
    p_hr.add_argument("--max-gain", type=float, default=32.0)
    p_hr.add_argument("--save", action="store_true")
    p_hr.set_defaults(func=cmd_headroom)

    p_rec = sub.add_parser("record", help="Record multi-ch WAV + DoA + live STT/diarization to shared bus")
    p_rec.add_argument("--name", default="meeting")
    p_rec.add_argument("--out-dir", default=None)
    p_rec.add_argument("--device", default=None)
    p_rec.add_argument("--allow-any-mic", action="store_true")
    p_rec.add_argument("--channels", type=int, default=0)
    p_rec.add_argument("--sample-rate", type=int, default=16000)
    p_rec.add_argument("--doa-hz", type=int, default=25)
    p_rec.add_argument("--duration", type=float, default=0.0)
    p_rec.add_argument("--speakers", type=int, default=0, help="0=auto (unlimited), or exact speaker count 1..N")
    p_rec.add_argument("--project", default=None, help="Optional project hint (e.g. clients/acme)")
    p_rec.add_argument("--no-live-stt", action="store_true")
    p_rec.add_argument(
        "--stt-cmd",
        default=None,
        help="External live STT shell command reading 16kHz s16le PCM on stdin and emitting JSONL on stdout (supports {language})",
    )
    p_rec.add_argument("--no-live-embedder", action="store_true")
    p_rec.add_argument("--auto-diarize", action="store_true")
    p_rec.add_argument("--transcribe", action="store_true")
    p_rec.add_argument("--language", default=None)
    p_rec.add_argument("--segment-sec", type=float, default=DEFAULT_MAX_SEGMENT_SEC, help="Rotate WAV segment every N seconds (default 3600)")
    p_rec.add_argument("--max-segment-bytes", type=int, default=DEFAULT_MAX_SEGMENT_BYTES, help="Hard byte cap per WAV segment strictly below 4 GiB RIFF limit")
    p_rec.add_argument("--min-free-mb", type=float, default=DEFAULT_MIN_FREE_BYTES / (1024 * 1024), help="Minimum free disk space in MiB before stopping gracefully")
    p_rec.add_argument("--status-json", action="store_true")
    p_rec.set_defaults(func=cmd_record)

    p_dia = sub.add_parser("diarize", help="Run canonical offline Track-2 diarization + optional Whisper on a WAV or .meta.json manifest")
    p_dia.add_argument("audio")
    p_dia.add_argument("--doa", default=None)
    p_dia.add_argument("--channel", type=int, default=0)
    p_dia.add_argument("--speakers", type=int, default=0, help="0=auto (unlimited), or exact 1..N")
    p_dia.add_argument("--doa-weight", type=float, default=0.25)
    p_dia.add_argument("--profiles", default=None)
    p_dia.add_argument("--transcribe", action="store_true")
    p_dia.add_argument(
        "--transcript-json",
        default=None,
        help="External word-timestamp transcript JSON (whisper.cpp -ojf, Soniox, Deepgram, WhisperX) to align against diarization",
    )
    p_dia.add_argument("--language", default=None)
    p_dia.add_argument("--out-prefix", default=None)
    p_dia.add_argument("--resume", action="store_true", default=True, help="Reuse completed segment checkpoints (default: on)")
    p_dia.add_argument("--no-resume", action="store_true", help="Re-run all segments from scratch")
    p_dia.add_argument("--stitch-threshold", type=float, default=0.62, help="CAM++ cosine threshold for cross-segment speaker matching")
    p_dia.set_defaults(func=cmd_diarize)

    p_rcv = sub.add_parser("recover", help="Non-destructively recover an overflowed (4 GiB+) or truncated-header WAV into valid segmented WAVs")
    p_rcv.add_argument("wav")
    p_rcv.add_argument("--out-dir", required=True)
    p_rcv.add_argument("--stem", default=None)
    p_rcv.add_argument("--doa", default=None)
    p_rcv.add_argument("--segment-sec", type=float, default=DEFAULT_MAX_SEGMENT_SEC)
    p_rcv.add_argument("--max-segment-bytes", type=int, default=DEFAULT_MAX_SEGMENT_BYTES)
    p_rcv.add_argument("--channels", type=int, default=None)
    p_rcv.add_argument("--sample-rate", type=int, default=None)
    p_rcv.add_argument("--sample-width", type=int, default=None)
    p_rcv.add_argument("--language", default=None)
    p_rcv.add_argument("--no-verify-sha256", action="store_true")
    p_rcv.add_argument("--json", action="store_true")
    p_rcv.set_defaults(func=cmd_recover)

    p_ses = sub.add_parser("sessions", help="List recordings as unified logical sessions with storage and diarization status")
    p_ses.add_argument("--recordings-dir", default=None)
    p_ses.add_argument("--json", action="store_true")
    p_ses.set_defaults(func=cmd_sessions)

    p_res = sub.add_parser("resume-pending", help="Reconcile interrupted sessions and resume pending/failed offline diarizations")
    p_res.add_argument("--recordings-dir", default=None)
    p_res.add_argument("--language", default=None)
    p_res.add_argument("--no-transcribe", action="store_true")
    p_res.add_argument("--dry-run", action="store_true")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=cmd_resume_pending)

    p_rep_s = sub.add_parser("repair", help="Reconcile manifests left in 'recording' state after SIGKILL or power loss")
    p_rep_s.add_argument("--recordings-dir", default=None)
    p_rep_s.add_argument("--json", action="store_true")
    p_rep_s.set_defaults(func=cmd_repair)

    p_rep = sub.add_parser("replay", help="Replay audio file through live STT + live speaker tagger + bus")
    p_rep.add_argument("audio")
    p_rep.add_argument("--doa", default=None)
    p_rep.add_argument("--channel", type=int, default=0)
    p_rep.add_argument("--speakers", type=int, default=0)
    p_rep.add_argument("--start-sec", type=float, default=0.0)
    p_rep.add_argument("--max-sec", type=float, default=0.0)
    p_rep.add_argument("--normalize", action="store_true")
    p_rep.add_argument("--title", default=None)
    p_rep.add_argument("--project", default=None)
    p_rep.add_argument("--language", default=None)
    p_rep.add_argument(
        "--stt-cmd",
        default=None,
        help="External live STT shell command reading 16kHz s16le PCM on stdin and emitting JSONL on stdout (supports {language})",
    )
    p_rep.add_argument("--bus-dir", default=None)
    p_rep.add_argument("--no-live-embedder", action="store_true")
    p_rep.add_argument("--realtime", action="store_true")
    p_rep.add_argument("--push-hub", action="store_true")
    p_rep.add_argument("--keep-live", action="store_true")
    p_rep.set_defaults(func=cmd_replay)

    p_hub = sub.add_parser("hub", help="Serve HTTP receiver mirroring remote live pushes into local bus_dir")
    p_hub.add_argument("--host", default="127.0.0.1")
    p_hub.add_argument("--port", type=int, default=18765)
    p_hub.add_argument("--bus-dir", default=None)
    p_hub.add_argument("--token", default=None)
    p_hub.set_defaults(func=cmd_hub)

    p_st = sub.add_parser("status", help="Show live meeting bus status")
    p_st.add_argument("--bus-dir", default=None)
    p_st.set_defaults(func=cmd_status)

    p_rd = sub.add_parser("read", help="Read recent or matching live meeting turns")
    p_rd.add_argument("--bus-dir", default=None)
    p_rd.add_argument("--last-minutes", type=float, default=5.0)
    p_rd.add_argument("--max-turns", type=int, default=60)
    p_rd.add_argument("--query", default=None)
    p_rd.add_argument("--live-only", action="store_true")
    p_rd.set_defaults(func=cmd_read)

    p_rn = sub.add_parser("rename", help="Rename a speaker in the current live session")
    p_rn.add_argument("speaker_id")
    p_rn.add_argument("new_name")
    p_rn.add_argument("--bus-dir", default=None)
    p_rn.set_defaults(func=cmd_rename)

    p_mcp = sub.add_parser("mcp", help="Run standalone stdio MCP server")
    p_mcp.set_defaults(func=lambda _a: mcp_main())

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
