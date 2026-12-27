from __future__ import annotations

import dataclasses
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from meeting_context.bus import (
    LiveMeetingBus,
    get_live_status,
    read_live_meeting,
    serve_hub,
)
from meeting_context.cli import main as cli_main
from meeting_context.config import AppConfig, load_config
from meeting_context.doa import align_doa_clock_to_audio, circular_distance_norm, circular_stats_deg
from meeting_context.doctor import TOOL_REGISTRY, run_doctor
from meeting_context.hallucination import is_hallucination_text
from meeting_context.live_stt import (
    CrispASRStreamBridge,
    LiveTranscriptEvent,
    SubprocessSTTBridge,
    create_stt_bridge,
    parse_stt_event,
)
from meeting_context.live_tagger import LiveSpeakerTagger, RingAudioBuffer, detect_checkin_name
from meeting_context.mcp_server import handle_request
from meeting_context.offline_diarize import (
    align_words_to_diarization,
    format_mmss,
    fuse_acoustic_and_doa,
    load_external_transcript_words,
    reconstruct_whisper_words,
    resume_pending_diarizations,
    run_offline_diarization,
    slice_doa_frames,
    stitch_segment_speakers,
)
from meeting_context.recorder import run_record
from meeting_context.storage import (
    RIFF_MAX_DATA_BYTES,
    RecorderAlreadyRunningError,
    RecorderLock,
    SegmentedWavWriter,
    allocate_unique_stem,
    inspect_wav_header,
    list_sessions,
    probe_writable_dir,
    reconcile_interrupted_recordings,
    recover_raw_pcm_wav,
    sanitize_session_name,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_embed_worker(conn):
    """One healthy answer, then a sudden native-worker exit."""
    import os
    conn.send(("ready", None))
    conn.recv()
    conn.send(("embedding", np.ones(192, dtype=np.float32)))
    conn.recv()
    os._exit(11)


def test_live_embedder_worker_crash_degrades_without_killing_recorder():
    from meeting_context.live_tagger import SenkoCoreMLEmbedder
    embedder = SenkoCoreMLEmbedder(lazy=True, worker_target=_fake_embed_worker)
    try:
        assert embedder.warmup()
        clip = np.ones(16000, dtype=np.float32)
        assert embedder.embed(clip).shape == (192,)
        assert embedder.embed(clip) is None
        assert embedder.embed(clip) is None
        assert not embedder.is_ready
    finally:
        embedder.close()


def _hung_embed_worker(conn):
    conn.send(("ready", None))
    conn.recv()
    time.sleep(10)


def test_live_embedder_worker_timeout_degrades_without_stalling_recorder():
    from meeting_context.live_tagger import SenkoCoreMLEmbedder
    embedder = SenkoCoreMLEmbedder(lazy=True, worker_target=_hung_embed_worker,
                                 request_timeout_sec=0.1)
    try:
        assert embedder.warmup()
        started = time.monotonic()
        assert embedder.embed(np.ones(16000, dtype=np.float32)) is None
        assert time.monotonic() - started < 2.0
        assert not embedder.is_ready
    finally:
        embedder.close()


def _hung_before_receiving_embed_worker(conn):
    conn.send(("ready", None))
    time.sleep(10)


def test_live_embedder_timeout_includes_blocked_large_pcm_send():
    from meeting_context.live_tagger import SenkoCoreMLEmbedder
    embedder = SenkoCoreMLEmbedder(lazy=True, worker_target=_hung_before_receiving_embed_worker,
                                 request_timeout_sec=0.1)
    try:
        assert embedder.warmup()
        started = time.monotonic()
        assert embedder.embed(np.ones(16000 * 30, dtype=np.float32)) is None
        assert time.monotonic() - started < 2.0
        assert not embedder.is_ready
    finally:
        embedder.close()


def test_circular_wraparound():
    mean_deg, r = circular_stats_deg([355.0, 358.0, 2.0, 5.0])
    assert mean_deg is not None
    assert circular_distance_norm(mean_deg, 0.0) < 0.01
    assert r > 0.99


def test_hallucination_filtering_and_boundary_word_alignment():
    whisper_sample = {
        "transcription": [
            {"offsets": {"from": 0, "to": 1800}, "text": " 한 안녕하세요 김철수입니다", "tokens": []},
            {"offsets": {"from": 8500, "to": 10000}, "text": " 안녕하세요 두번째입니다", "tokens": []},
            {"offsets": {"from": 19000, "to": 20000}, "text": " 반복 테스트 문장입니다", "tokens": []},
            {"offsets": {"from": 20000, "to": 21000}, "text": " 반복 테스트 문장입니다", "tokens": []},
            {"offsets": {"from": 21000, "to": 22000}, "text": " 반복 테스트 문장입니다", "tokens": []},
            {"offsets": {"from": 22000, "to": 22500}, "text": " 시청해 주셔서 감사합니다", "tokens": []},
        ]
    }
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", encoding="utf-8") as f:
        json.dump(whisper_sample, f, ensure_ascii=False)
        f.flush()
        words, dropped = reconstruct_whisper_words(Path(f.name))

    assert dropped == 4, f"Expected 4 hallucination segments dropped, got {dropped}"
    assert all("반복" not in w["text"] and "시청해" not in w["text"] for w in words)

    diar_segs = [
        {"start": 0.9, "end": 4.0, "speaker": "SPEAKER_01"},
        {"start": 9.8, "end": 14.0, "speaker": "SPEAKER_02"},
    ]
    turns = align_words_to_diarization(words, diar_segs, {})
    assert all(t["speaker"] != "UNKNOWN" for t in turns), f"Unexpected UNKNOWN in turns: {turns}"
    assert turns[0]["speaker"] == "SPEAKER_01"
    assert turns[-1]["speaker"] == "SPEAKER_02"


def test_ring_audio_buffer_wraparound():
    buf = RingAudioBuffer(sample_rate=100, max_seconds=2.0)
    ramp = np.arange(300, dtype=np.float32)
    buf.append_float32(ramp[:150])
    buf.append_float32(ramp[150:])
    assert abs(buf.duration_sec - 3.0) < 1e-6
    sl = buf.slice_seconds(1.5, 2.5)
    assert sl is not None and len(sl) == 100
    assert float(sl[0]) == 150.0 and float(sl[-1]) == 249.0


def test_live_tagger_unlimited_9_speakers_and_short_doa_rescue():
    rng = np.random.default_rng(123)
    vecs = []
    for _ in range(9):
        v = rng.normal(size=192).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)

    tagger = LiveSpeakerTagger(max_speakers=0, doa_weight=0.30)
    t = 0.0
    assigned_first = []
    for idx in range(9):
        ang = (idx * 40) % 360
        for step in range(8):
            tagger.add_doa_frame({"t_sec": t + step * 0.2, "doa_deg": ang, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False})
        res = tagger.tag_utterance(t, t + 1.8, f"안녕하세요 화자{idx+1} 발화입니다", embedding=vecs[idx])
        assigned_first.append(res["speaker_id"])
        t += 2.2

    assert len(set(assigned_first)) == 9, f"Expected 9 distinct speakers, got {assigned_first}"
    assert len(tagger.speakers_meta()) == 9

    ang7 = 6 * 40
    for step in range(4):
        tagger.add_doa_frame({"t_sec": t + step * 0.1, "doa_deg": ang7 + 2, "speech": True, "spenergy": [400.0, 0.0, 0.0, 400.0], "overlap": False})
    short_res = tagger.tag_utterance(t, t + 0.5, "네 맞아요", embedding=None)
    assert short_res["speaker_id"] == assigned_first[6], f"Short DoA rescue failed: {short_res} vs {assigned_first[6]}"


def test_live_tagger_fixed_speaker_cap_and_checkin_name():
    rng = np.random.default_rng(9)
    v1 = rng.normal(size=192).astype(np.float32); v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=192).astype(np.float32); v2 /= np.linalg.norm(v2)
    v3 = rng.normal(size=192).astype(np.float32); v3 /= np.linalg.norm(v3)

    tagger = LiveSpeakerTagger(max_speakers=2, enable_checkin_names=True)
    r1 = tagger.tag_utterance(1.0, 3.0, "안녕하세요 저는 김철수입니다.", embedding=v1)
    r2 = tagger.tag_utterance(4.0, 6.0, "반갑습니다 이영희입니다.", embedding=v2)
    r3 = tagger.tag_utterance(7.0, 9.0, "세번째 목소리지만 2명 고정 모드", embedding=v3)

    assert r1["speaker"] == "김철수"
    assert r2["speaker"] == "이영희"
    assert len(tagger.speakers_meta()) == 2
    assert r3["speaker_id"] == "UNKNOWN" and r3["mode"] == "unknown_speaker_cap"
    assert detect_checkin_name("저는 오늘 회의 진행합니다") is None


def test_stt_jsonl_event_parser():
    p = parse_stt_event({"type": "partial", "utterance_id": 1, "text": "지금 테스트", "t0": 1.2, "t1": 2.4})
    assert p is not None and p.kind == "partial" and p.t0 == 1.2 and p.t1 == 2.4
    f = parse_stt_event({"type": "final", "utterance_id": 1, "text": "지금 테스트 중입니다.", "t0": 1.2, "t1": 3.0})
    assert f is not None and f.kind == "final" and f.utterance_id == 1
    s = parse_stt_event({"type": "silence", "t": 4.0})
    assert s is not None and s.kind == "silence"


def test_bus_freshness_hub_push_and_mcp(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        local_dir = Path(td) / "local_bus"
        hub_dir = Path(td) / "hub_bus"
        # Wait for an actual loopback bind even on a slow hosted runner.
        from http.server import ThreadingHTTPServer

        ready = threading.Event()
        servers = []

        def listen(address, handler):
            server = ThreadingHTTPServer(address, handler)
            servers.append(server)
            ready.set()
            return server

        # HTTPServer does a reverse lookup before serve_forever. Keep the
        # actual socket and HTTP exchange independent of runner DNS.
        monkeypatch.setattr("socket.getfqdn", lambda host="": host or "localhost")
        monkeypatch.setattr("meeting_context.bus.ThreadingHTTPServer", listen)
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        token = "test-secret-token"

        t = threading.Thread(
            target=serve_hub,
            kwargs={"bus_dir": hub_dir, "host": "127.0.0.1", "port": 0, "token": token},
            daemon=True,
        )
        t.start()
        assert ready.wait(5)
        server = servers[0]
        port = server.server_port

        bus = LiveMeetingBus(local_dir, hub_url=f"http://127.0.0.1:{port}", hub_token=token)
        bus.start_session(session_id="s1", title="product-sync", project_hint="clients/acme")
        bus.append_turn(
            t0=2.0,
            t1=5.0,
            speaker_id="SPEAKER_01",
            speaker="SPEAKER_01",
            angle_deg=42.0,
            confidence=0.91,
            text="지난번 견적서 단가가 그대로인지 확인 부탁드립니다.",
            speakers_meta={"SPEAKER_01": {"label": "SPEAKER_01", "seat_deg": 42.0, "R": 0.98, "turns": 1}},
        )
        bus.rename_speaker("SPEAKER_01", "김대표")
        bus.close()  # drains the FIFO through the rename event
        server.shutdown()
        t.join(timeout=5)
        assert not t.is_alive()

        # Verify hub received the mirrored live meeting & rename
        hub_status = get_live_status(hub_dir, freshness_sec=60)
        assert hub_status["active"] is True
        assert hub_status["speakers"]["SPEAKER_01"]["label"] == "김대표"

        hub_read = read_live_meeting(hub_dir, query="견적서")
        assert len(hub_read["turns"]) == 1
        assert hub_read["turns"][0]["speaker"] == "김대표"

        # Verify MCP server over hub_dir
        monkeypatch.setenv("MEETING_CONTEXT_BUS_DIR", str(hub_dir))
        init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "meeting-context"
        list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [x["name"] for x in list_resp["result"]["tools"]]
        assert "live_meeting_read" in tool_names and "live_meeting_rename_speaker" in tool_names

        call_resp = handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "live_meeting_read", "arguments": {"last_minutes": 5}}}
        )
        parsed = json.loads(call_resp["result"]["content"][0]["text"])
        assert parsed["active"] is True and parsed["turns"][0]["speaker"] == "김대표"

        # Verify staleness blocks active flag (0-token idle gate!)
        meta_path = hub_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["updated_at"] = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        stale_status = get_live_status(hub_dir, freshness_sec=60)
        assert stale_status["active"] is False and stale_status["stale"] is True


def test_stationary_and_motion_guard_offline():
    rng = np.random.default_rng(42)
    c0 = rng.normal(size=192); c0 /= np.linalg.norm(c0)
    c1 = rng.normal(size=192); c1 /= np.linalg.norm(c1)
    subsegs = [(i * 2.0, i * 2.0 + 1.8) for i in range(10)]
    embs = np.stack([(c0 if i % 2 == 0 else c1) + rng.normal(scale=0.05, size=192) for i in range(10)])
    labels = np.array([i % 2 for i in range(10)])
    walking_doa = [
        {"t_sec": t * 0.2, "doa_deg": int((t * 47) % 360), "speech": True, "spenergy": [0.3, 0.0, 0.0, 0.3], "overlap": False}
        for t in range(120)
    ]
    fused, meta = fuse_acoustic_and_doa(subsegs, embs, labels, walking_doa)
    assert meta["doa_mode"] == "disabled_motion_or_sparse_doa"
    assert np.array_equal(fused, labels)


def test_config_defaults_to_auto_language_and_supports_stt_cmd(monkeypatch, tmp_path):
    monkeypatch.delenv("MEETING_CONTEXT_LANGUAGE", raising=False)
    monkeypatch.delenv("MEETING_CONTEXT_STT_CMD", raising=False)
    cfg = load_config(config_path=tmp_path / "missing.json")
    assert cfg.language == "auto"
    assert cfg.stt_cmd is None

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"language": "ja", "stt_cmd": "my-stt --lang {language}"}),
        encoding="utf-8",
    )
    cfg2 = load_config(config_path=cfg_file)
    assert cfg2.language == "ja"
    assert cfg2.stt_cmd == "my-stt --lang {language}"

    monkeypatch.setenv("MEETING_CONTEXT_STT_CMD", "env-stt --lang {language}")
    cfg3 = load_config(config_path=cfg_file)
    assert cfg3.stt_cmd == "env-stt --lang {language}"


def test_doctor_schema_capabilities_and_assembly_plan(tmp_path):
    base_cfg = AppConfig(
        bus_dir=tmp_path / "bus",
        recordings_dir=tmp_path / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin="/usr/local/bin/crispasr",
        crispasr_model="/models/cohere.gguf",
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli="/usr/local/bin/whisper-cli",
        whisper_model="/models/ggml-large-v3-turbo.bin",
        freshness_sec=60,
        stt_cmd=None,
    )

    all_tools_ok = {name: {"available": True, "path": f"/bin/{name}"} for name in TOOL_REGISTRY}
    full_report = run_doctor(
        cfg=base_cfg,
        probe_platform_fn=lambda: {"os": "Darwin", "arch": "arm64", "python": "3.12.0"},
        probe_hardware_fn=lambda: {
            "respeaker_audio": True,
            "respeaker_usb": True,
            "input_devices_count": 2,
            "default_input": "reSpeaker XVF3800",
        },
        probe_tools_fn=lambda _c: all_tools_ok,
        probe_packages_fn=lambda: {"numpy": True, "sounddevice": True, "usb": True, "senko": True},
    )
    assert set(full_report.keys()) == {
        "platform", "hardware", "tools", "python_packages",
        "models", "bus", "capabilities", "assembly_plan",
    }
    assert set(full_report["tools"].keys()) == set(TOOL_REGISTRY.keys())
    assert all(full_report["capabilities"].values())
    assert full_report["assembly_plan"] == []

    # Partial setup: no crispasr/senko/libusb, but whisperlivekit is installed
    partial_cfg = AppConfig(
        bus_dir=tmp_path / "bus",
        recordings_dir=tmp_path / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    partial_tools = {name: {"available": False, "path": None} for name in TOOL_REGISTRY}
    partial_tools["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    partial_tools["whisperlivekit"] = {"available": True, "path": "/usr/bin/whisperlivekit-server"}
    partial_report = run_doctor(
        cfg=partial_cfg,
        probe_platform_fn=lambda: {"os": "Linux", "arch": "x86_64", "python": "3.12.0"},
        probe_hardware_fn=lambda: {
            "respeaker_audio": True,
            "respeaker_usb": False,
            "input_devices_count": 1,
            "default_input": "reSpeaker XVF3800",
        },
        probe_tools_fn=lambda _c: partial_tools,
        probe_packages_fn=lambda: {"numpy": True, "sounddevice": True, "usb": False, "senko": False},
    )
    caps = partial_report["capabilities"]
    assert caps["live_stt"] is False
    assert caps["live_voiceprints"] is False
    assert caps["spatial_6ch_doa"] is False
    assert caps["offline_diarize"] is False
    assert caps["offline_whisper"] is False
    assert caps["generic_mic_fallback"] is True

    missing_keys = {item["missing"] for item in partial_report["assembly_plan"]}
    assert {"live_stt", "senko", "whisper-cli", "respeaker_usb_stack"}.issubset(missing_keys)
    stt_hint = next(item for item in partial_report["assembly_plan"] if item["missing"] == "live_stt")
    assert "whisperlivekit" in stt_hint["compose"] and "--stt-cmd" in stt_hint["compose"]
    plan_text = json.dumps(partial_report["assembly_plan"]).lower()
    assert "pkm" not in plan_text and "obsidian" not in plan_text

    # Setting stt_cmd enables live_stt even without crispasr
    cmd_cfg = AppConfig(**{**partial_cfg.__dict__, "stt_cmd": "custom-stt --lang {language}"})
    cmd_report = run_doctor(
        cfg=cmd_cfg,
        probe_platform_fn=lambda: {"os": "Linux", "arch": "x86_64", "python": "3.12.0"},
        probe_hardware_fn=lambda: {
            "respeaker_audio": False,
            "respeaker_usb": False,
            "input_devices_count": 1,
            "default_input": "Built-in Mic",
        },
        probe_tools_fn=lambda _c: partial_tools,
        probe_packages_fn=lambda: {"numpy": True, "sounddevice": True, "usb": False, "senko": False},
    )
    assert cmd_report["capabilities"]["live_stt"] is True


def test_external_stt_cmd_adapter_streams_pcm_into_tagger_and_bus(tmp_path):
    # Tiny external STT script reading 16kHz s16le PCM on stdin and emitting JSONL on stdout
    stt_script = tmp_path / "mock_stt.py"
    stt_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "lang = sys.argv[sys.argv.index('--lang') + 1] if '--lang' in sys.argv else 'missing'",
                "total = 0",
                "while True:",
                "    chunk = sys.stdin.buffer.read(3200)",
                "    if not chunk:",
                "        break",
                "    total += len(chunk)",
                "print(json.dumps({'type': 'partial', 'utterance_id': 1, 't0': 0.0, 't1': 0.8, 'text': 'Hi, I am', 'lang': lang, 'bytes': total}), flush=True)",
                "print(json.dumps({'type': 'final', 'utterance_id': 1, 't0': 0.0, 't1': 1.6, 'text': \"Hi, I'm Alice.\"}), flush=True)",
                "print(json.dumps({'type': 'final', 'utterance_id': 2, 't0': 2.0, 't1': 3.5, 'text': 'ご視聴ありがとうございました'}), flush=True)",
                "print(json.dumps({'type': 'final', 'utterance_id': 3, 't0': 4.0, 't1': 5.8, 'text': 'Let us review the Q4 budget.'}), flush=True)",
                "print(json.dumps({'type': 'silence', 't': 6.0}), flush=True)",
            ]
        ),
        encoding="utf-8",
    )

    bus_dir = tmp_path / "bus"
    bus = LiveMeetingBus(bus_dir)
    bus.start_session(session_id="ext_test", title="adapter-test")
    ring_buf = RingAudioBuffer(sample_rate=16000, max_seconds=30.0)
    tagger = LiveSpeakerTagger(max_speakers=0, audio_buffer=ring_buf)
    for step in range(10):
        tagger.add_doa_frame({"t_sec": step * 0.2, "doa_deg": 30, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False})
    for step in range(20, 30):
        tagger.add_doa_frame({"t_sec": step * 0.2, "doa_deg": 180, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False})

    partials: list[LiveTranscriptEvent] = []
    silences: list[LiveTranscriptEvent] = []

    def on_ev(ev: LiveTranscriptEvent) -> None:
        if ev.kind == "partial":
            partials.append(ev)
        elif ev.kind == "silence":
            silences.append(ev)
        elif ev.kind == "final":
            tag = tagger.tag_utterance(ev.t0, ev.t1, ev.text)
            bus.append_turn(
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

    cfg = AppConfig(
        bus_dir=bus_dir,
        recordings_dir=tmp_path,
        hub_url=None,
        hub_token=None,
        crispasr_bin="/nonexistent/crispasr",
        crispasr_model="/nonexistent/model.gguf",
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    stt_cmd = shlex.join([sys.executable, str(stt_script)]) + " --lang {language}"
    bridge = create_stt_bridge(cfg, stt_cmd=stt_cmd, language="ja", on_event=on_ev)
    assert isinstance(bridge, SubprocessSTTBridge)
    assert bridge.adapter == "command"

    bridge.start()
    pcm_chunk = np.zeros(1600, dtype="<i2").tobytes()  # 100ms of 16kHz s16le mono
    for _ in range(4):
        ring_buf.append_s16le(pcm_chunk)
        bridge.feed_s16le(pcm_chunk, block=True)
    rc = bridge.stop(drain_timeout_sec=5.0)
    bus.close()

    assert rc == 0
    assert len(partials) == 1
    assert partials[0].raw["lang"] == "ja"
    assert partials[0].raw["bytes"] == len(pcm_chunk) * 4
    assert len(silences) == 1

    reading = read_live_meeting(bus_dir, last_minutes=0)
    assert len(reading["turns"]) == 2
    assert reading["turns"][0]["speaker"] == "SPEAKER_01"
    assert reading["turns"][0]["text"] == "Hi, I'm Alice."
    assert reading["turns"][1]["speaker_id"] == "SPEAKER_02"
    assert reading["turns"][1]["text"] == "Let us review the Q4 budget."
    assert "untrusted speech data" in reading["notice"].lower()


def test_crispasr_bridge_defaults_to_auto_language():
    crisp = CrispASRStreamBridge(crispasr_bin="/bin/crispasr", model_path="/m.gguf")
    cmd = crisp.build_command()
    assert cmd[cmd.index("-l") + 1] == "auto"


def test_load_external_transcript_words_supports_soniox_and_generic_json(tmp_path):
    soniox_like = tmp_path / "soniox.json"
    soniox_like.write_text(
        json.dumps(
            {
                "tokens": [
                    {"start_ms": 1000, "end_ms": 1500, "text": "Hello"},
                    {"start_ms": 1500, "end_ms": 2100, "text": "world"},
                ]
            }
        ),
        encoding="utf-8",
    )
    words, dropped = load_external_transcript_words(soniox_like)
    assert dropped == 0
    assert words == [
        {"start": 1.0, "end": 1.5, "text": "Hello"},
        {"start": 1.5, "end": 2.1, "text": "world"},
    ]

    generic = tmp_path / "generic.json"
    generic.write_text(
        json.dumps({"words": [{"start": 3.0, "end": 3.4, "word": "Done"}]}),
        encoding="utf-8",
    )
    words2, _ = load_external_transcript_words(generic)
    assert words2 == [{"start": 3.0, "end": 3.4, "text": "Done"}]


def test_multilingual_hallucination_patterns_and_cjk_loops():
    hallucinations = [
        "Thanks for watching!",
        "Subtitles by Amara.org",
        "시청해 주셔서 감사합니다",
        "ご視聴ありがとうございました",
        "字幕制作",
        "感谢观看，请订阅",
        "Untertitel von Beispiel",
        "Vielen Dank fürs Zuschauen!",
        "Sous-titres réalisés par la communauté",
        "Merci d'avoir regardé cette vidéo",
        "Subtítulos por ejemplo",
        "Gracias por ver el video",
        "네 네 네 네",
        "yes yes yes yes",
        "ありがとうございますありがとうございますありがとうございます",
        "はいはいはいはい",
        "谢谢，谢谢，谢谢，谢谢",
        "没关系没关系没关系",
    ]
    for sample in hallucinations:
        assert is_hallucination_text(sample) is True, f"Expected hallucination: {sample!r}"

    legitimate = [
        "Let's ship the release on Friday.",
        "오늘 안건은 세 가지입니다.",
        "はい、分かりました。",
        "この動画の字幕を確認しましょう。",
        "今日の会議では進捗を確認します。",
        "谢谢谢谢",
        "我们检查一下视频字幕。",
        "我们今天讨论产品路线图。",
        "Wir treffen uns morgen um zehn Uhr.",
        "Nous validons le plan cette semaine.",
        "Revisamos los resultados del trimestre.",
    ]
    for sample in legitimate:
        assert is_hallucination_text(sample) is False, f"False positive hallucination: {sample!r}"


def test_multilingual_checkin_name_extraction_and_stop_words():
    positives = [
        ("Hi, I'm Alice.", "Alice"),
        ("My name is Bob.", "Bob"),
        ("This is Charlie speaking.", "Charlie"),
        ("안녕하세요 저는 김철수입니다.", "김철수"),
        ("이영희예요.", "이영희"),
        ("私は田中です。よろしくお願いします。", "田中"),
        ("はじめまして、佐藤と申します。", "佐藤"),
        ("私はアリスです。", "アリス"),
        ("大家好，我是王明。", "王明"),
        ("你好，我叫李华", "李华"),
        ("Hallo, ich bin Lukas.", "Lukas"),
        ("Mein Name ist Müller.", "Müller"),
        ("Bonjour, je m'appelle Sophie.", "Sophie"),
        ("Je suis Marc.", "Marc"),
        ("Hola, soy Carlos.", "Carlos"),
        ("Me llamo Lucía.", "Lucía"),
    ]
    for text, expected in positives:
        assert detect_checkin_name(text) == expected, f"Failed for {text!r}: got {detect_checkin_name(text)!r}"

    negatives = [
        "I'm Ready to start.",
        "This is Good news.",
        "저는 오늘 회의 진행합니다.",
        "私は担当です。",
        "私は大丈夫です。",
        "会議の確認です。",
        "我是今天",
        "我是负责产品的。",
        "Ich bin Bereit.",
        "Ich bin Entwickler.",
        "Je suis Prêt.",
        "Je suis Responsable.",
        "Soy Listo.",
        "Soy Responsable.",
    ]
    for text in negatives:
        assert detect_checkin_name(text) is None, f"Expected stop-word rejection for {text!r}"


def test_hooks_zero_token_idle_and_live_english_output(tmp_path):
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to verify integration hooks"

    claude_hook = REPO_ROOT / "integrations" / "claude-code-hook.mjs"
    agy_hook = REPO_ROOT / "integrations" / "antigravity-hook.mjs"
    bus_dir = tmp_path / "bus"
    bus_dir.mkdir()

    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "MEETING_CONTEXT_BUS_DIR": str(bus_dir),
        "MEETING_CONTEXT_FRESHNESS_SEC": "60",
    }

    # 1) Idle -> 0-token output
    res_cc_idle = subprocess.run([node_bin, str(claude_hook)], input="{}", text=True, capture_output=True, env=env, check=True)
    assert res_cc_idle.stdout == ""

    res_agy_idle = subprocess.run([node_bin, str(agy_hook)], input="{}", text=True, capture_output=True, env=env, check=True)
    assert json.loads(res_agy_idle.stdout) == {}

    # 2) Live session with multilingual turn -> English wrapper + UTF-8 transcript verbatim, no PKM tools
    bus = LiveMeetingBus(bus_dir)
    bus.start_session(session_id="hook_s1", title="global-sync", project_hint="team/core")
    bus.append_turn(
        t0=3.0,
        t1=5.5,
        speaker_id="SPEAKER_01",
        speaker="田中",
        angle_deg=90.0,
        text="プロジェクトの進捗を確認します。",
    )
    bus.close()

    res_cc_live = subprocess.run([node_bin, str(claude_hook)], input="{}", text=True, capture_output=True, env=env, check=True)
    cc_payload = json.loads(res_cc_live.stdout)
    cc_ctx = cc_payload["hookSpecificOutput"]["additionalContext"]
    assert "[LIVE MEETING ACTIVE]" in cc_ctx
    assert "プロジェクトの進捗を確認します。" in cc_ctx
    assert "live_meeting_read" in cc_ctx
    assert "pkm" not in cc_ctx.lower()

    agy_stdin = json.dumps({"conversationId": f"conv-{tmp_path.name}", "lastUserInput": "What was decided?"})
    res_agy_live = subprocess.run([node_bin, str(agy_hook)], input=agy_stdin, text=True, capture_output=True, env=env, check=True)
    agy_payload = json.loads(res_agy_live.stdout)
    agy_ctx = agy_payload["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[LIVE MEETING ACTIVE]" in agy_ctx
    assert "プロジェクトの進捗を確認します。" in agy_ctx
    assert "live_meeting_read" in agy_ctx
    assert "pkm" not in agy_ctx.lower()
    assert "실시간" not in agy_ctx

    res_agy_dedupe = subprocess.run([node_bin, str(agy_hook)], input=agy_stdin, text=True, capture_output=True, env=env, check=True)
    assert json.loads(res_agy_dedupe.stdout) == {}

    meta_path = bus_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    res_agy_after_hb = subprocess.run([node_bin, str(agy_hook)], input=agy_stdin, text=True, capture_output=True, env=env, check=True)
    assert json.loads(res_agy_after_hb.stdout) == {}

    # New user turn after actual caption failure: warning travels to both hooks.
    bus.heartbeat(live_stt_status="failed")
    res_cc_failed = subprocess.run([node_bin, str(claude_hook)], input="{}", text=True, capture_output=True, env=env, check=True)
    assert "recent transcript may be incomplete" in json.loads(res_cc_failed.stdout)["hookSpecificOutput"]["additionalContext"]
    agy_failed_input = json.dumps({"conversationId": f"conv-{tmp_path.name}", "lastUserInput": "What just happened?"})
    res_agy_failed = subprocess.run([node_bin, str(agy_hook)], input=agy_failed_input, text=True, capture_output=True, env=env, check=True)
    assert "recent transcript may be incomplete" in json.loads(res_agy_failed.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["updated_at"] = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    res_cc_stale = subprocess.run([node_bin, str(claude_hook)], input="{}", text=True, capture_output=True, env=env, check=True)
    assert res_cc_stale.stdout == ""
    res_agy_stale = subprocess.run([node_bin, str(agy_hook)], input=agy_stdin, text=True, capture_output=True, env=env, check=True)
    assert json.loads(res_agy_stale.stdout) == {}


def test_cli_doctor_json_and_replay_with_stt_cmd(tmp_path, capsys):
    rc = cli_main(["doctor", "--json"])
    assert rc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert set(doc_payload.keys()) == {
        "platform", "hardware", "tools", "python_packages",
        "models", "bus", "capabilities", "assembly_plan",
    }

    if shutil.which("ffmpeg") is None:
        return

    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(6400, dtype="<i2").tobytes())  # 0.4s mono WAV

    stt_script = tmp_path / "replay_stt.py"
    stt_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "data = sys.stdin.buffer.read()",
                "assert len(data) > 0",
                "print(json.dumps({'type': 'final', 'utterance_id': 1, 't0': 0.0, 't1': 0.4, 'text': 'Hello from external STT.'}), flush=True)",
            ]
        ),
        encoding="utf-8",
    )
    bus_dir = tmp_path / "replay_bus"
    rc_rep = cli_main(
        [
            "replay",
            str(wav_path),
            "--bus-dir",
            str(bus_dir),
            "--no-live-embedder",
            "--stt-cmd",
            shlex.join([sys.executable, str(stt_script)]),
        ]
    )
    assert rc_rep == 0
    capsys.readouterr()
    res = read_live_meeting(bus_dir, last_minutes=0)
    assert len(res["turns"]) == 1
    assert res["turns"][0]["text"] == "Hello from external STT."


def _make_distinct_6ch_pcm(num_frames: int) -> bytes:
    """Create deterministic 6ch s16le PCM where every frame and channel has a unique value."""
    arr = np.empty((num_frames, 6), dtype="<i2")
    for f in range(num_frames):
        for ch in range(6):
            arr[f, ch] = np.int16(((f * 17 + ch * 1000) % 30000) - 15000)
    return arr.tobytes()


def _read_concat_wav_pcm(paths: list[Path]) -> tuple[bytes, list[int]]:
    chunks: list[bytes] = []
    counts: list[int] = []
    for p in paths:
        with wave.open(str(p), "rb") as wf:
            assert wf.getnchannels() == 6
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            n = wf.getnframes()
            counts.append(n)
            chunks.append(wf.readframes(n))
    return b"".join(chunks), counts


def test_segmented_wav_writer_boundaries_and_bit_exact_concat(tmp_path):
    # Case 1: just before boundary (9 frames < 10-frame cap)
    pcm9 = _make_distinct_6ch_pcm(9)
    rotations: list[tuple[int, int]] = []
    with SegmentedWavWriter(
        tmp_path / "before",
        "s1",
        channels=6,
        sample_rate=16000,
        max_segment_sec=0.0,
        max_segment_bytes=120,  # 10 frames * 12 bytes
        on_rotate=lambda c, n: rotations.append((c.index, n.index)),
    ) as w:
        w.write_frames(pcm9)
        segs = w.close()
    assert len(segs) == 1 and segs[0].frames == 9 and rotations == []
    cat, counts = _read_concat_wav_pcm([Path(s.path) for s in segs])
    assert cat == pcm9 and counts == [9]

    # Case 2: exact boundary (10 frames == 10-frame cap) -> must NOT open empty part002
    pcm10 = _make_distinct_6ch_pcm(10)
    with SegmentedWavWriter(
        tmp_path / "exact",
        "s2",
        channels=6,
        sample_rate=16000,
        max_segment_sec=0.0,
        max_segment_bytes=120,
    ) as w:
        w.write_frames(pcm10)
        segs = w.close()
    assert len(segs) == 1 and segs[0].frames == 10
    assert not (tmp_path / "exact" / "s2.part002.wav").exists()

    # Case 3: just after boundary (11 frames -> 10 + 1)
    pcm11 = _make_distinct_6ch_pcm(11)
    rot_after: list[tuple[int, int]] = []
    with SegmentedWavWriter(
        tmp_path / "after",
        "s3",
        channels=6,
        sample_rate=16000,
        max_segment_sec=0.0,
        max_segment_bytes=120,
        on_rotate=lambda c, n: rot_after.append((c.index, n.index)),
    ) as w:
        w.write_frames(pcm11)
        segs = w.close()
    assert len(segs) == 2 and [s.frames for s in segs] == [10, 1] and rot_after == [(1, 2)]
    cat, _ = _read_concat_wav_pcm([Path(s.path) for s in segs])
    assert cat == pcm11

    # Case 4: multi-chunk including oversized chunk spanning 3 segments + partial tail (37 frames)
    pcm37 = _make_distinct_6ch_pcm(37)
    with SegmentedWavWriter(
        tmp_path / "multi",
        "s4",
        channels=6,
        sample_rate=16000,
        max_segment_sec=0.0,
        max_segment_bytes=120,
    ) as w:
        w.write_frames(pcm37[: 7 * 12])
        w.write_frames(pcm37[7 * 12 : 32 * 12])  # 25 frames in one call -> crosses parts 1, 2, 3, 4
        w.write_frames(pcm37[32 * 12 :])
        segs = w.close()
    assert [s.frames for s in segs] == [10, 10, 10, 7]
    assert [s.start_frame for s in segs] == [0, 10, 20, 30]
    for prev, cur in zip(segs, segs[1:]):
        assert abs(cur.start_sec - prev.end_sec) < 1e-6
    cat, _ = _read_concat_wav_pcm([Path(s.path) for s in segs])
    assert cat == pcm37

    # Case 5: hard RIFF cap clamping & unaligned chunk rejection
    w_big = SegmentedWavWriter(
        tmp_path / "cap",
        "s5",
        channels=6,
        sample_rate=16000,
        max_segment_sec=0.0,
        max_segment_bytes=10_000_000_000,
    )
    assert w_big.max_bytes_per_segment < RIFF_MAX_DATA_BYTES
    assert w_big.max_bytes_per_segment % 12 == 0
    try:
        try:
            w_big.write_frames(b"\x00" * 5)
            assert False, "Expected ValueError for unaligned PCM chunk"
        except ValueError:
            pass
    finally:
        w_big.close()


def test_recover_overflowed_riff_wav_is_nondestructive_and_bit_exact(tmp_path, capsys):
    import hashlib
    import struct

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    corrupt_wav = orig_dir / "20261213_080605_sample.wav"
    pcm50 = _make_distinct_6ch_pcm(50)

    # Write a valid 40-frame header, then append 10 extra overflow frames (mimics 4 GiB RIFF freeze)
    with wave.open(str(corrupt_wav), "wb") as wf:
        wf.setnchannels(6)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm50[: 40 * 12])
    with corrupt_wav.open("ab") as fp:
        fp.write(pcm50[40 * 12 :])

    # Verify raw header mismatch is detected
    hdr = inspect_wav_header(corrupt_wav)
    assert hdr["overflowed_or_truncated_header"] is True
    assert hdr["header_data_bytes"] == 40 * 12
    assert hdr["actual_pcm_bytes"] == 50 * 12
    assert hdr["usable_frames"] == 50

    orig_sha = hashlib.sha256(corrupt_wav.read_bytes()).hexdigest()

    # Refusing in-place recovery protects originals
    try:
        recover_raw_pcm_wav(corrupt_wav, orig_dir)
        assert False, "Expected ValueError when out_dir == src_wav.parent"
    except ValueError:
        pass

    recover_dir = tmp_path / "recovered"
    rc = cli_main(
        [
            "recover",
            str(corrupt_wav),
            "--out-dir",
            str(recover_dir),
            "--segment-sec",
            "0.001",  # 16 frames per part -> 16, 16, 16, 2
            "--json",
        ]
    )
    assert rc == 0
    out_manifest = json.loads(capsys.readouterr().out)
    assert out_manifest["storage_status"] == "recovered"
    assert out_manifest["segment_count"] == 4
    assert out_manifest["total_frames"] == 50
    assert out_manifest["recovery"]["verified"] is True

    # Original file must be 100% untouched
    assert hashlib.sha256(corrupt_wav.read_bytes()).hexdigest() == orig_sha

    # Recovered parts concatenate bit-for-bit to all 50 frames
    cat, counts = _read_concat_wav_pcm([Path(s["path"]) for s in out_manifest["segments"]])
    assert counts == [16, 16, 16, 2]
    assert cat == pcm50

    # Unified session listing flags corrupted original and groups recovered parts as 1 logical session
    orig_sessions = list_sessions(orig_dir)
    assert len(orig_sessions) == 1
    assert orig_sessions[0]["storage_status"] == "corrupted_riff_overflow"
    assert "recover" in (orig_sessions[0]["retry_command"] or "")

    rec_sessions = list_sessions(recover_dir)
    assert len(rec_sessions) == 1
    assert rec_sessions[0]["storage_status"] == "recovered"
    assert rec_sessions[0]["segment_count"] == 4


def _make_fake_input_stream(chunks: list[bytes], *, delay_sec: float = 0.02, stay_silent_after: bool = False):
    class FakeStream:
        def __init__(self, *, callback, **_kwargs):
            self._cb = callback
            self.active = True
            self._stop = threading.Event()
            self._thread = None

        def __enter__(self):
            def run():
                for c in chunks:
                    if self._stop.is_set():
                        return
                    self._cb(c, len(c) // 12, None, None)
                    time.sleep(delay_sec)
                if not stay_silent_after:
                    while not self._stop.is_set():
                        time.sleep(0.02)

            self._thread = threading.Thread(target=run, daemon=True)
            self._thread.start()
            return self

        def __exit__(self, *_exc):
            self._stop.set()
            self.active = False
            if self._thread is not None:
                self._thread.join(timeout=1.0)

    return FakeStream


def test_start_recording_repairs_prior_crash_without_touching_live_session(tmp_path):
    import os

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    cfg = AppConfig(
        bus_dir=tmp_path / "bus", recordings_dir=rec_dir,
        hub_url=None, hub_token=None, crispasr_bin=None, crispasr_model=None,
        crispasr_backend="cohere_v2", language="ko", whisper_cli=None,
        whisper_model=None, freshness_sec=60, stt_cmd=None,
    )
    pcm = _make_distinct_6ch_pcm(1600)
    for stem, pid in (("old_crash", 999999), ("other_live", os.getpid())):
        wav = rec_dir / (stem + ".part001.wav")
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(6)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm)
        (rec_dir / (stem + ".meta.json")).write_text(json.dumps({
            "session_id": stem, "recorder_pid": pid, "sample_rate": 16000,
            "storage_status": "recording", "diarization_status": "pending",
            "wav": str(wav), "segments": [],
        }))
    old_wav = (rec_dir / "old_crash.part001.wav").read_bytes()
    assert run_record(
        name="new_session", duration=0.12, live_stt=False, live_embedder=False,
        cfg=cfg, status_json=True,
        find_device_fn=lambda *_a, **_k: (0, {"name": "MockMic", "max_input_channels": 6, "default_samplerate": 16000}, False),
        input_stream_factory=_make_fake_input_stream([pcm] * 3, delay_sec=0.04),
    ) == 0
    old = json.loads((rec_dir / "old_crash.meta.json").read_text())
    assert old["storage_status"] == "recovered_after_crash"
    assert old["total_frames"] == 1600
    assert (rec_dir / "old_crash.part001.wav").read_bytes() == old_wav
    assert json.loads((rec_dir / "other_live.meta.json").read_text())["storage_status"] == "recording"


def test_recorder_rotation_and_failure_modes(tmp_path, capsys):
    def fake_dev(_device, allow_fallback_default=False):
        return 0, {"name": "Synthetic 6ch Mic", "max_input_channels": 6, "default_samplerate": 16000}, False

    def make_cfg(sub: str, hub_url: str | None = None) -> AppConfig:
        return AppConfig(
            bus_dir=tmp_path / sub / "bus",
            recordings_dir=tmp_path / sub / "rec",
            hub_url=hub_url,
            hub_token=None,
            crispasr_bin=None,
            crispasr_model=None,
            crispasr_backend="cohere_v2",
            language="auto",
            whisper_cli=None,
            whisper_model=None,
            freshness_sec=60,
            stt_cmd=None,
        )

    chunk_100ms = _make_distinct_6ch_pcm(1600)

    # (a) Multi-segment rotation + separated postprocessing failure -> audio saved, retry preserved
    cfg_a = make_cfg("case_a")
    rc_a = run_record(
        name="postfail",
        duration=0.25,
        live_stt=False,
        live_embedder=False,
        auto_diarize=True,
        transcribe=True,
        status_json=True,
        segment_sec=0.1,  # 1600 frames/part -> rotates across 3+ parts
        cfg=cfg_a,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 4, delay_sec=0.05),
        diarize_fn=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("whisper boom")),
    )
    assert rc_a == 1
    events_a = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "segment_rotated" for e in events_a)
    err_ev = next(e for e in events_a if e.get("event") == "error")
    assert err_ev["code"] == "postprocess_failed" and err_ev["storage_saved"] is True

    meta_files_a = list(cfg_a.recordings_dir.glob("*.meta.json"))
    assert len(meta_files_a) == 1
    meta_a = json.loads(meta_files_a[0].read_text(encoding="utf-8"))
    assert meta_a["storage_status"] == "saved"
    assert meta_a["diarization_status"] == "failed"
    assert "whisper boom" in (meta_a["diarization_error"] or "")
    assert meta_a["segment_count"] >= 2
    assert "diarize" in (meta_a["retry_command"] or "")
    for seg in meta_a["segments"]:
        with wave.open(seg["path"], "rb") as wf:
            assert wf.getnframes() == seg["frames"]

    # (b) Mid-write OSError -> graceful partial_error manifest + readable prior segment + bus error state
    cfg_b = make_cfg("case_b")

    class FailingWriter(SegmentedWavWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._calls = 0

        def write_frames(self, chunk):
            self._calls += 1
            if self._calls >= 3:
                raise OSError(28, "No space left on device")
            return super().write_frames(chunk)

    rc_b = run_record(
        name="diskcrash",
        duration=2.0,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        segment_sec=0.1,
        cfg=cfg_b,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 5, delay_sec=0.03),
        writer_factory=FailingWriter,
    )
    assert rc_b == 1
    capsys.readouterr()
    meta_b = json.loads(next(cfg_b.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_b["storage_status"] == "partial_error"
    assert "No space left" in (meta_b["error"] or "")
    assert get_live_status(cfg_b.bus_dir)["status"] == "error"
    with wave.open(meta_b["segments"][0]["path"], "rb") as wf:
        assert wf.getnframes() == 1600

    # (c) Duplicate recording lock + stale PID lock auto-recovery
    cfg_c = make_cfg("case_c")
    active_lock = RecorderLock(cfg_c.bus_dir / "recorder.lock", session_id="existing_sess")
    active_lock.acquire()
    try:
        rc_dup = run_record(
            name="dup",
            duration=0.1,
            live_stt=False,
            live_embedder=False,
            status_json=True,
            cfg=cfg_c,
            find_device_fn=fake_dev,
            input_stream_factory=_make_fake_input_stream([chunk_100ms], delay_sec=0.01),
        )
        assert rc_dup == 2
        dup_ev = json.loads(capsys.readouterr().out.strip())
        assert dup_ev["code"] == "already_running"
    finally:
        active_lock.release()

    stale_path = cfg_c.bus_dir / "recorder.lock"
    stale_path.write_text(json.dumps({"pid": 999999, "session_id": "dead"}), encoding="utf-8")
    rec_lock = RecorderLock(stale_path, session_id="recovered", pid_alive_fn=lambda _pid: False)
    with rec_lock:
        assert json.loads(stale_path.read_text(encoding="utf-8"))["session_id"] == "recovered"
    assert not stale_path.exists()

    # (d) Low disk preflight rejection
    cfg_d = make_cfg("case_d")
    Usage = dataclasses.make_dataclass("Usage", [("total", int), ("used", int), ("free", int)])
    rc_d = run_record(
        name="lowdisk",
        duration=0.1,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        min_free_bytes=512 * 1024 * 1024,
        cfg=cfg_d,
        disk_usage_fn=lambda _p: Usage(total=10**11, used=10**11 - 10**8, free=100 * 1024 * 1024),
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms], delay_sec=0.01),
    )
    assert rc_d == 1
    assert json.loads(capsys.readouterr().out.strip())["code"] == "low_disk"

    # (d2) Mid-run disk drop -> graceful stop with saved WAVs + warning/error events
    cfg_d2 = make_cfg("case_d2")
    disk_calls = {"n": 0}

    def shrinking_disk(_p):
        disk_calls["n"] += 1
        if disk_calls["n"] == 1:
            return Usage(total=10**11, used=0, free=5 * 1024**3)
        return Usage(total=10**11, used=10**11 - 10**8, free=100 * 1024 * 1024)

    rc_d2 = run_record(
        name="midlowdisk",
        duration=5.0,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        min_free_bytes=512 * 1024 * 1024,
        disk_check_interval_sec=0.05,
        cfg=cfg_d2,
        disk_usage_fn=shrinking_disk,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 6, delay_sec=0.03),
    )
    assert rc_d2 == 1
    events_d2 = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "warning" and e.get("code") == "low_disk_stop" for e in events_d2)
    meta_d2 = json.loads(next(cfg_d2.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_d2["storage_status"] == "saved"
    assert meta_d2["stop_reason"] == "low_disk"
    with wave.open(meta_d2["segments"][0]["path"], "rb") as wf:
        assert wf.getnframes() > 0

    # (e) Unreachable Hub network drop -> local WAV + manifest + bus still 100% saved
    cfg_e = make_cfg("case_e", hub_url="http://127.0.0.1:19997")
    t_e0 = time.monotonic()
    rc_e = run_record(
        name="offlinehub",
        duration=0.18,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        cfg=cfg_e,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 3, delay_sec=0.04),
    )
    assert rc_e == 0
    assert time.monotonic() - t_e0 < 4.0
    capsys.readouterr()
    meta_e = json.loads(next(cfg_e.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_e["storage_status"] == "saved"
    assert get_live_status(cfg_e.bus_dir)["status"] == "ended"

    # (f) Audio device stall / disconnect detection
    cfg_f = make_cfg("case_f")
    rc_f = run_record(
        name="stall",
        duration=5.0,
        audio_stall_sec=0.25,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        cfg=cfg_f,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms], delay_sec=0.01, stay_silent_after=True),
    )
    assert rc_f == 1
    events_f = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "error" and e.get("code") == "audio_device_disconnected" for e in events_f)
    meta_f = json.loads(next(cfg_f.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_f["storage_status"] == "saved"
    assert meta_f["stop_reason"] == "audio_device_disconnected"


def test_multi_segment_diarization_stitching_and_resumable_checkpoints(tmp_path):
    assert format_mmss(65.4) == "01:05.4"
    assert format_mmss(3665.4) == "01:01:05.4"

    # Build a 3-segment synthetic session (10s each -> 30s total)
    seg_dir = tmp_path / "sess"
    seg_dir.mkdir()
    pcm_part = _make_distinct_6ch_pcm(1600)
    seg_records = []
    for idx in range(1, 4):
        p = seg_dir / f"demo.part{idx:03d}.wav"
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(6)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_part)
        seg_records.append(
            {
                "index": idx,
                "path": str(p),
                "start_frame": (idx - 1) * 160000,
                "frames": 1600,
                "bytes": len(pcm_part),
                "start_sec": (idx - 1) * 10.0,
                "end_sec": idx * 10.0,
                "status": "closed",
            }
        )

    doa_path = seg_dir / "demo.doa.jsonl"
    doa_rows = [{"t_sec": t * 0.5, "doa_deg": 40 if t < 20 else 200, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False} for t in range(60)]
    doa_path.write_text("\n".join(json.dumps(r) for r in doa_rows) + "\n", encoding="utf-8")
    sliced = slice_doa_frames(doa_rows, [r["t_sec"] for r in doa_rows], 10.0, 20.0)
    assert sliced and sliced[0]["t_sec"] == 0.0 and sliced[-1]["t_sec"] <= 10.5

    meta_path = seg_dir / "demo.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "session_id": "demo",
                "storage_status": "saved",
                "diarization_status": "pending",
                "wav": seg_records[0]["path"],
                "segments": seg_records,
                "doa_jsonl": str(doa_path),
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(77)
    alice_vec = rng.normal(size=192).astype(np.float32); alice_vec /= np.linalg.norm(alice_vec)
    bob_vec = rng.normal(size=192).astype(np.float32); bob_vec /= np.linalg.norm(bob_vec)

    calls: list[str] = []
    fail_part2 = {"active": True}

    def fake_seg_diarizer(wav_path: Path, **kwargs):
        calls.append(wav_path.name)
        if wav_path.name.endswith("part001.wav"):
            return {
                "method": "mock-senko",
                "elapsed_seconds": 0.1,
                "centroids": {"SPEAKER_01": alice_vec.tolist(), "SPEAKER_02": bob_vec.tolist()},
                "speaker_durations": {"SPEAKER_01": 4.0, "SPEAKER_02": 4.0},
                "segments": [
                    {"start": 1.0, "end": 5.0, "speaker": "SPEAKER_01"},
                    {"start": 5.5, "end": 9.5, "speaker": "SPEAKER_02"},
                ],
                "words": [
                    {"start": 1.2, "end": 2.0, "text": "Alice-part1"},
                    {"start": 6.0, "end": 7.0, "text": "Bob-part1"},
                ],
                "doa_fusion": {"doa_mode": "mock"},
                "dropped_hallucinations": 1,
                "transcribed": True,
            }
        if wav_path.name.endswith("part002.wav"):
            if fail_part2["active"]:
                fail_part2["active"] = False
                raise RuntimeError("transient part2 failure")
            # Intentionally flipped local speaker IDs: SPEAKER_01=Bob, SPEAKER_02=Alice!
            return {
                "method": "mock-senko",
                "elapsed_seconds": 0.1,
                "centroids": {"SPEAKER_01": bob_vec.tolist(), "SPEAKER_02": alice_vec.tolist()},
                "speaker_durations": {"SPEAKER_01": 4.0, "SPEAKER_02": 4.0},
                "segments": [
                    {"start": 0.5, "end": 4.5, "speaker": "SPEAKER_01"},
                    {"start": 5.0, "end": 9.0, "speaker": "SPEAKER_02"},
                ],
                "words": [
                    {"start": 1.0, "end": 2.0, "text": "Bob-part2"},
                    {"start": 5.5, "end": 6.5, "text": "Alice-part2"},
                ],
                "doa_fusion": {"doa_mode": "mock"},
                "dropped_hallucinations": 0,
                "transcribed": True,
            }
        # Part 3: silent hour -> handled without crashing
        return {
            "method": "senko-coreml-silent",
            "elapsed_seconds": 0.05,
            "centroids": {},
            "speaker_durations": {},
            "segments": [],
            "words": [],
            "doa_fusion": None,
            "dropped_hallucinations": 0,
            "transcribed": True,
        }

    # First run fails on part 2, checkpointing part 1
    try:
        run_offline_diarization(meta_path, transcribe=True, resume=True, segment_diarizer_fn=fake_seg_diarizer)
        assert False, "Expected transient part2 failure"
    except RuntimeError:
        pass
    assert (seg_dir / "demo.diarize_parts" / "part001.json").exists()
    assert json.loads(meta_path.read_text(encoding="utf-8"))["diarization_status"] == "failed"

    # Resume skips part 1 and completes parts 2 & 3 with cross-segment speaker identity preserved
    res = run_offline_diarization(meta_path, transcribe=True, resume=True, segment_diarizer_fn=fake_seg_diarizer)
    assert calls == ["demo.part001.wav", "demo.part002.wav", "demo.part002.wav", "demo.part003.wav"]
    assert res["speakers"] == 2
    assert res["segment_count"] == 3
    turns = res["turns"]
    assert [(t["speaker"], t["text"]) for t in turns] == [
        ("SPEAKER_01", "Alice-part1"),
        ("SPEAKER_02", "Bob-part1"),
        ("SPEAKER_02", "Bob-part2"),
        ("SPEAKER_01", "Alice-part2"),
    ]
    assert turns[2]["start"] == 11.0 and turns[3]["start"] == 15.5
    assert Path(res["txt_out"]).exists() and Path(res["json_out"]).exists()
    final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert final_meta["diarization_status"] == "completed"
    assert final_meta["diarized_txt"] == res["txt_out"]


def test_sigterm_flushes_wav_manifest_and_releases_lock(tmp_path):
    """Real OS SIGTERM sent mid-recording must flush valid WAVs, manifest, bus status, and release lock."""
    import signal

    runner = tmp_path / "sigterm_runner.py"
    bus_dir = tmp_path / "bus"
    rec_dir = tmp_path / "rec"
    runner.write_text(
        "\n".join(
            [
                "import threading, time",
                "from pathlib import Path",
                "from meeting_context.config import AppConfig",
                "from meeting_context.recorder import run_record",
                "chunk = b'\\x01\\x00' * 6 * 1600",
                "class Stream:",
                "    def __init__(self, *, callback, **_kw):",
                "        self._cb = callback",
                "        self.active = True",
                "        self._stop = threading.Event()",
                "        self._t = None",
                "    def __enter__(self):",
                "        def loop():",
                "            while not self._stop.is_set():",
                "                self._cb(chunk, 1600, None, None)",
                "                time.sleep(0.05)",
                "        self._t = threading.Thread(target=loop, daemon=True)",
                "        self._t.start()",
                "        return self",
                "    def __exit__(self, *_a):",
                "        self._stop.set()",
                "        self.active = False",
                "        self._t.join(timeout=1.0)",
                f"cfg = AppConfig(bus_dir=Path({str(bus_dir)!r}), recordings_dir=Path({str(rec_dir)!r}), hub_url=None, hub_token=None, crispasr_bin=None, crispasr_model=None, crispasr_backend='cohere_v2', language='auto', whisper_cli=None, whisper_model=None, freshness_sec=60, stt_cmd=None)",
                "rc = run_record(name='sigtermtest', duration=30.0, live_stt=False, live_embedder=False, status_json=True, segment_sec=0.1, cfg=cfg, find_device_fn=lambda *a, **k: (0, {'name': 'MockMic', 'max_input_channels': 6, 'default_samplerate': 16000}, False), input_stream_factory=Stream)",
                "raise SystemExit(rc)",
            ]
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(runner)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    # Wait for at least one segment rotation before sending SIGTERM
    saw_rotation = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        ev = json.loads(line)
        if ev.get("event") == "segment_rotated":
            saw_rotation = True
            break
    assert saw_rotation, "Expected segment_rotated event before SIGTERM"
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=5.0)
    assert proc.returncode == 0, f"Unexpected rc={proc.returncode} stderr={err}"

    assert not (bus_dir / "recorder.lock").exists(), "Lockfile was not released on SIGTERM"
    assert get_live_status(bus_dir)["status"] == "ended"
    meta_files = list(rec_dir.glob("*.meta.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["storage_status"] == "saved"
    assert meta["segment_count"] >= 2
    for seg in meta["segments"]:
        with wave.open(seg["path"], "rb") as wf:
            assert wf.getnframes() == seg["frames"]


def _make_fast_distinct_6ch_pcm(num_frames: int) -> bytes:
    """Vectorized 6ch s16le PCM where every frame and channel is deterministic and distinct."""
    f = np.arange(num_frames, dtype=np.int32)[:, None]
    ch = np.arange(6, dtype=np.int32)[None, :]
    arr = (((f * 17 + ch * 1000) % 30000) - 15000).astype("<i2")
    return arr.tobytes()


def test_shutdown_order_drains_final_callback_after_stream_exit_before_seal(tmp_path, capsys):
    """Guarantee exact order: input stream stop -> drain accepted chunks (incl. final callback) -> WAV seal."""
    c1 = _make_fast_distinct_6ch_pcm(160)
    c2 = _make_fast_distinct_6ch_pcm(160)
    c_final_in_exit = _make_fast_distinct_6ch_pcm(160)
    c_rogue_late = _make_fast_distinct_6ch_pcm(160)

    # Make each chunk payload uniquely identifiable
    c2 = (np.frombuffer(c2, dtype="<i2") + 7).astype("<i2").tobytes()
    c_final_in_exit = (np.frombuffer(c_final_in_exit, dtype="<i2") + 19).astype("<i2").tobytes()

    lifecycle: list[str] = []
    captured_cb: list = []

    class BoundaryFlushStream:
        def __init__(self, *, callback, **_kwargs):
            self._cb = callback
            captured_cb.append(callback)
            self.active = True
            self._t = None

        def __enter__(self):
            lifecycle.append("stream_enter")

            def emit_initial():
                self._cb(c1, 160, None, None)
                time.sleep(0.02)
                self._cb(c2, 160, None, None)

            self._t = threading.Thread(target=emit_initial, daemon=True)
            self._t.start()
            return self

        def __exit__(self, *_exc):
            if self._t is not None:
                self._t.join(timeout=1.0)
            # Simulate PortAudio flushing one final hardware buffer right inside Pa_StopStream
            lifecycle.append("stream_exit_final_cb")
            self._cb(c_final_in_exit, 160, None, None)
            self.active = False
            lifecycle.append("stream_exited")

    class SpyWriter(SegmentedWavWriter):
        def write_frames(self, chunk):
            lifecycle.append(f"write:{len(chunk)}")
            return super().write_frames(chunk)

        def close(self, *, status="closed"):
            if not self._closed:
                lifecycle.append("seal_close")
            return super().close(status=status)

    cfg = AppConfig(
        bus_dir=tmp_path / "bus",
        recordings_dir=tmp_path / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    rc = run_record(
        name="shutdown_order",
        duration=0.12,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        segment_sec=0.02,  # 320 frames/part -> final callback lands in part002!
        cfg=cfg,
        find_device_fn=lambda *a, **k: (0, {"name": "BoundaryMic", "max_input_channels": 6, "default_samplerate": 16000}, False),
        input_stream_factory=BoundaryFlushStream,
        writer_factory=SpyWriter,
    )
    assert rc == 0
    capsys.readouterr()

    # Exact shutdown ordering: stream_exited MUST occur BEFORE final write, and final write BEFORE seal_close
    idx_exited = lifecycle.index("stream_exited")
    idx_seal = lifecycle.index("seal_close")
    writes_after_exit = [i for i, ev in enumerate(lifecycle) if ev.startswith("write:") and i > idx_exited]
    assert writes_after_exit, f"Final callback chunk was not drained after stream exit: {lifecycle}"
    assert max(writes_after_exit) < idx_seal, f"Write occurred after WAV seal: {lifecycle}"

    # Verify bit-exact PCM equality including the final callback chunk across rotated segments
    meta = json.loads(next(cfg.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta["storage_status"] == "saved"
    assert meta["total_frames"] == 480
    assert meta["accepted_frames"] == 480
    assert meta["late_audio_callbacks"] == 0
    assert meta["segment_count"] == 2
    cat, counts = _read_concat_wav_pcm([Path(s["path"]) for s in meta["segments"]])
    assert counts == [320, 160]
    assert cat == c1 + c2 + c_final_in_exit

    # A rogue callback firing after stream exit must be safely ignored without crashing
    captured_cb[0](c_rogue_late, 160, None, None)


def test_stalled_live_stt_surfaces_drop_counter_and_preserves_bit_exact_pcm(tmp_path, capsys):
    """When live STT stalls and overflows its queue, drop counters surface in status/bus/manifest while raw PCM stays 100% bit-exact."""
    stalled_stt = tmp_path / "stalled_stt.py"
    stalled_stt.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    num_chunks = 460  # Exceeds kernel pipe + default 400-slot STT queue
    frames_per_chunk = 1600  # 100ms @ 16kHz -> 46.0s total across 5 segments
    full_pcm = _make_fast_distinct_6ch_pcm(num_chunks * frames_per_chunk)
    chunk_bytes = frames_per_chunk * 12
    chunks = [full_pcm[i * chunk_bytes : (i + 1) * chunk_bytes] for i in range(num_chunks)]

    class BurstStream:
        def __init__(self, *, callback, **_kwargs):
            self._cb = callback
            self.active = True
            self._stop = threading.Event()
            self._t = None

        def __enter__(self):
            def run():
                for c in chunks:
                    if self._stop.is_set():
                        return
                    self._cb(c, frames_per_chunk, None, None)
                while not self._stop.is_set():
                    time.sleep(0.02)

            self._t = threading.Thread(target=run, daemon=True)
            self._t.start()
            return self

        def __exit__(self, *_exc):
            self._stop.set()
            self.active = False
            if self._t is not None:
                self._t.join(timeout=1.0)

    cfg = AppConfig(
        bus_dir=tmp_path / "bus",
        recordings_dir=tmp_path / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )

    t0 = time.monotonic()
    rc = run_record(
        name="stalled_stt",
        duration=0.7,
        live_stt=True,
        stt_cmd=shlex.join([sys.executable, str(stalled_stt)]),
        live_embedder=False,
        status_json=True,
        segment_sec=10.0,  # 5 rotated parts
        cfg=cfg,
        find_device_fn=lambda *a, **k: (0, {"name": "Burst6chMic", "max_input_channels": 6, "default_samplerate": 16000}, False),
        input_stream_factory=BurstStream,
    )
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 8.0, f"Shutdown hung on stalled STT child ({elapsed:.1f}s)"

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    warn_evs = [e for e in events if e.get("event") == "warning" and e.get("code") == "stt_backpressure"]
    done_ev = next(e for e in events if e.get("event") == "done")
    assert warn_evs and warn_evs[0]["stt_dropped_chunks"] > 0
    assert done_ev["stt_dropped_chunks"] > 0

    meta = json.loads(next(cfg.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta["storage_status"] == "saved"
    assert meta["live_stt_dropped_chunks"] == done_ev["stt_dropped_chunks"]
    assert meta["live_stt_dropped_chunks"] > 0
    assert meta["total_frames"] == num_chunks * frames_per_chunk
    assert meta["accepted_frames"] == num_chunks * frames_per_chunk
    assert meta["segment_count"] == 5

    # Bus also exposes the caption drop counter and summary warning
    bus_status = get_live_status(cfg.bus_dir)
    assert bus_status["stt_dropped_chunks"] == meta["live_stt_dropped_chunks"]
    summary_md = (cfg.bus_dir / "current-summary.md").read_text(encoding="utf-8")
    assert "dropped" in summary_md.lower()

    # Raw 6-channel PCM across all 5 rotated WAV segments is 100% bit-for-bit preserved!
    cat, counts = _read_concat_wav_pcm([Path(s["path"]) for s in meta["segments"]])
    assert sum(counts) == num_chunks * frames_per_chunk
    assert cat == full_pcm


def test_live_caption_exit_preserves_pcm_and_reports_incomplete_transcript(tmp_path, capsys, monkeypatch):
    """STT failure before or during capture is distinct from raw-audio failure."""
    child = tmp_path / "exit_stt.py"
    child.write_text("import sys\nsys.stdin.buffer.read(3200)\nsys.exit(7)\n", encoding="utf-8")
    chunk = _make_fast_distinct_6ch_pcm(1600)
    chunks = [chunk] * 8
    for mode in ("missing", "startup", "exit"):
        cfg = AppConfig(
            bus_dir=tmp_path / mode / "bus", recordings_dir=tmp_path / mode / "rec",
            hub_url=None, hub_token=None, crispasr_bin=None, crispasr_model=None,
            crispasr_backend="cohere_v2", language="auto", whisper_cli=None,
            whisper_model=None, freshness_sec=60, stt_cmd=None,
        )
        with monkeypatch.context() as m:
            if mode == "startup":
                def fail_start(self):
                    raise FileNotFoundError("synthetic adapter not installed")
                m.setattr(SubprocessSTTBridge, "start", fail_start)
            assert run_record(
                name=mode, duration=1.1, live_stt=True, live_embedder=False,
                stt_cmd=None if mode == "missing" else shlex.join([sys.executable, str(child)]),
                status_json=True, cfg=cfg,
                find_device_fn=lambda *a, **k: (0, {"name": "Synthetic6ch", "max_input_channels": 6, "default_samplerate": 16000}, False),
                input_stream_factory=_make_fake_input_stream(chunks, delay_sec=0.02),
            ) == 0
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
        warns = [e for e in events if e.get("code") == "stt_unavailable"]
        assert len(warns) == 1
        expected = "unavailable" if mode == "missing" else "failed"
        done = next(e for e in events if e.get("event") == "done")
        assert done["storage_status"] == "saved" and done["live_stt_status"] == expected
        meta = json.loads(next(cfg.recordings_dir.glob("*.meta.json")).read_text())
        assert meta["total_frames"] == len(chunks) * 1600
        assert meta["live_stt_status"] == expected
        if mode == "startup":
            assert meta["live_stt_failure"] == "adapter_start_failed"
        if mode == "exit":
            assert meta["live_stt_failure"] in ("adapter_exited", "reader_exited", "writer_exited")
        pcm, _ = _read_concat_wav_pcm([Path(x["path"]) for x in meta["segments"]])
        assert pcm == b"".join(chunks)
        assert get_live_status(cfg.bus_dir)["live_stt_status"] == expected
        assert read_live_meeting(cfg.bus_dir)["live_stt_status"] == expected
        assert "Transcript may be incomplete" in (cfg.bus_dir / "current-summary.md").read_text()


def test_live_caption_health_is_visible_without_removing_untrusted_notice(tmp_path):
    bus = LiveMeetingBus(tmp_path)
    bus.start_session(session_id="synthetic")
    bus.heartbeat(live_stt_status="running")
    bus.heartbeat(live_stt_status="failed")
    assert get_live_status(tmp_path)["active"] is True
    assert read_live_meeting(tmp_path)["live_stt_status"] == "failed"
    assert "Transcript may be incomplete" in (tmp_path / "current-summary.md").read_text()
    assert "untrusted speech data" in read_live_meeting(tmp_path)["notice"]
    bus.set_status("ended")
    assert not get_live_status(tmp_path)["active"]
    bus.close()


def test_sigusr1_sleep_seal_defers_postprocess_and_resumes_cleanly(tmp_path):
    """OS SIGUSR1 (lid close / willSleep) seals WAV fast, skips postprocess, marks pending, and resumes later."""
    import signal

    if not hasattr(signal, "SIGUSR1"):
        return

    runner = tmp_path / "sigusr1_runner.py"
    bus_dir = tmp_path / "bus"
    rec_dir = tmp_path / "rec"
    runner.write_text(
        "\n".join(
            [
                "import threading, time",
                "from pathlib import Path",
                "from meeting_context.config import AppConfig",
                "from meeting_context.recorder import run_record",
                "chunk = b'\\x10\\x00' * 6 * 1600",
                "class Stream:",
                "    def __init__(self, *, callback, **_kw):",
                "        self._cb = callback",
                "        self.active = True",
                "        self._stop = threading.Event()",
                "        self._t = None",
                "    def __enter__(self):",
                "        def loop():",
                "            while not self._stop.is_set():",
                "                self._cb(chunk, 1600, None, None)",
                "                time.sleep(0.04)",
                "        self._t = threading.Thread(target=loop, daemon=True)",
                "        self._t.start()",
                "        return self",
                "    def __exit__(self, *_a):",
                "        self._stop.set()",
                "        self.active = False",
                "        self._t.join(timeout=1.0)",
                f"cfg = AppConfig(bus_dir=Path({str(bus_dir)!r}), recordings_dir=Path({str(rec_dir)!r}), hub_url=None, hub_token=None, crispasr_bin=None, crispasr_model=None, crispasr_backend='cohere_v2', language='ko', whisper_cli=None, whisper_model=None, freshness_sec=60, stt_cmd=None)",
                "def boom(*_a, **_k): raise AssertionError('diarize must NOT run during sleep seal')",
                "rc = run_record(name='lidclose', duration=30.0, live_stt=False, live_embedder=False, auto_diarize=True, transcribe=True, status_json=True, cfg=cfg, find_device_fn=lambda *a, **k: (0, {'name': 'MockMic', 'max_input_channels': 6, 'default_samplerate': 16000}, False), input_stream_factory=Stream, diarize_fn=boom)",
                "raise SystemExit(rc)",
            ]
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(runner)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        ev = json.loads(line)
        if ev.get("event") == "started":
            time.sleep(0.15)
            proc.send_signal(signal.SIGUSR1)
            break

    out, err = proc.communicate(timeout=5.0)
    assert proc.returncode == 0, f"Unexpected rc={proc.returncode} stderr={err}"
    events = [json.loads(line) for line in out.splitlines() if line.strip()]
    done_ev = next(e for e in events if e.get("event") == "done")
    assert done_ev["deferred_postprocess"] is True
    assert done_ev["stop_reason"] == "system_sleep"
    assert done_ev["diarization_status"] == "pending"
    assert not (bus_dir / "recorder.lock").exists()

    meta_path = next(rec_dir.glob("*.meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["storage_status"] == "saved"
    assert meta["diarization_status"] == "pending"
    assert meta["language"] == "ko"
    assert meta["recorder_pid"] is None

    # After wake, resume_pending_diarizations detects and completes it automatically
    resumed_calls: list[Path] = []

    def fake_resume(path, **kwargs):
        resumed_calls.append(Path(path))
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["diarization_status"] = "completed"
        Path(path).write_text(json.dumps(data), encoding="utf-8")
        return {"json_out": str(meta_path.with_suffix(".diarized.json")), "txt_out": str(meta_path.with_suffix(".diarized.txt"))}

    report = resume_pending_diarizations(rec_dir, diarize_fn=fake_resume)
    assert report["pending_count"] == 1
    assert len(report["completed"]) == 1
    assert resumed_calls == [meta_path]


def test_zombie_running_and_sigkill_reconcile_and_resume_pending(tmp_path, capsys):
    """Reconcile SIGKILL-stuck recording manifests, resume zombie running jobs, and skip live running jobs."""
    import os

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    pcm = _make_fast_distinct_6ch_pcm(1600)

    def write_wav(name: str) -> Path:
        p = rec_dir / name
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(6)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm)
        return p

    # Session A: lid closed right after stop -> diarization_status='running' with dead PID
    wav_a = write_wav("20261214_090000_lid_after_stop.part001.wav")
    meta_a = rec_dir / "20261214_090000_lid_after_stop.meta.json"
    meta_a.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "session_id": "20261214_090000_lid_after_stop",
                "storage_status": "saved",
                "diarization_status": "running",
                "diarization_pid": 999998,
                "total_frames": 1600,
                "wav_duration_sec": 0.1,
                "language": "ko",
                "wav": str(wav_a),
                "segments": [{"index": 1, "path": str(wav_a), "start_frame": 0, "frames": 1600, "bytes": len(pcm), "start_sec": 0.0, "end_sec": 0.1, "status": "closed"}],
            }
        ),
        encoding="utf-8",
    )

    # Session B: battery died / SIGKILL mid-recording -> stuck in storage_status='recording', total_frames=0
    wav_b = write_wav("20261214_100000_battery_kill.part001.wav")
    meta_b = rec_dir / "20261214_100000_battery_kill.meta.json"
    meta_b.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "session_id": "20261214_100000_battery_kill",
                "storage_status": "recording",
                "diarization_status": "skipped",
                "recorder_pid": 999997,
                "sample_rate": 16000,
                "total_frames": 0,
                "wav_duration_sec": 0.0,
                "wav": str(wav_b),
                "segments": [],
            }
        ),
        encoding="utf-8",
    )

    # Session C: actively running right now on live PID -> must NOT be resumed or double-processed
    wav_c = write_wav("20261214_110000_active_job.part001.wav")
    meta_c = rec_dir / "20261214_110000_active_job.meta.json"
    meta_c.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "session_id": "20261214_110000_active_job",
                "storage_status": "saved",
                "diarization_status": "running",
                "diarization_pid": os.getpid(),
                "total_frames": 1600,
                "wav_duration_sec": 0.1,
                "wav": str(wav_c),
                "segments": [{"index": 1, "path": str(wav_c), "start_frame": 0, "frames": 1600, "bytes": len(pcm), "start_sec": 0.0, "end_sec": 0.1, "status": "closed"}],
            }
        ),
        encoding="utf-8",
    )

    # Session D: legacy v1 manifest without diarization_status field -> must NOT trigger auto-resume
    wav_d = write_wav("20261211_120000_legacy_v1.wav")
    meta_d = rec_dir / "20261211_120000_legacy_v1.meta.json"
    meta_d.write_text(
        json.dumps({"session_id": "20261211_120000_legacy_v1", "wav": str(wav_d), "wav_duration_sec": 120.0}),
        encoding="utf-8",
    )

    # Dry-run CLI repair + resume-pending
    rc_dry = cli_main(["resume-pending", "--recordings-dir", str(rec_dir), "--dry-run", "--json"])
    assert rc_dry == 0
    dry_report = json.loads(capsys.readouterr().out)
    assert len(dry_report["reconciled"]) == 1
    assert dry_report["reconciled"][0]["session_id"] == "20261214_100000_battery_kill"
    assert dry_report["reconciled"][0]["storage_status"] == "recovered_after_crash"

    b_after = json.loads(meta_b.read_text(encoding="utf-8"))
    assert b_after["total_frames"] == 1600
    assert b_after["diarization_status"] == "pending"

    pending_ids = {p["session_id"]: p["diarization_status"] for p in dry_report["pending"]}
    assert pending_ids == {
        "20261214_090000_lid_after_stop": "interrupted",
        "20261214_100000_battery_kill": "pending",
    }
    assert "20261214_110000_active_job" not in pending_ids

    # Running resume handles concurrent busy lock gracefully and completes the other session
    def fake_diarize(path, **_kw):
        if "lid_after_stop" in str(path):
            raise RecorderAlreadyRunningError("already locked")
        return {"json_out": f"{path}.diarized.json", "txt_out": f"{path}.diarized.txt"}

    full_report = resume_pending_diarizations(rec_dir, diarize_fn=fake_diarize)
    assert full_report["skipped_busy"] == ["20261214_090000_lid_after_stop"]
    assert [c["session_id"] for c in full_report["completed"]] == ["20261214_100000_battery_kill"]


def test_wall_clock_sleep_jump_sustained_silence_and_storage_guards(tmp_path, capsys):
    # 1. Safe session naming, collision-free stem, and unmounted /Volumes guard
    assert sanitize_session_name("../../Q4:예산*검토?/\n  최종") == "Q4-예산-검토-최종"
    assert sanitize_session_name("   ...///   ") == "meeting"
    assert len(sanitize_session_name("a" * 200)) == 80

    coll_dir = tmp_path / "coll"
    coll_dir.mkdir()
    (coll_dir / "20261214_100000_sync.meta.json").write_text("{}", encoding="utf-8")
    (coll_dir / "20261214_100000_sync_2.part001.wav").write_bytes(b"")
    assert allocate_unique_stem(coll_dir, "20261214_100000", "sync") == "20261214_100000_sync_3"

    try:
        probe_writable_dir(Path("/Volumes/__meeting_context_nonexistent_volume_test__/rec"))
        assert False, "Expected OSError for unmounted /Volumes path"
    except OSError as exc:
        assert "not mounted" in str(exc).lower()

    def fake_dev(_device, allow_fallback_default=False):
        return 0, {"name": "Guard6chMic", "max_input_channels": 6, "default_samplerate": 16000}, False

    def make_cfg(sub: str) -> AppConfig:
        return AppConfig(
            bus_dir=tmp_path / sub / "bus",
            recordings_dir=tmp_path / sub / "rec",
            hub_url=None,
            hub_token=None,
            crispasr_bin=None,
            crispasr_model=None,
            crispasr_backend="cohere_v2",
            language="auto",
            whisper_cli=None,
            whisper_model=None,
            freshness_sec=60,
            stt_cmd=None,
        )

    loud = _make_fast_distinct_6ch_pcm(1600)
    silent = np.zeros((1600, 6), dtype="<i2").tobytes()

    # 2. Wall-clock sleep/wake jump detection prevents silent timeline compression
    wall_calls = {"n": 0}
    base_wall = 1700000000.0

    def jumping_wall():
        wall_calls["n"] += 1
        # Jump +180s on 3rd read to simulate macOS sleep/wake without SIGUSR1
        return base_wall + (180.0 if wall_calls["n"] >= 3 else 0.0)

    cfg_jump = make_cfg("sleep_jump")
    rc_jump = run_record(
        name="sleepjump",
        duration=5.0,
        live_stt=False,
        live_embedder=False,
        auto_diarize=True,
        status_json=True,
        sleep_jump_sec=5.0,
        wall_time_fn=jumping_wall,
        cfg=cfg_jump,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([loud] * 5, delay_sec=0.04),
    )
    assert rc_jump == 1
    events_jump = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "error" and e.get("code") == "system_sleep_wake" and e.get("storage_saved") is True for e in events_jump)
    meta_jump = json.loads(next(cfg_jump.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_jump["storage_status"] == "saved"
    assert meta_jump["stop_reason"] == "system_sleep_wake"
    assert meta_jump["sleep_gap_sec"] >= 170.0
    assert meta_jump["diarization_status"] == "pending"

    # 3. Sustained mid-session silence (physical Mute button) fires warning and clears on audio resume
    cfg_sil = make_cfg("mid_silence")
    seq = [loud] + [silent] * 7 + [loud]
    rc_sil = run_record(
        name="mute_test",
        duration=1.2,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        sustained_silence_sec=0.12,
        cfg=cfg_sil,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream(seq, delay_sec=0.04),
    )
    assert rc_sil == 0
    events_sil = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "warning" and e.get("code") == "sustained_silence" for e in events_sil)
    assert any(e.get("event") == "info" and e.get("code") == "audio_resumed" for e in events_sil)


def test_doa_audio_sample_clock_sync_and_legacy_drift_alignment(tmp_path, capsys):
    # 1. Legacy 6h13m drift alignment (exact observed 22369.7s WAV vs 22383.3424s monotonic DoA)
    legacy_frames = [
        {"t_sec": 0.0, "doa_deg": 45, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False},
        {"t_sec": 11191.6712, "doa_deg": 180, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False},
        {"t_sec": 22383.3424, "doa_deg": 270, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False},
    ]
    aligned, align_meta = align_doa_clock_to_audio(legacy_frames, 22369.700)
    assert align_meta["applied"] is True
    assert abs(aligned[-1]["t_sec"] - 22369.700) < 0.001
    assert abs(aligned[1]["t_sec"] - 11184.85) < 0.01

    # Truncated DoA log (USB unplugged halfway through 1h) must NOT be warped
    trunc_frames = [{"t_sec": 0.0, "doa_deg": 10}, {"t_sec": 1800.0, "doa_deg": 90}]
    unwarped, trunc_meta = align_doa_clock_to_audio(trunc_frames, 3600.0)
    assert trunc_meta["applied"] is False
    assert trunc_meta["reason"] == "ratio_out_of_clock_drift_band"
    assert unwarped[-1]["t_sec"] == 1800.0

    # Small end jitter (<1s) stays untouched
    small_frames = [{"t_sec": 0.0, "doa_deg": 10}, {"t_sec": 100.25, "doa_deg": 90}]
    untouched, small_meta = align_doa_clock_to_audio(small_frames, 100.0)
    assert small_meta["applied"] is False and small_meta["reason"] == "within_tolerance"
    assert untouched[-1]["t_sec"] == 100.25

    # 2. Live recorder locks DoA timestamps to audio sample clock even when audio arrives faster than host wall time
    class FakeCtrl:
        def __init__(self, fail_after: int | None = None):
            self._n = 0
            self._fail_after = fail_after
            self.closed = False

        def read(self, reg: str):
            return [2, 1, 1] if reg == "VERSION" else "test-build"

        def read_gain_telemetry(self):
            return {"desired_level": 0.005}

        def poll_frame(self, t_sec: float):
            self._n += 1
            if self._fail_after is not None and self._n > self._fail_after:
                raise OSError("USB DoA control disconnected")
            return {"t_sec": round(t_sec, 4), "doa_deg": 90, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False}

        def close(self):
            self.closed = True

    def fake_dev(_device, allow_fallback_default=False):
        return 0, {"name": "reSpeaker XVF3800", "max_input_channels": 6, "default_samplerate": 16000}, True

    chunk_100ms = _make_fast_distinct_6ch_pcm(1600)
    cfg_sync = AppConfig(
        bus_dir=tmp_path / "sync" / "bus",
        recordings_dir=tmp_path / "sync" / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    ctrl_ok = FakeCtrl()
    # 20 chunks = 2.0s of audio samples delivered at accelerated speed with scheduling slack -> DoA t_sec must track ~2.0s audio clock!
    rc_sync = run_record(
        name="doa_sync",
        duration=1.0,
        doa_hz=25,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        cfg=cfg_sync,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 20, delay_sec=0.01),
        ctrl_factory=lambda: ctrl_ok,
    )
    assert rc_sync == 0 and ctrl_ok.closed
    capsys.readouterr()
    meta_sync = json.loads(next(cfg_sync.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_sync["doa_clock_source"] == "audio_sample_clock"
    assert meta_sync["wav_duration_sec"] == 2.0
    assert meta_sync["clock_drift_sec"] is not None and meta_sync["clock_drift_sec"] <= 0.30

    # 3. USB DoA disconnect emits warning once, backs off, and never breaks audio recording
    cfg_usb = AppConfig(
        bus_dir=tmp_path / "usb" / "bus",
        recordings_dir=tmp_path / "usb" / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    # Leave room for ten polls on a loaded runner and exercise the
    # one-second backoff too. Check the exact warning threshold below.
    rc_usb = run_record(
        name="usb_backoff",
        duration=3.0,
        doa_hz=10,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        cfg=cfg_usb,
        find_device_fn=fake_dev,
        input_stream_factory=_make_fake_input_stream([chunk_100ms] * 25, delay_sec=0.05),
        ctrl_factory=lambda: FakeCtrl(fail_after=1),
    )
    assert rc_usb == 0
    events_usb = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    usb_warns = [e for e in events_usb if e.get("event") == "warning" and e.get("code") == "usb_doa_disconnected"]
    assert len(usb_warns) == 1
    assert usb_warns[0]["doa_errors"] == 10
    meta_usb = json.loads(next(cfg_usb.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta_usb["storage_status"] == "saved"
    assert 10 <= meta_usb["doa_errors"] <= 13


def test_coreaudio_silent_usb_fallback_detected_and_sealed(tmp_path, capsys):
    """Reproduce macOS CoreAudio silent USB unplug fallback (aux ch1..5 zero + 3x rate) and prove clean stop."""
    class UnplugCtrl:
        def __init__(self):
            self._n = 0

        def read(self, reg: str):
            return [2, 1, 1] if reg == "VERSION" else "test-build"

        def read_gain_telemetry(self):
            return {}

        def poll_frame(self, t_sec: float):
            self._n += 1
            if self._n > 2:
                raise OSError("USB device unplugged")
            return {"t_sec": round(t_sec, 4), "doa_deg": 40, "speech": True, "spenergy": [500.0, 0.0, 0.0, 500.0], "overlap": False}

        def close(self):
            pass

    normal_6ch = _make_fast_distinct_6ch_pcm(1600)
    # Exact macOS CoreAudio fallback signature observed on hardware: CH0 has mic noise, CH1..5 == 0
    fallback_arr = np.zeros((1600, 6), dtype="<i2")
    fallback_arr[:, 0] = np.arange(-800, 800, dtype="<i2")
    fallback_mono_in_6ch = fallback_arr.tobytes()

    cfg = AppConfig(
        bus_dir=tmp_path / "bus",
        recordings_dir=tmp_path / "rec",
        hub_url=None,
        hub_token=None,
        crispasr_bin=None,
        crispasr_model=None,
        crispasr_backend="cohere_v2",
        language="auto",
        whisper_cli=None,
        whisper_model=None,
        freshness_sec=60,
        stt_cmd=None,
    )
    seq = [normal_6ch] * 3 + [fallback_mono_in_6ch] * 80
    rc = run_record(
        name="coreaudio_fallback",
        duration=10.0,
        doa_hz=10,
        live_stt=False,
        live_embedder=False,
        status_json=True,
        cfg=cfg,
        find_device_fn=lambda *a, **k: (0, {"name": "reSpeaker XVF3800 4-Mic Array", "max_input_channels": 6, "default_samplerate": 16000}, True),
        input_stream_factory=_make_fake_input_stream(seq, delay_sec=0.05),
        ctrl_factory=UnplugCtrl,
    )
    assert rc == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(e.get("event") == "warning" and e.get("code") == "usb_doa_disconnected" for e in events)
    err_ev = next(e for e in events if e.get("event") == "error")
    assert err_ev["code"] == "audio_device_disconnected"
    assert err_ev["storage_saved"] is True
    meta = json.loads(next(cfg.recordings_dir.glob("*.meta.json")).read_text(encoding="utf-8"))
    assert meta["storage_status"] == "saved"
    assert meta["stop_reason"] == "audio_device_disconnected"
    with wave.open(meta["segments"][0]["path"], "rb") as wf:
        assert wf.getnframes() == meta["total_frames"]
