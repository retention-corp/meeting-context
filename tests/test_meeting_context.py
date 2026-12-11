from __future__ import annotations

import dataclasses
import json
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
from meeting_context.doa import circular_distance_norm, circular_stats_deg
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
    fuse_acoustic_and_doa,
    load_external_transcript_words,
    reconstruct_whisper_words,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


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

    tagger = LiveSpeakerTagger(max_speakers=2)
    r1 = tagger.tag_utterance(1.0, 3.0, "안녕하세요 저는 김철수입니다.", embedding=v1)
    r2 = tagger.tag_utterance(4.0, 6.0, "반갑습니다 이영희입니다.", embedding=v2)
    r3 = tagger.tag_utterance(7.0, 9.0, "세번째 목소리지만 2명 고정 모드", embedding=v3)

    assert r1["speaker"] == "김철수"
    assert r2["speaker"] == "이영희"
    assert len(tagger.speakers_meta()) == 2
    assert r3["speaker_id"] in ("SPEAKER_01", "SPEAKER_02")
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
        port = 18973
        token = "test-secret-token"

        t = threading.Thread(
            target=serve_hub,
            kwargs={"bus_dir": hub_dir, "host": "127.0.0.1", "port": port, "token": token},
            daemon=True,
        )
        t.start()
        time.sleep(0.2)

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
        time.sleep(0.35)
        bus.close()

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
    stt_cmd = f"{sys.executable} {stt_script} --lang {{language}}"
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
    assert reading["turns"][0]["speaker"] == "Alice"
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
            f"{sys.executable} {stt_script}",
        ]
    )
    assert rc_rep == 0
    capsys.readouterr()
    res = read_live_meeting(bus_dir, last_minutes=0)
    assert len(res["turns"]) == 1
    assert res["turns"][0]["text"] == "Hello from external STT."
