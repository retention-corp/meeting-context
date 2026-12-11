"""Offline high-precision diarizer (Senko CoreML CAM++ + Motion-Aware XVF3800 DoA Fusion + Word Alignment).

Fixes over v1:
- Runs Whisper hallucination/repeat filter before word alignment (prevents trailing UNKNOWN repeat loops).
- Eliminates edge-word UNKNOWN leakage via widened nearest-speaker fallback + adjacent-word inheritance.
- Supports unlimited speaker counts (auto=0, or exact 1..N including 1 and 7+ large meetings) cleanly.
- Zero hardcoded personal paths (resolves whisper-cli / model via meeting_context.config).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppConfig, load_config
from .doa import circular_distance_norm, circular_stats_deg, load_doa_frames, summarize_doa_window
from .hallucination import drop_hallucination_segments


def fuse_acoustic_and_doa(
    subsegments: list[tuple[float, float]],
    embeddings: np.ndarray,
    base_labels: np.ndarray,
    doa_frames: list[dict],
    doa_weight: float = 0.25,
    motion_r_threshold: float = 0.65,
    short_turn_sec: float = 1.5,
    short_margin_thr: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse CAM++ embeddings with XVF3800 DoA frames, with automatic motion-drift guard."""
    times = [float(f["t_sec"]) for f in doa_frames]
    seg_doas: list[float | None] = []
    seg_overlaps: list[bool] = []
    for a, b in subsegments:
        ang, _r, ovl = summarize_doa_window(doa_frames, times, a, b)
        seg_doas.append(ang)
        seg_overlaps.append(ovl)

    uniq = sorted(set(int(x) for x in base_labels))
    seat_angles: dict[int, float | None] = {}
    seat_rs: dict[int, float] = {}
    for k in uniq:
        long_angs = [
            seg_doas[i]
            for i, lab in enumerate(base_labels)
            if int(lab) == k and seg_doas[i] is not None and (subsegments[i][1] - subsegments[i][0]) >= 1.0
        ]
        angs = long_angs or [
            seg_doas[i] for i, lab in enumerate(base_labels) if int(lab) == k and seg_doas[i] is not None
        ]
        mean_ang, r_val = circular_stats_deg(angs)
        seat_angles[k] = mean_ang
        seat_rs[k] = round(r_val, 3)

    valid_rs = [r for k, r in seat_rs.items() if seat_angles[k] is not None]
    median_r = float(np.median(valid_rs)) if valid_rs else 0.0

    meta: dict[str, Any] = {
        "doa_frames": len(doa_frames),
        "seat_angles_deg": {f"SPEAKER_{k+1:02d}": (round(v, 1) if v is not None else None) for k, v in seat_angles.items()},
        "seat_stability_r": {f"SPEAKER_{k+1:02d}": v for k, v in seat_rs.items()},
        "median_stability_r": round(median_r, 3),
        "overlap_subsegments": sum(seg_overlaps),
        "short_rescues": 0,
        "doa_reassignments": 0,
    }

    if not valid_rs or median_r < motion_r_threshold:
        meta["doa_mode"] = "disabled_motion_or_sparse_doa"
        return base_labels.copy(), meta

    meta["doa_mode"] = "stationary_hybrid_active"
    embs_n = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    durs = np.array([b - a for a, b in subsegments], dtype=np.float32)
    centroids: dict[int, np.ndarray] = {}
    for k in uniq:
        mask = (base_labels == k) & (durs >= 1.0)
        if not np.any(mask):
            mask = base_labels == k
        c = embs_n[mask].mean(axis=0)
        centroids[k] = c / max(float(np.linalg.norm(c)), 1e-8)

    final_labels = base_labels.copy()
    valid_ks = [k for k in uniq if seat_angles[k] is not None]
    if not valid_ks:
        return final_labels, meta

    for i, ((a, b), ang) in enumerate(zip(subsegments, seg_doas)):
        if ang is None:
            continue
        dur = b - a
        acoustic_scores = {k: float(embs_n[i] @ centroids[k]) for k in uniq}
        ranked = sorted(acoustic_scores.items(), key=lambda kv: kv[1], reverse=True)
        _top_k, top_s = ranked[0]
        margin = (top_s - ranked[1][1]) if len(ranked) > 1 else 1.0

        if dur < short_turn_sec and margin < short_margin_thr:
            best_k = min(
                valid_ks,
                key=lambda k: (1.0 - acoustic_scores[k]) * 0.4 + circular_distance_norm(ang, seat_angles[k]) * 0.6,
            )
            if best_k != int(final_labels[i]):
                final_labels[i] = best_k
                meta["short_rescues"] += 1
        else:
            best_k = min(
                valid_ks,
                key=lambda k: (1.0 - acoustic_scores[k]) * (1.0 - doa_weight)
                + circular_distance_norm(ang, seat_angles[k]) * doa_weight,
            )
            if best_k != int(final_labels[i]):
                final_labels[i] = best_k
                meta["doa_reassignments"] += 1

    return final_labels, meta


def normalize_to_wav16k(src_path: Path, dst_wav: Path, channel: int = 0) -> None:
    """Extract channel (default CH0=processed beam on XVF3800 or mono), highpass 80Hz + dynaudnorm."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_path),
        "-af",
        f"pan=mono|c0=c{channel},highpass=f=80,dynaudnorm=f=150:g=15:p=0.9:m=15",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def reconstruct_whisper_words(whisper_json_path: Path, filter_hallucinations: bool = True) -> tuple[list[dict], int]:
    """Decode whisper-cli -ojf JSON safely across split UTF-8 BPE tokens into word-level items.

    Returns (words, dropped_hallucination_segments).
    """
    raw = whisper_json_path.read_bytes()
    data = json.loads(raw.decode("utf-8", "replace"))
    raw_segs = [s for s in data.get("transcription", []) if str(s.get("text", "")).strip()]

    dropped = 0
    if filter_hallucinations:
        raw_segs, dropped = drop_hallucination_segments(raw_segs)

    words: list[dict] = []
    for seg in raw_segs:
        seg_text = str(seg.get("text", "")).strip()
        if not seg_text:
            continue
        seg_a = seg["offsets"]["from"] / 1000.0
        seg_b = seg["offsets"]["to"] / 1000.0
        tokens = [t for t in seg.get("tokens", []) if not t.get("text", "").startswith("[_")]
        if not tokens:
            words.append({"start": seg_a, "end": seg_b, "text": seg_text})
            continue
        clean_words = seg_text.split()
        spans = [(t["offsets"]["from"] / 1000.0, t["offsets"]["to"] / 1000.0, t.get("text", "")) for t in tokens]
        groups: list[tuple[float, float]] = []
        for ta, tb, txt in spans:
            if not groups or (txt.startswith(" ") and groups):
                groups.append((ta, tb))
            else:
                ga, gb = groups[-1]
                groups[-1] = (ga, max(gb, tb))
        if len(groups) == len(clean_words):
            for (ga, gb), w in zip(groups, clean_words):
                words.append({"start": ga, "end": max(gb, ga + 0.05), "text": w})
        else:
            total_chars = max(1, sum(len(w) for w in clean_words))
            cur = seg_a
            dur = max(0.05, seg_b - seg_a)
            for w in clean_words:
                w_dur = dur * (len(w) / total_chars)
                words.append({"start": round(cur, 3), "end": round(cur + w_dur, 3), "text": w})
                cur += w_dur
    return words, dropped


def align_words_to_diarization(
    words: list[dict],
    diar_segments: list[dict],
    name_map: dict[str, str],
    pause_split_sec: float = 1.2,
    nearest_max_gap_sec: float = 3.0,
) -> list[dict]:
    """Assign each word to overlapping diarization speaker, eliminating boundary UNKNOWN leaks."""
    tagged: list[dict] = []
    for w in words:
        a, b = float(w["start"]), float(w["end"])
        mid = (a + b) / 2.0
        c = Counter()
        for ds in diar_segments:
            if ds["end"] <= a - 0.08:
                continue
            if ds["start"] >= b + 0.08:
                break
            ov = min(ds["end"], b) - max(ds["start"], a)
            if ov > 0:
                c[ds["speaker"]] += ov
        if c:
            spk = c.most_common(1)[0][0]
        else:
            nearest = min(
                diar_segments,
                key=lambda ds: min(abs(ds["start"] - mid), abs(ds["end"] - mid)),
                default=None,
            )
            if nearest is not None:
                gap = min(abs(nearest["start"] - mid), abs(nearest["end"] - mid))
                spk = nearest["speaker"] if gap <= nearest_max_gap_sec else "UNKNOWN"
            else:
                spk = "UNKNOWN"
        tagged.append({"start": a, "end": b, "text": w["text"], "spk": spk})

    # Inherit speaker for short boundary UNKNOWN words sitting tightly next to an attributed word
    for idx, item in enumerate(tagged):
        if item["spk"] != "UNKNOWN":
            continue
        best_spk = None
        best_gap = 1.5
        if idx > 0 and tagged[idx - 1]["spk"] != "UNKNOWN":
            g = max(0.0, item["start"] - tagged[idx - 1]["end"])
            if g <= best_gap:
                best_gap = g
                best_spk = tagged[idx - 1]["spk"]
        if idx + 1 < len(tagged) and tagged[idx + 1]["spk"] != "UNKNOWN":
            g = max(0.0, tagged[idx + 1]["start"] - item["end"])
            if g <= best_gap:
                best_gap = g
                best_spk = tagged[idx + 1]["spk"]
        if best_spk is not None:
            item["spk"] = best_spk

    # Smooth single-word (<0.35s) island flickers when sandwiched tightly (<0.25s gap) by one speaker
    for i in range(1, len(tagged) - 1):
        cur, prev, nxt = tagged[i], tagged[i - 1], tagged[i + 1]
        if (
            prev["spk"] == nxt["spk"]
            and cur["spk"] != prev["spk"]
            and (cur["end"] - cur["start"]) < 0.35
            and (cur["start"] - prev["end"]) < 0.25
            and (nxt["start"] - cur["end"]) < 0.25
        ):
            cur["spk"] = prev["spk"]

    turns: list[dict] = []
    for item in tagged:
        a, b, spk = item["start"], item["end"], item["spk"]
        display = name_map.get(spk, spk)
        if not turns or turns[-1]["speaker"] != display or a - turns[-1]["end"] > pause_split_sec:
            turns.append(
                {
                    "start": round(a, 2),
                    "end": round(b, 2),
                    "speaker": display,
                    "raw_speaker": spk,
                    "words": [item["text"]],
                }
            )
        else:
            turns[-1]["end"] = round(max(turns[-1]["end"], b), 2)
            turns[-1]["words"].append(item["text"])
    for t in turns:
        t["text"] = " ".join(t.pop("words")).strip()
    return turns


def match_profiles(
    centroids: dict[str, np.ndarray],
    profiles: dict[str, list[float]],
    min_score: float = 0.72,
    min_margin: float = 0.035,
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    refs = {k: np.asarray(v, dtype=np.float32) for k, v in profiles.items()}
    refs = {k: v / np.linalg.norm(v) for k, v in refs.items()}
    scores: dict[str, dict[str, float]] = {}
    pairs: list[tuple[float, str, str]] = []
    for spk, vec in sorted(centroids.items()):
        vn = vec / max(float(np.linalg.norm(vec)), 1e-8)
        sc = {name: round(float(vn @ ref), 4) for name, ref in refs.items()}
        scores[spk] = sc
        for name, val in sc.items():
            pairs.append((val, spk, name))
    pairs.sort(reverse=True)
    assigned: dict[str, str] = {}
    used_spks, used_names = set(), set()
    for val, spk, name in pairs:
        if spk in used_spks or name in used_names:
            continue
        others = [v for n, v in scores[spk].items() if n != name]
        margin = val - max(others) if others else val
        if val >= min_score and margin >= min_margin:
            assigned[spk] = name
            used_spks.add(spk)
            used_names.add(name)
    return assigned, scores


def merge_labeled_subsegments(subsegments: list[tuple[float, float]], labels: np.ndarray) -> list[dict]:
    out: list[dict] = []
    for (a, b), lab in zip(subsegments, labels):
        spk = f"SPEAKER_{int(lab)+1:02d}"
        if out and out[-1]["speaker"] == spk and a <= out[-1]["end"] + 0.05:
            out[-1]["end"] = round(max(out[-1]["end"], float(b)), 3)
        else:
            out.append({"start": round(float(a), 3), "end": round(float(b), 3), "speaker": spk})
    return out


def format_mmss(sec: float) -> str:
    m, s = divmod(sec, 60.0)
    return f"{int(m):02d}:{s:04.1f}"


def load_external_transcript_words(transcript_path: Path, filter_hallucinations: bool = True) -> tuple[list[dict], int]:
    """Load word-level timestamps from whisper.cpp `-ojf` JSON or generic external STT JSON (Soniox, Deepgram, WhisperX)."""
    raw = transcript_path.read_bytes()
    data = json.loads(raw.decode("utf-8", "replace"))
    if isinstance(data, dict) and "transcription" in data:
        return reconstruct_whisper_words(transcript_path, filter_hallucinations=filter_hallucinations)

    items = (
        data
        if isinstance(data, list)
        else (data.get("words") or data.get("tokens") or data.get("segments") or [])
    )
    words: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue
        if "start_ms" in item and "end_ms" in item:
            a = float(item["start_ms"]) / 1000.0
            b = float(item["end_ms"]) / 1000.0
        else:
            a = float(item.get("start", item.get("t0", 0.0)))
            b = float(item.get("end", item.get("t1", a + 0.05)))
        words.append({"start": a, "end": max(b, a + 0.05), "text": text})
    return words, 0


def run_offline_diarization(
    audio_path: Path,
    *,
    doa_path: Path | None = None,
    channel: int = 0,
    speakers: int = 0,
    doa_weight: float = 0.25,
    profiles_path: Path | None = None,
    transcribe: bool = False,
    transcript_json: Path | None = None,
    language: str = "auto",
    out_prefix: Path | None = None,
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    """Run canonical Track-2 offline diarization with optional Whisper or external transcript alignment."""
    import senko
    from senko.cluster.cluster_cpu import CommonClustering

    cfg = cfg or load_config()
    audio_path = audio_path.expanduser().resolve()
    out_prefix = out_prefix.expanduser() if out_prefix else audio_path.with_suffix("")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    diarizer = senko.Diarizer(device="auto", warmup=False, quiet=True)
    dropped_hallucinations = 0

    with tempfile.TemporaryDirectory() as td:
        norm_wav = Path(td) / "norm16k.wav"
        normalize_to_wav16k(audio_path, norm_wav, channel=channel)
        res = diarizer.diarize(str(norm_wav), accurate=True, generate_colors=False)
        if res is None:
            raise RuntimeError("No speech detected.")

        subsegs = diarizer._generate_subsegments(res["vad"], True)
        ff, fl, fo, fd = diarizer._extract_fbank_features(str(norm_wav), subsegs)
        embs = diarizer._generate_embeddings(ff, fl, [int(x) for x in fo], fd)

        if speakers == 1 or len(embs) <= 1:
            labels = np.zeros(len(embs), dtype=int)
            method = "senko-coreml-single"
        elif speakers > 1:
            eff_spks = min(speakers, len(embs))
            min_cs = max(1, min(4, len(embs) // max(1, eff_spks)))
            cl = CommonClustering(
                cluster_type="spectral",
                mer_cos=0.95,
                min_num_spks=eff_spks,
                max_num_spks=eff_spks,
                min_cluster_size=min_cs,
                oracle_num=eff_spks,
                pval=0.012,
            )
            labels = cl(embs)
            method = f"senko-coreml-spectral-oracle{eff_spks}"
        else:
            if len(embs) < 40:
                labels = diarizer.spectral_cluster(embs)
            else:
                labels = diarizer.umap_hdbscan_cluster(embs)
            method = "senko-coreml-auto"

        doa_meta = None
        if doa_path and doa_path.expanduser().exists():
            doa_frames = load_doa_frames(doa_path.expanduser())
            labels, doa_meta = fuse_acoustic_and_doa(
                subsegs, embs, np.asarray(labels), doa_frames, doa_weight=doa_weight
            )
            method += f"+{doa_meta['doa_mode']}"

        diar_segs = merge_labeled_subsegments(subsegs, np.asarray(labels))
        centroids: dict[str, np.ndarray] = {}
        for k in sorted(set(int(x) for x in labels)):
            v = embs[np.asarray(labels) == k].mean(axis=0)
            centroids[f"SPEAKER_{k+1:02d}"] = v / max(float(np.linalg.norm(v)), 1e-8)

        name_map: dict[str, str] = {}
        profile_scores: dict[str, dict[str, float]] = {}
        if profiles_path and profiles_path.expanduser().exists():
            profiles = json.loads(profiles_path.expanduser().read_text(encoding="utf-8"))
            name_map, profile_scores = match_profiles(centroids, profiles)

        turns = None
        if transcript_json and transcript_json.expanduser().exists():
            words, dropped_hallucinations = load_external_transcript_words(transcript_json.expanduser())
            turns = align_words_to_diarization(words, diar_segs, name_map)
        elif transcribe:
            if not cfg.whisper_cli or not cfg.whisper_model:
                raise RuntimeError("whisper-cli or whisper model not found; set WHISPER_CLI_BIN and WHISPER_MODEL.")
            w_out = Path(td) / "whisper_out"
            subprocess.run(
                [
                    cfg.whisper_cli,
                    "-m",
                    cfg.whisper_model,
                    "-l",
                    language,
                    "-t",
                    "8",
                    "-mc",
                    "0",
                    "-ojf",
                    "-of",
                    str(w_out),
                    str(norm_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            words, dropped_hallucinations = reconstruct_whisper_words(Path(f"{w_out}.json"))
            turns = align_words_to_diarization(words, diar_segs, name_map)

    payload: dict[str, Any] = {
        "audio": str(audio_path),
        "method": method,
        "elapsed_seconds": round(time.time() - t0, 2),
        "speakers": len(centroids),
        "name_map": name_map,
        "profile_scores": profile_scores,
        "doa_fusion": doa_meta,
        "dropped_hallucinations": dropped_hallucinations,
        "segments": diar_segs,
        "turns": turns,
    }
    json_out = Path(f"{out_prefix}.diarized.json")
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    txt_out = None
    if turns:
        txt_out = Path(f"{out_prefix}.diarized.txt")
        lines = [f"# Speaker-Diarized Transcript ({audio_path.name}, {method})\n"]
        for t in turns:
            lines.append(f"[{format_mmss(t['start'])}–{format_mmss(t['end'])}] {t['speaker']}: {t['text']}")
        txt_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload["json_out"] = str(json_out)
    payload["txt_out"] = str(txt_out) if txt_out else None
    return payload
