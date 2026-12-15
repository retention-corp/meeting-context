"""Offline high-precision diarizer (Senko CoreML CAM++ + Motion-Aware XVF3800 DoA Fusion + Word Alignment).

Supports both single audio files and multi-segment session manifests (.meta.json) as one logical
session with resumable per-segment checkpointing and cross-segment CAM++ speaker stitching.
"""
from __future__ import annotations

import bisect
import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import AppConfig, load_config
from .doa import (
    align_doa_clock_to_audio,
    circular_distance_norm,
    circular_stats_deg,
    load_doa_frames,
    summarize_doa_window,
)
from .hallucination import drop_hallucination_segments
from .storage import (
    RecorderAlreadyRunningError,
    RecorderLock,
    atomic_write_json,
    find_pending_diarizations,
    reconcile_interrupted_recordings,
    resolve_session_input,
    session_stem_from_path,
)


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


def slice_doa_frames(
    doa_frames: list[dict],
    doa_times: list[float],
    start_sec: float,
    end_sec: float,
    pad_sec: float = 0.5,
) -> list[dict]:
    """Slice global DoA frames for [start_sec, end_sec] and shift t_sec relative to start_sec."""
    if not doa_frames:
        return []
    lo = bisect.bisect_left(doa_times, start_sec - pad_sec)
    hi = bisect.bisect_right(doa_times, end_sec + pad_sec)
    shifted: list[dict] = []
    for fr in doa_frames[lo:hi]:
        local_t = float(fr["t_sec"]) - start_sec
        if local_t < -pad_sec:
            continue
        item = dict(fr)
        item["t_sec"] = round(max(0.0, local_t), 4)
        shifted.append(item)
    return shifted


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
    """Decode whisper-cli -ojf JSON safely across split UTF-8 BPE tokens into word-level items."""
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
    diar_sorted = sorted(diar_segments, key=lambda ds: (float(ds["start"]), float(ds["end"])))
    diar_starts = [float(ds["start"]) for ds in diar_sorted]

    tagged: list[dict] = []
    for w in words:
        a, b = float(w["start"]), float(w["end"])
        mid = (a + b) / 2.0
        c: Counter[str] = Counter()

        # Find candidate diarization segments via binary search + small lookback window
        pos = bisect.bisect_right(diar_starts, b + 0.08)
        scan_lo = max(0, bisect.bisect_left(diar_starts, a - 60.0))
        for idx in range(scan_lo, pos):
            ds = diar_sorted[idx]
            if ds["end"] <= a - 0.08:
                continue
            ov = min(ds["end"], b) - max(ds["start"], a)
            if ov > 0:
                c[ds["speaker"]] += ov

        if c:
            spk = c.most_common(1)[0][0]
        elif diar_sorted:
            cand_lo = max(0, pos - 20)
            cand_hi = min(len(diar_sorted), pos + 5)
            nearest = min(
                diar_sorted[cand_lo:cand_hi],
                key=lambda ds: min(abs(ds["start"] - mid), abs(ds["end"] - mid)),
            )
            gap = min(abs(nearest["start"] - mid), abs(nearest["end"] - mid))
            spk = nearest["speaker"] if gap <= nearest_max_gap_sec else "UNKNOWN"
        else:
            spk = "UNKNOWN"
        tagged.append({"start": a, "end": b, "text": w["text"], "spk": spk})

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
    sec = max(0.0, float(sec))
    if sec >= 3600.0:
        h = int(sec // 3600)
        rem = sec - h * 3600.0
        m, s = divmod(rem, 60.0)
        return f"{h:02d}:{int(m):02d}:{s:04.1f}"
    m, s = divmod(sec, 60.0)
    return f"{int(m):02d}:{s:04.1f}"


def load_external_transcript_words(transcript_path: Path, filter_hallucinations: bool = True) -> tuple[list[dict], int]:
    """Load word-level timestamps from whisper.cpp `-ojf` JSON or generic external STT JSON."""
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


def stitch_segment_speakers(
    part_results: list[dict[str, Any]],
    *,
    stitch_threshold: float = 0.62,
    max_speakers: int = 0,
) -> tuple[list[dict], dict[str, np.ndarray], list[dict], list[dict[str, str]], int]:
    """Align local speaker IDs across sequential segments by CAM++ centroid cosine similarity.

    Returns (global_diar_segments, global_centroids, global_words, per_part_maps, total_dropped_hallucinations).
    """
    global_bank: dict[str, dict[str, Any]] = {}
    global_diar_segs: list[dict] = []
    global_words: list[dict] = []
    per_part_maps: list[dict[str, str]] = []
    total_dropped = 0

    for part in sorted(part_results, key=lambda p: int(p["index"])):
        offset_sec = float(part.get("start_sec", 0.0))
        local_centroids_raw = part.get("centroids") or {}
        local_weights = part.get("speaker_durations") or {}
        total_dropped += int(part.get("dropped_hallucinations", 0))

        local_vecs: dict[str, np.ndarray] = {}
        for lspk, vec_raw in sorted(local_centroids_raw.items()):
            v = np.asarray(vec_raw, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            if norm > 1e-8:
                local_vecs[lspk] = v / norm

        part_map: dict[str, str] = {}
        used_globals: set[str] = set()

        if global_bank and local_vecs:
            pairs: list[tuple[float, str, str]] = []
            for lspk, lvec in local_vecs.items():
                for gspk, ginfo in global_bank.items():
                    sim = float(lvec @ ginfo["centroid"])
                    pairs.append((sim, lspk, gspk))
            pairs.sort(reverse=True)
            for sim, lspk, gspk in pairs:
                if lspk in part_map or gspk in used_globals:
                    continue
                if sim >= stitch_threshold:
                    part_map[lspk] = gspk
                    used_globals.add(gspk)

        for lspk, lvec in local_vecs.items():
            if lspk in part_map:
                continue
            if max_speakers > 0 and len(global_bank) >= max_speakers:
                avail = [g for g in global_bank if g not in used_globals] or list(global_bank.keys())
                best_g = max(avail, key=lambda g: float(lvec @ global_bank[g]["centroid"]))
                part_map[lspk] = best_g
                used_globals.add(best_g)
            else:
                new_gid = f"SPEAKER_{len(global_bank) + 1:02d}"
                part_map[lspk] = new_gid
                used_globals.add(new_gid)
                global_bank[new_gid] = {
                    "centroid": lvec.copy(),
                    "weight": 0.0,
                }

        for lspk, gspk in part_map.items():
            lvec = local_vecs[lspk]
            w = max(0.5, float(local_weights.get(lspk, 1.0)))
            entry = global_bank[gspk]
            if entry["weight"] == 0.0:
                entry["centroid"] = lvec.copy()
                entry["weight"] = w
            else:
                blended = entry["centroid"] * entry["weight"] + lvec * w
                norm = float(np.linalg.norm(blended))
                if norm > 1e-8:
                    entry["centroid"] = blended / norm
                entry["weight"] += w

        per_part_maps.append(part_map)

        for seg in part.get("segments") or []:
            a = round(float(seg["start"]) + offset_sec, 3)
            b = round(float(seg["end"]) + offset_sec, 3)
            gspk = part_map.get(seg["speaker"], seg["speaker"])
            if global_diar_segs and global_diar_segs[-1]["speaker"] == gspk and a <= global_diar_segs[-1]["end"] + 0.15:
                global_diar_segs[-1]["end"] = round(max(global_diar_segs[-1]["end"], b), 3)
            else:
                global_diar_segs.append({"start": a, "end": b, "speaker": gspk})

        for w in part.get("words") or []:
            global_words.append(
                {
                    "start": round(float(w["start"]) + offset_sec, 3),
                    "end": round(float(w["end"]) + offset_sec, 3),
                    "text": w["text"],
                }
            )

    global_centroids = {gid: info["centroid"] for gid, info in global_bank.items()}
    return global_diar_segs, global_centroids, global_words, per_part_maps, total_dropped


def _diarize_single_wav(
    wav_path: Path,
    *,
    diarizer: Any,
    doa_frames: list[dict] | None,
    channel: int,
    speakers: int,
    doa_weight: float,
    transcribe: bool,
    language: str,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Run Senko + optional DoA fusion + optional whisper-cli on one WAV segment."""
    from senko.cluster.cluster_cpu import CommonClustering

    t0 = time.time()
    dropped_hallucinations = 0
    with tempfile.TemporaryDirectory() as td:
        norm_wav = Path(td) / "norm16k.wav"
        normalize_to_wav16k(wav_path, norm_wav, channel=channel)
        res = diarizer.diarize(str(norm_wav), accurate=True, generate_colors=False)
        if res is None:
            return {
                "method": "senko-coreml-silent",
                "elapsed_seconds": round(time.time() - t0, 2),
                "centroids": {},
                "speaker_durations": {},
                "segments": [],
                "words": [],
                "doa_fusion": None,
                "dropped_hallucinations": 0,
                "transcribed": bool(transcribe),
            }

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
        if doa_frames:
            labels, doa_meta = fuse_acoustic_and_doa(
                subsegs, embs, np.asarray(labels), doa_frames, doa_weight=doa_weight
            )
            method += f"+{doa_meta['doa_mode']}"

        diar_segs = merge_labeled_subsegments(subsegs, np.asarray(labels))
        centroids_list: dict[str, list[float]] = {}
        spk_durs: dict[str, float] = {}
        labels_arr = np.asarray(labels)
        for k in sorted(set(int(x) for x in labels_arr)):
            mask = labels_arr == k
            v = embs[mask].mean(axis=0)
            vn = v / max(float(np.linalg.norm(v)), 1e-8)
            spk_id = f"SPEAKER_{k+1:02d}"
            centroids_list[spk_id] = [round(float(x), 6) for x in vn.tolist()]
            spk_durs[spk_id] = round(
                sum(float(subsegs[i][1] - subsegs[i][0]) for i in range(len(subsegs)) if mask[i]),
                3,
            )

        words: list[dict] = []
        if transcribe:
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

    return {
        "method": method,
        "elapsed_seconds": round(time.time() - t0, 2),
        "centroids": centroids_list,
        "speaker_durations": spk_durs,
        "segments": diar_segs,
        "words": words,
        "doa_fusion": doa_meta,
        "dropped_hallucinations": dropped_hallucinations,
        "transcribed": bool(transcribe),
    }


def _update_manifest_status(
    manifest_path: Path | None,
    *,
    status: str,
    json_out: str | None = None,
    txt_out: str | None = None,
    error: str | None = None,
    pid: int | None = None,
) -> None:
    if manifest_path is None or not manifest_path.exists():
        return
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        data["diarization_status"] = status
        data["diarization_error"] = error
        data["diarization_pid"] = pid
        if json_out is not None:
            data["diarized_json"] = json_out
        if txt_out is not None:
            data["diarized_txt"] = txt_out
        atomic_write_json(manifest_path, data)
    except Exception:
        pass


def run_offline_diarization(
    audio_or_manifest_path: Path,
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
    resume: bool = True,
    stitch_threshold: float = 0.62,
    cfg: AppConfig | None = None,
    segment_diarizer_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run canonical Track-2 offline diarization on a single WAV or multi-segment session manifest."""
    cfg = cfg or load_config()
    input_path = Path(audio_or_manifest_path).expanduser().resolve()
    session, manifest_path = resolve_session_input(input_path)
    segments_meta = session.get("segments") or []
    if not segments_meta:
        raise RuntimeError(f"No audio segments found for {input_path}")

    stem = session.get("session_id") or session_stem_from_path(input_path)
    out_prefix = out_prefix.expanduser() if out_prefix else (input_path.parent / stem)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    resolved_doa = doa_path.expanduser() if doa_path else None
    if resolved_doa is None and session.get("doa_jsonl"):
        cand = Path(str(session["doa_jsonl"])).expanduser()
        if cand.exists():
            resolved_doa = cand

    all_doa_frames: list[dict] = []
    all_doa_times: list[float] = []
    doa_clock_align_meta: dict[str, Any] | None = None
    if resolved_doa and resolved_doa.exists():
        raw_doa_frames = load_doa_frames(resolved_doa)
        total_audio_dur = max(
            float(session.get("wav_duration_sec") or 0.0),
            max((float(s.get("end_sec", 0.0)) for s in segments_meta), default=0.0),
        )
        all_doa_frames, doa_clock_align_meta = align_doa_clock_to_audio(
            raw_doa_frames,
            total_audio_dur,
        )
        all_doa_times = [float(f["t_sec"]) for f in all_doa_frames]

    t0 = time.time()
    diarize_lock = RecorderLock(Path(f"{out_prefix}.diarize.lock"), session_id=stem)
    diarize_lock.acquire()
    _update_manifest_status(manifest_path, status="running", error=None, pid=os.getpid())

    try:
        diarizer = None
        if segment_diarizer_fn is None:
            import senko

            diarizer = senko.Diarizer(device="auto", warmup=False, quiet=True)

        want_part_transcribe = bool(transcribe and not (transcript_json and transcript_json.expanduser().exists()))
        is_multi = len(segments_meta) > 1
        ckpt_dir = Path(f"{out_prefix}.diarize_parts") if is_multi else None
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)

        part_results: list[dict[str, Any]] = []
        for seg in sorted(segments_meta, key=lambda s: int(s["index"])):
            seg_idx = int(seg["index"])
            seg_path = Path(str(seg["path"])).expanduser()
            if not seg_path.is_absolute():
                seg_path = (input_path.parent / seg_path).resolve()
            if not seg_path.exists():
                raise FileNotFoundError(f"Segment {seg_idx} audio file missing: {seg_path}")

            seg_start = float(seg.get("start_sec", 0.0))
            seg_end = float(seg.get("end_sec", 0.0))
            seg_frames = int(seg.get("frames", 0))

            ckpt_path = ckpt_dir / f"part{seg_idx:03d}.json" if ckpt_dir is not None else None
            if resume and ckpt_path is not None and ckpt_path.exists():
                try:
                    cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    if (
                        int(cached.get("frames", -1)) == seg_frames
                        and (not want_part_transcribe or cached.get("transcribed") is True)
                    ):
                        part_results.append(cached)
                        continue
                except Exception:
                    pass

            if is_multi and all_doa_frames:
                seg_doa = slice_doa_frames(all_doa_frames, all_doa_times, seg_start, seg_end)
            else:
                seg_doa = all_doa_frames or None

            if segment_diarizer_fn is not None:
                part_res = segment_diarizer_fn(
                    seg_path,
                    doa_frames=seg_doa,
                    channel=channel,
                    speakers=speakers,
                    doa_weight=doa_weight,
                    transcribe=want_part_transcribe,
                    language=language,
                    cfg=cfg,
                )
            else:
                part_res = _diarize_single_wav(
                    seg_path,
                    diarizer=diarizer,
                    doa_frames=seg_doa,
                    channel=channel,
                    speakers=speakers,
                    doa_weight=doa_weight,
                    transcribe=want_part_transcribe,
                    language=language,
                    cfg=cfg,
                )

            part_record = {
                "index": seg_idx,
                "path": str(seg_path),
                "start_sec": seg_start,
                "end_sec": seg_end,
                "frames": seg_frames,
                **part_res,
            }
            if ckpt_path is not None:
                atomic_write_json(ckpt_path, part_record)
            part_results.append(part_record)

        if is_multi:
            diar_segs, centroids, part_words, part_maps, dropped_hallucinations = stitch_segment_speakers(
                part_results,
                stitch_threshold=stitch_threshold,
                max_speakers=speakers,
            )
            methods = sorted(set(str(p.get("method", "")) for p in part_results if p.get("method")))
            method = f"segmented({len(part_results)}):{'+'.join(methods[:2])}"
            doa_meta: Any = {
                "clock_drift_alignment": doa_clock_align_meta,
                "parts": [
                    {"index": p["index"], "doa_fusion": p.get("doa_fusion")}
                    for p in part_results
                    if p.get("doa_fusion") is not None
                ],
                "speaker_maps": part_maps,
            }
        else:
            p0 = part_results[0]
            if not p0.get("segments") and not p0.get("words") and p0.get("method") == "senko-coreml-silent":
                raise RuntimeError("No speech detected.")
            diar_segs = p0.get("segments") or []
            centroids = {
                k: np.asarray(v, dtype=np.float32)
                for k, v in (p0.get("centroids") or {}).items()
            }
            part_words = p0.get("words") or []
            dropped_hallucinations = int(p0.get("dropped_hallucinations", 0))
            method = str(p0.get("method") or "senko-coreml")
            doa_meta = p0.get("doa_fusion")
            if isinstance(doa_meta, dict) and doa_clock_align_meta is not None:
                doa_meta = {**doa_meta, "clock_drift_alignment": doa_clock_align_meta}

        name_map: dict[str, str] = {}
        profile_scores: dict[str, dict[str, float]] = {}
        if profiles_path and profiles_path.expanduser().exists() and centroids:
            profiles = json.loads(profiles_path.expanduser().read_text(encoding="utf-8"))
            name_map, profile_scores = match_profiles(centroids, profiles)

        turns = None
        if transcript_json and transcript_json.expanduser().exists():
            ext_words, ext_dropped = load_external_transcript_words(transcript_json.expanduser())
            dropped_hallucinations += ext_dropped
            turns = align_words_to_diarization(ext_words, diar_segs, name_map)
        elif transcribe:
            turns = align_words_to_diarization(part_words, diar_segs, name_map)

        payload: dict[str, Any] = {
            "session_id": stem,
            "audio": str(input_path),
            "segment_count": len(segments_meta),
            "source_segments": [
                {
                    "index": int(s["index"]),
                    "path": str(s["path"]),
                    "start_sec": float(s.get("start_sec", 0.0)),
                    "end_sec": float(s.get("end_sec", 0.0)),
                }
                for s in segments_meta
            ],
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
        atomic_write_json(json_out, payload)

        txt_out = None
        if turns is not None:
            txt_out = Path(f"{out_prefix}.diarized.txt")
            lines = [f"# Speaker-Diarized Transcript ({stem}, {method})\n"]
            for t in turns:
                lines.append(f"[{format_mmss(t['start'])}–{format_mmss(t['end'])}] {t['speaker']}: {t['text']}")
            txt_tmp = txt_out.with_suffix(".txt.tmp")
            txt_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            txt_tmp.replace(txt_out)

        _update_manifest_status(
            manifest_path,
            status="completed",
            json_out=str(json_out),
            txt_out=str(txt_out) if txt_out else None,
            error=None,
            pid=None,
        )
        payload["json_out"] = str(json_out)
        payload["txt_out"] = str(txt_out) if txt_out else None
        return payload
    except Exception as exc:
        _update_manifest_status(manifest_path, status="failed", error=str(exc), pid=None)
        raise
    finally:
        diarize_lock.release()


def resume_pending_diarizations(
    recordings_dir: Path,
    *,
    transcribe: bool = True,
    language: str | None = None,
    dry_run: bool = False,
    cfg: AppConfig | None = None,
    active_lock_path: Path | None = None,
    diarize_fn: Callable[..., dict[str, Any]] | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """Reconcile crashed recordings and resume all pending/interrupted/failed Track-2 diarizations."""
    cfg = cfg or load_config()
    rec_dir = Path(recordings_dir).expanduser()
    reconciled = reconcile_interrupted_recordings(
        rec_dir,
        active_lock_path=active_lock_path or (cfg.bus_dir / "recorder.lock"),
        pid_alive_fn=pid_alive_fn,
    )
    pending = find_pending_diarizations(rec_dir, pid_alive_fn=pid_alive_fn)
    report: dict[str, Any] = {
        "recordings_dir": str(rec_dir),
        "reconciled": reconciled,
        "pending_count": len(pending),
        "pending": pending,
        "completed": [],
        "failed": [],
        "skipped_busy": [],
    }
    if dry_run or not pending:
        return report

    runner = diarize_fn or run_offline_diarization
    for item in pending:
        mpath = Path(item["manifest_path"])
        eff_lang = language or item.get("language") or cfg.language
        doa_p = Path(item["doa_jsonl"]) if item.get("doa_jsonl") else None
        try:
            res = runner(
                mpath,
                doa_path=doa_p if (doa_p and doa_p.exists()) else None,
                transcribe=transcribe,
                language=eff_lang,
                resume=True,
                cfg=cfg,
            )
            report["completed"].append(
                {
                    "session_id": item["session_id"],
                    "manifest_path": str(mpath),
                    "json_out": res.get("json_out"),
                    "txt_out": res.get("txt_out"),
                }
            )
        except RecorderAlreadyRunningError:
            report["skipped_busy"].append(item["session_id"])
        except Exception as exc:
            report["failed"].append(
                {
                    "session_id": item["session_id"],
                    "manifest_path": str(mpath),
                    "error": str(exc),
                }
            )
    return report
