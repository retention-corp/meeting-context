"""Pure circular statistics and XVF3800 Direction-of-Arrival (DoA) window summaries."""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np


def circular_stats_deg(angles_deg: Sequence[float]) -> tuple[float | None, float]:
    """Return (circular_mean_deg in [0, 360), resultant_length R in [0, 1])."""
    if not angles_deg:
        return None, 0.0
    rads = np.radians(angles_deg)
    s = float(np.mean(np.sin(rads)))
    c = float(np.mean(np.cos(rads)))
    r = math.hypot(s, c)
    mean_deg = math.degrees(math.atan2(s, c)) % 360.0
    return mean_deg, r


def circular_distance_deg(a_deg: float, b_deg: float) -> float:
    """Shortest angular difference in degrees [0, 180]."""
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def circular_distance_norm(a_deg: float, b_deg: float) -> float:
    """Normalized circular distance in [0, 1] where 180 deg = 1.0."""
    return circular_distance_deg(a_deg, b_deg) / 180.0


def load_doa_frames(doa_path: Path) -> list[dict]:
    frames: list[dict] = []
    with doa_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            frames.append(json.loads(line))
    frames.sort(key=lambda x: float(x["t_sec"]))
    return frames


def summarize_doa_window(
    frames: Sequence[dict],
    times: Sequence[float],
    start: float,
    end: float,
    energy_thr: float = 0.01,
) -> tuple[float | None, float, bool]:
    """Compute (circular_mean_deg, resultant_R, has_overlap) over speech-active frames in [start, end]."""
    lo = bisect.bisect_left(times, start)
    hi = bisect.bisect_right(times, end)
    angles: list[float] = []
    overlap_frames = 0
    for fr in frames[lo:hi]:
        sp = fr.get("spenergy") or []
        active = bool(fr.get("speech")) and (not sp or max(sp) >= energy_thr)
        if active:
            angles.append(float(fr["doa_deg"]) % 360.0)
        if fr.get("overlap"):
            overlap_frames += 1
    mean_deg, r = circular_stats_deg(angles)
    has_overlap = overlap_frames >= 2
    return mean_deg, r, has_overlap


def align_doa_clock_to_audio(
    doa_frames: Sequence[dict],
    audio_duration_sec: float,
    *,
    min_drift_sec: float = 1.0,
    max_drift_ratio: float = 0.02,
) -> tuple[list[dict], dict[str, object]]:
    """Linearly align legacy monotonic-clock DoA frames to the audio sample timeline within a safe crystal-drift band.

    Only applies scaling when |raw_drift| >= min_drift_sec AND |audio_dur / doa_dur - 1.0| <= max_drift_ratio
    so truncated DoA logs (e.g. mid-session USB unplug) are never warped.
    """
    frames_list = list(doa_frames)
    if not frames_list or audio_duration_sec <= 0.0:
        return frames_list, {"applied": False, "reason": "no_doa_or_duration"}

    doa_max_t = float(frames_list[-1].get("t_sec", 0.0))
    if doa_max_t <= 0.0:
        return frames_list, {"applied": False, "reason": "zero_doa_span"}

    raw_drift = doa_max_t - float(audio_duration_sec)
    scale = float(audio_duration_sec) / doa_max_t
    ratio_err = abs(scale - 1.0)

    if abs(raw_drift) < min_drift_sec:
        return frames_list, {
            "applied": False,
            "reason": "within_tolerance",
            "raw_drift_sec": round(raw_drift, 3),
            "scale": round(scale, 6),
        }

    if ratio_err > max_drift_ratio:
        return frames_list, {
            "applied": False,
            "reason": "ratio_out_of_clock_drift_band",
            "raw_drift_sec": round(raw_drift, 3),
            "doa_duration_sec": round(doa_max_t, 3),
            "audio_duration_sec": round(float(audio_duration_sec), 3),
            "scale": round(scale, 6),
        }

    aligned: list[dict] = []
    for fr in frames_list:
        item = dict(fr)
        item["t_sec"] = round(float(fr["t_sec"]) * scale, 4)
        aligned.append(item)

    return aligned, {
        "applied": True,
        "raw_drift_sec": round(raw_drift, 3),
        "doa_duration_sec": round(doa_max_t, 3),
        "audio_duration_sec": round(float(audio_duration_sec), 3),
        "scale": round(scale, 6),
    }
