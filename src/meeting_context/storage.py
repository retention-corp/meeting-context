"""Crash-safe segmented WAV storage, session manifests, process locking, disk guards, and 4 GiB+ recovery."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import threading
import time
import unicodedata
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


RIFF_MAX_DATA_BYTES = 0xFFFFFFFF - 36
SAFE_RIFF_HARD_CAP_BYTES = 3_500_000_000
DEFAULT_MAX_SEGMENT_SEC = 3600.0
DEFAULT_MAX_SEGMENT_BYTES = 2_000_000_000
DEFAULT_MIN_FREE_BYTES = 512 * 1024 * 1024
DEFAULT_WARN_FREE_BYTES = 2 * 1024 * 1024 * 1024

_PART_RE = re.compile(r"^(?P<stem>.+)\.part(?P<idx>\d{3,})\.wav$", re.IGNORECASE)
_UNSAFE_NAME_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]+')


def sanitize_session_name(name: str, max_len: int = 80) -> str:
    """Normalize a user-provided meeting name into a safe cross-platform filename fragment."""
    raw = unicodedata.normalize("NFC", str(name or ""))
    cleaned = _UNSAFE_NAME_RE.sub("-", raw)
    cleaned = cleaned.replace("..", "-")
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".- ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(".- ")
    return cleaned or "meeting"


def allocate_unique_stem(target_dir: Path, stamp: str, safe_name: str) -> str:
    """Allocate a collision-free session stem so rapid restarts never overwrite prior recordings."""
    base = f"{stamp}_{safe_name}"
    candidate = base
    suffix = 2
    while (
        (target_dir / f"{candidate}.meta.json").exists()
        or (target_dir / f"{candidate}.part001.wav").exists()
        or (target_dir / f"{candidate}.wav").exists()
    ):
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def probe_writable_dir(target_dir: Path) -> None:
    """Verify target_dir is writable and guard against unmounted /Volumes/<name> paths on macOS."""
    resolved = Path(target_dir).expanduser()
    parts = resolved.parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        mount_root = Path("/Volumes") / parts[2]
        if not mount_root.exists():
            raise OSError(f"External volume is not mounted: {mount_root}")
    resolved.mkdir(parents=True, exist_ok=True)
    probe = resolved / f".mc_write_probe_{os.getpid()}_{threading.get_ident()}"
    try:
        probe.write_bytes(b"")
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def session_stem_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".meta.json"):
        return name[: -len(".meta.json")]
    m = _PART_RE.match(name)
    if m:
        return m.group("stem")
    if name.endswith(".diarized.json"):
        return name[: -len(".diarized.json")]
    if name.endswith(".diarized.txt"):
        return name[: -len(".diarized.txt")]
    return path.stem


@dataclass
class SegmentRecord:
    index: int
    path: str
    start_frame: int
    frames: int
    bytes: int
    start_sec: float
    end_sec: float
    status: str = "open"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentRecord:
        return cls(
            index=int(data["index"]),
            path=str(data["path"]),
            start_frame=int(data.get("start_frame", 0)),
            frames=int(data.get("frames", 0)),
            bytes=int(data.get("bytes", 0)),
            start_sec=float(data.get("start_sec", 0.0)),
            end_sec=float(data.get("end_sec", 0.0)),
            status=str(data.get("status", "closed")),
        )


@dataclass(frozen=True)
class DiskStatus:
    free_bytes: int
    total_bytes: int
    status: str  # "ok" | "warn" | "critical"


def check_disk_space(
    path: Path,
    *,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    warn_free_bytes: int = DEFAULT_WARN_FREE_BYTES,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> DiskStatus:
    probe_path = path
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent
    usage = (disk_usage_fn or shutil.disk_usage)(probe_path)
    free = int(usage.free)
    total = int(usage.total)
    if free < min_free_bytes:
        status = "critical"
    elif free < warn_free_bytes:
        status = "warn"
    else:
        status = "ok"
    return DiskStatus(free_bytes=free, total_bytes=total, status=status)


class RecorderAlreadyRunningError(RuntimeError):
    """Raised when another active recorder process holds the session lock."""


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class RecorderLock:
    """PID-backed exclusive lockfile with automatic stale-lock recovery."""

    def __init__(
        self,
        lock_path: Path,
        *,
        session_id: str,
        pid_alive_fn: Callable[[int], bool] | None = None,
    ):
        self.lock_path = Path(lock_path).expanduser()
        self.session_id = session_id
        self._pid_alive = pid_alive_fn or _pid_is_alive
        self._acquired = False
        self._pid = os.getpid()

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"pid": self._pid, "session_id": self.session_id, "started_at": _now_iso()},
            ensure_ascii=False,
        ).encode("utf-8")

        for attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, payload)
                finally:
                    os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                info = self._read_lock()
                other_pid = int(info.get("pid", 0)) if info else 0
                if other_pid and self._pid_alive(other_pid):
                    other_sess = info.get("session_id", "unknown") if info else "unknown"
                    raise RecorderAlreadyRunningError(
                        f"Another recorder is already running (pid={other_pid}, session={other_sess})."
                    )
                if attempt == 0:
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                raise RecorderAlreadyRunningError(
                    f"Could not acquire recorder lock at {self.lock_path}."
                )

    def _read_lock(self) -> dict[str, Any] | None:
        try:
            raw = self.lock_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def release(self) -> None:
        if not self._acquired:
            return
        self._acquired = False
        info = self._read_lock()
        if info is None or int(info.get("pid", -1)) == self._pid:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass

    def __enter__(self) -> RecorderLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class SegmentedWavWriter:
    """Frame-aligned rotating WAV writer bounded by duration and hard RIFF byte cap."""

    def __init__(
        self,
        out_dir: Path,
        stem: str,
        *,
        channels: int,
        sample_rate: int,
        sample_width: int = 2,
        max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
        max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
        on_rotate: Callable[[SegmentRecord, SegmentRecord], None] | None = None,
    ):
        if channels <= 0 or sample_rate <= 0 or sample_width <= 0:
            raise ValueError("channels, sample_rate, and sample_width must be positive.")
        self.out_dir = Path(out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stem = stem
        self.channels = int(channels)
        self.sample_rate = int(sample_rate)
        self.sample_width = int(sample_width)
        self.frame_bytes = self.channels * self.sample_width

        if max_segment_bytes < self.frame_bytes:
            raise ValueError(
                f"max_segment_bytes ({max_segment_bytes}) must be >= frame_bytes ({self.frame_bytes})."
            )
        if max_segment_sec < 0:
            raise ValueError("max_segment_sec must be >= 0.")

        capped_bytes = min(int(max_segment_bytes), SAFE_RIFF_HARD_CAP_BYTES)
        max_frames_by_bytes = capped_bytes // self.frame_bytes
        if max_frames_by_bytes <= 0:
            raise ValueError("Effective max frames per segment must be >= 1.")

        if max_segment_sec > 0:
            max_frames_by_time = max(1, int(round(float(max_segment_sec) * self.sample_rate)))
            self.max_frames_per_segment = min(max_frames_by_bytes, max_frames_by_time)
        else:
            self.max_frames_per_segment = max_frames_by_bytes

        self.max_bytes_per_segment = self.max_frames_per_segment * self.frame_bytes
        assert self.max_bytes_per_segment < RIFF_MAX_DATA_BYTES

        self.max_segment_sec = float(max_segment_sec)
        self.max_segment_bytes = capped_bytes
        self._on_rotate = on_rotate

        self._wf: wave.Wave_write | None = None
        self._segments: list[SegmentRecord] = []
        self._current: SegmentRecord | None = None
        self.total_frames: int = 0
        self.total_bytes: int = 0
        self._closed: bool = False
        self._open_next_segment()

    def segment_path(self, index: int) -> Path:
        return self.out_dir / f"{self.stem}.part{index:03d}.wav"

    @property
    def segments(self) -> list[SegmentRecord]:
        return list(self._segments)

    @property
    def active_segment(self) -> SegmentRecord | None:
        return self._current

    @property
    def current_segment_index(self) -> int:
        return self._current.index if self._current is not None else len(self._segments)

    @property
    def total_duration_sec(self) -> float:
        return self.total_frames / self.sample_rate

    def _open_next_segment(self) -> SegmentRecord:
        idx = len(self._segments) + 1
        path = self.segment_path(idx)
        wf = wave.open(str(path), "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.sample_width)
        wf.setframerate(self.sample_rate)
        start_sec = round(self.total_frames / self.sample_rate, 6)
        seg = SegmentRecord(
            index=idx,
            path=str(path),
            start_frame=self.total_frames,
            frames=0,
            bytes=0,
            start_sec=start_sec,
            end_sec=start_sec,
            status="open",
        )
        self._wf = wf
        self._current = seg
        self._segments.append(seg)
        return seg

    def _close_current_segment(self, status: str = "closed") -> SegmentRecord | None:
        seg = self._current
        wf = self._wf
        self._wf = None
        if seg is not None:
            seg.end_sec = round((seg.start_frame + seg.frames) / self.sample_rate, 6)
            seg.status = status
        if wf is not None:
            try:
                wf.close()
            except Exception:
                if seg is not None:
                    seg.status = "partial_error"
                raise
        return seg

    def write_frames(self, chunk: bytes | memoryview) -> int:
        if self._closed:
            raise RuntimeError("SegmentedWavWriter is closed.")
        view = memoryview(chunk).cast("B")
        nbytes = len(view)
        if nbytes == 0:
            return 0
        if nbytes % self.frame_bytes != 0:
            raise ValueError(
                f"Unaligned PCM chunk: {nbytes} bytes is not a multiple of frame_bytes={self.frame_bytes}."
            )

        offset = 0
        written_frames = 0
        while offset < nbytes:
            assert self._current is not None and self._wf is not None
            rem_frames = self.max_frames_per_segment - self._current.frames
            if rem_frames <= 0:
                closed_seg = self._close_current_segment(status="closed")
                new_seg = self._open_next_segment()
                if self._on_rotate is not None and closed_seg is not None:
                    self._on_rotate(closed_seg, new_seg)
                rem_frames = self.max_frames_per_segment

            take_bytes = min(nbytes - offset, rem_frames * self.frame_bytes)
            sub = view[offset : offset + take_bytes]
            try:
                self._wf.writeframes(sub)
            except Exception:
                if self._current is not None:
                    self._current.status = "partial_error"
                try:
                    self._close_current_segment(status="partial_error")
                except Exception:
                    pass
                self._closed = True
                raise

            frames = take_bytes // self.frame_bytes
            self._current.frames += frames
            self._current.bytes += take_bytes
            self._current.end_sec = round(
                (self._current.start_frame + self._current.frames) / self.sample_rate, 6
            )
            self.total_frames += frames
            self.total_bytes += take_bytes
            written_frames += frames
            offset += take_bytes
        return written_frames

    def close(self, *, status: str = "closed") -> list[SegmentRecord]:
        if self._closed:
            return self.segments
        self._closed = True
        if self._wf is not None:
            final_status = (
                "partial_error"
                if self._current is not None and self._current.status == "partial_error"
                else status
            )
            self._close_current_segment(status=final_status)
        return self.segments

    def __enter__(self) -> SegmentedWavWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close(status="partial_error" if exc_type is not None else "closed")
        except Exception:
            if exc_type is None:
                raise


def build_retry_diarize_command(
    manifest_or_wav: Path,
    *,
    doa_path: Path | None = None,
    speakers: int = 0,
    transcribe: bool = True,
    language: str = "auto",
) -> str:
    parts = ["meeting-context", "diarize", str(manifest_or_wav)]
    if doa_path is not None:
        parts.extend(["--doa", str(doa_path)])
    if speakers > 0:
        parts.extend(["--speakers", str(speakers)])
    if transcribe:
        parts.append("--transcribe")
    if language:
        parts.extend(["--language", str(language)])
    parts.append("--resume")
    return " ".join(parts)


def resolve_session_input(path: Path) -> tuple[dict[str, Any], Path | None]:
    """Load a unified logical session from a .meta.json manifest, .partNNN.wav, or single .wav."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Session or audio file not found: {p}")

    manifest_path: Path | None = None
    if p.name.endswith(".meta.json"):
        manifest_path = p
    else:
        stem = session_stem_from_path(p)
        candidate = p.parent / f"{stem}.meta.json"
        if candidate.exists() and _PART_RE.match(p.name):
            manifest_path = candidate

    if manifest_path is not None:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid session manifest: {manifest_path}")
        segments = data.get("segments")
        if not segments:
            wav_str = data.get("wav")
            if not wav_str:
                raise ValueError(f"Manifest {manifest_path} contains neither 'segments' nor 'wav'.")
            wav_p = Path(wav_str).expanduser()
            if not wav_p.is_absolute():
                wav_p = (manifest_path.parent / wav_p).resolve()
            dur = float(data.get("wav_duration_sec") or 0.0)
            sr = int(data.get("sample_rate") or 16000)
            ch = int(data.get("channels") or 1)
            sw = int(data.get("sample_width") or 2)
            frames = int(round(dur * sr))
            if wav_p.exists() and frames == 0:
                try:
                    with wave.open(str(wav_p), "rb") as wf:
                        frames = wf.getnframes()
                        sr = wf.getframerate()
                        ch = wf.getnchannels()
                        sw = wf.getsampwidth()
                        dur = frames / sr
                except Exception:
                    pass
            segments = [
                SegmentRecord(
                    index=1,
                    path=str(wav_p),
                    start_frame=0,
                    frames=frames,
                    bytes=frames * ch * sw,
                    start_sec=0.0,
                    end_sec=round(dur, 6),
                    status="closed",
                ).to_dict()
            ]
            data = dict(data)
            data["segments"] = segments
        return data, manifest_path

    # Single standalone audio file (WAV or other ffmpeg-readable format)
    stem = session_stem_from_path(p)
    frames = 0
    sr = 16000
    ch = 1
    sw = 2
    dur = 0.0
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                frames = wf.getnframes()
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                dur = frames / sr if sr else 0.0
        except Exception:
            pass
    sibling_meta = p.parent / f"{stem}.meta.json"
    sibling_doa = p.parent / f"{stem}.doa.jsonl"
    session = {
        "schema_version": 2,
        "session_id": stem,
        "wav": str(p),
        "doa_jsonl": str(sibling_doa) if sibling_doa.exists() else None,
        "channels": ch,
        "sample_rate": sr,
        "sample_width": sw,
        "wav_duration_sec": round(dur, 3),
        "segments": [
            SegmentRecord(
                index=1,
                path=str(p),
                start_frame=0,
                frames=frames,
                bytes=frames * ch * sw,
                start_sec=0.0,
                end_sec=round(dur, 6),
                status="closed",
            ).to_dict()
        ],
    }
    return session, (sibling_meta if sibling_meta.exists() else None)


def inspect_wav_header(wav_path: Path) -> dict[str, Any]:
    """Read RIFF/WAV chunks strictly read-only, tolerating 4 GiB+ overflowed data sizes."""
    wav_path = Path(wav_path).expanduser().resolve()
    file_size = wav_path.stat().st_size
    if file_size < 44:
        raise ValueError(f"File too small to be a WAV ({file_size} bytes): {wav_path}")

    fmt_info: dict[str, int] | None = None
    data_offset: int | None = None
    header_data_size: int | None = None

    with wav_path.open("rb") as fp:
        head = fp.read(12)
        if len(head) < 12 or head[0:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE file: {wav_path}")
        riff_size = struct.unpack("<I", head[4:8])[0]
        pos = 12
        # Scan up to 1 MiB of header chunks to locate fmt and data
        while pos + 8 <= min(file_size, 1024 * 1024):
            fp.seek(pos)
            chdr = fp.read(8)
            if len(chdr) < 8:
                break
            cid = chdr[0:4]
            csz = struct.unpack("<I", chdr[4:8])[0]
            if cid == b"fmt ":
                raw_fmt = fp.read(min(csz, 64))
                if len(raw_fmt) >= 16:
                    audio_fmt, channels, sr, _byte_rate, block_align, bits = struct.unpack(
                        "<HHIIHH", raw_fmt[:16]
                    )
                    fmt_info = {
                        "audio_format": audio_fmt,
                        "channels": channels,
                        "sample_rate": sr,
                        "block_align": block_align,
                        "bits_per_sample": bits,
                        "sample_width": bits // 8,
                    }
            elif cid == b"data":
                data_offset = pos + 8
                header_data_size = csz
                break
            step = csz + (csz & 1)
            if step <= 0:
                break
            pos += 8 + step

    if fmt_info is None or data_offset is None:
        raise ValueError(f"Could not locate fmt/data chunks in {wav_path}")

    actual_pcm_bytes = file_size - data_offset
    frame_bytes = fmt_info["channels"] * fmt_info["sample_width"]
    overflowed = (
        file_size > RIFF_MAX_DATA_BYTES + data_offset
        or (header_data_size is not None and actual_pcm_bytes != header_data_size)
    )
    return {
        "path": str(wav_path),
        "file_size": file_size,
        "riff_size": riff_size,
        "data_offset": data_offset,
        "header_data_bytes": header_data_size,
        "actual_pcm_bytes": actual_pcm_bytes,
        "frame_bytes": frame_bytes,
        "partial_trailing_bytes": actual_pcm_bytes % frame_bytes if frame_bytes > 0 else 0,
        "usable_frames": actual_pcm_bytes // frame_bytes if frame_bytes > 0 else 0,
        "duration_sec": round((actual_pcm_bytes // frame_bytes) / fmt_info["sample_rate"], 3)
        if frame_bytes > 0 and fmt_info["sample_rate"] > 0
        else 0.0,
        "overflowed_or_truncated_header": overflowed,
        **fmt_info,
    }


def recover_raw_pcm_wav(
    src_wav: Path,
    out_dir: Path,
    *,
    stem: str | None = None,
    doa_path: Path | None = None,
    segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
    channels: int | None = None,
    sample_rate: int | None = None,
    sample_width: int | None = None,
    data_offset: int | None = None,
    verify_sha256: bool = True,
    language: str = "auto",
) -> dict[str, Any]:
    """Strictly read-only recovery of a 4 GiB+ overflowed or header-truncated WAV into valid segmented WAVs."""
    src_wav = Path(src_wav).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if src_wav.parent == out_dir:
        raise ValueError("out_dir must be a separate directory from the source WAV so originals stay untouched.")
    out_dir.mkdir(parents=True, exist_ok=True)

    header_info: dict[str, Any] | None = None
    if channels is None or sample_rate is None or sample_width is None or data_offset is None:
        header_info = inspect_wav_header(src_wav)

    eff_channels = int(channels if channels is not None else header_info["channels"])
    eff_sr = int(sample_rate if sample_rate is not None else header_info["sample_rate"])
    eff_sw = int(sample_width if sample_width is not None else header_info["sample_width"])
    eff_offset = int(data_offset if data_offset is not None else header_info["data_offset"])
    frame_bytes = eff_channels * eff_sw

    file_size = src_wav.stat().st_size
    if eff_offset > file_size:
        raise ValueError(f"data_offset ({eff_offset}) exceeds file size ({file_size}).")
    actual_pcm_bytes = file_size - eff_offset
    dropped_trailing_bytes = actual_pcm_bytes % frame_bytes
    usable_pcm_bytes = actual_pcm_bytes - dropped_trailing_bytes
    expected_frames = usable_pcm_bytes // frame_bytes

    out_stem = stem or session_stem_from_path(src_wav)
    src_hasher = hashlib.sha256() if verify_sha256 else None

    chunk_target = (4 * 1024 * 1024 // frame_bytes) * frame_bytes
    remaining = usable_pcm_bytes

    with SegmentedWavWriter(
        out_dir,
        out_stem,
        channels=eff_channels,
        sample_rate=eff_sr,
        sample_width=eff_sw,
        max_segment_sec=segment_sec,
        max_segment_bytes=max_segment_bytes,
    ) as writer:
        with src_wav.open("rb") as src_fp:
            src_fp.seek(eff_offset)
            while remaining > 0:
                to_read = min(chunk_target, remaining)
                buf = src_fp.read(to_read)
                if not buf:
                    break
                aligned_len = (len(buf) // frame_bytes) * frame_bytes
                if aligned_len <= 0:
                    break
                piece = buf[:aligned_len]
                if src_hasher is not None:
                    src_hasher.update(piece)
                writer.write_frames(piece)
                remaining -= aligned_len
        segments = writer.close()

    # Verify every output segment cleanly via stdlib wave.open + optional bit-exact SHA256
    verified_frames = 0
    out_hasher = hashlib.sha256() if verify_sha256 else None
    for seg in segments:
        seg_p = Path(seg.path)
        with wave.open(str(seg_p), "rb") as wf:
            if (
                wf.getnchannels() != eff_channels
                or wf.getsampwidth() != eff_sw
                or wf.getframerate() != eff_sr
            ):
                raise RuntimeError(f"Recovered segment header mismatch: {seg_p}")
            seg_frames = wf.getnframes()
            if seg_frames != seg.frames:
                raise RuntimeError(f"Recovered segment frame count mismatch ({seg_frames} != {seg.frames}): {seg_p}")
            verified_frames += seg_frames
            if out_hasher is not None:
                while True:
                    raw = wf.readframes(262144)
                    if not raw:
                        break
                    out_hasher.update(raw)

    if verified_frames != expected_frames:
        raise RuntimeError(
            f"Recovered frame sum mismatch: {verified_frames} != expected {expected_frames}"
        )

    src_sha = src_hasher.hexdigest() if src_hasher is not None else None
    out_sha = out_hasher.hexdigest() if out_hasher is not None else None
    if verify_sha256 and src_sha != out_sha:
        raise RuntimeError(f"Recovered PCM SHA-256 mismatch: {out_sha} != {src_sha}")

    resolved_doa = doa_path.expanduser().resolve() if doa_path else None
    if resolved_doa is None:
        sibling_doa = src_wav.parent / f"{session_stem_from_path(src_wav)}.doa.jsonl"
        if sibling_doa.exists():
            resolved_doa = sibling_doa

    meta_path = out_dir / f"{out_stem}.meta.json"
    retry_cmd = build_retry_diarize_command(
        meta_path,
        doa_path=resolved_doa,
        transcribe=True,
        language=language,
    )
    duration_sec = round(verified_frames / eff_sr, 3)
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "session_id": out_stem,
        "title": out_stem,
        "storage_status": "recovered",
        "diarization_status": "pending",
        "error": None,
        "diarization_error": None,
        "retry_command": retry_cmd,
        "wav": segments[0].path if segments else None,
        "segments": [s.to_dict() for s in segments],
        "segment_count": len(segments),
        "total_frames": verified_frames,
        "wav_duration_sec": duration_sec,
        "channels": eff_channels,
        "sample_rate": eff_sr,
        "sample_width": eff_sw,
        "max_segment_sec": float(segment_sec),
        "max_segment_bytes": int(max_segment_bytes),
        "doa_jsonl": str(resolved_doa) if resolved_doa and resolved_doa.exists() else None,
        "live_jsonl": None,
        "diarized_json": None,
        "diarized_txt": None,
        "recovery": {
            "source_wav": str(src_wav),
            "source_file_size": file_size,
            "data_offset": eff_offset,
            "header_data_bytes": header_info["header_data_bytes"] if header_info else None,
            "actual_pcm_bytes": actual_pcm_bytes,
            "dropped_trailing_bytes": dropped_trailing_bytes,
            "recovered_frames": verified_frames,
            "pcm_sha256": out_sha,
            "verified": True,
            "recovered_at": _now_iso(),
        },
        "recorded_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    atomic_write_json(meta_path, manifest)
    manifest["manifest_path"] = str(meta_path)
    return manifest


def list_sessions(recordings_dir: Path) -> list[dict[str, Any]]:
    """List recordings as unified logical sessions (combining multi-segment parts under one session)."""
    rec_dir = Path(recordings_dir).expanduser()
    if not rec_dir.exists():
        return []

    sessions: list[dict[str, Any]] = []
    claimed_wavs: set[str] = set()

    for meta_path in sorted(rec_dir.glob("*.meta.json"), reverse=True):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            sessions.append(
                {
                    "session_id": session_stem_from_path(meta_path),
                    "manifest_path": str(meta_path),
                    "storage_status": "corrupted_manifest",
                    "diarization_status": "unknown",
                    "segment_count": 0,
                    "wav_duration_sec": 0.0,
                    "diarized_txt": None,
                    "error": str(exc),
                    "retry_command": None,
                }
            )
            continue

        segs = data.get("segments") or []
        for s in segs:
            if s.get("path"):
                claimed_wavs.add(str(Path(s["path"]).resolve()))
        if data.get("wav"):
            claimed_wavs.add(str(Path(data["wav"]).resolve()))

        stem = data.get("session_id") or session_stem_from_path(meta_path)
        diar_txt = data.get("diarized_txt")
        if not diar_txt:
            cand_txt = rec_dir / f"{stem}.diarized.txt"
            if cand_txt.exists():
                diar_txt = str(cand_txt)
        diar_status = data.get("diarization_status") or ("completed" if diar_txt else "pending")
        storage_status = data.get("storage_status") or "saved"
        sessions.append(
            {
                "session_id": stem,
                "manifest_path": str(meta_path),
                "storage_status": storage_status,
                "diarization_status": diar_status,
                "segment_count": len(segs) if segs else (1 if data.get("wav") else 0),
                "wav_duration_sec": float(data.get("wav_duration_sec") or 0.0),
                "diarized_txt": diar_txt,
                "error": data.get("error") or data.get("diarization_error"),
                "retry_command": data.get("retry_command")
                or build_retry_diarize_command(meta_path, transcribe=True),
            }
        )

    for wav_path in sorted(rec_dir.glob("*.wav"), reverse=True):
        resolved = str(wav_path.resolve())
        if resolved in claimed_wavs:
            continue
        stem = session_stem_from_path(wav_path)
        cand_txt = rec_dir / f"{stem}.diarized.txt"
        storage_status = "saved"
        err = None
        dur = 0.0
        retry = build_retry_diarize_command(wav_path, transcribe=True)
        try:
            hdr = inspect_wav_header(wav_path)
            dur = float(hdr["duration_sec"])
            if hdr["overflowed_or_truncated_header"]:
                storage_status = "corrupted_riff_overflow"
                err = (
                    f"RIFF header size mismatch (header={hdr['header_data_bytes']}, "
                    f"actual={hdr['actual_pcm_bytes']} bytes)."
                )
                retry = f"meeting-context recover {wav_path} --out-dir {rec_dir / ('recovered_' + stem)}"
        except Exception as exc:
            storage_status = "unreadable_wav"
            err = str(exc)

        sessions.append(
            {
                "session_id": stem,
                "manifest_path": None,
                "wav": str(wav_path),
                "storage_status": storage_status,
                "diarization_status": "completed" if cand_txt.exists() else "pending",
                "segment_count": 1,
                "wav_duration_sec": dur,
                "diarized_txt": str(cand_txt) if cand_txt.exists() else None,
                "error": err,
                "retry_command": retry,
            }
        )

    sessions.sort(key=lambda s: str(s.get("session_id") or ""), reverse=True)
    return sessions


def _manifest_uint(value: Any) -> int:
    """Read integer fields without truncating fractional PIDs or accepting booleans."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError("Invalid unsigned manifest field")


def reconcile_interrupted_recordings(
    recordings_dir: Path,
    *,
    active_lock_path: Path | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> list[dict[str, Any]]:
    """Repair manifests left stuck in storage_status='recording' after SIGKILL or power loss."""
    rec_dir = Path(recordings_dir).expanduser()
    if not rec_dir.exists():
        return []
    is_alive = pid_alive_fn or _pid_is_alive

    active_session_id: str | None = None
    if active_lock_path is not None and active_lock_path.exists():
        try:
            lock_data = json.loads(active_lock_path.read_text(encoding="utf-8"))
            lpid = int(lock_data.get("pid", 0))
            if lpid > 0 and is_alive(lpid):
                active_session_id = str(lock_data.get("session_id") or "")
        except Exception:
            pass

    reconciled: list[dict[str, Any]] = []
    for meta_path in sorted(rec_dir.glob("*.meta.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("storage_status") != "recording":
            continue

        stem = str(data.get("session_id") or session_stem_from_path(meta_path))
        if active_session_id and stem == active_session_id:
            continue
        # Corrupt ownership metadata must neither authorize a repair nor
        # prevent another session in this directory from being recovered.
        try:
            rec_pid = _manifest_uint(data.get("recorder_pid"))
            sr = _manifest_uint(data.get("sample_rate", 16000))
            if not rec_pid or not sr or is_alive(rec_pid):
                continue
        except (ValueError, OverflowError):
            continue

        if stem != session_stem_from_path(meta_path):
            continue
        part_paths = sorted(rec_dir.glob(f"{glob.escape(stem)}.part*.wav"))
        if not part_paths and data.get("wav"):
            p0 = Path(str(data["wav"]))
            if p0.exists():
                part_paths = [p0]

        updated_segments: list[dict[str, Any]] = []
        total_frames = 0
        needs_recovery_wav: str | None = None
        for idx, pp in enumerate(part_paths, start=1):
            try:
                hdr = inspect_wav_header(pp)
            except Exception:
                needs_recovery_wav = str(pp)
                continue
            frames = int(hdr["usable_frames"])
            part_sr = int(hdr["sample_rate"]) or sr
            seg_status = "needs_recovery" if hdr["overflowed_or_truncated_header"] else "closed"
            if hdr["overflowed_or_truncated_header"]:
                needs_recovery_wav = str(pp)
            updated_segments.append(
                SegmentRecord(
                    index=idx,
                    path=str(pp),
                    start_frame=total_frames,
                    frames=frames,
                    bytes=int(hdr["actual_pcm_bytes"]),
                    start_sec=round(total_frames / part_sr, 6),
                    end_sec=round((total_frames + frames) / part_sr, 6),
                    status=seg_status,
                ).to_dict()
            )
            total_frames += frames

        data["segments"] = updated_segments
        data["segment_count"] = len(updated_segments)
        data["total_frames"] = total_frames
        data["wav_duration_sec"] = round(total_frames / sr, 3) if sr > 0 else 0.0
        data["recorder_pid"] = None
        data["updated_at"] = _now_iso()

        if not updated_segments:
            data["storage_status"] = "partial_error"
            data["error"] = "Recording crashed before any audio frames were written."
        elif needs_recovery_wav is not None:
            data["storage_status"] = "needs_recovery"
            data["error"] = f"Interrupted WAV header mismatch detected in {needs_recovery_wav}."
            data["retry_command"] = (
                f"meeting-context recover {needs_recovery_wav} "
                f"--out-dir {rec_dir / ('recovered_' + stem)}"
            )
        else:
            data["storage_status"] = "recovered_after_crash"
            data["stop_reason"] = "unexpected_crash_reconciled"
            data["error"] = "Recovered valid WAV segments after an unclean shutdown."
            if data.get("diarization_status") in ("skipped", "running"):
                data["diarization_status"] = "pending"
            data["retry_command"] = build_retry_diarize_command(
                meta_path,
                doa_path=Path(data["doa_jsonl"]) if data.get("doa_jsonl") else None,
                transcribe=True,
                language=str(data.get("language") or "auto"),
            )

        atomic_write_json(meta_path, data)
        reconciled.append(
            {
                "session_id": stem,
                "manifest_path": str(meta_path),
                "storage_status": data["storage_status"],
                "segment_count": data["segment_count"],
                "wav_duration_sec": data["wav_duration_sec"],
                "retry_command": data.get("retry_command"),
            }
        )
    return reconciled


def find_pending_diarizations(
    recordings_dir: Path,
    *,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> list[dict[str, Any]]:
    """Return saved/recovered sessions whose offline diarization is pending, failed, or interrupted."""
    rec_dir = Path(recordings_dir).expanduser()
    if not rec_dir.exists():
        return []
    is_alive = pid_alive_fn or _pid_is_alive

    pending: list[dict[str, Any]] = []
    for meta_path in sorted(rec_dir.glob("*.meta.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        st = str(data.get("storage_status") or "saved")
        if st not in ("saved", "recovered", "recovered_after_crash"):
            continue
        try:
            frames = _manifest_uint(data.get("total_frames", 0))
            duration = float(data.get("wav_duration_sec", 0.0))
            if not math.isfinite(duration) or duration < 0 or not (frames or duration):
                continue
            count = data.get("segment_count")
            segment_count = _manifest_uint(count) if count is not None else len(data.get("segments") or [])
        except (TypeError, ValueError, OverflowError):
            continue

        raw_diar_status = data.get("diarization_status")
        if raw_diar_status is None:
            # Legacy v1 manifests without explicit diarization_status are not queued for auto-resume.
            continue
        diar_status = str(raw_diar_status)
        if diar_status in ("completed", "skipped"):
            continue
        if diar_status == "running":
            try:
                dpid = _manifest_uint(data.get("diarization_pid"))
                if not dpid or is_alive(dpid):
                    continue
            except (ValueError, OverflowError):
                continue
            reason = "interrupted"
        else:
            reason = diar_status

        pending.append(
            {
                "session_id": str(data.get("session_id") or session_stem_from_path(meta_path)),
                "manifest_path": str(meta_path),
                "storage_status": st,
                "diarization_status": reason,
                "segment_count": segment_count,
                "wav_duration_sec": duration,
                "language": str(data.get("language") or "auto"),
                "doa_jsonl": data.get("doa_jsonl"),
                "retry_command": data.get("retry_command")
                or build_retry_diarize_command(meta_path, transcribe=True),
            }
        )
    return pending
