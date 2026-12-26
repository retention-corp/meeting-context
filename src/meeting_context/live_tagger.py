"""Real-time online speaker diarization combining XVF3800 25Hz DoA and Senko CoreML CAM++ voiceprints.

Supports:
- Unlimited speakers by default (`max_speakers=0`) or explicit lock (`max_speakers=1..N`).
- Stationary table DoA+voiceprint fusion with automatic motion-drift guard (R < 0.65 disables DoA weight).
- Short-turn (<1.5s) instant DoA rescue for multilingual backchannels.
- Graceful degradation: works with DoA+CAM++, DoA-only (0ms), or CAM++-only (any standard Mac mic).
- Session-only check-in name detection (no permanent biometric database by default).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import queue
import re
import sys
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .doa import circular_distance_deg, summarize_doa_window

@dataclass(frozen=True)
class CheckinPattern:
    lang: str
    pattern: re.Pattern[str]
    stop_words: frozenset[str]
    min_len: int = 2
    case_fold_stop: bool = False


# Table-driven session-only self-introduction check-in patterns (EN, KO, JA, ZH, DE, FR, ES).
CHECKIN_PATTERNS: tuple[CheckinPattern, ...] = (
    CheckinPattern(
        lang="ko",
        pattern=re.compile(
            r"(?:안녕하세요[,.\s]*)?(?:저는|제가|이름은)?\s*([가-힣]{2,4})\s*(?:입니다|이에요|예요|라고\s*합니다|역할)"
        ),
        stop_words=frozenset({
            "오늘", "지금", "여기", "회의", "진행", "발표", "감사", "처음", "안녕", "담당",
            "테스트", "시작", "녹음", "화자", "대표", "팀장", "실장", "매니저", "그리고", "그냥",
        }),
    ),
    CheckinPattern(
        lang="en",
        pattern=re.compile(
            r"\b(?i:i['’]m|i\s+am|my\s+name\s+is|this\s+is)\s+([A-Z][a-z]{1,18})\b"
        ),
        stop_words=frozenset({
            "sorry", "ready", "here", "good", "fine", "just", "going", "calling",
            "speaking", "testing", "working", "looking", "trying", "starting",
            "done", "back", "sure", "happy", "glad", "excited", "not", "also",
        }),
        case_fold_stop=True,
    ),
    CheckinPattern(
        lang="ja",
        pattern=re.compile(
            r"(?:私は|わたしは|ぼくは|僕は|名前は)\s*([\u3040-\u30ff\u3400-\u9fffー]{2,8})(?:です|と申します|といいます)"
        ),
        stop_words=frozenset({
            "今日", "現在", "会議", "担当", "司会", "発表", "最初", "確認", "準備",
            "大丈夫", "よろしく", "テスト", "開始", "録音", "話者", "代表", "部長",
            "課長", "マネージャー", "はじめまして", "こんにちは", "お疲れ様",
        }),
    ),
    CheckinPattern(
        lang="ja",
        pattern=re.compile(
            r"(?:^|[、。！？,\s]|(?:はじめまして|こんにちは|お疲れ様です)[、,\s]*)([\u3040-\u30ff\u3400-\u9fffー]{2,8})と申します"
        ),
        stop_words=frozenset({
            "今日", "現在", "会議", "担当", "司会", "発表", "最初", "確認", "準備",
            "大丈夫", "よろしく", "テスト", "開始", "録音", "話者", "代表", "部長",
            "課長", "マネージャー", "はじめまして", "こんにちは", "お疲れ様",
        }),
    ),
    CheckinPattern(
        lang="zh",
        pattern=re.compile(
            r"(?:我是|我叫|我的名字是)\s*([\u4e00-\u9fff]{2,4})(?=$|[，。！？、,.\s])"
        ),
        stop_words=frozenset({
            "今天", "现在", "这里", "会议", "负责", "负责人", "主持", "大家", "经理",
            "总监", "老师", "测试", "开始", "录音", "说话", "准备", "这个", "那个",
            "一个", "来自", "觉得", "认为",
        }),
    ),
    CheckinPattern(
        lang="de",
        pattern=re.compile(
            r"\b(?i:ich\s+bin|mein\s+name\s+ist|ich\s+hei(?:ß|ss)e)\s+([A-ZÄÖÜ][a-zäöüß-]{1,18})\b"
        ),
        stop_words=frozenset({
            "bereit", "hier", "heute", "fertig", "da", "neu", "gut", "sicher", "froh",
            "entwickler", "manager", "leiter", "gast", "teilnehmer", "moderator", "sprecher",
        }),
        case_fold_stop=True,
    ),
    CheckinPattern(
        lang="fr",
        pattern=re.compile(
            r"\b(?i:je\s+m['’]appelle|je\s+suis|moi\s+c['’]est)\s+([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ-]{1,18})\b"
        ),
        stop_words=frozenset({
            "prêt", "prête", "ici", "là", "désolé", "désolée", "sûr", "sûre",
            "content", "contente", "responsable", "directeur", "manager", "présent", "présente",
        }),
        case_fold_stop=True,
    ),
    CheckinPattern(
        lang="es",
        pattern=re.compile(
            r"\b(?i:soy|me\s+llamo|mi\s+nombre\s+es)\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ-]{1,18})\b"
        ),
        stop_words=frozenset({
            "listo", "lista", "aquí", "nuevo", "nueva", "responsable", "gerente",
            "director", "directora", "invitado", "invitada", "parte", "quien", "quién",
        }),
        case_fold_stop=True,
    ),
)


def detect_checkin_name(text: str) -> str | None:
    """Extract a speaker's self-introduced name from a check-in utterance, if unambiguous."""
    if not text or not text.strip():
        return None
    for spec in CHECKIN_PATTERNS:
        m = spec.pattern.search(text)
        if not m:
            continue
        cand = m.group(1).strip()
        if len(cand) < spec.min_len:
            continue
        key = cand.lower() if spec.case_fold_stop else cand
        if key in spec.stop_words:
            continue
        return cand
    return None


class RingAudioBuffer:
    """Thread-safe rolling 16kHz mono float32 PCM ring buffer indexed by stream time (seconds)."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 180.0):
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self._buf = np.zeros(self.max_samples, dtype=np.float32)
        self._total_samples = 0
        self._lock = threading.Lock()

    def append_s16le(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        self.append_float32(samples)

    def append_float32(self, samples: np.ndarray) -> None:
        n = int(samples.size)
        if n == 0:
            return
        with self._lock:
            if n >= self.max_samples:
                self._buf[:] = samples[-self.max_samples :]
                self._total_samples += n
                return
            pos = self._total_samples % self.max_samples
            end = pos + n
            if end <= self.max_samples:
                self._buf[pos:end] = samples
            else:
                first = self.max_samples - pos
                self._buf[pos:] = samples[:first]
                self._buf[: n - first] = samples[first:]
            self._total_samples += n

    @property
    def duration_sec(self) -> float:
        with self._lock:
            return self._total_samples / self.sample_rate

    def slice_seconds(self, t0: float, t1: float) -> np.ndarray | None:
        """Return contiguous float32 slice for [t0, t1] if still inside the ring buffer."""
        if t1 <= t0:
            return None
        with self._lock:
            end_total = self._total_samples
            start_total = max(0, end_total - self.max_samples)
            s0 = max(start_total, int(round(t0 * self.sample_rate)))
            s1 = min(end_total, int(round(t1 * self.sample_rate)))
            if s1 <= s0:
                return None
            length = s1 - s0
            p0 = s0 % self.max_samples
            p1 = p0 + length
            if p1 <= self.max_samples:
                return self._buf[p0:p1].copy()
            return np.concatenate((self._buf[p0:], self._buf[: p1 - self.max_samples])).copy()


MIN_ANGLE_WEIGHT_FOR_STABILITY = 1.5
SINGLE_WINDOW_MAX_SEC = 2.0
EMBED_WINDOW_SEC = 1.5
EMBED_STEP_SEC = 1.0
EMBED_MAX_WINDOWS = 6


def _build_embedding_windows(dur: float) -> list[tuple[float, float]]:
    if dur <= SINGLE_WINDOW_MAX_SEC:
        return [(0.0, dur)]
    subsegs: list[tuple[float, float]] = []
    cur = 0.0
    while cur < dur - 0.5 and len(subsegs) < EMBED_MAX_WINDOWS:
        subsegs.append((cur, min(dur, cur + EMBED_WINDOW_SEC)))
        cur += EMBED_STEP_SEC
    return subsegs


class _InProcessSenkoCoreMLEmbedder:
    """In-memory 192-d CAM++ speaker embedder backed by Senko CoreML (~10–20ms per clip on Apple Silicon)."""

    def __init__(self, lazy: bool = True):
        self._diarizer = None
        self._lock = threading.Lock()
        self._failed = False
        self._ready = threading.Event()
        if not lazy:
            self.warmup()

    def warmup_async(self) -> None:
        threading.Thread(target=self.warmup, daemon=True).start()

    def warmup(self) -> bool:
        if self._diarizer is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._diarizer is not None:
                return True
            try:
                import senko

                self._diarizer = senko.Diarizer(device="auto", warmup=False, quiet=True)
                self._ready.set()
                return True
            except Exception:
                self._failed = True
                self._ready.set()
                return False

    @property
    def is_ready(self) -> bool:
        return self._diarizer is not None

    def embed(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        """Extract a single L2-normalized 192-d CAM++ embedding from a 16kHz float32 clip."""
        if audio_f32 is None or audio_f32.size < int(sample_rate * 0.55) or self._diarizer is None:
            return None
        clip = np.ascontiguousarray(audio_f32, dtype=np.float32)
        subsegs = _build_embedding_windows(float(clip.size) / float(sample_rate))
        with self._lock:
            ff, fl, fo, fd = self._diarizer._extract_fbank_features(clip, subsegs)
            embs = self._diarizer._generate_embeddings(ff, fl, [int(x) for x in fo], fd)
        if embs is None or len(embs) == 0:
            return None
        vec = np.asarray(embs, dtype=np.float32).mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return None
        return vec / norm


def _senko_embed_worker(conn) -> None:
    """Keep Senko's ctypes/CoreML/compiled runtime outside the recorder process."""
    import os

    # Structured recorder stdout belongs to the parent only.
    os.dup2(2, 1)
    try:
        local = _InProcessSenkoCoreMLEmbedder(lazy=True)
        if not local.warmup():
            conn.send(("error", "Senko warmup failed"))
            return
        conn.send(("ready", None))
        while True:
            request = conn.recv()
            if request is None:
                return
            clip, sample_rate = request
            conn.send(("embedding", local.embed(clip, sample_rate)))
    except EOFError:
        return
    except Exception as exc:
        try:
            conn.send(("error", str(exc)))
        except (BrokenPipeError, OSError):
            pass
    finally:
        conn.close()


class SenkoCoreMLEmbedder:
    """Persistent spawn-isolated speaker embedding; a worker failure falls back to DoA.

    Native crashes cannot be caught by Python try/except in the recorder. A child
    crash or timeout therefore disables voiceprints for the rest of the session
    while WAV writing, DoA and STT continue independently.
    """

    def __init__(self, lazy: bool = True, *, worker_target=None,
                 warmup_timeout_sec: float = 20.0, request_timeout_sec: float = 2.0):
        self._target = worker_target or _senko_embed_worker
        self._warmup_timeout = warmup_timeout_sec
        self._request_timeout = request_timeout_sec
        self._lock = threading.Lock()
        self._process = None
        self._conn = None
        self._failed = False
        self._closed = False
        self._ready = False
        if not lazy:
            self.warmup()

    def warmup_async(self) -> None:
        threading.Thread(target=self.warmup, name="senko-worker-warmup", daemon=True).start()

    def _dispose_locked(self, *, graceful: bool = False) -> None:
        conn, proc = self._conn, self._process
        self._conn = self._process = None
        self._ready = False
        if conn is not None:
            if graceful:
                try:
                    conn.send(None)
                except (OSError, EOFError):
                    pass
            conn.close()
        if proc is not None and proc.pid is not None:
            proc.join(timeout=0.35)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=0.35)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.35)
            if not proc.is_alive():
                proc.close()

    def _fail_locked(self, reason: str) -> None:
        if not self._failed:
            print(f"[WARN] Live speaker embedding disabled: {reason}; recording and DoA continue.",
                  file=sys.stderr, flush=True)
        self._failed = True
        self._dispose_locked()

    def warmup(self) -> bool:
        with self._lock:
            if self._closed or self._failed:
                return False
            if self._ready:
                return self.is_ready
            ctx = mp.get_context("spawn")
            parent, child = ctx.Pipe(duplex=True)
            self._conn = parent
            self._process = ctx.Process(target=self._target, args=(child,), daemon=True)
            try:
                self._process.start()
                child.close()
                if not parent.poll(self._warmup_timeout):
                    self._fail_locked("worker warmup timed out")
                    return False
                kind, payload = parent.recv()
                if kind != "ready":
                    self._fail_locked(str(payload))
                    return False
                self._ready = True
                return True
            except (EOFError, OSError, RuntimeError, ValueError) as exc:
                self._fail_locked(f"worker startup failed ({exc!r})")
                return False
            finally:
                child.close()

    @property
    def is_ready(self) -> bool:
        proc = self._process
        if not self._ready or self._failed or self._closed or proc is None:
            return False
        try:
            return proc.is_alive()
        except ValueError:
            return False

    def embed(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        if audio_f32 is None or audio_f32.size < int(sample_rate * 0.55):
            return None
        # Warmup runs on another thread; never stall caption delivery waiting for it.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if not self._ready or self._failed or self._closed:
                return None
            if not self.is_ready:
                self._fail_locked("worker exited")
                return None
            # Sending a large PCM message can itself block if a native worker
            # hangs before reading. Bound the complete exchange, not just recv().
            conn = self._conn
            results: queue.Queue = queue.Queue(maxsize=1)
            request = (np.ascontiguousarray(audio_f32, dtype=np.float32), sample_rate)

            def exchange():
                try:
                    conn.send(request)
                    results.put(conn.recv())
                except (EOFError, OSError, RuntimeError, ValueError) as exc:
                    results.put(("error", f"worker disconnected ({exc!r})"))

            threading.Thread(target=exchange, name="senko-worker-rpc", daemon=True).start()
            try:
                kind, payload = results.get(timeout=self._request_timeout)
            except queue.Empty:
                self._fail_locked("worker response timed out")
                return None
            if kind != "embedding":
                self._fail_locked(str(payload))
                return None
            return payload
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._dispose_locked(graceful=True)


@dataclass
class SpeakerCluster:
    speaker_id: str
    display_name: str
    centroid: np.ndarray | None = None
    emb_weight: float = 0.0
    sin_sum: float = 0.0
    cos_sum: float = 0.0
    angle_weight: float = 0.0
    turns: int = 0
    speaking_sec: float = 0.0

    @property
    def seat_deg(self) -> float | None:
        if self.angle_weight <= 0.0:
            return None
        return math.degrees(math.atan2(self.sin_sum, self.cos_sum)) % 360.0

    @property
    def stability_r(self) -> float:
        if self.angle_weight <= 0.0:
            return 0.0
        return math.hypot(self.sin_sum / self.angle_weight, self.cos_sum / self.angle_weight)

    def update(self, emb: np.ndarray | None, angle_deg: float | None, dur: float) -> None:
        w = max(0.3, min(dur, 4.0))
        if emb is not None:
            if self.centroid is None:
                self.centroid = emb.copy()
                self.emb_weight = w
            else:
                merged = self.centroid * self.emb_weight + emb * w
                norm = float(np.linalg.norm(merged))
                if norm > 1e-8:
                    self.centroid = merged / norm
                    self.emb_weight += w
        if angle_deg is not None:
            rad = math.radians(angle_deg)
            aw = max(0.4, min(dur, 3.0))
            self.sin_sum += math.sin(rad) * aw
            self.cos_sum += math.cos(rad) * aw
            self.angle_weight += aw
        self.turns += 1
        self.speaking_sec += max(0.0, dur)

    def to_meta(self) -> dict[str, Any]:
        return {
            "label": self.display_name,
            "seat_deg": round(self.seat_deg, 1) if self.seat_deg is not None else None,
            "R": round(self.stability_r, 3) if self.angle_weight > 0 else None,
            "turns": self.turns,
            "speaking_sec": round(self.speaking_sec, 1),
        }


class LiveSpeakerTagger:
    """Online speaker clustering over XVF3800 DoA + live CAM++ embeddings.

    `max_speakers=0` allows unlimited dynamic speakers (suitable for 2–20+ person meetings).
    `max_speakers=N` locks the cluster cap at N.
    """

    def __init__(
        self,
        *,
        max_speakers: int = 0,
        embed_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
        audio_buffer: RingAudioBuffer | None = None,
        doa_weight: float = 0.30,
        motion_r_threshold: float = 0.65,
        acoustic_new_spk_thr: float = 0.56,
        doa_new_spk_deg: float = 34.0,
        enable_checkin_names: bool = False,
        checkin_window_sec: float = 120.0,
        max_doa_frames: int = 15000,
    ):
        self.max_speakers = max(0, int(max_speakers))
        self.embed_fn = embed_fn
        self.audio_buffer = audio_buffer
        self.doa_weight = doa_weight
        self.motion_r_threshold = motion_r_threshold
        self.acoustic_new_spk_thr = acoustic_new_spk_thr
        self.doa_new_spk_deg = doa_new_spk_deg
        self.enable_checkin_names = enable_checkin_names
        self.checkin_window_sec = checkin_window_sec

        self._doa_frames: deque[dict[str, Any]] = deque(maxlen=max_doa_frames)
        self._doa_times: deque[float] = deque(maxlen=max_doa_frames)
        self._clusters: list[SpeakerCluster] = []
        self._lock = threading.Lock()

    def add_doa_frame(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._doa_frames.append(frame)
            self._doa_times.append(float(frame["t_sec"]))

    def _doa_summary(self, t0: float, t1: float) -> tuple[float | None, float, bool]:
        with self._lock:
            if not self._doa_frames:
                return None, 0.0, False
            frames = list(self._doa_frames)
            times = list(self._doa_times)
        return summarize_doa_window(frames, times, t0, t1)

    def _is_stationary_doa_active(self) -> bool:
        mature_cluster_stabilities = [
            c.stability_r for c in self._clusters if c.angle_weight >= MIN_ANGLE_WEIGHT_FOR_STABILITY
        ]
        if not mature_cluster_stabilities:
            return True
        return float(np.median(mature_cluster_stabilities)) >= self.motion_r_threshold

    def _should_spawn_new_speaker(
        self,
        *,
        best_cos: float | None,
        best_ang: float | None,
        dur: float,
    ) -> bool:
        if best_cos is not None and best_ang is not None:
            if best_cos < self.acoustic_new_spk_thr and best_ang >= 20.0 and dur >= 1.0:
                return True
            return best_cos < 0.64 and best_ang >= self.doa_new_spk_deg and dur >= 1.5
        if best_cos is not None:
            return best_cos < self.acoustic_new_spk_thr and dur >= 0.9
        if best_ang is not None:
            return best_ang >= self.doa_new_spk_deg and dur >= 0.7
        return False

    def rename_speaker(self, speaker_id: str, new_name: str) -> bool:
        new_name = new_name.strip()
        if not new_name or "UNKNOWN" in (speaker_id, new_name):
            return False
        with self._lock:
            for c in self._clusters:
                if c.speaker_id == speaker_id or c.display_name == speaker_id:
                    c.display_name = new_name
                    return True
        return False

    def speakers_meta(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {c.speaker_id: c.to_meta() for c in self._clusters}

    def tag_partial_doa(self, t0: float, t1: float) -> dict[str, Any]:
        """Fast 0ms speaker hint for live partial captions using DoA seat matching."""
        angle_deg, doa_r, overlap = self._doa_summary(t0, t1)
        with self._lock:
            if (angle_deg is not None and not overlap and doa_r >= self.motion_r_threshold
                    and self._clusters and self._is_stationary_doa_active()):
                angled = [c for c in self._clusters if c.seat_deg is not None]
                if angled:
                    best = min(angled, key=lambda c: circular_distance_deg(angle_deg, c.seat_deg))
                    if circular_distance_deg(angle_deg, best.seat_deg) < self.doa_new_spk_deg:
                        return {
                            "speaker_id": best.speaker_id,
                            "speaker": best.display_name,
                            "angle_deg": round(angle_deg, 1),
                            "overlap": overlap,
                        }
            return {
                "speaker_id": "UNKNOWN",
                "speaker": "UNKNOWN",
                "angle_deg": round(angle_deg, 1) if angle_deg is not None else None,
                "overlap": overlap,
            }

    def tag_utterance(
        self,
        t0: float,
        t1: float,
        text: str,
        *,
        embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Assign a globally consistent speaker ID to a finalized utterance `[t0, t1]`."""
        dur = max(0.05, float(t1) - float(t0))
        angle_deg, doa_r, overlap = self._doa_summary(t0, t1)

        def unknown(reason: str) -> dict[str, Any]:
            return {
                "speaker_id": "UNKNOWN", "speaker": "UNKNOWN", "renamed_to": None,
                "angle_deg": round(angle_deg, 1) if angle_deg is not None else None,
                "doa_r": round(doa_r, 3) if angle_deg is not None else None,
                "overlap": overlap, "confidence": 0.0, "mode": reason,
            }

        # A mixed clip cannot safely establish or update a single voiceprint.
        if overlap:
            return unknown("unknown_overlap")
        if not math.isfinite(doa_r) or doa_r < self.motion_r_threshold:
            angle_deg = None

        emb = embedding
        if emb is None and self.embed_fn is not None and self.audio_buffer is not None and dur >= 0.60:
            clip = self.audio_buffer.slice_seconds(t0, t1)
            if clip is not None:
                emb = self.embed_fn(clip)
        if emb is not None:
            norm = float(np.linalg.norm(emb))
            emb = (emb / norm) if math.isfinite(norm) and norm > 1e-8 else None

        with self._lock:
            stationary = self._is_stationary_doa_active()
            if emb is None and (angle_deg is None or not stationary):
                return unknown("unknown_no_evidence")
            can_spawn = self.max_speakers == 0 or len(self._clusters) < self.max_speakers

            if not self._clusters:
                chosen = self._spawn_cluster()
                confidence = 0.85
                mode = "first_speaker"
            else:
                scored: list[tuple[float, float | None, float | None, SpeakerCluster]] = []
                for c in self._clusters:
                    cos_sim = float(emb @ c.centroid) if (emb is not None and c.centroid is not None) else None
                    ang_dist_deg = (
                        circular_distance_deg(angle_deg, c.seat_deg)
                        if (stationary and angle_deg is not None and c.seat_deg is not None)
                        else None
                    )
                    if cos_sim is not None and ang_dist_deg is not None:
                        ang_sim = 1.0 - (ang_dist_deg / 180.0)
                        w = 0.60 if dur < 1.5 else self.doa_weight
                        fused = (1.0 - w) * cos_sim + w * ang_sim
                    elif cos_sim is not None:
                        fused = cos_sim
                    elif ang_dist_deg is not None:
                        fused = 1.0 - (ang_dist_deg / 180.0)
                    else:
                        fused = 0.0
                    scored.append((fused, cos_sim, ang_dist_deg, c))

                scored.sort(key=lambda x: x[0], reverse=True)
                best_fused, best_cos, best_ang, best_c = scored[0]

                if best_cos is None and best_ang is None:
                    return unknown("unknown_no_comparable_signal")
                if self._should_spawn_new_speaker(
                    best_cos=best_cos,
                    best_ang=best_ang,
                    dur=dur,
                ):
                    if not can_spawn:
                        return unknown("unknown_speaker_cap")
                    chosen = self._spawn_cluster()
                    confidence = 0.78
                    mode = "new_speaker_hybrid" if (best_cos is not None and best_ang is not None) else (
                        "new_speaker_acoustic" if best_cos is not None else "new_speaker_doa"
                    )
                else:
                    if best_cos is None and best_ang is not None and best_ang >= self.doa_new_spk_deg:
                        return unknown("unknown_distant_seat")
                    if best_cos is not None and best_cos < self.acoustic_new_spk_thr:
                        return unknown("unknown_weak_voice")
                    chosen = best_c
                    confidence = max(0.0, min(1.0, best_fused))
                    if best_cos is not None and best_ang is not None:
                        mode = "short_doa_rescue" if dur < 1.5 else "hybrid_doa_campp"
                    elif best_cos is not None:
                        mode = "acoustic_campp"
                    else:
                        mode = "doa_only"

            chosen.update(emb, angle_deg if (stationary or chosen.turns == 0) else None, dur)

            renamed_to = None
            if (
                self.enable_checkin_names
                and t0 <= self.checkin_window_sec
                and chosen.display_name == chosen.speaker_id
            ):
                detected = detect_checkin_name(text)
                if detected and all(c.display_name != detected for c in self._clusters):
                    chosen.display_name = detected
                    renamed_to = detected

            return {
                "speaker_id": chosen.speaker_id,
                "speaker": chosen.display_name,
                "renamed_to": renamed_to,
                "angle_deg": round(angle_deg, 1) if angle_deg is not None else None,
                "doa_r": round(doa_r, 3) if angle_deg is not None else None,
                "overlap": overlap,
                "confidence": round(confidence, 3),
                "mode": mode,
            }

    def _spawn_cluster(self) -> SpeakerCluster:
        idx = len(self._clusters) + 1
        sid = f"SPEAKER_{idx:02d}"
        c = SpeakerCluster(speaker_id=sid, display_name=sid)
        self._clusters.append(c)
        return c
