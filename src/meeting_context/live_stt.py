"""Composable stdin PCM streaming STT bridge (`crispasr` + arbitrary external `--stt-cmd` adapters)."""
from __future__ import annotations

import json
import math
import queue
import shlex
import subprocess
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

from .hallucination import is_hallucination_text

if TYPE_CHECKING:
    from .config import AppConfig

EventKind = Literal["partial", "final", "silence", "error"]


@dataclass(frozen=True)
class LiveTranscriptEvent:
    kind: EventKind
    utterance_id: int | None
    t0: float
    t1: float
    text: str
    raw: dict[str, Any]


def build_crispasr_command(
    *,
    crispasr_bin: str,
    model_path: str,
    backend: str = "cohere_v2",
    language: str = "auto",
    step_ms: int = 1000,
    final_on_silence_ms: int = 650,
    utterance_max_sec: int = 14,
    final_mode: str = "redecode",
    use_vad: bool = True,
    extra_args: list[str] | None = None,
    **_ignored: Any,
) -> list[str]:
    cmd = [
        crispasr_bin,
        "--stream",
        "--stream-json",
        "--backend",
        backend,
        "-m",
        model_path,
        "-l",
        language,
        "--stream-step",
        str(step_ms),
        "--stream-final-on-silence-ms",
        str(final_on_silence_ms),
        "--stream-utterance-max-sec",
        str(utterance_max_sec),
        "--stream-final-mode",
        final_mode,
    ]
    if use_vad:
        cmd.append("--vad")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_shell_command(
    *,
    stt_cmd: str,
    language: str = "auto",
    **_ignored: Any,
) -> list[str]:
    raw_cmd = stt_cmd.strip()
    if not raw_cmd:
        raise ValueError("stt_cmd must be a non-empty shell command string.")
    rendered = raw_cmd.replace("{language}", shlex.quote(language or "auto"))
    return ["/bin/sh", "-c", rendered]


STT_ADAPTERS: dict[str, Callable[..., list[str]]] = {
    "crispasr": build_crispasr_command,
    "command": build_shell_command,
}


class SubprocessSTTBridge:
    """Pipes 16kHz mono s16le PCM on stdin to an STT adapter subprocess and parses JSONL events on stdout."""

    def __init__(
        self,
        *,
        adapter: str = "crispasr",
        adapter_options: dict[str, Any] | None = None,
        command: list[str] | None = None,
        on_event: Callable[[LiveTranscriptEvent], None] | None = None,
        on_stderr: Callable[[str], None] | None = None,
        filter_hallucinations: bool = True,
    ):
        self.adapter = adapter
        self.adapter_options = dict(adapter_options or {})
        self._explicit_command = list(command) if command is not None else None
        self.on_event = on_event
        self.on_stderr = on_stderr
        self.filter_hallucinations = filter_hallucinations

        self._proc: subprocess.Popen[bytes] | None = None
        self._pcm_q: queue.Queue[bytes | None] = queue.Queue(maxsize=400)
        self._writer_t: threading.Thread | None = None
        self._reader_t: threading.Thread | None = None
        self._stderr_t: threading.Thread | None = None
        self._dropped_chunks = 0
        self._stopped = threading.Event()

    def build_command(self) -> list[str]:
        if self._explicit_command is not None:
            return list(self._explicit_command)
        builder = STT_ADAPTERS.get(self.adapter)
        if builder is None:
            supported = ", ".join(sorted(STT_ADAPTERS))
            raise ValueError(f"Unknown STT adapter '{self.adapter}' (supported: {supported}).")
        return builder(**self.adapter_options)

    def start(self) -> None:
        if self._proc is not None:
            return
        cmd = self.build_command()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._writer_t = threading.Thread(target=self._writer_loop, daemon=True)
        self._reader_t = threading.Thread(target=self._reader_loop, daemon=True)
        self._stderr_t = threading.Thread(target=self._stderr_loop, daemon=True)
        self._writer_t.start()
        self._reader_t.start()
        self._stderr_t.start()

    def feed_s16le(self, pcm_bytes: bytes, *, block: bool = False) -> None:
        if self._stopped.is_set() or not pcm_bytes:
            return
        if block:
            self._pcm_q.put(pcm_bytes)
            return
        try:
            self._pcm_q.put_nowait(pcm_bytes)
        except queue.Full:
            self._dropped_chunks += 1

    def stop(self, drain_timeout_sec: float = 8.0) -> int | None:
        if self._stopped.is_set():
            return self._proc.returncode if self._proc else None
        self._stopped.set()
        backpressured = False
        try:
            self._pcm_q.put(None, timeout=1.0)
        except queue.Full:
            backpressured = True
        if backpressured and self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._writer_t:
            self._writer_t.join(timeout=1.0 if backpressured else 3.0)
        if self._reader_t:
            self._reader_t.join(timeout=1.0 if backpressured else drain_timeout_sec)
        if self._proc:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            return self._proc.returncode
        return None

    def failure_reason(self) -> str | None:
        """Detect an unexpected process or pipe-worker exit before normal stop."""
        if self._stopped.is_set() or self._proc is None:
            return None
        if self._proc.poll() is not None:
            return "adapter_exited"
        if self._reader_t is not None and not self._reader_t.is_alive():
            return "reader_exited"
        if self._writer_t is not None and not self._writer_t.is_alive():
            return "writer_exited"
        return None

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def _writer_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            return
        try:
            while True:
                item = self._pcm_q.get()
                if item is None:
                    break
                proc.stdin.write(item)
                proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, RecursionError):
                continue
            ev = parse_stt_event(obj)
            if ev is None:
                continue
            if self.filter_hallucinations and ev.kind == "final" and is_hallucination_text(ev.text):
                continue
            if self.on_event is not None:
                self.on_event(ev)

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw_line in proc.stderr:
            text = raw_line.decode("utf-8", errors="replace").rstrip()
            if text and self.on_stderr is not None:
                self.on_stderr(text)


class CrispASRStreamBridge(SubprocessSTTBridge):
    def __init__(
        self,
        *,
        crispasr_bin: str,
        model_path: str,
        backend: str = "cohere_v2",
        language: str = "auto",
        step_ms: int = 1000,
        final_on_silence_ms: int = 650,
        utterance_max_sec: int = 14,
        final_mode: str = "redecode",
        use_vad: bool = True,
        on_event: Callable[[LiveTranscriptEvent], None] | None = None,
        on_stderr: Callable[[str], None] | None = None,
        extra_args: list[str] | None = None,
    ):
        self.crispasr_bin = crispasr_bin
        self.model_path = model_path
        self.backend = backend
        self.language = language
        self.step_ms = step_ms
        self.final_on_silence_ms = final_on_silence_ms
        self.utterance_max_sec = utterance_max_sec
        self.final_mode = final_mode
        self.use_vad = use_vad
        self.extra_args = extra_args or []
        super().__init__(
            adapter="crispasr",
            adapter_options={
                "crispasr_bin": crispasr_bin,
                "model_path": model_path,
                "backend": backend,
                "language": language,
                "step_ms": step_ms,
                "final_on_silence_ms": final_on_silence_ms,
                "utterance_max_sec": utterance_max_sec,
                "final_mode": final_mode,
                "use_vad": use_vad,
                "extra_args": self.extra_args,
            },
            on_event=on_event,
            on_stderr=on_stderr,
        )


def create_stt_bridge(
    cfg: AppConfig,
    *,
    stt_cmd: str | None = None,
    language: str | None = None,
    on_event: Callable[[LiveTranscriptEvent], None] | None = None,
    on_stderr: Callable[[str], None] | None = None,
) -> SubprocessSTTBridge | None:
    """Resolve the active live STT adapter (`--stt-cmd` / `cfg.stt_cmd` first, then CrispASR)."""
    effective_lang = language or cfg.language or "auto"
    effective_cmd = stt_cmd if stt_cmd is not None else cfg.stt_cmd
    if effective_cmd and effective_cmd.strip():
        return SubprocessSTTBridge(
            adapter="command",
            adapter_options={"stt_cmd": effective_cmd.strip(), "language": effective_lang},
            on_event=on_event,
            on_stderr=on_stderr,
        )
    if cfg.crispasr_bin and cfg.crispasr_model:
        return CrispASRStreamBridge(
            crispasr_bin=cfg.crispasr_bin,
            model_path=cfg.crispasr_model,
            backend=cfg.crispasr_backend,
            language=effective_lang,
            on_event=on_event,
            on_stderr=on_stderr,
        )
    return None


def parse_stt_event(obj: dict[str, Any]) -> LiveTranscriptEvent | None:
    """Reject malformed rows individually, keeping the adapter reader alive."""
    if not isinstance(obj, dict):
        return None
    try:
        return _parse_event(obj)
    except (TypeError, ValueError, OverflowError):
        # Keep callback errors outside this boundary.
        return None


def _seconds(raw: Any) -> float:
    value = float(raw)
    if isinstance(raw, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid STT time")
    return value


def _parse_event(obj: dict[str, Any]) -> LiveTranscriptEvent | None:
    kind = str(obj.get("type", "")).strip().lower()
    if kind in ("partial", "final"):
        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        t0 = _seconds(obj.get("t0", obj.get("start", 0.0)))
        t1 = _seconds(obj.get("t1", obj.get("end", t0)))
        if t1 < t0:
            return None
        uid = obj.get("utterance_id")
        return LiveTranscriptEvent(
            kind=kind,
            utterance_id=int(uid) if uid is not None else None,
            t0=t0,
            t1=t1,
            text=text.strip(),
            raw=obj,
        )
    if kind == "silence":
        t = _seconds(obj.get("t", obj.get("t0", 0.0)))
        return LiveTranscriptEvent(kind="silence", utterance_id=None, t0=t, t1=t, text="", raw=obj)
    if kind == "error":
        text = str(obj.get("text") or obj.get("message") or "").strip()
        t = _seconds(obj.get("t", obj.get("t0", 0.0)))
        return LiveTranscriptEvent(kind="error", utterance_id=None, t0=t, t1=t, text=text, raw=obj)
    return None
