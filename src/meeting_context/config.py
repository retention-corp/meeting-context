"""Environment and user-config resolution for meeting-context (no hardcoded personal paths)."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "meeting-context" / "config.json"
DEFAULT_BUS_DIR = Path.home() / ".local" / "share" / "meeting-context" / "live-meeting"
DEFAULT_RECORDINGS_DIR = Path.home() / "Documents" / "MeetingContext"


def _expand(val: str | None) -> Path | None:
    if not val:
        return None
    return Path(os.path.expanduser(val))


def _load_json_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def discover_crispasr_bin() -> str | None:
    """Locate crispasr binary from env, PATH, or standard macOS install folders."""
    for env_key in ("MEETING_CONTEXT_CRISPASR_BIN", "CRISPASR_BIN"):
        v = os.environ.get(env_key)
        if v and Path(os.path.expanduser(v)).exists():
            return os.path.expanduser(v)

    found = shutil.which("crispasr")
    if found:
        return found

    candidates: list[Path] = [
        Path.home() / ".local" / "bin" / "crispasr",
        Path("/opt/homebrew/bin/crispasr"),
        Path("/usr/local/bin/crispasr"),
    ]
    cohere_root = Path.home() / "Library" / "Application Support" / "CohereNano"
    if cohere_root.exists():
        for ver_dir in sorted(cohere_root.iterdir(), reverse=True):
            candidates.append(ver_dir / "crispasr-macos-arm64" / "crispasr")
            candidates.append(ver_dir / "crispasr")
    mc_bin = Path.home() / ".local" / "share" / "meeting-context" / "bin" / "crispasr"
    candidates.append(mc_bin)

    for p in candidates:
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return None


def _infer_crispasr_backend(model_path: str | None) -> str:
    if not model_path:
        return "cohere_v2"
    lowered = model_path.lower()
    if "whisper" in lowered or Path(model_path).name.lower().startswith("ggml-"):
        return "whisper"
    return "cohere_v2"


def discover_crispasr_model() -> tuple[str | None, str]:
    """Locate a local CrispASR model and infer its backend ('cohere_v2' or 'whisper')."""
    for env_key in ("MEETING_CONTEXT_CRISPASR_MODEL", "CRISPASR_MODEL"):
        v = os.environ.get(env_key)
        if v and Path(os.path.expanduser(v)).exists():
            p = os.path.expanduser(v)
            return p, _infer_crispasr_backend(p)

    cohere_root = Path.home() / "Library" / "Application Support" / "CohereNano"
    if cohere_root.exists():
        for ver_dir in sorted(cohere_root.iterdir(), reverse=True):
            m = ver_dir / "model.gguf"
            if m.exists():
                return str(m), "cohere_v2"

    local_model = Path.home() / ".local" / "share" / "meeting-context" / "models" / "cohere-transcribe-2-nano.gguf"
    if local_model.exists():
        return str(local_model), "cohere_v2"

    w_model = discover_whisper_model()
    if w_model:
        return w_model, "whisper"
    return None, "cohere_v2"


def discover_whisper_cli() -> str | None:
    for env_key in ("MEETING_CONTEXT_WHISPER_CLI", "WHISPER_CLI_BIN"):
        v = os.environ.get(env_key)
        if v and Path(os.path.expanduser(v)).exists():
            return os.path.expanduser(v)
    return shutil.which("whisper-cli") or (
        "/opt/homebrew/bin/whisper-cli" if Path("/opt/homebrew/bin/whisper-cli").exists() else None
    )


def discover_whisper_model() -> str | None:
    for env_key in ("MEETING_CONTEXT_WHISPER_MODEL", "WHISPER_MODEL"):
        v = os.environ.get(env_key)
        if v and Path(os.path.expanduser(v)).exists():
            return os.path.expanduser(v)
    for p in (
        Path.home() / ".whisper" / "ggml-large-v3-turbo.bin",
        Path.home() / ".local" / "share" / "whisper" / "ggml-large-v3-turbo.bin",
    ):
        if p.exists():
            return str(p)
    return None


@dataclass(frozen=True)
class AppConfig:
    bus_dir: Path
    recordings_dir: Path
    hub_url: str | None
    hub_token: str | None
    crispasr_bin: str | None
    crispasr_model: str | None
    crispasr_backend: str
    language: str
    whisper_cli: str | None
    whisper_model: str | None
    freshness_sec: int
    stt_cmd: str | None = None


def load_config(config_path: Path | None = None) -> AppConfig:
    path = config_path or _expand(os.environ.get("MEETING_CONTEXT_CONFIG")) or DEFAULT_CONFIG_PATH
    cfg = _load_json_config(path)

    bus_dir = (
        _expand(os.environ.get("MEETING_CONTEXT_BUS_DIR"))
        or _expand(cfg.get("bus_dir"))
        or DEFAULT_BUS_DIR
    )
    recordings_dir = (
        _expand(os.environ.get("MEETING_CONTEXT_RECORDINGS_DIR"))
        or _expand(cfg.get("recordings_dir"))
        or DEFAULT_RECORDINGS_DIR
    )
    hub_url = os.environ.get("MEETING_CONTEXT_HUB_URL") or cfg.get("hub_url") or None
    hub_token = os.environ.get("MEETING_CONTEXT_HUB_TOKEN") or cfg.get("hub_token") or None

    def _expand_str(val: str | None) -> str | None:
        return os.path.expanduser(val) if val else None

    crispasr_bin = (
        _expand_str(os.environ.get("MEETING_CONTEXT_CRISPASR_BIN"))
        or _expand_str(cfg.get("crispasr_bin"))
        or discover_crispasr_bin()
    )
    disc_model, disc_backend = discover_crispasr_model()
    explicit_model = _expand_str(os.environ.get("MEETING_CONTEXT_CRISPASR_MODEL")) or _expand_str(cfg.get("crispasr_model"))
    crispasr_model = explicit_model or disc_model
    crispasr_backend = (
        os.environ.get("MEETING_CONTEXT_CRISPASR_BACKEND")
        or cfg.get("crispasr_backend")
        or (_infer_crispasr_backend(explicit_model) if explicit_model else disc_backend)
    )
    language = os.environ.get("MEETING_CONTEXT_LANGUAGE") or cfg.get("language") or "auto"
    raw_stt_cmd = os.environ.get("MEETING_CONTEXT_STT_CMD") or cfg.get("stt_cmd") or None
    stt_cmd = raw_stt_cmd.strip() if isinstance(raw_stt_cmd, str) and raw_stt_cmd.strip() else None

    whisper_cli = (
        _expand_str(os.environ.get("MEETING_CONTEXT_WHISPER_CLI"))
        or _expand_str(cfg.get("whisper_cli"))
        or discover_whisper_cli()
    )
    whisper_model = (
        _expand_str(os.environ.get("MEETING_CONTEXT_WHISPER_MODEL"))
        or _expand_str(cfg.get("whisper_model"))
        or discover_whisper_model()
    )
    freshness_sec = int(
        os.environ.get("MEETING_CONTEXT_FRESHNESS_SEC")
        or cfg.get("freshness_sec")
        or 60
    )

    return AppConfig(
        bus_dir=bus_dir,
        recordings_dir=recordings_dir,
        hub_url=hub_url,
        hub_token=hub_token,
        crispasr_bin=crispasr_bin,
        crispasr_model=crispasr_model,
        crispasr_backend=crispasr_backend,
        language=language,
        whisper_cli=whisper_cli,
        whisper_model=whisper_model,
        freshness_sec=freshness_sec,
        stt_cmd=stt_cmd,
    )
