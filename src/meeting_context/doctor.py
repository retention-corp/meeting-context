"""Agent-discoverable environment probe and composable assembly hints (`meeting-context doctor`)."""
from __future__ import annotations

import ctypes.util
import importlib.util
import os
import platform
import shutil
from pathlib import Path
from typing import Callable, TypedDict

from .config import AppConfig, discover_crispasr_bin, discover_whisper_cli, load_config
from .xvf3800 import XVF3800Control

_RESPEAKER_KEYWORDS = ("respeaker", "xvf3800", "xvf 3800", "seeed", "xmos")
_REQUIRED_PACKAGES = ("numpy", "sounddevice", "usb", "senko")


class PlatformInfo(TypedDict):
    os: str
    arch: str
    python: str


class HardwareInfo(TypedDict):
    respeaker_audio: bool
    respeaker_usb: bool
    input_devices_count: int
    default_input: str | None


class ToolInfo(TypedDict):
    available: bool
    path: str | None


class PythonPackagesInfo(TypedDict):
    numpy: bool
    sounddevice: bool
    usb: bool
    senko: bool


class ModelsInfo(TypedDict):
    crispasr_model: str | None
    crispasr_backend: str
    whisper_model: str | None


class BusInfo(TypedDict):
    bus_dir: str
    hub_url: str | None
    freshness_sec: int


class CapabilitiesInfo(TypedDict):
    spatial_6ch_doa: bool
    live_stt: bool
    live_voiceprints: bool
    offline_diarize: bool
    offline_whisper: bool
    generic_mic_fallback: bool


class AssemblyHint(TypedDict):
    missing: str
    impact: str
    compose: str


class DoctorReport(TypedDict):
    platform: PlatformInfo
    hardware: HardwareInfo
    tools: dict[str, ToolInfo]
    python_packages: PythonPackagesInfo
    models: ModelsInfo
    bus: BusInfo
    capabilities: CapabilitiesInfo
    assembly_plan: list[AssemblyHint]


def _find_executable(*names: str) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
        for prefix in (
            Path.home() / ".local" / "bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ):
            candidate = prefix / name
            if candidate.exists() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _find_libusb() -> str | None:
    candidates = (
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/usr/local/lib/libusb-1.0.dylib",
        "/usr/lib/aarch64-linux-gnu/libusb-1.0.so.0",
        "/usr/lib/x86_64-linux-gnu/libusb-1.0.so.0",
        "/usr/lib/libusb-1.0.so",
    )
    for path in candidates:
        if Path(path).exists():
            return path
    found = ctypes.util.find_library("usb-1.0")
    return found or None


def _find_whisperlivekit() -> str | None:
    found = _find_executable("whisperlivekit-server", "whisperlivekit")
    if found:
        return found
    spec = importlib.util.find_spec("whisperlivekit")
    if spec is not None:
        return spec.origin or "python:whisperlivekit"
    return None


TOOL_REGISTRY: dict[str, Callable[[AppConfig], str | None]] = {
    "ffmpeg": lambda _cfg: _find_executable("ffmpeg"),
    "libusb": lambda _cfg: _find_libusb(),
    "crispasr": lambda cfg: cfg.crispasr_bin or discover_crispasr_bin(),
    "whisper-cli": lambda cfg: cfg.whisper_cli or discover_whisper_cli(),
    "whisperlivekit": lambda _cfg: _find_whisperlivekit(),
    "muesli-cli": lambda _cfg: _find_executable("muesli-cli"),
    "anarlog": lambda _cfg: _find_executable("anarlog"),
    "uv": lambda _cfg: _find_executable("uv"),
    "node": lambda _cfg: _find_executable("node"),
    "swiftc": lambda _cfg: _find_executable("swiftc"),
}


def probe_platform() -> PlatformInfo:
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
    }


def probe_python_packages() -> PythonPackagesInfo:
    return {
        "numpy": importlib.util.find_spec("numpy") is not None,
        "sounddevice": importlib.util.find_spec("sounddevice") is not None,
        "usb": importlib.util.find_spec("usb") is not None,
        "senko": importlib.util.find_spec("senko") is not None,
    }


def probe_tools(cfg: AppConfig) -> dict[str, ToolInfo]:
    out: dict[str, ToolInfo] = {}
    for name, finder in TOOL_REGISTRY.items():
        try:
            path = finder(cfg)
        except Exception:
            path = None
        out[name] = {"available": bool(path), "path": path}
    return out


def probe_hardware() -> HardwareInfo:
    respeaker_audio = False
    respeaker_usb = False
    input_devices_count = 0
    default_input: str | None = None

    try:
        import sounddevice as sd

        devices = sd.query_devices()
        for dev in devices:
            if int(dev.get("max_input_channels", 0)) > 0:
                input_devices_count += 1
                name_low = str(dev.get("name", "")).lower()
                if any(kw in name_low for kw in _RESPEAKER_KEYWORDS):
                    respeaker_audio = True
        default_in = sd.default.device[0]
        if default_in is not None and int(default_in) >= 0 and int(default_in) < len(devices):
            dev = devices[int(default_in)]
            if int(dev.get("max_input_channels", 0)) > 0:
                default_input = str(dev.get("name", ""))
    except Exception:
        pass

    try:
        ctrl = XVF3800Control.connect()
        if ctrl is not None:
            respeaker_usb = True
            ctrl.close()
    except Exception:
        pass

    return {
        "respeaker_audio": respeaker_audio,
        "respeaker_usb": respeaker_usb,
        "input_devices_count": input_devices_count,
        "default_input": default_input,
    }


def compute_capabilities(
    *,
    hardware: HardwareInfo,
    tools: dict[str, ToolInfo],
    python_packages: PythonPackagesInfo,
    models: ModelsInfo,
    stt_cmd: str | None = None,
) -> CapabilitiesInfo:
    has_crispasr = bool(tools.get("crispasr", {}).get("available"))
    has_ffmpeg = bool(tools.get("ffmpeg", {}).get("available"))
    has_libusb = bool(tools.get("libusb", {}).get("available"))
    has_whisper_cli = bool(tools.get("whisper-cli", {}).get("available"))

    return {
        "spatial_6ch_doa": bool(
            hardware["respeaker_audio"]
            and hardware["respeaker_usb"]
            and python_packages["sounddevice"]
            and python_packages["usb"]
            and has_libusb
        ),
        "live_stt": bool(
            (stt_cmd and stt_cmd.strip())
            or (has_crispasr and models["crispasr_model"])
        ),
        "live_voiceprints": bool(python_packages["numpy"] and python_packages["senko"]),
        "offline_diarize": bool(has_ffmpeg and python_packages["numpy"] and python_packages["senko"]),
        "offline_whisper": bool(has_ffmpeg and has_whisper_cli and models["whisper_model"]),
        "generic_mic_fallback": bool(python_packages["sounddevice"] and hardware["input_devices_count"] > 0),
    }


def build_assembly_plan(
    *,
    hardware: HardwareInfo,
    tools: dict[str, ToolInfo],
    python_packages: PythonPackagesInfo,
    models: ModelsInfo,
    capabilities: CapabilitiesInfo,
) -> list[AssemblyHint]:
    """Return concise hints naming missing components and external OSS tools or `--stt-cmd` to compose."""
    hints: list[AssemblyHint] = []

    if not capabilities["live_stt"]:
        alt_tools = [
            name
            for name in ("whisperlivekit", "muesli-cli", "anarlog")
            if tools.get(name, {}).get("available")
        ]
        if alt_tools:
            found_str = ", ".join(alt_tools)
            hints.append(
                {
                    "missing": "live_stt",
                    "impact": "Live streaming captions are disabled until an STT adapter is configured.",
                    "compose": f"Compose installed {found_str} via --stt-cmd (16kHz s16le PCM stdin -> JSONL stdout).",
                }
            )
        elif tools.get("crispasr", {}).get("available") and not models["crispasr_model"]:
            hints.append(
                {
                    "missing": "crispasr_model",
                    "impact": "crispasr binary found, but no local model is configured for live STT.",
                    "compose": "Set MEETING_CONTEXT_CRISPASR_MODEL to a GGUF/ggml model, or pass --stt-cmd with WhisperLiveKit, mlx-whisper, or faster-whisper.",
                }
            )
        else:
            hints.append(
                {
                    "missing": "live_stt",
                    "impact": "Live streaming captions are unavailable (audio capture + DoA still work).",
                    "compose": "Install CrispASR + a local model, or pass --stt-cmd wrapping WhisperLiveKit, mlx-whisper, or faster-whisper.",
                }
            )

    if not capabilities["live_voiceprints"]:
        missing_pkg = "senko" if python_packages["numpy"] else "numpy+senko"
        hints.append(
            {
                "missing": missing_pkg,
                "impact": "Real-time CAM++ voiceprints and offline Senko diarization are unavailable.",
                "compose": "Install optional diarization extras (pip install 'meeting-context[diarize]') or run DoA-only / compose an external diarizer.",
            }
        )

    if not tools.get("ffmpeg", {}).get("available"):
        hints.append(
            {
                "missing": "ffmpeg",
                "impact": "Audio replay and offline diarization normalization require ffmpeg.",
                "compose": "Install ffmpeg via Homebrew (brew install ffmpeg) or your OS package manager.",
            }
        )

    if not capabilities["offline_whisper"]:
        if not tools.get("whisper-cli", {}).get("available"):
            hints.append(
                {
                    "missing": "whisper-cli",
                    "impact": "Offline word-aligned transcription (--transcribe) is unavailable.",
                    "compose": "Install whisper.cpp (whisper-cli) + a ggml model, or compose an external batch STT tool.",
                }
            )
        elif not models["whisper_model"]:
            hints.append(
                {
                    "missing": "whisper_model",
                    "impact": "whisper-cli is installed, but no ggml model was discovered for --transcribe.",
                    "compose": "Download a whisper.cpp ggml model and set MEETING_CONTEXT_WHISPER_MODEL.",
                }
            )

    if not capabilities["generic_mic_fallback"]:
        if not python_packages["sounddevice"]:
            hints.append(
                {
                    "missing": "sounddevice",
                    "impact": "Live microphone capture is unavailable.",
                    "compose": "Install audio extras (pip install 'meeting-context[audio]').",
                }
            )
        else:
            hints.append(
                {
                    "missing": "audio_input",
                    "impact": "No active audio input device was detected.",
                    "compose": "Connect a microphone (or ReSpeaker XVF3800) and verify OS microphone permissions.",
                }
            )

    if not capabilities["spatial_6ch_doa"]:
        if hardware["respeaker_audio"] and not hardware["respeaker_usb"]:
            if not python_packages["usb"] or not tools.get("libusb", {}).get("available"):
                hints.append(
                    {
                        "missing": "respeaker_usb_stack",
                        "impact": "ReSpeaker audio is present, but 25Hz DoA USB control requires libusb + pyusb.",
                        "compose": "Install libusb (brew install libusb) and pyusb (pip install 'meeting-context[audio]').",
                    }
                )
            else:
                hints.append(
                    {
                        "missing": "respeaker_usb",
                        "impact": "ReSpeaker audio detected without USB control interface (2886:001a).",
                        "compose": "Connect the XMOS USB-C port next to the 3.5mm jack, or use --allow-any-mic for voiceprint-only mode.",
                    }
                )
        elif not hardware["respeaker_audio"]:
            hints.append(
                {
                    "missing": "respeaker_xvf3800",
                    "impact": "Spatial 6ch+DoA fusion is inactive; standard microphone mode still works.",
                    "compose": "Optional: connect Seeed ReSpeaker XVF3800 for 360-degree DoA fusion, or record with --allow-any-mic.",
                }
            )

    return hints


def run_doctor(
    cfg: AppConfig | None = None,
    *,
    probe_platform_fn: Callable[[], PlatformInfo] = probe_platform,
    probe_hardware_fn: Callable[[], HardwareInfo] = probe_hardware,
    probe_tools_fn: Callable[[AppConfig], dict[str, ToolInfo]] = probe_tools,
    probe_packages_fn: Callable[[], PythonPackagesInfo] = probe_python_packages,
) -> DoctorReport:
    """Inspect local hardware, OSS tools, Python packages, models, and bus capabilities."""
    cfg = cfg or load_config()
    plat = probe_platform_fn()
    hardware = probe_hardware_fn()
    tools = probe_tools_fn(cfg)
    packages = probe_packages_fn()
    models: ModelsInfo = {
        "crispasr_model": cfg.crispasr_model,
        "crispasr_backend": cfg.crispasr_backend,
        "whisper_model": cfg.whisper_model,
    }
    bus: BusInfo = {
        "bus_dir": str(cfg.bus_dir),
        "hub_url": cfg.hub_url,
        "freshness_sec": cfg.freshness_sec,
    }
    capabilities = compute_capabilities(
        hardware=hardware,
        tools=tools,
        python_packages=packages,
        models=models,
        stt_cmd=cfg.stt_cmd,
    )
    assembly_plan = build_assembly_plan(
        hardware=hardware,
        tools=tools,
        python_packages=packages,
        models=models,
        capabilities=capabilities,
    )
    return {
        "platform": plat,
        "hardware": hardware,
        "tools": tools,
        "python_packages": packages,
        "models": models,
        "bus": bus,
        "capabilities": capabilities,
        "assembly_plan": assembly_plan,
    }


def format_doctor_text(report: DoctorReport) -> str:
    plat = report["platform"]
    hw = report["hardware"]
    caps = report["capabilities"]
    lines = [
        f"=== Platform ===\n  {plat['os']} {plat['arch']} | Python {plat['python']}",
        "\n=== Hardware ===",
        f"  respeaker_audio={hw['respeaker_audio']} | respeaker_usb={hw['respeaker_usb']} | inputs={hw['input_devices_count']} | default={hw['default_input']}",
        "\n=== Tools ===",
    ]
    for name, info in report["tools"].items():
        tag = "OK" if info["available"] else "MISS"
        lines.append(f"  [{tag:4s}] {name:15s} {info['path'] or '-'}")
    lines.append("\n=== Python Packages ===")
    for name in _REQUIRED_PACKAGES:
        ok = report["python_packages"][name]
        lines.append(f"  [{'OK' if ok else 'MISS':4s}] {name}")
    m = report["models"]
    lines.append("\n=== Models & Bus ===")
    lines.append(f"  crispasr_model={m['crispasr_model']} (backend={m['crispasr_backend']})")
    lines.append(f"  whisper_model={m['whisper_model']}")
    b = report["bus"]
    lines.append(f"  bus_dir={b['bus_dir']} | hub_url={b['hub_url']} | freshness_sec={b['freshness_sec']}")
    lines.append("\n=== Capabilities ===")
    for cap, enabled in caps.items():
        lines.append(f"  [{'ON' if enabled else 'OFF':3s}] {cap}")
    if report["assembly_plan"]:
        lines.append("\n=== Assembly Plan ===")
        for item in report["assembly_plan"]:
            lines.append(f"  - missing={item['missing']}: {item['impact']}")
            lines.append(f"    compose: {item['compose']}")
    return "\n".join(lines)
