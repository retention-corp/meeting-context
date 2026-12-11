"""ReSpeaker XVF3800 USB vendor control and CoreAudio device discovery (macOS/Linux)."""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any

VID = 0x2886
PID = 0x001A
CONTROL_SUCCESS = 0
SERVICER_COMMAND_RETRY = 64

# Verified against official respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY python_control/xvf_host.py (v2.1.1)
PARAMETERS: dict[str, tuple[int, int, int, str, str]] = {
    "VERSION": (48, 0, 3, "ro", "uint8"),
    "BLD_MSG": (48, 1, 50, "ro", "char"),
    "SAVE_CONFIGURATION": (48, 9, 1, "wo", "uint8"),
    "PP_AGCONOFF": (17, 10, 1, "rw", "int32"),
    "PP_AGCMAXGAIN": (17, 11, 1, "rw", "float"),
    "PP_AGCDESIREDLEVEL": (17, 12, 1, "rw", "float"),
    "PP_AGCGAIN": (17, 13, 1, "rw", "float"),
    "AEC_NUM_MICS": (33, 71, 1, "ro", "int32"),
    "AEC_MIC_ARRAY_GEO": (33, 74, 12, "ro", "float"),
    "AEC_AZIMUTH_VALUES": (33, 75, 4, "ro", "radians"),
    "AEC_SPENERGY_VALUES": (33, 80, 4, "ro", "float"),
    "AEC_FIXEDBEAMSONOFF": (33, 37, 1, "rw", "int32"),
    "AUDIO_MGR_MIC_GAIN": (35, 0, 1, "rw", "float"),
    "AUDIO_MGR_OP_L": (35, 15, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_R": (35, 19, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH3": (35, 28, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH4": (35, 29, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH5": (35, 30, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH6": (35, 31, 2, "rw", "uint8"),
    "DOA_VALUE": (20, 18, 2, "ro", "uint16"),
    "LED_EFFECT": (20, 12, 1, "rw", "uint8"),
    "LED_DOA_COLOR": (20, 17, 2, "rw", "uint32"),
    "GPI_READ_VALUES": (36, 0, 3, "ro", "uint8"),
}


def _find_usb_backend():
    """Find Homebrew libusb on Apple Silicon macOS when default search misses /opt/homebrew."""
    import usb.backend.libusb1 as libusb1

    candidates = [
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/usr/local/lib/libusb-1.0.dylib",
    ]
    for path in candidates:
        if Path(path).exists():
            backend = libusb1.get_backend(find_library=lambda _name, p=path: p)
            if backend is not None:
                return backend
    return libusb1.get_backend()


class XVF3800Control:
    TIMEOUT_MS = 2000

    def __init__(self, dev):
        self.dev = dev

    @classmethod
    def connect(cls, vid: int = VID, pid: int = PID) -> "XVF3800Control | None":
        try:
            import usb.core
        except ImportError:
            return None

        backend = _find_usb_backend()
        dev = usb.core.find(idVendor=vid, idProduct=pid, backend=backend)
        if dev is None:
            return None
        return cls(dev)

    def read(self, name: str):
        import usb.util

        resid, cmdid, cnt, _access, dtype = PARAMETERS[name]
        wvalue = 0x80 | cmdid
        if dtype in ("uint8", "char"):
            length = cnt + 1
        elif dtype == "uint16":
            length = cnt * 2 + 1
        else:
            length = cnt * 4 + 1

        req_type = usb.util.CTRL_IN | usb.util.CTRL_TYPE_VENDOR | usb.util.CTRL_RECIPIENT_DEVICE
        response = None
        for _ in range(40):
            response = self.dev.ctrl_transfer(req_type, 0, wvalue, resid, length, self.TIMEOUT_MS)
            if response[0] == CONTROL_SUCCESS:
                break
            if response[0] == SERVICER_COMMAND_RETRY:
                time.sleep(0.005)
                continue
            raise RuntimeError(f"XVF3800 control error {response[0]} on {name}")
        else:
            raise TimeoutError(f"XVF3800 control retry timeout on {name}")

        raw = response.tobytes()[1:]
        if dtype == "uint8":
            return struct.unpack(f"<{cnt}B", raw[:cnt])
        if dtype == "char":
            return raw.rstrip(b"\x00").decode("utf-8", errors="replace")
        if dtype == "uint16":
            return struct.unpack(f"<{cnt}H", raw[: cnt * 2])
        if dtype == "int32":
            return struct.unpack(f"<{cnt}i", raw[: cnt * 4])
        if dtype == "uint32":
            return struct.unpack(f"<{cnt}I", raw[: cnt * 4])
        if dtype in ("float", "radians"):
            return struct.unpack(f"<{cnt}f", raw[: cnt * 4])
        raise ValueError(f"Unsupported dtype {dtype}")

    def write(self, name: str, values: list[int | float]):
        import usb.util

        resid, cmdid, cnt, access, dtype = PARAMETERS[name]
        if access == "ro":
            raise ValueError(f"{name} is read-only")
        if len(values) != cnt:
            raise ValueError(f"{name} expects {cnt} values, got {len(values)}")
        if dtype == "uint8":
            payload = struct.pack(f"<{cnt}B", *(int(v) for v in values))
        elif dtype == "int32":
            payload = struct.pack(f"<{cnt}i", *(int(v) for v in values))
        elif dtype == "uint32":
            payload = struct.pack(f"<{cnt}I", *(int(v) for v in values))
        elif dtype in ("float", "radians"):
            payload = struct.pack(f"<{cnt}f", *(float(v) for v in values))
        else:
            raise ValueError(f"Unsupported write dtype {dtype}")
        req_type = usb.util.CTRL_OUT | usb.util.CTRL_TYPE_VENDOR | usb.util.CTRL_RECIPIENT_DEVICE
        self.dev.ctrl_transfer(req_type, 0, cmdid, resid, payload, self.TIMEOUT_MS)

    def read_gain_telemetry(self) -> dict[str, Any]:
        """Inspect AGC and microphone gain registers to diagnose close-speech clipping."""
        out: dict[str, Any] = {}
        for key in ("PP_AGCONOFF", "PP_AGCDESIREDLEVEL", "PP_AGCMAXGAIN", "PP_AGCGAIN", "AUDIO_MGR_MIC_GAIN"):
            try:
                vals = self.read(key)
                out[key] = round(float(vals[0]), 6) if vals else None
            except Exception:
                out[key] = None
        return out

    def apply_headroom_preset(self, desired_level: float = 0.005, max_gain: float = 32.0, save: bool = False) -> dict[str, Any]:
        """Set conservative AGC headroom to avoid 0.9999+ clipping during close-range speech."""
        self.write("PP_AGCDESIREDLEVEL", [float(desired_level)])
        self.write("PP_AGCMAXGAIN", [float(max_gain)])
        if save:
            self.write("SAVE_CONFIGURATION", [1])
        return self.read_gain_telemetry()

    def poll_frame(self, t_sec: float, overlap_energy_thr: float = 100.0) -> dict[str, Any]:
        doa_deg, speech = self.read("DOA_VALUE")
        az_rad = self.read("AEC_AZIMUTH_VALUES")
        spenergy = self.read("AEC_SPENERGY_VALUES")
        az_deg = [round((math.degrees(r) % 360.0), 1) for r in az_rad]
        sp_vals = [round(float(v), 4) for v in spenergy]

        # Focused beam 1 (idx 0) and Focused beam 2 (idx 1) simultaneous activity with >=25 deg separation
        b1_b2_sep = abs((az_deg[0] - az_deg[1] + 180.0) % 360.0 - 180.0)
        overlap = bool(
            sp_vals[0] > overlap_energy_thr
            and sp_vals[1] > overlap_energy_thr
            and b1_b2_sep >= 25.0
        )

        mute_pressed = None
        try:
            gpi = self.read("GPI_READ_VALUES")
            mute_pressed = bool(gpi[0] == 0)
        except Exception:
            pass

        return {
            "t_sec": round(t_sec, 4),
            "doa_deg": int(doa_deg) % 360,
            "speech": bool(speech),
            "azimuth_deg": az_deg,
            "spenergy": sp_vals,
            "overlap": overlap,
            "mute": mute_pressed,
        }

    def close(self):
        import usb.util

        usb.util.dispose_resources(self.dev)


def find_audio_input_device(requested: str | None = None, allow_fallback_default: bool = False) -> tuple[int, dict, bool]:
    """Find ReSpeaker XVF3800 input device (or requested device, or default mic if fallback allowed).

    Returns (device_index, device_info, is_respeaker).
    """
    import sounddevice as sd

    devices = sd.query_devices()
    if requested is not None:
        if requested.isdigit():
            idx = int(requested)
            d = devices[idx]
            is_resp = any(kw in d["name"].lower() for kw in ("respeaker", "xvf3800", "xvf 3800", "seeed", "xmos"))
            return idx, d, is_resp
        for idx, d in enumerate(devices):
            if d["max_input_channels"] > 0 and requested.lower() in d["name"].lower():
                is_resp = any(kw in d["name"].lower() for kw in ("respeaker", "xvf3800", "xvf 3800", "seeed", "xmos"))
                return idx, d, is_resp
        raise RuntimeError(f"Audio input matching '{requested}' not found.")

    for kw in ("respeaker", "xvf3800", "xvf 3800", "seeed", "xmos"):
        for idx, d in enumerate(devices):
            if d["max_input_channels"] > 0 and kw in d["name"].lower():
                return idx, d, True

    if allow_fallback_default:
        default_in = sd.default.device[0]
        if default_in is not None and default_in >= 0:
            return int(default_in), devices[int(default_in)], False

    raise RuntimeError(
        "ReSpeaker XVF3800 audio input not found. Connect the XMOS USB-C port next to the 3.5mm jack (or pass --device / --allow-any-mic)."
    )
