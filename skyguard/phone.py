"""Phone screen capture over ADB.

The drone's controller app runs on the phone and the phone shows the video, so
SkyGuard mirrors the phone's screen and detects on that. The mechanics are
``adb exec-out screenrecord`` piped into ffmpeg, which is unchanged - but
everything around it is what makes the difference between a demo and something
you can leave running:

* ``screenrecord`` stops on its own after three minutes. The supervisor sees the
  pipe close and restarts it in well under a second, so a flight longer than
  three minutes no longer ends in a frozen picture.
* The capture size is derived from the phone's *current* display size, including
  rotation, and ffmpeg is told to scale to exactly that - so a rotated phone or
  an odd aspect ratio can never desynchronise the raw frame stream.
* Reads happen on their own thread and always keep only the newest frame, so a
  slow detector adds no latency to the picture; it just detects less often.
* Both child processes have their stderr read and logged, which turns "it didn't
  work" into "device unauthorized - check the phone screen".
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .logs import get_logger

log = get_logger("phone")

_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

# Where the tools usually live when they are not on PATH.
_ADB_HINTS = [
    Path.home() / "platform-tools",
    Path.home() / "AppData/Local/Android/Sdk/platform-tools",
    Path("C:/platform-tools"),
    Path("/usr/local/bin"),
    Path("/opt/homebrew/bin"),
    Path.home() / "Library/Android/sdk/platform-tools",
    Path.home() / "Android/Sdk/platform-tools",
]
_FFMPEG_HINTS = [
    Path("C:/ffmpeg/bin"),
    Path("/usr/local/bin"),
    Path("/opt/homebrew/bin"),
]


def find_tool(name: str, hints: Optional[List[Path]] = None) -> Optional[str]:
    """Locate an executable.

    ``SKYGUARD_ADB`` / ``SKYGUARD_FFMPEG`` win, then PATH, then the places these
    tools usually get installed - so a working setup does not depend on the user
    having edited their PATH correctly.
    """
    override = os.environ.get(f"SKYGUARD_{name.upper()}")
    if override and Path(override).exists():
        return override
    found = shutil.which(name)
    if found:
        return found
    suffix = ".exe" if os.name == "nt" else ""
    for folder in hints or []:
        candidate = folder / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    return None


def adb_path() -> Optional[str]:
    return find_tool("adb", _ADB_HINTS)


def ffmpeg_path() -> Optional[str]:
    return find_tool("ffmpeg", _FFMPEG_HINTS)


def _run(args: List[str], timeout: float = 6.0) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, **_NO_WINDOW
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 1, "", str(exc)


@dataclass
class PhoneDevice:
    serial: str
    state: str
    model: str = ""
    display: str = ""

    @property
    def usable(self) -> bool:
        return self.state == "device"

    @property
    def label(self) -> str:
        name = self.model or self.serial
        return f"{name} ({self.serial})" if self.model else self.serial

    def as_dict(self) -> dict:
        return {
            "serial": self.serial,
            "state": self.state,
            "model": self.model,
            "display": self.display,
            "usable": self.usable,
            "label": self.label,
            "hint": _STATE_HINTS.get(self.state, ""),
        }


_STATE_HINTS = {
    "unauthorized": "Unlock the phone and tap Allow on the USB debugging prompt.",
    "offline": "Unplug and replug the cable, or restart the phone's USB debugging.",
    "no permissions": "Your user cannot access the USB device (udev rules on Linux).",
    "recovery": "The phone is in recovery mode - reboot it normally.",
}


def list_devices() -> List[PhoneDevice]:
    """Everything ``adb devices -l`` knows about, with friendly model names."""
    adb = adb_path()
    if not adb:
        return []
    code, out, _ = _run([adb, "devices", "-l"])
    if code != 0:
        return []
    devices: List[PhoneDevice] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        serial, state = parts[0], parts[1] if len(parts) > 1 else "unknown"
        model = ""
        for token in parts[2:]:
            if token.startswith("model:"):
                model = token.split(":", 1)[1].replace("_", " ")
        device = PhoneDevice(serial=serial, state=state, model=model)
        if device.usable:
            size = display_size(serial)
            if size:
                device.display = f"{size[0]}x{size[1]}"
        devices.append(device)
    return devices


def display_size(serial: str = "") -> Optional[Tuple[int, int]]:
    """The phone's display size *as it is right now*, rotation included."""
    adb = adb_path()
    if not adb:
        return None
    base = [adb] + (["-s", serial] if serial else [])

    # dumpsys knows the rotated size; wm size only reports the natural one.
    code, out, _ = _run(base + ["shell", "dumpsys", "window", "displays"])
    if code == 0:
        match = re.search(r"cur=(\d+)x(\d+)", out)
        if match:
            return int(match.group(1)), int(match.group(2))
        match = re.search(r"init=(\d+)x(\d+)", out)
        if match:
            return int(match.group(1)), int(match.group(2))

    code, out, _ = _run(base + ["shell", "wm", "size"])
    if code == 0:
        match = re.search(r"(\d+)x(\d+)", out)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


def plan_capture_size(
    display: Optional[Tuple[int, int]], max_w: int, max_h: int
) -> Tuple[int, int]:
    """Largest 16-pixel-aligned box with the phone's aspect that fits the cap.

    Matching the phone's aspect ratio means no black bars are captured, encoded
    and then run through the detector - every captured pixel is picture.
    """
    if not display:
        return _align(max_w), _align(max_h)
    dw, dh = display
    if dw <= 0 or dh <= 0:
        return _align(max_w), _align(max_h)
    # Compare against the cap in the same orientation as the phone.
    cap_w, cap_h = (max(max_w, max_h), min(max_w, max_h)) if dw >= dh else (min(max_w, max_h), max(max_w, max_h))
    scale = min(cap_w / dw, cap_h / dh, 1.0)
    return max(_align(dw * scale), 160), max(_align(dh * scale), 160)


def _align(value: float, multiple: int = 16) -> int:
    return int(max(multiple, round(value / multiple) * multiple))


def enable_wireless(serial: str = "", port: int = 5555) -> Dict[str, object]:
    """Switch a USB-connected phone to ADB over Wi-Fi so the cable can come out."""
    adb = adb_path()
    if not adb:
        return {"ok": False, "error": "adb was not found on this computer"}
    base = [adb] + (["-s", serial] if serial else [])

    address = ""
    code, out, _ = _run(base + ["shell", "ip", "route"])
    if code == 0:
        match = re.search(r"src (\d+\.\d+\.\d+\.\d+)", out)
        if match:
            address = match.group(1)
    if not address:
        code, out, _ = _run(base + ["shell", "ip", "-f", "inet", "addr", "show", "wlan0"])
        match = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", out or "")
        if match:
            address = match.group(1)
    if not address:
        return {"ok": False, "error": "the phone has no Wi-Fi address - connect it to the same network first"}

    code, out, err = _run(base + ["tcpip", str(port)], timeout=10)
    if code != 0:
        return {"ok": False, "error": err or out or "adb tcpip failed"}
    time.sleep(1.0)
    target = f"{address}:{port}"
    code, out, err = _run([adb, "connect", target], timeout=10)
    ok = code == 0 and "connected" in (out or "").lower()
    return {
        "ok": ok,
        "serial": target if ok else "",
        "message": out or err,
        "error": "" if ok else (out or err or "could not connect"),
    }


_fps_flags_cache: Dict[str, List[str]] = {}


def _frame_rate_flags(ffmpeg: str) -> List[str]:
    """Pass frames through as they arrive, without duplicating to hit a rate.

    ``-fps_mode`` replaced ``-vsync`` in ffmpeg 5.1; older builds do not know it
    and refuse to start, so the version decides which spelling to use.
    """
    if ffmpeg in _fps_flags_cache:
        return _fps_flags_cache[ffmpeg]
    flags = ["-fps_mode", "passthrough"]
    code, out, err = _run([ffmpeg, "-version"], timeout=5)
    match = re.search(r"version\s+n?(\d+)\.(\d+)", (out or err or ""))
    if match:
        major, minor = int(match.group(1)), int(match.group(2))
        if (major, minor) < (5, 1):
            flags = ["-vsync", "0"]
    _fps_flags_cache[ffmpeg] = flags
    return flags


class _StderrPump(threading.Thread):
    """Reads a child's stderr so it cannot fill its pipe, and remembers it."""

    def __init__(self, stream, tag: str, sink: Callable[[str, str], None]) -> None:
        super().__init__(name=f"skyguard-{tag}-stderr", daemon=True)
        self.stream = stream
        self.tag = tag
        self.sink = sink
        self.lines: List[str] = []

    def run(self) -> None:
        try:
            for raw in iter(self.stream.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                self.lines.append(line)
                del self.lines[:-20]
                self.sink(self.tag, line)
        except (ValueError, OSError):
            pass


@dataclass
class CaptureStats:
    frames: int = 0
    bytes_read: int = 0
    restarts: int = 0
    started_at: float = 0.0
    last_frame_at: float = 0.0
    short_reads: int = 0
    width: int = 0
    height: int = 0
    # rolling window, so the figure reflects now rather than the whole session
    _mark_at: float = 0.0
    _mark_frames: int = 0
    fps: float = 0.0

    def count(self, size: int) -> None:
        now = time.time()
        self.frames += 1
        self.bytes_read += size
        self.last_frame_at = now
        if not self._mark_at:
            self._mark_at, self._mark_frames = now, self.frames
        elif now - self._mark_at >= 1.0:
            self.fps = (self.frames - self._mark_frames) / (now - self._mark_at)
            self._mark_at, self._mark_frames = now, self.frames

    def as_dict(self) -> dict:
        stale = time.time() - self.last_frame_at if self.last_frame_at else 0.0
        return {
            "frames": self.frames,
            "restarts": self.restarts,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps if stale < 2.0 else 0.0, 1),
            "uptime": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "stale_ms": round(stale * 1000) if self.last_frame_at else 0,
            "megabytes": round(self.bytes_read / 1e6, 1),
        }


class PhoneCapture:
    """One adb|ffmpeg pair, restarted for as long as the stream is wanted."""

    #: screenrecord's own hard limit; we ask for it explicitly and restart
    SEGMENT_SECONDS = 175

    def __init__(self, on_event: Optional[Callable[[str, str, str, dict], None]] = None) -> None:
        self.stats = CaptureStats()
        self.on_event = on_event or (lambda level, kind, message, data: None)
        self.serial = ""
        self.width = 0
        self.height = 0
        self.bitrate = 6_000_000
        self.running = False
        self.error: str = ""

        self._frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._frame_id = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._procs: List[subprocess.Popen] = []
        self._new_frame = threading.Event()

    # -- lifecycle -------------------------------------------------------
    def start(self, *, serial: str, width: int, height: int, bitrate: int, auto_restart: bool = True) -> None:
        if self.running:
            return
        self.serial = serial
        self.width, self.height = width, height
        self.bitrate = bitrate
        self.auto_restart = auto_restart
        self.error = ""
        self.stats = CaptureStats(started_at=time.time(), width=width, height=height)
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._supervise, name="skyguard-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        self._stop.set()
        self._kill_children()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=3.0)
        self._thread = None

    # -- frames ----------------------------------------------------------
    def latest(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return self._frame

    def latest_with_id(self) -> Tuple[Optional[np.ndarray], int]:
        with self._frame_lock:
            return self._frame, self._frame_id

    def wait_for_frame(self, timeout: float = 1.0) -> bool:
        got = self._new_frame.wait(timeout)
        self._new_frame.clear()
        return got

    def crop(self, rect: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """A slice of the newest full-resolution frame, for the zoom pass."""
        frame = self.latest()
        if frame is None:
            return None
        height, width = frame.shape[:2]
        x1 = max(0, min(int(rect[0]), width - 2))
        y1 = max(0, min(int(rect[1]), height - 2))
        x2 = max(x1 + 1, min(int(rect[2]), width))
        y2 = max(y1 + 1, min(int(rect[3]), height))
        return frame[y1:y2, x1:x2].copy()

    # -- internals -------------------------------------------------------
    def _supervise(self) -> None:
        backoff = 0.4
        while not self._stop.is_set():
            segment_started = time.time()
            clean_exit = self._run_segment()
            if self._stop.is_set():
                break
            if not getattr(self, "auto_restart", True):
                break
            lived = time.time() - segment_started
            if clean_exit and lived > 20:
                # The expected three-minute cut-off: restart straight away.
                self.stats.restarts += 1
                self.on_event(
                    "info", "capture.restart",
                    f"Capture segment ended after {lived:.0f}s, reconnecting",
                    {"restarts": self.stats.restarts},
                )
                backoff = 0.4
                time.sleep(0.15)
                continue
            self.stats.restarts += 1
            self.on_event(
                "warning", "capture.retry",
                f"Capture stopped after {lived:.1f}s, retrying in {backoff:.1f}s"
                + (f" - {self.error}" if self.error else ""),
                {"restarts": self.stats.restarts, "error": self.error},
            )
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, 5.0)
        self.running = False

    def _run_segment(self) -> bool:
        adb, ffmpeg = adb_path(), ffmpeg_path()
        if not adb or not ffmpeg:
            self.error = "adb or ffmpeg is missing"
            self._stop.set()
            return False

        prefix = [adb] + (["-s", self.serial] if self.serial else [])
        adb_cmd = prefix + [
            "exec-out", "screenrecord",
            "--output-format=h264",
            "--size", f"{self.width}x{self.height}",
            "--bit-rate", str(self.bitrate),
            "--time-limit", str(self.SEGMENT_SECONDS),
            "-",
        ]
        # Scaling in ffmpeg guarantees the raw frame size no matter what
        # screenrecord decides to emit, which is what keeps the byte stream in
        # step with our reads.
        #
        # Deliberately *not* used here: `-fflags nobuffer -flags low_delay`.
        # They sound right for a live stream, but on ffmpeg 7 that combination
        # makes the decoder emit nothing at all from a piped h264 elementary
        # stream - no error, just an empty output.
        ffmpeg_cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "warning",
            "-f", "h264", "-i", "pipe:0",
            "-an", "-sn",
            "-vf", f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
                   f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2",
            "-f", "rawvideo", "-pix_fmt", "bgr24", *_frame_rate_flags(ffmpeg),
            "pipe:1",
        ]

        adb_proc = ffmpeg_proc = None
        try:
            adb_proc = subprocess.Popen(
                adb_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, **_NO_WINDOW
            )
            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd, stdin=adb_proc.stdout, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, **_NO_WINDOW
            )
            adb_proc.stdout.close()   # ffmpeg owns it now; we want EOF to travel
        except OSError as exc:
            self.error = f"could not start capture: {exc}"
            self.on_event("error", "capture.spawn", self.error, {})
            for proc in (adb_proc, ffmpeg_proc):
                if proc:
                    proc.kill()
            return False

        self._procs = [adb_proc, ffmpeg_proc]
        adb_err = _StderrPump(adb_proc.stderr, "adb", self._child_log)
        ff_err = _StderrPump(ffmpeg_proc.stderr, "ffmpeg", self._child_log)
        adb_err.start()
        ff_err.start()

        frame_bytes = self.width * self.height * 3
        buffer = bytearray(frame_bytes)
        view = memoryview(buffer)
        stdout = ffmpeg_proc.stdout
        clean = False
        try:
            while not self._stop.is_set():
                filled = 0
                while filled < frame_bytes:
                    chunk = stdout.readinto(view[filled:])
                    if not chunk:
                        clean = filled == 0     # EOF on a frame boundary
                        break
                    filled += chunk
                if filled < frame_bytes:
                    if filled:
                        self.stats.short_reads += 1
                    break
                frame = np.frombuffer(bytes(buffer), dtype=np.uint8).reshape(
                    (self.height, self.width, 3)
                )
                with self._frame_lock:
                    self._frame = frame
                    self._frame_id += 1
                self._new_frame.set()
                self.stats.count(frame_bytes)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        finally:
            self._kill_children()
            errors = [line for line in (adb_err.lines + ff_err.lines) if line]
            if errors and not clean:
                self.error = errors[-1]
        return clean

    def _child_log(self, tag: str, line: str) -> None:
        lowered = line.lower()
        if "error" in lowered or "failed" in lowered or "unauthorized" in lowered:
            self.on_event("error", f"capture.{tag}", f"{tag}: {line}", {})
        else:
            log.debug("%s: %s", tag, line)

    def _kill_children(self) -> None:
        for proc in self._procs:
            if proc and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            if proc:
                for pipe in (proc.stdout, proc.stderr, proc.stdin):
                    try:
                        if pipe:
                            pipe.close()
                    except OSError:
                        pass
        self._procs = []


def preflight(serial: str = "") -> Dict[str, object]:
    """Everything the UI needs to explain why phone mode will or will not work."""
    adb = adb_path()
    ffmpeg = ffmpeg_path()
    devices = list_devices() if adb else []
    chosen = None
    if serial:
        chosen = next((d for d in devices if d.serial == serial), None)
    if chosen is None:
        chosen = next((d for d in devices if d.usable), None)

    problems: List[str] = []
    if not adb:
        problems.append("ADB is not installed or not on PATH")
    if not ffmpeg:
        problems.append("FFmpeg is not installed or not on PATH")
    if adb and not devices:
        problems.append("No phone is connected - plug it in and allow USB debugging")
    elif chosen is not None and not chosen.usable:
        problems.append(f"Phone is {chosen.state}. {_STATE_HINTS.get(chosen.state, '')}".strip())

    return {
        "adb": adb or "",
        "ffmpeg": ffmpeg or "",
        "devices": [d.as_dict() for d in devices],
        "selected": chosen.serial if chosen else "",
        "display": chosen.display if chosen else "",
        "ready": not problems,
        "problems": problems,
    }
