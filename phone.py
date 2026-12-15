# phone.py
# Mirror an Android phone's screen over USB, using scrcpy's server.
#
# This replaced `adb exec-out screenrecord | ffmpeg`, which had problems no
# amount of tuning could fix:
#   - Android stops screenrecord after 3 minutes, so the stream simply died;
#   - inference ran inside the frame-reading loop, so while a frame was being
#     checked the pipe filled up and the delay grew the longer it ran;
#   - every frame was squeezed into 1280x720 whatever the phone's shape;
#   - "started" was reported after a fixed 0.6s, whether or not a phone was
#     even plugged in.
#
# scrcpy's server is a small Java program pushed to the phone and started with
# app_process. It streams the screen as H.264 over an adb tunnel, with no time
# limit, follows rotation, and frames every packet, so we know where each one
# starts and ends. One thread reads and decodes it here, keeping only the newest
# frame for detection; the encoded packets are also handed on untouched, so a
# browser can decode the video itself at full frame rate.

import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import av

BASE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = BASE_DIR / "tools"

# The server on the phone and the version we announce to it must match
# exactly, or it refuses to start. The launcher downloads this version.
SCRCPY_VERSION = "3.3.3"
DEVICE_SERVER_PATH = "/data/local/tmp/skyguard-scrcpy-server.jar"

MAX_SIZE = 1920              # longest side; the zoom pass crops from full resolution
BIT_RATE = 8_000_000         # plenty over USB, and keeps small drones sharp
I_FRAME_INTERVAL = 2         # seconds - how long a newly opened page waits for a picture

# packet header flags (scrcpy protocol)
_FLAG_CONFIG = 1 << 63
_FLAG_KEY = 1 << 62
_PTS_MASK = _FLAG_KEY - 1

_WINDOWS = sys.platform.startswith("win")
_NO_WINDOW = 0x08000000 if _WINDOWS else 0   # CREATE_NO_WINDOW: no console pop-ups


def _log(text: str) -> None:
    """Print without ever raising: a Windows console in a legacy code page
    cannot print every character, and the phone's own log can contain anything.
    An exception here would kill the thread that keeps the stream alive."""
    line = f"[phone] {text}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(enc, "replace").decode(enc, "replace"), flush=True)
    except Exception:
        pass


# ------------------------------------------------------------------ tools ----
def _exe(name: str) -> str:
    return name + ".exe" if _WINDOWS else name


def find_adb() -> Optional[str]:
    """adb to use. One adb throughout matters: two adb versions on one machine
    keep restarting each other's server, which drops the phone mid-stream."""
    env = os.environ.get("SKYGUARD_ADB")
    if env and Path(env).is_file():
        return env
    on_path = shutil.which("adb")
    if on_path:
        return on_path
    for candidate in (TOOLS_DIR / "platform-tools" / _exe("adb"),
                      TOOLS_DIR / "scrcpy" / _exe("adb")):
        if candidate.is_file():
            return str(candidate)
    return None


def _scrcpy_version(exe: str) -> Optional[str]:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             timeout=10, creationflags=_NO_WINDOW)
        first = (out.stdout or out.stderr).split()
        if len(first) >= 2 and first[0] == "scrcpy":
            return first[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def find_server() -> Optional[Tuple[str, str]]:
    """(path to scrcpy-server, its version), or None.

    Prefers the copy the launcher downloads into tools/, whose version we pin;
    otherwise uses an installed scrcpy and asks it for its version.
    """
    env = os.environ.get("SKYGUARD_SCRCPY_SERVER")
    if env and Path(env).is_file():
        return env, os.environ.get("SKYGUARD_SCRCPY_VERSION", SCRCPY_VERSION)
    pinned = TOOLS_DIR / f"scrcpy-server-v{SCRCPY_VERSION}"
    if pinned.is_file():
        return str(pinned), SCRCPY_VERSION
    exe = shutil.which("scrcpy")
    if exe:
        here = Path(exe).resolve().parent
        for candidate in (here / "scrcpy-server",
                          here.parent / "share" / "scrcpy" / "scrcpy-server",
                          Path("/usr/share/scrcpy/scrcpy-server"),
                          Path("/usr/local/share/scrcpy/scrcpy-server")):
            if candidate.is_file():
                version = _scrcpy_version(exe)
                if version:
                    return str(candidate), version
    return None


def _run(args: List[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                          creationflags=_NO_WINDOW)


def list_devices(adb: str) -> List[Tuple[str, str]]:
    """[(serial, state)] - state is 'device', 'unauthorized', 'offline', ..."""
    out = _run([adb, "devices"], timeout=10).stdout
    found = []
    for line in out.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) == 2 and parts[0].strip():
            found.append((parts[0].strip(), parts[1].strip()))
    return found


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("the phone stream closed")
        buf += chunk
    return bytes(buf)


class _StreamEnded(Exception):
    """The session ended in a way the user should hear about."""

    def __init__(self, state: str, message: str):
        super().__init__(message)
        self.state, self.message = state, message


# ------------------------------------------------------------------ stream ---
class PhoneStream:
    """Keeps a phone mirrored for as long as it is wanted.

    start() and stop() return at once; a supervisor thread does the work and
    reconnects by itself - unplug the phone and plug it back in, and the stream
    resumes. Everything the outside needs to know arrives through ``on_event``,
    called from that thread:

        on_event("status", {...})          state changes, for the page
        on_event("packet", (kind, pts, data))  each H.264 packet,
                                           kind = "config" | "key" | "delta"
    """

    def __init__(self, on_event: Callable[[str, object], None]):
        self._on_event = on_event
        self._lock = threading.Lock()
        self._want = False
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self._proc: Optional[subprocess.Popen] = None
        self._server_log: deque = deque(maxlen=12)

        self.max_fps = 30
        self.state = "idle"
        self.message = "Press Start to mirror your phone."
        self.device = ""
        self.width = 0
        self.height = 0
        # Every status change gets a number, so a page can tell a stale status
        # (say, the reply to its own Start click) from a newer one pushed to it.
        self._status_seq = 0

        self._frame = None          # newest decoded av.VideoFrame
        self._frame_seq = 0
        self._frame_lock = threading.Lock()
        self._gop: List[Tuple[str, int, bytes]] = []   # config + packets since the last key frame

    # -- public ---------------------------------------------------------------
    def start(self, max_fps: int = 30) -> None:
        with self._lock:
            self.max_fps = int(max_fps)
            self._want = True
            if self._thread and self._thread.is_alive():
                return
            self._set("starting", "Starting...")
            self._thread = threading.Thread(target=self._supervise, name="phone", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Blocking (up to a few seconds): call it off the event loop."""
        with self._lock:
            self._want = False
            thread = self._thread
            self._interrupt()
        if thread:
            thread.join(timeout=6)
        with self._lock:
            self._thread = None
            self._clear_video()
            self._set("idle", "Stopped. Press Start to mirror your phone.")

    @property
    def running(self) -> bool:
        return self._want

    def status(self) -> dict:
        return {"state": self.state, "message": self.message, "device": self.device,
                "width": self.width, "height": self.height, "running": self._want,
                "seq": self._status_seq}

    def latest_frame(self):
        """(av.VideoFrame or None, sequence number). Convert it off the loop."""
        with self._frame_lock:
            return self._frame, self._frame_seq

    def replay(self) -> List[Tuple[str, int, bytes]]:
        """What a newly connected viewer needs to start decoding immediately:
        the codec config and every packet since the last key frame."""
        with self._frame_lock:
            return list(self._gop)

    # -- internals ------------------------------------------------------------
    def _set(self, state: str, message: str) -> None:
        if state == self.state and message == self.message:
            return
        self.state, self.message = state, message
        self._status_seq += 1
        _log(f"{state}: {message}")
        self._emit("status", self.status())

    def _emit(self, kind: str, payload) -> None:
        try:
            self._on_event(kind, payload)
        except Exception as exc:          # a broken listener must not stop the stream
            _log(f"listener error: {exc}")

    def _interrupt(self) -> None:
        sock, proc = self._sock, self._proc
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _clear_video(self) -> None:
        with self._frame_lock:
            self._frame = None
            self._gop = []
        self.width = self.height = 0

    def _sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while self._want and time.time() < end:
            time.sleep(0.1)

    def _supervise(self) -> None:
        failures = 0
        while self._want:
            try:
                self._session()
                failures = 0
            except _StreamEnded as ended:
                if self._want:
                    self._set(ended.state, ended.message)
            except Exception as exc:
                failures += 1
                if self._want:
                    self._set("error", f"{exc}")
            finally:
                self._clear_video()
            # back off a little on repeated failures, but keep trying: the fix
            # is usually something the user does on the phone
            self._sleep(min(5.0, 1.0 + failures))

    def _session(self) -> None:
        tcp = os.environ.get("SKYGUARD_PHONE_TCP")   # testing without a phone
        if tcp:
            host, _, port = tcp.rpartition(":")
            self._set("starting", f"Connecting to {tcp}...")
            self._stream(self._connect(host or "127.0.0.1", int(port), deadline=5.0), tcp)
            return

        adb = find_adb()
        if not adb:
            raise _StreamEnded("error", "adb was not found. Run SkyGuard.bat (or SkyGuard.command) "
                                        "once and it will set the phone tools up.")
        server = find_server()
        if not server:
            raise _StreamEnded("error", "The scrcpy server was not found. Run SkyGuard.bat (or "
                                        "SkyGuard.command) once and it will download it.")
        server_path, version = server

        try:
            devices = list_devices(adb)
        except (OSError, subprocess.SubprocessError) as exc:
            raise _StreamEnded("error", f"adb did not respond ({exc}).")
        wanted = os.environ.get("SKYGUARD_PHONE_SERIAL")
        ready = [s for s, st in devices if st == "device" and (not wanted or s == wanted)]
        if not ready:
            states = {st for _, st in devices}
            if "unauthorized" in states:
                raise _StreamEnded("waiting", "Unlock your phone and tap Allow on the "
                                              "\"Allow USB debugging?\" prompt.")
            if "offline" in states:
                raise _StreamEnded("waiting", "The phone is offline. Unplug it and plug it back in.")
            if any("permission" in st for st in states):
                raise _StreamEnded("error", "No permission to use the phone over USB "
                                            "(on Linux, add a udev rule for it).")
            raise _StreamEnded("waiting", "Plug your phone in with a USB cable and turn on "
                                          "USB debugging (Settings > Developer options).")
        serial = ready[0]

        self._set("starting", "Starting mirroring on the phone...")
        pushed = _run([adb, "-s", serial, "push", server_path, DEVICE_SERVER_PATH], timeout=30)
        if pushed.returncode != 0:
            raise _StreamEnded("error", "Could not copy the scrcpy server to the phone: "
                                        + (pushed.stderr or pushed.stdout).strip())

        scid = random.randrange(1, 0x7FFFFFFF)
        forward = _run([adb, "-s", serial, "forward", "tcp:0", f"localabstract:scrcpy_{scid:08x}"])
        try:
            port = int(forward.stdout.strip())
        except ValueError:
            raise _StreamEnded("error", "adb could not open a tunnel to the phone: "
                                        + (forward.stderr or forward.stdout).strip())
        try:
            args = [
                adb, "-s", serial, "shell",
                f"CLASSPATH={DEVICE_SERVER_PATH}", "app_process", "/",
                "com.genymobile.scrcpy.Server", version,
                f"scid={scid:08x}", "log_level=info",
                "tunnel_forward=true", "audio=false", "control=false", "cleanup=true",
                "stay_awake=true",          # restored by the server when it exits
                "video_codec=h264", f"max_size={MAX_SIZE}", f"max_fps={self.max_fps}",
                f"video_bit_rate={BIT_RATE}",
                f"video_codec_options=i-frame-interval:int={I_FRAME_INTERVAL}",
            ]
            self._server_log.clear()
            self._proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
            threading.Thread(target=self._pump_server_log, args=(self._proc,),
                             name="phone-log", daemon=True).start()
            sock = self._connect("127.0.0.1", port, deadline=8.0)
            self._stream(sock, serial)
        finally:
            self._interrupt()
            self._proc = None
            _run([adb, "-s", serial, "forward", "--remove", f"tcp:{port}"], timeout=5)

    def _pump_server_log(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._server_log.append(line)
                _log(line)

    def _server_said(self) -> str:
        for line in reversed(self._server_log):
            if "ERROR" in line or "Exception" in line:
                return line.split("ERROR:", 1)[-1].strip()
        return ""

    def _connect(self, host: str, port: int, deadline: float) -> socket.socket:
        """Connect to the tunnel and wait for the server's first byte.

        adb accepts the connection before the phone side is listening, so an
        accepted socket proves nothing; the server's dummy byte does.
        """
        stop_at = time.time() + deadline
        while self._want and time.time() < stop_at:
            if self._proc is not None and self._proc.poll() is not None:
                break
            try:
                sock = socket.create_connection((host, port), timeout=2)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock = sock
                if sock.recv(1) == b"\x00":
                    sock.settimeout(None)     # a still screen sends nothing for a while
                    return sock
                sock.close()
            except OSError:
                pass
            time.sleep(0.15)
        said = self._server_said()
        if not self._want:
            raise _StreamEnded("idle", "Stopped.")
        raise _StreamEnded("error", "The phone did not start mirroring"
                                    + (f": {said}" if said else "."))

    def _stream(self, sock: socket.socket, label: str) -> None:
        name = _recv_exact(sock, 64).split(b"\x00", 1)[0].decode("utf-8", "replace") or label
        codec_id, width, height = struct.unpack(">III", _recv_exact(sock, 12))
        if codec_id != 0x68323634:          # "h264"
            raise _StreamEnded("error", "The phone could not start its video encoder"
                                        + (f": {self._server_said()}" if self._server_said() else "."))
        self.device = name
        self.width, self.height = width, height
        self._set("streaming", f"Mirroring {name}")

        decoder = av.CodecContext.create("h264", "r")
        decoder.thread_type = "SLICE"        # frame threading would add frames of delay
        decoder.options = {"flags": "low_delay"}
        config = b""
        try:
            while self._want:
                pts_flags, size = struct.unpack(">QI", _recv_exact(sock, 12))
                data = _recv_exact(sock, size)
                if pts_flags & _FLAG_CONFIG:
                    config = data
                    with self._frame_lock:
                        self._gop = [("config", 0, data)]
                    self._emit("packet", ("config", 0, data))
                    continue
                kind = "key" if pts_flags & _FLAG_KEY else "delta"
                pts = pts_flags & _PTS_MASK
                with self._frame_lock:
                    if kind == "key":
                        self._gop = [g for g in self._gop if g[0] == "config"]
                    self._gop.append((kind, pts, data))
                self._emit("packet", (kind, pts, data))

                # The decoder gets the config glued to the next frame, as
                # scrcpy's own client does - some decoders want it that way.
                packet = av.Packet(config + data if config else data)
                config = b""
                try:
                    frames = decoder.decode(packet)
                except av.error.InvalidDataError:
                    continue                  # one bad packet; the next key frame recovers
                for frame in frames:
                    with self._frame_lock:
                        self._frame = frame
                        self._frame_seq += 1
                    if (frame.width, frame.height) != (self.width, self.height):
                        self.width, self.height = frame.width, frame.height
                        self._status_seq += 1
                        self._emit("status", self.status())   # rotated
        except (ConnectionError, OSError):
            if self._want:
                raise _StreamEnded("waiting", "The phone disconnected. Plug it back in and "
                                              "the stream resumes by itself.")
