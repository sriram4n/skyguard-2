#!/usr/bin/env python3
"""
SkyGuard one-click launcher.

Sets up everything the project needs and starts the server:
  1. creates a private virtual environment (.venv)
  2. installs the Python dependencies into it
  3. downloads the YOLO model (best.pt) if it is missing
  4. starts the web server and opens the browser

Uses only the standard library so it can run on a bare Python install.

Usage:
    python launcher.py [--port N] [--host H] [--gpu] [--reinstall] [--no-browser]
"""

import argparse
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import venv
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
REQUIREMENTS = BASE_DIR / "requirements.txt"
MODEL_PATH = BASE_DIR / "best.pt"
STAMP = VENV_DIR / ".skyguard-deps"

# Model published with the project (see readme.md).
MODEL_DRIVE_ID = "1O_r1fPU53s1wvmW7EDEtE1hNk7rbmZjd"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"

MIN_PYTHON = (3, 9)
DEFAULT_PORT = 8000
PORT_SCAN_RANGE = 20

IS_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------
# console helpers
# --------------------------------------------------------------------------
def say(msg=""):
    print(msg, flush=True)


def step(msg):
    say(f"\n>> {msg}")


class SetupError(Exception):
    """A failure we can explain to the user in plain language."""


def banner():
    say("=" * 62)
    say("  SkyGuard  -  drone detection")
    say("=" * 62)


# --------------------------------------------------------------------------
# virtual environment
# --------------------------------------------------------------------------
def venv_python():
    if IS_WINDOWS:
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def running_inside_venv():
    try:
        return Path(sys.executable).resolve() == venv_python().resolve()
    except OSError:
        return False


def venv_is_usable():
    """A leftover .venv whose interpreter no longer runs is worse than none."""
    if not venv_python().exists():
        return False
    try:
        return subprocess.call(
            [str(venv_python()), "-c", "import sys"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) == 0
    except OSError:
        return False


def create_venv():
    if venv_is_usable():
        return

    if VENV_DIR.exists():
        say("The existing .venv is broken, rebuilding it.")
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    step("Creating virtual environment (.venv)")
    try:
        venv.EnvBuilder(with_pip=True, clear=False).create(VENV_DIR)
    except Exception as exc:
        raise SetupError(
            f"Could not create the virtual environment: {exc}\n"
            "On Debian/Ubuntu this usually means python3-venv is missing:\n"
            "    sudo apt install python3-venv"
        ) from exc

    if not venv_python().exists():
        raise SetupError(f"Virtual environment was created but {venv_python()} is missing.")


def reexec_in_venv(argv):
    """Re-run this launcher using the venv's interpreter."""
    step("Switching to the virtual environment")
    env = dict(os.environ, SKYGUARD_BOOTSTRAPPED="1")
    cmd = [str(venv_python()), str(Path(__file__).resolve()), *argv]
    return subprocess.call(cmd, cwd=str(BASE_DIR), env=env)


# --------------------------------------------------------------------------
# dependencies
# --------------------------------------------------------------------------
def pip(*args, why="", optional=False):
    """Run pip install. Returns True on success.

    With optional=True a failure is reported but not fatal, so an unreachable
    package index cannot block the whole setup.
    """
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args]
    result = subprocess.call(cmd, cwd=str(BASE_DIR))
    if result == 0:
        return True
    if optional:
        return False
    raise SetupError(
        f"Installing {why or 'dependencies'} failed (pip exited with {result}).\n"
        "Check that you are online, then run this launcher again."
    )


def requirements_fingerprint(gpu):
    data = REQUIREMENTS.read_bytes() if REQUIREMENTS.exists() else b""
    tag = f"{sys.version_info[:2]}|gpu={gpu}|".encode()
    return hashlib.sha256(tag + data).hexdigest()


def deps_are_current(gpu):
    if not STAMP.exists():
        return False
    return STAMP.read_text(encoding="utf-8").strip() == requirements_fingerprint(gpu)


def install_torch(gpu):
    """Install the preferred PyTorch build before the rest of the requirements.

    On Linux the default PyPI wheels drag in several GB of CUDA libraries, so
    pull CPU builds from PyTorch's own index unless a GPU build was asked for.
    Windows and macOS PyPI wheels are already CPU-only.

    This step is best effort. If PyTorch's index is unreachable (offline, or a
    firewall/proxy blocking it) we fall through and let requirements.txt install
    torch from regular PyPI, which works everywhere - just with a bigger
    download on Linux.
    """
    if gpu:
        step("Installing PyTorch (CUDA 12.1 build)")
        index = TORCH_CUDA_INDEX
    elif platform.system() == "Linux":
        step("Installing PyTorch (CPU build)")
        index = TORCH_CPU_INDEX
    else:
        return  # PyPI wheels are already the right build here

    if not pip("torch", "torchvision", "--index-url", index, optional=True):
        say()
        say(f"Could not reach {index} - falling back to the standard PyPI build.")
        if gpu:
            say("The GPU build was not installed; SkyGuard will run on CPU.")


def install_deps(gpu, force=False):
    if deps_are_current(gpu) and not force:
        say("Dependencies already installed.")
        return

    if not REQUIREMENTS.exists():
        raise SetupError(f"{REQUIREMENTS.name} is missing from {BASE_DIR}.")

    step("Installing dependencies (first run takes a few minutes)")
    pip("--upgrade", "pip", "wheel", "setuptools", why="packaging tools")
    install_torch(gpu)
    pip("-r", str(REQUIREMENTS), why="project requirements")

    STAMP.write_text(requirements_fingerprint(gpu), encoding="utf-8")
    say("Dependencies installed.")


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def looks_like_a_model(path):
    """Guard against saving an HTML error page as best.pt."""
    try:
        if path.stat().st_size < 100_000:
            return False
        with open(path, "rb") as fh:
            head = fh.read(512).lstrip().lower()
    except OSError:
        return False
    return not head.startswith((b"<!doctype", b"<html"))


def download_from_url(url, dest):
    say(f"Downloading model from {url}")
    with urllib.request.urlopen(url) as response, open(dest, "wb") as fh:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)


def download_from_drive(dest):
    say("Downloading model from Google Drive (about 20 MB)")
    try:
        import gdown
    except ImportError as exc:
        raise SetupError(
            "gdown is not installed, so the model cannot be downloaded automatically."
        ) from exc
    gdown.download(id=MODEL_DRIVE_ID, output=str(dest), quiet=False)


def ensure_model():
    if MODEL_PATH.exists() and looks_like_a_model(MODEL_PATH):
        return

    if MODEL_PATH.exists():
        say("Existing best.pt looks corrupted, downloading it again.")
        MODEL_PATH.unlink()

    step("Fetching the detection model (best.pt)")
    partial = MODEL_PATH.with_suffix(".pt.part")
    override = os.environ.get("SKYGUARD_MODEL_URL")
    try:
        if override:
            download_from_url(override, partial)
        else:
            download_from_drive(partial)
    except SetupError:
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise SetupError(
            f"Could not download the model: {exc}\n\n"
            "Download it by hand instead:\n"
            f"    https://drive.google.com/file/d/{MODEL_DRIVE_ID}/view\n"
            f"and save it as:\n    {MODEL_PATH}"
        ) from exc

    if not partial.exists() or not looks_like_a_model(partial):
        partial.unlink(missing_ok=True)
        raise SetupError(
            "The downloaded model file is not valid - Google Drive probably "
            "returned a quota page instead of the file.\n\n"
            "Download it by hand instead:\n"
            f"    https://drive.google.com/file/d/{MODEL_DRIVE_ID}/view\n"
            f"and save it as:\n    {MODEL_PATH}"
        )

    partial.replace(MODEL_PATH)
    say(f"Model saved to {MODEL_PATH}")


# --------------------------------------------------------------------------
# phone tools (optional: only the phone stream needs them)
# --------------------------------------------------------------------------
TOOLS_DIR = BASE_DIR / "tools"
SCRCPY_SERVER_URL = ("https://github.com/Genymobile/scrcpy/releases/download/"
                     "v{v}/scrcpy-server-v{v}")
# SHA-256 of scrcpy-server v3.3.3. phone.SCRCPY_VERSION pins the version; if
# that is ever bumped, this has to change with it.
SCRCPY_SERVER_SHA256 = {
    "3.3.3": "7e70323ba7f259649dd4acce97ac4fefbae8102b2c6d91e2e7be613fd5354be0",
}
PLATFORM_TOOLS_URL = "https://dl.google.com/android/repository/platform-tools-latest-{os}.zip"


def fetch(url, dest, sha256=None, magic=None):
    """Download to dest via a .part file, checking it before it is kept."""
    partial = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as fh:
            shutil.copyfileobj(response, fh, 1 << 20)
        data_ok = True
        if magic is not None:
            with open(partial, "rb") as fh:
                data_ok = fh.read(len(magic)) == magic
        if data_ok and sha256:
            digest = hashlib.sha256(partial.read_bytes()).hexdigest()
            data_ok = digest == sha256
        if not data_ok:
            raise ValueError("the downloaded file did not check out")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)


def ensure_phone_tools():
    """Get what the phone stream needs: scrcpy's server and adb.

    Best effort - a failure here only disables the phone stream, never the
    webcam, so it is reported and skipped rather than stopping the launcher.
    An installed scrcpy or adb is used as-is.
    """
    try:
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        import phone
    except Exception as exc:
        say(f"Phone stream unavailable: {exc}")
        return
    if phone.find_server() and phone.find_adb():
        return

    step("Setting up the phone stream tools")
    TOOLS_DIR.mkdir(exist_ok=True)
    version = phone.SCRCPY_VERSION

    if not phone.find_server():
        dest = TOOLS_DIR / f"scrcpy-server-v{version}"
        say(f"Downloading the scrcpy {version} server (about 90 KB)")
        try:
            # it is a jar, so a zip: "PK"
            fetch(SCRCPY_SERVER_URL.format(v=version), dest,
                  sha256=SCRCPY_SERVER_SHA256.get(version), magic=b"PK")
        except Exception as exc:
            say(f"Could not download it ({exc}).")
            say("The phone stream will not work until it is downloaded from")
            say(f"    {SCRCPY_SERVER_URL.format(v=version)}")
            say(f"and saved as {dest}")

    if not phone.find_adb():
        system = {"Windows": "windows", "Darwin": "darwin"}.get(platform.system(), "linux")
        archive = TOOLS_DIR / "platform-tools.zip"
        say("Downloading Android platform-tools (adb, about 10 MB)")
        try:
            fetch(PLATFORM_TOOLS_URL.format(os=system), archive, magic=b"PK")
            import zipfile
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(TOOLS_DIR)
            if not IS_WINDOWS:
                adb = TOOLS_DIR / "platform-tools" / "adb"
                adb.chmod(adb.stat().st_mode | 0o111)   # zip does not keep the exec bit
        except Exception as exc:
            say(f"Could not set up adb ({exc}). Install Android platform-tools")
            say("(https://developer.android.com/tools/releases/platform-tools)")
            say("to use the phone stream.")
        finally:
            archive.unlink(missing_ok=True)

    if phone.find_server() and phone.find_adb():
        say("Phone stream tools ready.")


# --------------------------------------------------------------------------
# server
# --------------------------------------------------------------------------
def port_is_free(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if not IS_WINDOWS:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(preferred):
    for port in range(preferred, preferred + PORT_SCAN_RANGE):
        if port_is_free(port):
            if port != preferred:
                say(f"Port {preferred} is busy, using {port} instead.")
            return port
    raise SetupError(
        f"No free port between {preferred} and {preferred + PORT_SCAN_RANGE - 1}. "
        "Close whatever is using them, or pass --port."
    )


def open_browser_when_ready(url, timeout=180.0):
    """Wait for the server to answer, then open the browser."""
    def wait():
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=2):
                    break
            except Exception:
                time.sleep(0.5)
        else:
            return
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=wait, daemon=True).start()


def run_server(host, port, open_browser):
    try:
        import uvicorn
    except ImportError as exc:
        raise SetupError(
            "uvicorn is not installed. Delete the .venv folder and run the launcher again."
        ) from exc

    url = f"http://localhost:{port}"
    say()
    say("=" * 62)
    say(f"  SkyGuard is starting at  {url}")
    say("  Loading the model takes a few seconds on first start.")
    say("  Press Ctrl+C in this window to stop.")
    say("=" * 62)
    say()

    if open_browser:
        open_browser_when_ready(f"http://127.0.0.1:{port}/")

    os.chdir(BASE_DIR)
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    uvicorn.run("server:app", host=host, port=port, workers=1, log_level="info")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="launcher.py", description="Set up and start SkyGuard."
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port to serve on (default {DEFAULT_PORT})")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to bind (default 0.0.0.0, so phones on the same wifi can reach it)")
    parser.add_argument("--gpu", action="store_true",
                        help="install the CUDA build of PyTorch (NVIDIA GPUs)")
    parser.add_argument("--reinstall", action="store_true",
                        help="reinstall the dependencies even if they look fine")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser window")
    return parser.parse_args(argv)


def check_python_version():
    if sys.version_info < MIN_PYTHON:
        raise SetupError(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is required, "
            f"but this is Python {platform.python_version()}.\n"
            "Install a newer Python from https://www.python.org/downloads/"
        )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)

    banner()
    check_python_version()

    # Phase 1: bootstrap with whatever Python started us, then hand off to the venv.
    if not running_inside_venv():
        if os.environ.get("SKYGUARD_BOOTSTRAPPED") == "1":
            raise SetupError(
                "The virtual environment did not take over as expected.\n"
                f"Delete {VENV_DIR} and try again."
            )
        create_venv()
        return reexec_in_venv(argv)

    # Phase 2: running inside the venv - install, fetch, serve.
    install_deps(gpu=args.gpu, force=args.reinstall)
    ensure_model()
    ensure_phone_tools()
    port = pick_port(args.port)
    run_server(args.host, port, open_browser=not args.no_browser)
    return 0


def pause_if_needed():
    """Keep the console open when the launcher was started by double-click."""
    if os.environ.get("SKYGUARD_NO_PAUSE") == "1":
        return
    if not sys.stdin or not sys.stdin.isatty():
        return
    try:
        input("\nPress Enter to close this window...")
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nSkyGuard stopped.")
        sys.exit(0)
    except SetupError as err:
        say("\n" + "!" * 62)
        say("SkyGuard could not start:\n")
        say(str(err))
        say("!" * 62)
        pause_if_needed()
        sys.exit(1)
    except Exception as err:  # pragma: no cover - last-resort safety net
        say("\n" + "!" * 62)
        say(f"Unexpected error: {type(err).__name__}: {err}")
        say("!" * 62)
        import traceback
        traceback.print_exc()
        pause_if_needed()
        sys.exit(1)
