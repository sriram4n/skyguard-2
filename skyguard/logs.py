"""Logging setup.

Three sinks, each with a different job:

  console          short, colourised, meant to be watched while flying
  logs/skyguard.log  rotating plain text, the thing you paste into a bug report
  logs/events.jsonl  one JSON object per event, for later analysis

The noisy third parties (ultralytics printing a line per prediction, uvicorn
logging every MJPEG chunk request) are quietened here rather than at every
call site.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Any, Dict

RESET = "\033[0m"
LEVEL_COLOURS = {
    "DEBUG": "\033[38;5;245m",
    "INFO": "\033[38;5;39m",
    "WARNING": "\033[38;5;214m",
    "ERROR": "\033[38;5;203m",
    "CRITICAL": "\033[48;5;203;38;5;231m",
}
LEVEL_SHORT = {"DEBUG": "dbg", "INFO": "log", "WARNING": "wrn", "ERROR": "err", "CRITICAL": "!!!"}

_configured = False


def _supports_colour() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not sys.stdout.isatty():
        return False
    if os.name == "nt":
        # Windows 10+ terminals understand ANSI once the console mode is set;
        # colorama (pulled in by ultralytics) usually did that for us already.
        return os.environ.get("WT_SESSION") or os.environ.get("TERM") or "colorama" in sys.modules
    return True


class ConsoleFormatter(logging.Formatter):
    """``12:04:31 log  phone   stream started at 1280x720``"""

    def __init__(self, colour: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        name = record.name.replace("skyguard.", "")
        short = LEVEL_SHORT.get(record.levelname, record.levelname[:3].lower())
        stamp = self.formatTime(record, self.datefmt)
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        line = f"{stamp} {short:<4}{name:<9} {message}"
        if self.colour:
            colour = LEVEL_COLOURS.get(record.levelname, "")
            line = f"\033[38;5;240m{stamp}{RESET} {colour}{short:<4}{RESET}\033[38;5;245m{name:<9}{RESET} {message}"
        return line


class JsonlWriter:
    """Append-only structured event file with a size cap."""

    def __init__(self, path: Path, max_bytes: int = 8 << 20) -> None:
        self.path = path
        self.max_bytes = max_bytes

    def write(self, record: Dict[str, Any]) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                self.path.replace(self.path.with_suffix(".jsonl.1"))
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
        except OSError:
            pass


class _AccessNoise(logging.Filter):
    """Drop uvicorn access lines for endpoints that fire constantly."""

    QUIET = ("/phone_preview", "/api/phone/preview", "/api/stats", "/static/", "/favicon")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        return not any(part in message for part in self.QUIET)


def setup(log_dir: Path, level: str = "INFO") -> JsonlWriter:
    """Configure logging once and return the structured-event writer."""
    global _configured
    log_dir.mkdir(parents=True, exist_ok=True)
    jsonl = JsonlWriter(log_dir / "events.jsonl")
    if _configured:
        set_level(level)
        return jsonl

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(ConsoleFormatter(bool(_supports_colour())))
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(console)

    try:
        rotating = logging.handlers.RotatingFileHandler(
            log_dir / "skyguard.log", maxBytes=4 << 20, backupCount=3, encoding="utf-8"
        )
        rotating.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)-22s %(message)s")
        )
        rotating.setLevel(logging.DEBUG)
        root.addHandler(rotating)
    except OSError:
        pass

    # Third-party noise.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").addFilter(_AccessNoise())
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    os.environ.setdefault("YOLO_VERBOSE", "false")

    _configured = True
    return jsonl


def set_level(level: str) -> None:
    """Change the console verbosity; the log file always keeps everything."""
    wanted = getattr(logging, str(level).upper(), logging.INFO)
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            handler.setLevel(wanted)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"skyguard.{name}" if not name.startswith("skyguard") else name)


def tail(path: Path, lines: int = 200) -> str:
    """Last N lines of a log file, for the diagnostics panel."""
    if not path.exists():
        return ""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            block = 8192
            data = b""
            while size > 0 and data.count(b"\n") <= lines:
                step = min(block, size)
                size -= step
                fh.seek(size)
                data = fh.read(step) + data
        return b"\n".join(data.splitlines()[-lines:]).decode("utf-8", "replace")
    except OSError:
        return ""
