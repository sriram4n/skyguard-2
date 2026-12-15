# evidence.py
# Save an annotated still whenever an alert fires, and hand them back out at /logs.
#
# alerts.db tells you a target was seen; this makes that claim checkable - every
# alert gets a JPEG with the boxes burned in, filed under logs/<date>/, and a
# page that lists them newest first.

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

_COLOUR = (40, 220, 90)  # BGR, matches the boxes drawn elsewhere in this project

# --- storage limit -----------------------------------------------------------
# Captures are capped by disk space, not count: a 1080p capture runs 30-460 KB,
# and with a drone in view an alert can fire every few seconds, so a count says
# little about how much disk is used. Past the limit the oldest are deleted.
STORAGE_PATH = BASE_DIR / "storage.json"     # the chosen limit (git-ignored)
LIMIT_CHOICES_MB = [50, 100, 250, 500, 1000, 2000]
DEFAULT_LIMIT_MB = 250
MAX_FILES = 20000        # a ceiling on the folder itself; the size limit binds long before
_lock = threading.Lock()  # alerts from the phone and a webcam can prune at once


def limit_mb() -> int:
    try:
        value = int(json.loads(STORAGE_PATH.read_text(encoding="utf-8")).get("max_mb"))
        if value in LIMIT_CHOICES_MB:
            return value
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return DEFAULT_LIMIT_MB


def set_limit_mb(value: int) -> List[str]:
    """Store a new limit and enforce it at once. Returns what was deleted."""
    if value not in LIMIT_CHOICES_MB:
        raise ValueError(f"choose one of {LIMIT_CHOICES_MB} MB")
    STORAGE_PATH.write_text(json.dumps({"max_mb": value}), encoding="utf-8")
    return prune()


def _captures() -> List[os.DirEntry]:
    """Every saved capture, oldest first."""
    found = []
    for day in os.scandir(LOGS_DIR):
        if day.is_dir():
            found.extend(f for f in os.scandir(day.path)
                         if f.is_file() and f.name.endswith(".jpg"))
    found.sort(key=lambda f: f.stat().st_mtime)
    return found


def usage() -> Dict:
    files = _captures()
    oldest = files[0].stat().st_mtime if files else None
    return {"files": len(files), "bytes": sum(f.stat().st_size for f in files),
            "max_mb": limit_mb(), "choices_mb": LIMIT_CHOICES_MB,
            "oldest": time.strftime("%Y-%m-%d %H:%M", time.localtime(oldest)) if oldest else None}


def prune() -> List[str]:
    """Delete the oldest captures until the folder is within the limit.

    Returns the deleted paths, relative to logs/ the way alerts.db stores them,
    so the caller can drop their log entries too - otherwise the logs page
    would show broken images for them.
    """
    with _lock:
        files = _captures()
        budget = limit_mb() * 1024 * 1024
        total = sum(f.stat().st_size for f in files)
        removed = []
        for f in files:
            if total <= budget and len(files) - len(removed) <= MAX_FILES:
                break
            size = f.stat().st_size
            try:
                os.remove(f.path)
            except OSError:
                continue
            total -= size
            removed.append(Path(f.path).relative_to(LOGS_DIR).as_posix())
        for day in os.scandir(LOGS_DIR):
            if day.is_dir() and not any(os.scandir(day.path)):
                try:
                    os.rmdir(day.path)
                except OSError:
                    pass
    if removed:
        print(f"[logs] storage limit {limit_mb()} MB: deleted the {len(removed)} oldest "
              f"capture(s)", flush=True)
    return removed


def _annotate(frame: np.ndarray, boxes: Sequence, source: str, max_conf: float) -> np.ndarray:
    img = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        conf = float(box[5]) if len(box) > 5 else 0.0
        cv2.rectangle(img, (x1, y1), (x2, y2), _COLOUR, 2)
        label = f"drone {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), _COLOUR, -1)
        cv2.putText(img, label, (x1 + 3, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (10, 10, 10), 1, cv2.LINE_AA)

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    tag = f"{source.upper()}  {stamp}  max {max_conf:.0%}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    h = img.shape[0]
    cv2.rectangle(img, (0, h - th - 12), (tw + 14, h), (0, 0, 0), -1)
    cv2.putText(img, tag, (7, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save_snapshot(frame: Optional[np.ndarray], boxes: Sequence, source: str,
                   max_conf: float) -> Optional[str]:
    """Write an annotated JPEG for one alert.

    Runs synchronously (encode + one small file write) - callers on the async
    path should wrap it in asyncio.to_thread, same as the other blocking image
    work in this project. Returns a path relative to logs/, e.g.
    "2026-08-22/webcam-143007-512.jpg", or None if there was nothing to save.
    Does not enforce the storage limit: call prune() afterwards, and drop the
    log entries of whatever it deletes.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        annotated = _annotate(frame, boxes, source, max_conf)
        day = time.strftime("%Y-%m-%d")
        folder = LOGS_DIR / day
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{source}-{time.strftime('%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        (folder / name).write_bytes(buf.tobytes())
        return f"{day}/{name}"
    except Exception:
        return None


def resolve(relative: str) -> Optional[Path]:
    """Turn a stored 'YYYY-MM-DD/name.jpg' back into a real path.

    Refuses to resolve outside logs/, so a crafted path in the URL cannot read
    arbitrary files off disk.
    """
    try:
        candidate = (LOGS_DIR / relative).resolve()
        candidate.relative_to(LOGS_DIR.resolve())
    except (ValueError, OSError):
        return None
    return candidate if candidate.is_file() else None
