# evidence.py
# Save an annotated still whenever an alert fires, and hand them back out at /logs.
#
# alerts.db tells you a target was seen; this makes that claim checkable - every
# alert gets a JPEG with the boxes burned in, filed under logs/<date>/, and a
# page that lists them newest first.

import time
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

MAX_SNAPSHOTS = 500      # oldest files are pruned once this many exist
_COLOUR = (40, 220, 90)  # BGR, matches the boxes drawn elsewhere in this project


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
        _prune()
        return f"{day}/{name}"
    except Exception:
        return None


def _prune(limit: int = MAX_SNAPSHOTS) -> None:
    """Keep disk use bounded - delete the oldest files once there are too many."""
    files = sorted(LOGS_DIR.glob("*/*.jpg"), key=lambda p: p.stat().st_mtime)
    for stale in files[:-limit] if len(files) > limit else []:
        stale.unlink(missing_ok=True)
    for day_dir in LOGS_DIR.glob("*"):
        if day_dir.is_dir() and not any(day_dir.iterdir()):
            day_dir.rmdir()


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
