"""Settings for SkyGuard.

Three layers, in increasing priority:

  1. the defaults below
  2. ``settings.json`` next to the project (written when the UI changes something)
  3. ``SKYGUARD_*`` environment variables

Everything the operator can sensibly change while the system is running lives in
:class:`RuntimeSettings`, which the UI edits through ``/api/config``. Anything
that is only read at startup (model path, paths, ports) stays in :class:`Paths`
or is passed on the command line.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
SETTINGS_FILE = BASE_DIR / "settings.json"

# Input sizes the detector is allowed to use. YOLO wants multiples of 32; the
# ladder is coarse on purpose so the adaptive controller does not oscillate.
SIZE_LADDER = (160, 192, 224, 256, 320, 384, 448, 512, 576, 640)


def _env(name: str) -> Optional[str]:
    value = os.environ.get(f"SKYGUARD_{name.upper()}")
    return value.strip() if value and value.strip() else None


def _coerce(value: Any, template: Any) -> Any:
    """Convert a JSON/env value to the type of the default it replaces."""
    if isinstance(template, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(template, int):
        return int(round(float(value)))
    if isinstance(template, float):
        return float(value)
    if isinstance(template, str):
        return str(value)
    return value


@dataclass
class Paths:
    base: Path = BASE_DIR
    static: Path = BASE_DIR / "static"
    model: Path = BASE_DIR / "best.pt"
    db: Path = BASE_DIR / "alerts.db"
    logs: Path = BASE_DIR / "logs"
    snapshots: Path = BASE_DIR / "logs" / "snapshots"

    def ensure(self) -> None:
        self.logs.mkdir(parents=True, exist_ok=True)
        self.snapshots.mkdir(parents=True, exist_ok=True)


@dataclass
class RuntimeSettings:
    """Live-tunable knobs. Every field must be a bool/int/float/str."""

    # --- detector -----------------------------------------------------------
    conf: float = 0.30                  # keep boxes at or above this
    iou: float = 0.50                   # NMS threshold
    max_det: int = 20
    imgsz: int = 256                    # current/base input size
    imgsz_min: int = 160
    imgsz_max: int = 448
    adaptive_imgsz: bool = True         # shrink/grow imgsz to hit the budget
    target_infer_fps: float = 5.0       # the latency budget the sizer aims for

    # --- foveated second look ----------------------------------------------
    zoom_enabled: bool = True
    zoom_imgsz: int = 320               # input size used for a zoomed crop
    zoom_max_passes: int = 1            # zoom inferences per detection cycle
    zoom_conf_low: float = 0.15         # look again at boxes above this...
    zoom_conf_high: float = 0.80        # ...and below this
    zoom_pad: float = 1.8               # crop this many times the box size
    zoom_min_crop: int = 128            # never crop smaller than this (px)
    zoom_max_upscale: float = 1.6       # blowing a crop up past this adds no detail
    sweep_enabled: bool = True          # patrol the frame when nothing is seen
    sweep_grid: int = 3                 # an NxN grid: square grids give tiles
    sweep_overlap: float = 0.18         # with the frame's own aspect ratio

    # --- tracking -----------------------------------------------------------
    track_iou: float = 0.25             # match threshold between frames
    track_max_misses: int = 8           # drop a target after this many misses
    track_min_hits: int = 2             # confirm a target after this many hits
    track_smoothing: float = 0.55       # 0 = jump to new box, 1 = never move

    # --- alerts -------------------------------------------------------------
    alert_conf: float = 0.60
    alert_min_hits: int = 2
    alert_cooldown: float = 8.0         # seconds between alerts for one target
    alert_snapshots: bool = True

    # --- preview ------------------------------------------------------------
    preview_width: int = 960
    preview_quality: int = 62
    preview_max_fps: float = 12.0

    # --- phone capture ------------------------------------------------------
    phone_width: int = 1280
    phone_height: int = 720
    phone_bitrate: int = 6_000_000
    phone_serial: str = ""              # "" = whichever device is attached
    phone_auto_restart: bool = True     # screenrecord dies after ~3 minutes

    # --- housekeeping -------------------------------------------------------
    log_level: str = "INFO"
    retention_days: int = 0             # 0 keeps history forever

    def clamped(self) -> "RuntimeSettings":
        """Return a copy with every value forced into a sane range."""
        c = replace(self)
        c.conf = min(max(c.conf, 0.01), 0.95)
        c.iou = min(max(c.iou, 0.1), 0.95)
        c.max_det = min(max(c.max_det, 1), 300)
        c.imgsz_min = _snap_size(c.imgsz_min)
        c.imgsz_max = _snap_size(max(c.imgsz_max, c.imgsz_min))
        c.imgsz = min(max(_snap_size(c.imgsz), c.imgsz_min), c.imgsz_max)
        c.target_infer_fps = min(max(c.target_infer_fps, 0.5), 30.0)

        c.zoom_imgsz = _snap_size(c.zoom_imgsz)
        c.zoom_max_passes = min(max(c.zoom_max_passes, 0), 4)
        c.zoom_conf_low = min(max(c.zoom_conf_low, 0.01), 0.95)
        c.zoom_conf_high = min(max(c.zoom_conf_high, c.zoom_conf_low + 0.01), 0.99)
        c.zoom_pad = min(max(c.zoom_pad, 1.05), 6.0)
        c.zoom_min_crop = min(max(c.zoom_min_crop, 32), 1024)
        c.zoom_max_upscale = min(max(c.zoom_max_upscale, 1.0), 4.0)
        c.sweep_grid = min(max(c.sweep_grid, 1), 5)
        c.sweep_overlap = min(max(c.sweep_overlap, 0.0), 0.5)

        c.track_iou = min(max(c.track_iou, 0.05), 0.9)
        c.track_max_misses = min(max(c.track_max_misses, 1), 120)
        c.track_min_hits = min(max(c.track_min_hits, 1), 30)
        c.track_smoothing = min(max(c.track_smoothing, 0.0), 0.95)

        c.alert_conf = min(max(c.alert_conf, 0.05), 0.99)
        c.alert_min_hits = min(max(c.alert_min_hits, 1), 30)
        c.alert_cooldown = min(max(c.alert_cooldown, 0.0), 600.0)

        c.preview_width = min(max(_even(c.preview_width), 320), 1920)
        c.preview_quality = min(max(c.preview_quality, 20), 95)
        c.preview_max_fps = min(max(c.preview_max_fps, 1.0), 30.0)

        c.phone_width = min(max(_even(c.phone_width), 320), 3840)
        c.phone_height = min(max(_even(c.phone_height), 240), 2160)
        c.phone_bitrate = min(max(c.phone_bitrate, 500_000), 40_000_000)

        c.log_level = c.log_level.upper() if c.log_level.upper() in _LEVELS else "INFO"
        c.retention_days = min(max(c.retention_days, 0), 3650)
        return c


_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}


def _even(value: int) -> int:
    value = int(value)
    return value - (value % 2)


def _snap_size(value: float) -> int:
    """Snap an input size onto the nearest rung of the ladder."""
    return min(SIZE_LADDER, key=lambda s: abs(s - float(value)))


class Config:
    """Thread-safe holder for the runtime settings.

    Readers take a snapshot (``config.current``) which is an immutable-by-
    convention dataclass, so a settings change mid-frame can never produce a
    half-updated pipeline.
    """

    def __init__(self, paths: Optional[Paths] = None) -> None:
        self.paths = paths or Paths()
        self._lock = threading.Lock()
        self._settings = self._load()
        self._listeners: list = []

    # -- loading ---------------------------------------------------------
    def _load(self) -> RuntimeSettings:
        settings = RuntimeSettings()
        stored: Dict[str, Any] = {}
        if SETTINGS_FILE.exists():
            try:
                stored = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = {}
        known = {f.name: getattr(settings, f.name) for f in fields(settings)}
        for key, default in known.items():
            if key in stored:
                try:
                    setattr(settings, key, _coerce(stored[key], default))
                except (TypeError, ValueError):
                    pass
            env_value = _env(key)
            if env_value is not None:
                try:
                    setattr(settings, key, _coerce(env_value, default))
                except (TypeError, ValueError):
                    pass
        return settings.clamped()

    # -- access ----------------------------------------------------------
    @property
    def current(self) -> RuntimeSettings:
        with self._lock:
            return self._settings

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self.current)

    def update(self, changes: Dict[str, Any], *, persist: bool = True) -> Dict[str, Any]:
        """Apply a partial update. Returns the fields that actually changed."""
        applied: Dict[str, Any] = {}
        with self._lock:
            candidate = replace(self._settings)
            for key, value in changes.items():
                if not hasattr(candidate, key):
                    continue
                try:
                    setattr(candidate, key, _coerce(value, getattr(RuntimeSettings(), key)))
                except (TypeError, ValueError):
                    continue
            candidate = candidate.clamped()
            for f in fields(candidate):
                new = getattr(candidate, f.name)
                if new != getattr(self._settings, f.name):
                    applied[f.name] = new
            self._settings = candidate
            snapshot = asdict(candidate)
        if applied and persist:
            self._persist(snapshot)
        for listener in list(self._listeners):
            try:
                listener(applied)
            except Exception:  # a bad listener must not break settings
                pass
        return applied

    def note_imgsz(self, imgsz: int) -> None:
        """The adaptive sizer reporting where it settled (not persisted)."""
        with self._lock:
            if self._settings.imgsz != imgsz:
                self._settings = replace(self._settings, imgsz=imgsz)

    def on_change(self, listener) -> None:
        self._listeners.append(listener)

    def _persist(self, snapshot: Dict[str, Any]) -> None:
        tmp = SETTINGS_FILE.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(SETTINGS_FILE)
        except OSError:
            pass


# Field metadata for the settings UI: label, group, min, max, step.
# Anything not listed here is still editable through the API, just not shown.
SETTINGS_UI: Dict[str, Dict[str, Any]] = {
    "conf": dict(group="Detector", label="Detection threshold", min=0.05, max=0.9, step=0.01),
    "target_infer_fps": dict(group="Detector", label="Target detections/sec", min=1, max=15, step=0.5),
    "adaptive_imgsz": dict(group="Detector", label="Adaptive input size"),
    "imgsz": dict(group="Detector", label="Input size", min=160, max=640, step=32,
                  hint="Used directly when adaptive sizing is off"),
    "imgsz_max": dict(group="Detector", label="Max input size", min=192, max=640, step=32,
                      hint="Also limited by what this machine measured at startup"),
    "zoom_enabled": dict(group="Smart zoom", label="Foveated second look"),
    "zoom_imgsz": dict(group="Smart zoom", label="Zoom input size", min=192, max=640, step=32),
    "zoom_max_passes": dict(group="Smart zoom", label="Zoom passes per cycle", min=0, max=3, step=1),
    "zoom_conf_low": dict(group="Smart zoom", label="Re-inspect above", min=0.05, max=0.6, step=0.01),
    "zoom_conf_high": dict(group="Smart zoom", label="Re-inspect below", min=0.3, max=0.99, step=0.01),
    "sweep_enabled": dict(group="Smart zoom", label="Patrol empty frames"),
    "sweep_grid": dict(group="Smart zoom", label="Patrol grid (N x N)", min=1, max=5, step=1,
                       hint="A 3x3 patrol inspects each tile at three times the detail"),
    "alert_conf": dict(group="Alerts", label="Alert threshold", min=0.2, max=0.99, step=0.01),
    "alert_min_hits": dict(group="Alerts", label="Frames before alerting", min=1, max=10, step=1),
    "alert_cooldown": dict(group="Alerts", label="Alert cooldown (s)", min=0, max=120, step=1),
    "alert_snapshots": dict(group="Alerts", label="Save snapshots"),
    "track_max_misses": dict(group="Tracking", label="Frames before dropping a target", min=1, max=60, step=1),
    "track_smoothing": dict(group="Tracking", label="Box smoothing", min=0, max=0.9, step=0.05),
    "preview_width": dict(group="Preview", label="Preview width", min=480, max=1920, step=80),
    "preview_quality": dict(group="Preview", label="Preview quality", min=30, max=95, step=1),
    "preview_max_fps": dict(group="Preview", label="Preview FPS cap", min=2, max=30, step=1),
    "log_level": dict(group="System", label="Log level", choices=["DEBUG", "INFO", "WARNING", "ERROR"]),
    "retention_days": dict(group="System", label="Keep history (days)", min=0, max=365, step=1),
}
