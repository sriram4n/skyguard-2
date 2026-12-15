"""One video source, end to end.

    frame -> full-frame detection -> tracking -> zoom planning -> alerts

The pipeline is source-agnostic: the phone loop and the browser webcam socket
both hand it frames and get the same result object back. The only difference is
who crops the zoom region - the phone pipeline can do it locally because the
server holds the full-resolution frame, while the browser has to be asked for it
(see :meth:`DetectionPipeline.pending_zoom`).
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .engine import AdaptiveSizer, InferenceEngine
from .events import Recorder, utc_now
from .foveate import ZoomPlanner, ZoomRequest, map_detections
from .geometry import Detection
from .tracking import CONFIRMED, Track, Tracker

Rect = Tuple[int, int, int, int]
CropProvider = Callable[[Rect], Optional[np.ndarray]]


class RollingRate:
    """Events per second over a short window - steadier than 1/dt."""

    def __init__(self, window: float = 3.0) -> None:
        self.window = window
        self._stamps: Deque[float] = deque(maxlen=180)

    def tick(self, now: Optional[float] = None) -> None:
        self._stamps.append(now or time.monotonic())

    @property
    def value(self) -> float:
        if len(self._stamps) < 2:
            return 0.0
        now = time.monotonic()
        while self._stamps and now - self._stamps[0] > self.window:
            self._stamps.popleft()
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0


@dataclass
class FrameResult:
    tracks: List[Track] = field(default_factory=list)
    detections: List[Detection] = field(default_factory=list)
    zoom_requests: List[ZoomRequest] = field(default_factory=list)
    alerts: List[dict] = field(default_factory=list)
    frame_w: int = 0
    frame_h: int = 0
    imgsz: int = 0
    latency_ms: float = 0.0
    skipped: bool = False


class DetectionPipeline:
    def __init__(
        self,
        name: str,
        engine: InferenceEngine,
        config: Config,
        recorder: Recorder,
        storage=None,
    ) -> None:
        self.name = name
        self.engine = engine
        self.config = config
        self.recorder = recorder
        self.storage = storage

        settings = config.current
        self.tracker = Tracker()
        self.planner = ZoomPlanner()
        self.sizer = AdaptiveSizer(settings.imgsz, settings.imgsz_min, settings.imgsz_max)

        self.capture_rate = RollingRate()
        self.detect_rate = RollingRate()
        self.zoom_rate = RollingRate(window=10.0)

        self.frame_w = 0
        self.frame_h = 0
        self.started_at = 0.0
        self.running = False
        self.frames_seen = 0
        self.frames_processed = 0
        self.frames_dropped = 0
        self.detections_total = 0
        self.alerts_total = 0
        self.targets_total = 0
        self.latency_ms = 0.0
        self.queue_ms = 0.0
        self.last_activity = 0.0
        self.last_zoom: Optional[dict] = None

        self._busy = False
        self._pending_zoom: Deque[ZoomRequest] = deque(maxlen=4)
        self._inflight_zoom: Dict[int, ZoomRequest] = {}
        self._alert_history: Deque[dict] = deque(maxlen=50)
        self._last_snapshot = 0.0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self.running = True
        self.started_at = time.time()
        self.tracker.reset()
        self.frames_seen = self.frames_processed = self.frames_dropped = 0
        self.detections_total = self.alerts_total = self.targets_total = 0
        self.recorder.info(self.name, "pipeline.start", "Detection pipeline started",
                           imgsz=self.sizer.size, device=self.engine.device)

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self.recorder.info(
            self.name, "pipeline.stop", "Detection pipeline stopped",
            frames=self.frames_processed, targets=self.targets_total, alerts=self.alerts_total,
            uptime_s=round(time.time() - self.started_at, 1) if self.started_at else 0,
        )
        self.tracker.reset()

    @property
    def busy(self) -> bool:
        return self._busy

    def note_skipped(self, count: int) -> None:
        """Frames that arrived while the detector was busy with the last one.

        Always working from the newest frame is the right call - it keeps the
        boxes matched to what is on screen - but the operator should still be
        able to see how much of the stream is going past unexamined.
        """
        if count > 0:
            self.frames_dropped += count

    # -- main path -------------------------------------------------------
    async def process(
        self,
        frame: np.ndarray,
        *,
        crop_provider: Optional[CropProvider] = None,
        full_size: Optional[Tuple[int, int]] = None,
    ) -> FrameResult:
        """Run one detection cycle.

        ``frame`` is what the detector sees. ``full_size`` is the resolution the
        zoom crops will come from when that is larger than ``frame`` (the
        browser keeps its high-resolution video locally and only sends a
        downscaled copy), so rectangles are expressed in those coordinates.
        """
        settings = self.config.current
        self.frames_seen += 1
        self.capture_rate.tick()

        if self._busy:
            self.frames_dropped += 1
            return FrameResult(skipped=True)

        self._busy = True
        try:
            height, width = frame.shape[:2]
            self.frame_w, self.frame_h = (full_size or (width, height))
            scale_x = self.frame_w / max(width, 1)
            scale_y = self.frame_h / max(height, 1)

            cycle_ms = 1000.0 / max(settings.target_infer_fps, 0.5)
            # The zoom pass runs on the same worker thread, so the full-frame
            # pass only owns part of the cycle when the second look is enabled.
            base_budget_ms = cycle_ms * (0.55 if self._zoom_active(settings) else 1.0)

            if settings.adaptive_imgsz:
                # Bounds first: a measurement has to be credited to the size it
                # was actually taken at, or the controller chases its own tail.
                self.sizer.set_bounds(
                    settings.imgsz_min, self._size_ceiling(settings), self.sizer.size
                )
                imgsz = self.sizer.size
            else:
                imgsz = settings.imgsz

            result = await self.engine.infer(
                frame,
                imgsz=imgsz,
                conf=settings.conf,
                iou=settings.iou,
                max_det=settings.max_det,
                kind="base",
            )
            self.frames_processed += 1
            self.detect_rate.tick()
            # Seed the averages from the first sample rather than from zero, so
            # the number shown on screen is honest from the very first frame.
            self.latency_ms = (
                result.latency_ms if not self.latency_ms
                else 0.7 * self.latency_ms + 0.3 * result.latency_ms
            )
            self.queue_ms = (
                result.queued_ms if not self.queue_ms
                else 0.7 * self.queue_ms + 0.3 * result.queued_ms
            )

            if settings.adaptive_imgsz:
                changed = self.sizer.observe(result.latency_ms, base_budget_ms)
                if changed:
                    self.config.note_imgsz(changed)
                    self.recorder.debug(
                        self.name, "engine.resize",
                        f"Input size now {changed}px ({result.latency_ms:.0f}ms per frame)",
                        imgsz=changed, latency_ms=round(result.latency_ms),
                    )

            # Detections come back in the coordinates of the frame we sent, which
            # may be a downscaled copy of the real one.
            detections = [
                Detection(
                    x1=d.x1 * scale_x, y1=d.y1 * scale_y,
                    x2=d.x2 * scale_x, y2=d.y2 * scale_y,
                    conf=d.conf, cls=d.cls, origin="base",
                )
                for d in result.detections
            ]
            self.detections_total += len(detections)
            if detections:
                self.last_activity = time.time()

            created, dropped = self.tracker.update(
                detections,
                iou_threshold=settings.track_iou,
                max_misses=settings.track_max_misses,
                min_hits=settings.track_min_hits,
                smoothing=settings.track_smoothing,
            )
            self._log_track_changes(created, dropped)

            frame_result = FrameResult(
                tracks=self.tracker.active(),
                detections=detections,
                frame_w=self.frame_w,
                frame_h=self.frame_h,
                imgsz=result.imgsz,
                latency_ms=result.latency_ms,
            )

            # Plan the second look, and take it now if we hold the pixels.
            spare_ms = cycle_ms - result.latency_ms
            zoom_cost_ms = self._zoom_cost_ms(settings)
            limit = settings.zoom_max_passes
            if spare_ms < zoom_cost_ms * 0.6:
                limit = min(limit, 1)          # one pass only when time is tight
            requests = self.planner.plan(
                list(self.tracker.tracks.values()), settings,
                self.frame_w, self.frame_h, limit=limit, base_imgsz=result.imgsz,
                allow_patrol=spare_ms >= zoom_cost_ms * 0.75,
            )
            if requests and crop_provider is not None:
                for request in requests:
                    await self._run_zoom_locally(request, crop_provider, settings)
                frame_result.tracks = self.tracker.active()
            elif requests:
                for request in requests:
                    self._pending_zoom.append(request)
                frame_result.zoom_requests = requests

            frame_result.alerts = await self._check_alerts(settings, frame)
            return frame_result
        finally:
            self._busy = False

    def _size_ceiling(self, settings) -> int:
        """The user's ceiling, or what the machine can afford - whichever is lower."""
        measured = self.engine.size_ceiling
        return min(settings.imgsz_max, measured) if measured else settings.imgsz_max

    # -- zoom ------------------------------------------------------------
    def _zoom_active(self, settings) -> bool:
        return bool(settings.zoom_enabled and settings.zoom_max_passes)

    def _zoom_cost_ms(self, settings) -> float:
        """What one zoom pass is likely to cost, from the startup calibration."""
        if not self._zoom_active(settings):
            return 0.0
        measured = self.engine.calibration.get(settings.zoom_imgsz)
        if measured:
            return measured
        if self.engine.calibration:
            # Cost tracks pixel count closely enough to extrapolate from a
            # neighbouring measurement.
            size, ms = min(
                self.engine.calibration.items(), key=lambda kv: abs(kv[0] - settings.zoom_imgsz)
            )
            return ms * (settings.zoom_imgsz / max(size, 1)) ** 2
        return max(self.latency_ms, 1.0)

    async def _run_zoom_locally(
        self, request: ZoomRequest, crop_provider: CropProvider, settings
    ) -> None:
        crop = crop_provider(request.rect)
        if crop is None or crop.size == 0:
            return
        await self.apply_zoom(crop, request, settings=settings)

    def pending_zoom(self) -> Optional[ZoomRequest]:
        """Next region a remote source should send us at full resolution."""
        while self._pending_zoom:
            request = self._pending_zoom.popleft()
            if time.time() - request.created < 2.0:
                self._inflight_zoom[request.seq] = request
                if len(self._inflight_zoom) > 8:
                    self._inflight_zoom.pop(next(iter(self._inflight_zoom)))
                return request
        return None

    def take_inflight(self, seq: int) -> Optional[ZoomRequest]:
        return self._inflight_zoom.pop(int(seq), None)

    async def apply_zoom(
        self, crop: np.ndarray, request: ZoomRequest, settings=None
    ) -> List[Detection]:
        """Run the detector on a high-resolution crop and fold in the result."""
        settings = settings or self.config.current
        if crop is None or crop.size == 0:
            return []
        result = await self.engine.infer(
            crop,
            imgsz=settings.zoom_imgsz,
            conf=max(settings.conf * 0.75, 0.05),   # a closer look earns a lower bar
            iou=settings.iou,
            max_det=settings.max_det,
            kind="zoom",
            zoom_factor=request.zoom_factor,
        )
        self.zoom_rate.tick()
        mapped = map_detections(result.detections, request.rect, crop.shape[:2], request.zoom_factor)
        updated, created = self.tracker.reinforce(
            mapped,
            iou_threshold=max(settings.track_iou * 0.8, 0.1),
            smoothing=settings.track_smoothing * 0.6,
            min_hits=settings.track_min_hits,
        )
        retired = False
        if request.track_id:
            hit = any(track.id == request.track_id for track in updated)
            retired = self.tracker.note_inspection(request.track_id, hit)
            if retired:
                self.recorder.debug(
                    self.name, "track.retired",
                    f"Target {request.track_id} dropped - a close look found nothing there",
                    track=request.track_id,
                )
        self.planner.note_result(request, len(mapped), len(created))

        self.last_zoom = {
            **request.as_dict(),
            "found": len(mapped),
            "new": len(created),
            "best": round(max((d.conf for d in mapped), default=0.0), 3),
            "latency_ms": round(result.latency_ms),
            "at": time.time(),
        }
        if created:
            self.recorder.info(
                self.name, "zoom.found",
                f"Zoom on {request.reason} found {len(created)} target"
                f"{'s' if len(created) != 1 else ''} the full-frame pass missed "
                f"({request.zoom_factor:.1f}x detail)",
                rect=list(request.rect), zoom=round(request.zoom_factor, 2),
                conf=round(max(d.conf for d in mapped), 3), reason=request.reason,
            )
        elif updated:
            best = max(d.conf for d in mapped)
            self.recorder.debug(
                self.name, "zoom.refine",
                f"Zoom refined target {updated[0].id} to {best:.0%} ({request.zoom_factor:.1f}x detail)",
                track=updated[0].id, conf=round(best, 3), reason=request.reason,
            )
        elif not retired:
            self.recorder.debug(
                self.name, "zoom.empty",
                f"Zoom on {request.reason} found nothing",
                rect=list(request.rect), reason=request.reason,
            )
        return mapped

    # -- alerts ----------------------------------------------------------
    async def _check_alerts(self, settings, frame: Optional[np.ndarray]) -> List[dict]:
        now = time.time()
        raised: List[dict] = []
        for track in self.tracker.tracks.values():
            confidence = max(track.conf, track.zoom_conf)
            if track.state != CONFIRMED or confidence < settings.alert_conf:
                continue
            if track.hits < settings.alert_min_hits:
                continue
            if now - track.alerted_at < settings.alert_cooldown:
                continue

            track.alerted_at = now
            track.alert_count += 1
            self.alerts_total += 1
            payload = {
                "timestamp": utc_now(),
                "source": self.name,
                "track_id": track.id,
                "max_conf": round(confidence, 3),
                "num_boxes": 1,
                "boxes": [[*[round(v, 1) for v in track.box], track.cls, round(confidence, 3)]],
                "frame_w": self.frame_w,
                "frame_h": self.frame_h,
                "duration": round(track.age, 1),
                "zoomed": track.zoom_hits > 0,
                "label": self.engine.names.get(track.cls, str(track.cls)),
                "repeat": track.alert_count,
            }
            if settings.alert_snapshots and frame is not None and self.storage is not None:
                snapshot = await self._snapshot(frame, track)
                if snapshot:
                    payload["snapshot"] = snapshot

            self._alert_history.appendleft(payload)
            raised.append(payload)
            if self.storage is not None:
                self.storage.record_alert(payload)
            self.recorder.warning(
                self.name, "alert.raised",
                f"Drone detected - target {track.id} at {confidence:.0%} confidence"
                + (" (confirmed by zoom)" if track.zoom_hits else ""),
                track=track.id, conf=round(confidence, 3), zoomed=bool(track.zoom_hits),
                age_s=round(track.age, 1), snapshot=payload.get("snapshot"),
            )
        return raised

    async def _snapshot(self, frame: np.ndarray, track: Track) -> Optional[str]:
        if time.time() - self._last_snapshot < 1.0:
            return None
        self._last_snapshot = time.time()

        def encode() -> Optional[bytes]:
            import cv2

            canvas = frame.copy()
            height, width = canvas.shape[:2]
            sx = width / max(self.frame_w, 1)
            sy = height / max(self.frame_h, 1)
            x1, y1, x2, y2 = (int(track.box[0] * sx), int(track.box[1] * sy),
                              int(track.box[2] * sx), int(track.box[3] * sy))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 220, 90), 2)
            label = f"#{track.id} {max(track.conf, track.zoom_conf):.0%}"
            cv2.putText(canvas, label, (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 220, 90), 2, cv2.LINE_AA)
            cv2.putText(canvas, time.strftime("%Y-%m-%d %H:%M:%S"), (8, height - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            return buffer.tobytes() if ok else None

        try:
            jpeg = await asyncio.to_thread(encode)
        except Exception:
            return None
        return self.storage.save_snapshot(jpeg, prefix=f"{self.name}-t{track.id}") if jpeg else None

    def _log_track_changes(self, created: Sequence[Track], dropped: Sequence[Track]) -> None:
        for track in created:
            self.targets_total += 1
            self.recorder.info(
                self.name, "track.new",
                f"New target {track.id} at {track.conf:.0%} confidence",
                track=track.id, conf=round(track.conf, 3),
                box=[round(v) for v in track.box],
            )
        for track in dropped:
            level = self.recorder.info if track.alert_count else self.recorder.debug
            level(
                self.name, "track.lost",
                f"Target {track.id} lost after {track.age:.1f}s (peak {track.peak_conf:.0%})",
                track=track.id, peak=round(track.peak_conf, 3), age_s=round(track.age, 1),
                inspections=track.inspections,
            )

    # -- reporting -------------------------------------------------------
    def payload(self, result: Optional[FrameResult] = None) -> dict:
        tracks = (result.tracks if result else self.tracker.active())
        boxes = [
            [*[round(v, 1) for v in t.box], t.cls, round(max(t.conf, t.zoom_conf), 3)]
            for t in tracks
        ]
        return {
            "type": "detections",
            "ts": time.time(),
            "source": self.name,
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
            "boxes": boxes,                                   # legacy clients
            "tracks": [t.as_dict(self.frame_w, self.frame_h) for t in tracks],
            "zoom": self.last_zoom,
            "stats": self.stats(),
        }

    def stats(self) -> dict:
        settings = self.config.current
        return {
            "source": self.name,
            "running": self.running,
            "capture_fps": round(self.capture_rate.value, 1),
            "detect_fps": round(self.detect_rate.value, 2),
            "zoom_fps": round(self.zoom_rate.value, 2),
            "latency_ms": round(self.latency_ms),
            "queue_ms": round(self.queue_ms),
            "imgsz": self.sizer.size if settings.adaptive_imgsz else settings.imgsz,
            "imgsz_auto": settings.adaptive_imgsz,
            "zoom_imgsz": settings.zoom_imgsz,
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
            "frames": self.frames_processed,
            "dropped": self.frames_dropped,
            "detections": self.detections_total,
            "tracks_active": len(self.tracker.active()),
            "tracks_confirmed": len(self.tracker.confirmed()),
            "targets_total": self.targets_total,
            "alerts": self.alerts_total,
            "uptime": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "device": self.engine.device,
            "zoom_stats": self.planner.stats(),
        }

    def recent_alerts(self, limit: int = 20) -> List[dict]:
        return list(self._alert_history)[:limit]
