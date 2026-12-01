"""Live sources: the phone stream and the shared websocket fan-out.

``PhoneStream`` owns everything that has to keep running between HTTP requests -
the capture supervisor, the detection pipeline, the JPEG preview and the list of
connected browsers. The webcam source needs none of this because the browser
holds the camera; it only borrows :class:`Hub`.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Set

from .config import Config
from .engine import InferenceEngine
from .events import Recorder
from .phone import PhoneCapture, plan_capture_size, preflight
from .pipeline import DetectionPipeline
from .logs import get_logger

log = get_logger("stream")


class Hub:
    """Fan-out to a set of websockets that never blocks the producer."""

    def __init__(self) -> None:
        self.clients: Set[Any] = set()

    def add(self, ws) -> None:
        self.clients.add(ws)

    def discard(self, ws) -> None:
        self.clients.discard(ws)

    def __len__(self) -> int:
        return len(self.clients)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.clients:
            return
        text = json.dumps(message, default=str)
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


class PhoneStream:
    """Phone capture -> detection -> preview + websocket updates."""

    def __init__(self, engine: InferenceEngine, config: Config, recorder: Recorder, storage=None) -> None:
        self.engine = engine
        self.config = config
        self.recorder = recorder
        self.capture = PhoneCapture(on_event=self._capture_event)
        self.pipeline = DetectionPipeline("phone", engine, config, recorder, storage)
        self.hub = Hub()

        self.running = False
        self.error = ""
        self.serial = ""
        self.preview_viewers = 0
        self.latest_jpeg: Optional[bytes] = None
        self.preview_seq = 0

        self._tasks: List[asyncio.Task] = []
        self._preview_event = asyncio.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # -- lifecycle -------------------------------------------------------
    async def start(self, serial: str = "", width: int = 0, height: int = 0) -> Dict[str, Any]:
        if self.running:
            return {"started": True, "already": True, **self.status()}

        settings = self.config.current
        checks = preflight(serial or settings.phone_serial)
        if not checks["ready"]:
            self.error = "; ".join(checks["problems"])  # type: ignore[arg-type]
            self.recorder.error("phone", "start.blocked", f"Cannot start phone capture: {self.error}",
                                problems=checks["problems"])
            return {"started": False, "reason": self.error, "checks": checks}

        self.serial = serial or checks["selected"] or settings.phone_serial  # type: ignore[assignment]
        display = None
        if checks.get("display"):
            try:
                dw, dh = str(checks["display"]).split("x")
                display = (int(dw), int(dh))
            except ValueError:
                display = None

        cap_w, cap_h = plan_capture_size(
            display, width or settings.phone_width, height or settings.phone_height
        )
        self.error = ""
        self._loop = asyncio.get_running_loop()
        self.capture.start(
            serial=self.serial, width=cap_w, height=cap_h,
            bitrate=settings.phone_bitrate, auto_restart=settings.phone_auto_restart,
        )
        self.pipeline.start()
        self.running = True
        self._tasks = [
            asyncio.create_task(self._detect_loop(), name="phone-detect"),
            asyncio.create_task(self._preview_loop(), name="phone-preview"),
        ]
        self.recorder.info(
            "phone", "stream.start",
            f"Phone capture started at {cap_w}x{cap_h} from {self.serial or 'the attached device'}"
            + (f" (screen {display[0]}x{display[1]})" if display else ""),
            width=cap_w, height=cap_h, serial=self.serial, bitrate=settings.phone_bitrate,
        )
        await asyncio.sleep(0.4)   # let the first frame land so the UI can show it
        return {"started": True, **self.status()}

    async def stop(self) -> Dict[str, Any]:
        if not self.running:
            return {"stopped": True, "already": True}
        self.running = False
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        await asyncio.to_thread(self.capture.stop)
        self.pipeline.stop()
        self.latest_jpeg = None
        self.recorder.info("phone", "stream.stop", "Phone capture stopped")
        await self.hub.broadcast({"type": "state", "running": False, "source": "phone"})
        return {"stopped": True}

    # -- loops -----------------------------------------------------------
    async def _detect_loop(self) -> None:
        last_id = -1
        idle_since = time.time()
        try:
            while self.running:
                frame, frame_id = self.capture.latest_with_id()
                if frame is None or frame_id == last_id:
                    if time.time() - idle_since > 8 and self.capture.running:
                        self.recorder.warning(
                            "phone", "stream.stall",
                            "No frames from the phone for 8s - is the screen on?",
                            restarts=self.capture.stats.restarts,
                        )
                        idle_since = time.time()
                    await asyncio.sleep(0.004)
                    continue

                if last_id >= 0:
                    self.pipeline.note_skipped(frame_id - last_id - 1)
                last_id = frame_id
                idle_since = time.time()
                result = await self.pipeline.process(frame, crop_provider=self.capture.crop)
                if result.skipped:
                    continue
                payload = self.pipeline.payload(result)
                payload["capture"] = self.capture.stats.as_dict()
                await self.hub.broadcast(payload)
                for alert in result.alerts:
                    await self.hub.broadcast({"type": "alert", "alert": True, "payload": alert})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.error = str(exc)
            self.recorder.error("phone", "stream.error", f"Detection loop stopped: {exc}")

    async def _preview_loop(self) -> None:
        """Encode preview JPEGs only while somebody is watching."""
        import cv2

        last_id = -1
        try:
            while self.running:
                settings = self.config.current
                interval = 1.0 / max(settings.preview_max_fps, 1.0)
                if self.preview_viewers <= 0:
                    await asyncio.sleep(0.2)
                    continue
                frame, frame_id = self.capture.latest_with_id()
                if frame is None or frame_id == last_id:
                    await asyncio.sleep(0.01)
                    continue
                last_id = frame_id

                width = min(settings.preview_width, frame.shape[1])
                height = int(round(frame.shape[0] * width / max(frame.shape[1], 1)))

                def encode(image=frame, w=width, h=height, q=settings.preview_quality):
                    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                    ok, buffer = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                    return buffer.tobytes() if ok else None

                jpeg = await asyncio.to_thread(encode)
                if jpeg:
                    self.latest_jpeg = jpeg
                    self.preview_seq += 1
                    self._preview_event.set()
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.recorder.error("phone", "preview.error", f"Preview encoder stopped: {exc}")

    # -- preview feed ----------------------------------------------------
    async def mjpeg(self):
        """Multipart JPEG generator for ``<img src="...">``."""
        boundary = b"--skyguard"
        self.preview_viewers += 1
        try:
            last_seq = -1
            idle = 0
            while True:
                if self.latest_jpeg is None or self.preview_seq == last_seq:
                    try:
                        await asyncio.wait_for(self._preview_event.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        idle += 1
                        if idle > 30 and not self.running:
                            break
                        continue
                    finally:
                        self._preview_event.clear()
                jpeg = self.latest_jpeg
                if jpeg is None:
                    continue
                last_seq = self.preview_seq
                idle = 0
                yield (
                    boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                )
        finally:
            self.preview_viewers = max(0, self.preview_viewers - 1)

    def snapshot(self) -> Optional[bytes]:
        return self.latest_jpeg

    # -- reporting -------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "serial": self.serial,
            "error": self.error,
            "capture": self.capture.stats.as_dict(),
            "capture_running": self.capture.running,
            "viewers": len(self.hub),
            "preview_viewers": self.preview_viewers,
            "stats": self.pipeline.stats(),
        }

    def _capture_event(self, level: str, kind: str, message: str, data: dict) -> None:
        """Called from the capture thread - hop back to the loop for the bus."""
        self.error = message if level == "error" else self.error
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(
                lambda: self.recorder.emit(level, "phone", kind, message, **data)
            )
        else:
            self.recorder.emit(level, "phone", kind, message, **data)


class WebcamSession:
    """Per-connection state for a browser camera.

    The browser is the source of frames here, so pacing is done with
    acknowledgements: the server answers every frame, and the page only sends
    the next one once it has an answer. That single change is what stops a slow
    machine from building a queue of stale frames and showing boxes a second and
    a half late.
    """

    _counter = 0

    def __init__(self, engine: InferenceEngine, config: Config, recorder: Recorder, storage=None) -> None:
        WebcamSession._counter += 1
        self.id = WebcamSession._counter
        self.pipeline = DetectionPipeline("webcam", engine, config, recorder, storage)
        self.recorder = recorder
        self.opened = time.time()
        self.frames = 0
        self.zoom_frames = 0
        self.bytes_in = 0

    def start(self) -> None:
        self.pipeline.start()

    def stop(self) -> None:
        self.pipeline.stop()

    def summary(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "frames": self.frames,
            "zoom_frames": self.zoom_frames,
            "megabytes": round(self.bytes_in / 1e6, 2),
            "seconds": round(time.time() - self.opened, 1),
        }
