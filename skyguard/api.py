"""HTTP and websocket surface.

Route naming: everything new lives under ``/api``; the handful of paths the
first version used (``/start_phone_adb``, ``/ws_phone``, ``/alerts`` ...) are
kept as thin aliases so nothing that already points at SkyGuard breaks.
"""

from __future__ import annotations

import asyncio
import json
import platform
import struct
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from . import __version__, logs, phone as phone_tools
from .config import SETTINGS_UI, Config, Paths
from .engine import InferenceEngine
from .events import EventBus, Recorder, install
from .storage import Storage
from .streams import PhoneStream, WebcamSession

log = logs.get_logger("api")

paths = Paths()
paths.ensure()
config = Config(paths)
jsonl = logs.setup(paths.logs, config.current.log_level)
bus = EventBus()
storage = Storage(paths.db, paths.snapshots)
recorder = Recorder(bus, jsonl=jsonl, storage=storage)
install(recorder)

engine = InferenceEngine(paths.model, device="")
engine_ready = asyncio.Event()
phone_stream: Optional[PhoneStream] = None
started_at = time.time()


# ---------------------------------------------------------------------------
# startup
# ---------------------------------------------------------------------------
async def _prepare_engine() -> None:
    """Load, warm up and calibrate without holding up the web server."""
    try:
        await asyncio.to_thread(engine.load)
    except FileNotFoundError:
        recorder.error(
            "system", "model.missing",
            f"The detection model is missing: {paths.model}. "
            "Run SkyGuard.bat / SkyGuard.command and it will download it for you.",
            path=str(paths.model),
        )
        return
    except Exception as exc:
        engine.state = "failed"
        recorder.error("system", "model.error", f"The model failed to load: {exc}")
        return

    recorder.info(
        "system", "model.loaded",
        f"Model loaded on {engine.device} in {engine.load_seconds:.1f}s - warming up",
        **{k: v for k, v in engine.info().items() if k in ("weights", "backend", "device", "threads")},
    )
    await asyncio.to_thread(engine.warmup)

    settings = config.current
    cycle_ms = 1000.0 / max(settings.target_infer_fps, 0.5)
    # Same split the pipeline uses: the zoom pass shares the worker thread.
    budget_ms = cycle_ms * (0.55 if settings.zoom_enabled and settings.zoom_max_passes else 1.0)
    calibration = await asyncio.to_thread(engine.calibrate)
    if calibration:
        ceiling = engine.suggested_max_size(budget_ms, settings.imgsz_max)
        engine.size_ceiling = ceiling
        fastest = min(calibration.items(), key=lambda kv: kv[1])
        recorder.info(
            "system", "engine.calibrated",
            f"This machine runs {fastest[0]}px in {fastest[1]:.0f}ms - "
            f"input size will stay at or below {ceiling}px",
            calibration={str(k): round(v) for k, v in calibration.items()},
            ceiling=ceiling,
        )

    # Only now is the detector genuinely ready: measuring while real frames are
    # arriving would make both of them slow and mislead the adaptive sizer.
    engine.state = "ready"
    engine_ready.set()
    recorder.info("system", "model.ready", "Detector ready", device=engine.device)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global phone_stream
    recorder.info("system", "boot", f"SkyGuard {__version__} starting", python=platform.python_version())
    phone_stream = PhoneStream(engine, config, recorder, storage)
    task = asyncio.create_task(_prepare_engine(), name="engine-prepare")

    if config.current.retention_days:
        asyncio.create_task(asyncio.to_thread(storage.prune, config.current.retention_days))

    try:
        yield
    finally:
        recorder.info("system", "shutdown", "SkyGuard stopping")
        task.cancel()
        if phone_stream and phone_stream.running:
            await phone_stream.stop()
        engine.shutdown()
        storage.close()


app = FastAPI(title="SkyGuard", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(paths.static)), name="static")


@app.middleware("http")
async def never_cache_the_console(request: Request, call_next):
    """Serve the console fresh, always.

    This is a local tool whose files people edit. A browser holding a stale
    script that no longer matches the server produces a page that looks alive
    and does nothing - and because ES modules import each other by bare path,
    versioning the URLs in the HTML would not reach ``util.js`` anyway. Over
    localhost the download is free, so simply never store it.
    """
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/static") or path in ("/", "/phone", "/webcam"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def _config_changed(changes: Dict[str, Any]) -> None:
    if "log_level" in changes:
        logs.set_level(changes["log_level"])


config.on_change(_config_changed)


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def _page(name: str) -> FileResponse:
    target = paths.static / name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"{name} is missing from static/")
    return FileResponse(target)


@app.get("/", response_class=FileResponse)
async def index():
    return _page("index.html")


@app.get("/phone", response_class=FileResponse)
async def phone_page():
    return _page("console.html")


@app.get("/webcam", response_class=FileResponse)
async def webcam_page():
    return _page("console.html")


@app.get("/favicon.ico")
async def favicon():
    icon = paths.static / "favicon.svg"
    if icon.exists():
        return FileResponse(icon, media_type="image/svg+xml")
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# status and settings
# ---------------------------------------------------------------------------
_preflight_cache: Dict[str, Any] = {"at": 0.0, "value": None}


async def _preflight(max_age: float = 2.5) -> Dict[str, Any]:
    """Cached device check.

    ``adb devices`` spawns a process and can take a couple of hundred
    milliseconds. Calling it straight from a request handler blocks the event
    loop - and therefore every websocket reply - so it runs in a thread, and
    repeat calls inside a couple of seconds reuse the answer.
    """
    now = time.time()
    if _preflight_cache["value"] is not None and now - _preflight_cache["at"] < max_age:
        return _preflight_cache["value"]
    value = await asyncio.to_thread(phone_tools.preflight, config.current.phone_serial)
    _preflight_cache.update(at=now, value=value)
    return value


@app.get("/api/status")
async def status():
    checks = await _preflight()
    return {
        "version": __version__,
        "uptime": round(time.time() - started_at, 1),
        "model": engine.info(),
        "model_ready": engine_ready.is_set(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "torch": _torch_version(),
        "phone": phone_stream.status() if phone_stream else {"running": False},
        "tools": {
            "adb": checks["adb"],
            "ffmpeg": checks["ffmpeg"],
            "devices": checks["devices"],
            "ready": checks["ready"],
            "problems": checks["problems"],
        },
        "storage": storage.stats(),
        "settings": config.as_dict(),
    }


@app.get("/api/config")
async def get_config():
    return {"settings": config.as_dict(), "schema": SETTINGS_UI}


@app.post("/api/config")
async def set_config(request: Request):
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="expected a JSON object")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="expected a JSON object")
    changed = config.update(body)
    if changed:
        recorder.info("system", "config.change",
                      "Settings updated: " + ", ".join(f"{k}={v}" for k, v in changed.items()),
                      **changed)
    return {"changed": changed, "settings": config.as_dict()}


@app.get("/healthz", response_class=PlainTextResponse)
async def healthz():
    return "ok" if engine_ready.is_set() else "starting"


# ---------------------------------------------------------------------------
# phone
# ---------------------------------------------------------------------------
@app.get("/api/phone/devices")
async def phone_devices(fresh: bool = False):
    return await _preflight(max_age=0.0 if fresh else 2.5)


@app.post("/api/phone/start")
async def phone_start(request: Request):
    if phone_stream is None:
        raise HTTPException(status_code=503, detail="the server is still starting")
    if not engine_ready.is_set():
        return JSONResponse({"started": False, "reason": "the model is still loading"}, status_code=503)
    body: Dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        pass
    return await phone_stream.start(
        serial=str(body.get("serial", "") or ""),
        width=int(body.get("width", 0) or 0),
        height=int(body.get("height", 0) or 0),
    )


@app.post("/api/phone/stop")
async def phone_stop():
    if phone_stream is None:
        return {"stopped": True}
    return await phone_stream.stop()


@app.post("/api/phone/wireless")
async def phone_wireless(request: Request):
    body: Dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        pass
    result = await asyncio.to_thread(phone_tools.enable_wireless, str(body.get("serial", "") or ""))
    level = "info" if result.get("ok") else "warning"
    recorder.emit(level, "phone", "wireless",
                  f"Wi-Fi ADB: {result.get('message') or result.get('error')}", **result)
    return result


@app.get("/api/phone/preview")
async def phone_preview():
    if phone_stream is None:
        raise HTTPException(status_code=503, detail="the server is still starting")
    return StreamingResponse(
        phone_stream.mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=skyguard",
        headers={"Cache-Control": "no-store, no-cache", "Pragma": "no-cache",
                 "X-Accel-Buffering": "no"},
    )


@app.get("/api/phone/frame.jpg")
async def phone_frame():
    jpeg = phone_stream.snapshot() if phone_stream else None
    if not jpeg:
        raise HTTPException(status_code=404, detail="no frame yet")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket):
    await ws.accept()
    if phone_stream is None:
        await ws.close()
        return
    phone_stream.hub.add(ws)
    try:
        await ws.send_text(json.dumps({
            "type": "hello",
            "source": "phone",
            "running": phone_stream.running,
            "settings": config.as_dict(),
            "status": phone_stream.status(),
        }, default=str))
        while True:
            message = await ws.receive_text()
            await _handle_control(ws, message)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as exc:
        log.debug("phone websocket ended: %s", exc)
    finally:
        phone_stream.hub.discard(ws)


async def _handle_control(ws: WebSocket, message: str) -> None:
    try:
        body = json.loads(message)
    except ValueError:
        return
    if body.get("type") == "config":
        changed = config.update({k: v for k, v in body.items() if k != "type"})
        await ws.send_text(json.dumps({"type": "config", "changed": changed,
                                       "settings": config.as_dict()}, default=str))
    elif body.get("type") == "ping":
        await ws.send_text(json.dumps({"type": "pong", "ts": time.time()}))


# ---------------------------------------------------------------------------
# webcam
# ---------------------------------------------------------------------------
@app.websocket("/ws/webcam")
async def ws_webcam(ws: WebSocket):
    """Frames in, detections out.

    Binary messages carry a small JSON header so one socket can serve both the
    full frames and the high-resolution zoom crops::

        [uint32 header length][utf-8 JSON header][JPEG bytes]

    Every frame gets exactly one reply, which is what paces the browser.
    """
    await ws.accept()
    session = WebcamSession(engine, config, recorder, storage)
    session.start()
    recorder.info("webcam", "session.open", f"Browser camera connected (session {session.id})")

    try:
        await ws.send_text(json.dumps({
            "type": "hello", "source": "webcam", "session": session.id,
            "model_ready": engine_ready.is_set(), "settings": config.as_dict(),
        }, default=str))

        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                await _webcam_binary(ws, session, message["bytes"])
            elif message.get("text") is not None:
                await _handle_control(ws, message["text"])
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as exc:
        log.debug("webcam websocket ended: %s", exc)
    finally:
        session.stop()
        recorder.info("webcam", "session.close",
                      f"Browser camera disconnected (session {session.id})", **session.summary())


async def _webcam_binary(ws: WebSocket, session: WebcamSession, blob: bytes) -> None:
    if len(blob) < 5:
        return
    header_len = struct.unpack(">I", blob[:4])[0]
    if header_len > 4096 or 4 + header_len > len(blob):
        return
    try:
        header = json.loads(blob[4:4 + header_len].decode("utf-8"))
    except ValueError:
        return
    payload = blob[4 + header_len:]
    session.bytes_in += len(blob)

    if not engine_ready.is_set():
        await ws.send_text(json.dumps({"type": "wait", "reason": "the model is still loading"}))
        return

    frame = await asyncio.to_thread(_decode_jpeg, payload)
    if frame is None:
        await ws.send_text(json.dumps({"type": "detections", "boxes": [], "tracks": [],
                                       "error": "could not decode the frame"}))
        return

    kind = header.get("type", "frame")
    if kind == "zoom":
        request = session.pipeline.take_inflight(int(header.get("seq", 0)))
        if request is not None:
            session.zoom_frames += 1
            await session.pipeline.apply_zoom(frame, request)
        reply = session.pipeline.payload()
        reply["zoom_ack"] = header.get("seq")
        await ws.send_text(json.dumps(reply, default=str))
        return

    session.frames += 1
    full = (int(header.get("fw") or frame.shape[1]), int(header.get("fh") or frame.shape[0]))
    result = await session.pipeline.process(frame, full_size=full)
    if result.skipped:
        await ws.send_text(json.dumps({"type": "skip", "ts": time.time()}))
        return

    reply = session.pipeline.payload(result)
    pending = session.pipeline.pending_zoom()
    reply["zoom_request"] = pending.as_dict() if pending else None
    await ws.send_text(json.dumps(reply, default=str))
    for alert in result.alerts:
        await ws.send_text(json.dumps({"type": "alert", "alert": True, "payload": alert}, default=str))


def _decode_jpeg(payload: bytes) -> Optional[np.ndarray]:
    import cv2

    if not payload:
        return None
    buffer = np.frombuffer(payload, np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# events, alerts, logs
# ---------------------------------------------------------------------------
@app.websocket("/ws/events")
async def ws_events(ws: WebSocket):
    await ws.accept()
    queue = bus.subscribe()
    try:
        await ws.send_text(json.dumps({"type": "events", "replay": True,
                                       "events": bus.recent(200)}, default=str))
        while True:
            event = await queue.get()
            await ws.send_text(json.dumps({"type": "event", "event": event.as_dict()}, default=str))
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as exc:
        log.debug("event websocket ended: %s", exc)
    finally:
        bus.unsubscribe(queue)


@app.get("/api/events")
async def get_events(
    limit: int = Query(200, ge=1, le=2000),
    level: str = "",
    kind: str = "",
    source: str = "",
    live: bool = False,
):
    if live:
        return bus.recent(limit, level or "debug", source)
    return await asyncio.to_thread(storage.recent_events, limit, level, kind, source)


@app.get("/api/alerts")
async def get_alerts(limit: int = Query(50, ge=1, le=1000), source: str = ""):
    return await asyncio.to_thread(storage.recent_alerts, limit, source)


@app.get("/api/alerts.csv", response_class=PlainTextResponse)
async def export_alerts(limit: int = Query(5000, ge=1, le=100000)):
    body = await asyncio.to_thread(storage.export_alerts_csv, limit)
    return PlainTextResponse(
        body, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=skyguard-alerts.csv"},
    )


@app.get("/api/snapshots/{name:path}")
async def get_snapshot(name: str):
    target = storage.snapshot_path(name)
    if target is None:
        raise HTTPException(status_code=404, detail="no such snapshot")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/api/logs", response_class=PlainTextResponse)
async def get_log(lines: int = Query(300, ge=1, le=5000)):
    return logs.tail(paths.logs / "skyguard.log", lines)


@app.get("/api/diagnostics")
async def diagnostics():
    checks = await _preflight(max_age=0.0)
    return {
        "version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": _torch_version(),
        "model": engine.info(),
        "tools": checks,
        "settings": config.as_dict(),
        "storage": storage.stats(),
        "phone": phone_stream.status() if phone_stream else {},
        "log_tail": logs.tail(paths.logs / "skyguard.log", 80),
    }


# ---------------------------------------------------------------------------
# legacy aliases (the first version's paths)
# ---------------------------------------------------------------------------
@app.post("/start_phone_adb")
async def legacy_start(request: Request):
    return await phone_start(request)


@app.post("/stop_phone_adb")
async def legacy_stop():
    return await phone_stop()


@app.get("/phone_preview")
async def legacy_preview():
    return await phone_preview()


@app.get("/alerts")
async def legacy_alerts(limit: int = 50):
    return await get_alerts(limit=limit)


@app.websocket("/ws_phone")
async def legacy_ws_phone(ws: WebSocket):
    await ws_phone(ws)


@app.websocket("/ws_webcam")
async def legacy_ws_webcam(ws: WebSocket):
    """The original webcam socket: raw JPEG in, ``{"boxes": [...]}`` out."""
    await ws.accept()
    session = WebcamSession(engine, config, recorder, storage)
    session.start()
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is None:
                continue
            frame = await asyncio.to_thread(_decode_jpeg, message["bytes"])
            if frame is None:
                continue
            result = await session.pipeline.process(frame)
            payload = session.pipeline.payload(result)
            await ws.send_text(json.dumps(
                {"boxes": payload["boxes"], "frame_w": payload["frame_w"],
                 "frame_h": payload["frame_h"], "ts": payload["ts"]}, default=str))
            for alert in result.alerts:
                await ws.send_text(json.dumps({"alert": True, "payload": alert}, default=str))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        session.stop()


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except Exception:
        return "not installed"
