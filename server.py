# server.py
# Unified FastAPI: phone MJPEG + phone WS + webcam WS (browser sends frames -> server runs YOLO -> returns JSON)
import io, json, os, sys, asyncio, time, sqlite3, subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone
from collections import deque
from typing import Set, Optional

from fastapi import FastAPI, WebSocket, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np
import cv2
import torch
from ultralytics import YOLO

# --------------- CONFIG ----------------
# Everything is resolved against the folder holding this file, so the server
# works no matter which directory it was started from.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "best.pt"
IMG_SIZE = 224            # model input
CONF = 0.35

# alerts
ALERT_CONF = 0.65
ALERT_FRAMES = 2
ALERT_COOLDOWN = 5.0

# phone capture (LANDSCAPE)
PHONE_WIDTH = 1280
PHONE_HEIGHT = 720
PHONE_BITRATE = "6000000"

# preview (small JPEG for web)
PREVIEW_OUT_W = 640
PREVIEW_OUT_H = 360
PREVIEW_JPEG_QUALITY = 60
PREVIEW_MAX_FPS = 8    # how often MJPEG updates

# inference throttle (server-side)
INFER_MAX_FPS = 4.0     # how often to run YOLO per-source (approx)

DB_PATH = BASE_DIR / "alerts.db"

# 'cuda' when a GPU build of torch is installed, otherwise 'cpu'.
# Override with SKYGUARD_DEVICE=cpu to force CPU inference.
DEVICE = os.environ.get("SKYGUARD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
# ---------------------------------------

# load model once
def load_model():
    if not MODEL_PATH.exists():
        print(
            "\n" + "!" * 62 +
            f"\nThe detection model is missing:\n    {MODEL_PATH}\n\n"
            "Start SkyGuard with SkyGuard.bat (Windows) or SkyGuard.command\n"
            "(macOS/Linux) and it will download the model for you.\n\n"
            "To do it by hand, download best.pt from\n"
            "    https://drive.google.com/file/d/1O_r1fPU53s1wvmW7EDEtE1hNk7rbmZjd/view\n"
            f"and save it as {MODEL_PATH}\n" + "!" * 62 + "\n",
            file=sys.stderr, flush=True,
        )
        raise SystemExit(1)

    print(f"Loading YOLO model: {MODEL_PATH} (device: {DEVICE})", flush=True)
    loaded = YOLO(str(MODEL_PATH))
    print("Model loaded.", flush=True)
    return loaded

model = load_model()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", response_class=FileResponse)
async def root():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/phone", response_class=FileResponse)
async def phone_page():
    return FileResponse(STATIC_DIR / "phone.html")

@app.get("/webcam", response_class=FileResponse)
async def webcam_page():
    return FileResponse(STATIC_DIR / "webcam.html")

# simple sqlite helpers for alert history (same as before)
def _init_db_sync():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT,
        max_conf REAL,
        num_boxes INTEGER,
        boxes_json TEXT
    )
    """)
    conn.commit()
    conn.close()
async def init_db():
    await asyncio.to_thread(_init_db_sync)
async def insert_alert(payload: dict):
    def _ins(p):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO alerts (ts, max_conf, num_boxes, boxes_json) VALUES (?,?,?,?)",
                  (p.get("timestamp"), p.get("max_conf"), p.get("num_boxes"), json.dumps(p.get("boxes", []))))
        conn.commit(); conn.close()
    await asyncio.to_thread(_ins, payload)
def _get_recent_alerts_sync(limit: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, ts, max_conf, num_boxes, boxes_json FROM alerts ORDER BY id DESC LIMIT ?", (limit,))
    rows = c.fetchall(); conn.close()
    out = []
    for r in rows:
        out.append({"id": r[0], "timestamp": r[1], "max_conf": r[2], "num_boxes": r[3], "boxes": json.loads(r[4]) if r[4] else []})
    return out
async def get_recent_alerts(limit: int = 50):
    return await asyncio.to_thread(_get_recent_alerts_sync, limit)

# ----------------- Phone (ADB) preview + detector broadcast -----------------
_phone_task: Optional[asyncio.Task] = None
_phone_running = False
_phone_clients: Set[WebSocket] = set()
_PHONE_ALERT_DEQUE = deque(maxlen=ALERT_FRAMES)
_PHONE_LAST_ALERT_TS = 0.0
_latest_phone_jpeg = None
_latest_phone_jpeg_lock = asyncio.Lock()
_latest_phone_event = asyncio.Event()

async def _broadcast_json_to_phone_clients(payload: dict):
    if not _phone_clients: return
    txt = json.dumps(payload)
    dead=[]
    for ws in list(_phone_clients):
        try:
            await ws.send_text(txt)
        except Exception:
            dead.append(ws)
    for d in dead: _phone_clients.discard(d)

async def _phone_loop(width=PHONE_WIDTH, height=PHONE_HEIGHT, bitrate=PHONE_BITRATE):
    # simplified phone loop - reads raw frames via adb|ffmpeg -> small preview jpeg -> inference (throttled) -> json broadcast
    global _phone_running, _PHONE_ALERT_DEQUE, _PHONE_LAST_ALERT_TS, _latest_phone_jpeg
    _phone_running = True
    _PHONE_ALERT_DEQUE = deque(maxlen=ALERT_FRAMES)
    _PHONE_LAST_ALERT_TS = 0.0

    adb_cmd = ["adb", "exec-out", "screenrecord", "--output-format=h264", "--size", f"{width}x{height}", "--bit-rate", bitrate, "-"]
    ffmpeg_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "image2pipe", "-pix_fmt", "bgr24", "-vcodec", "rawvideo", "pipe:1"]

    try:
        adb = subprocess.Popen(adb_cmd, stdout=subprocess.PIPE)
        ff = subprocess.Popen(ffmpeg_cmd, stdin=adb.stdout, stdout=subprocess.PIPE)
    except Exception as e:
        print("Error launching ADB/FFmpeg:", e); _phone_running=False; return

    frame_size = width * height * 3
    loop = asyncio.get_event_loop()
    try:
        while _phone_running:
            data = await loop.run_in_executor(None, ff.stdout.read, frame_size)
            if not data or len(data) < frame_size:
                await asyncio.sleep(0.02); continue
            try:
                frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
            except Exception:
                continue

            # encode small preview in thread
            try:
                def enc_small(img):
                    s = cv2.resize(img, (PREVIEW_OUT_W, PREVIEW_OUT_H), interpolation=cv2.INTER_LINEAR)
                    _, enc = cv2.imencode('.jpg', s, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY])
                    return enc.tobytes()
                jpg = await asyncio.to_thread(enc_small, frame)
                async with _latest_phone_jpeg_lock:
                    _latest_phone_jpeg = jpg
                    _latest_phone_event.set()
            except Exception:
                pass

            # throttle inference
            now = time.time()
            if (now - getattr(_phone_loop, "_last_infer_ts", 0.0)) < (1.0 / INFER_MAX_FPS):
                await asyncio.sleep(0); continue
            _phone_loop._last_infer_ts = now

            # run inference on full frame in thread
            try:
                results = await asyncio.to_thread(lambda: model.predict(source=frame, imgsz=IMG_SIZE, conf=CONF, device=DEVICE))
                res = results[0]
            except Exception as e:
                print("Phone inference error:", e); res=None

            detections=[]
            if res and hasattr(res, "boxes") and res.boxes is not None:
                for box in res.boxes:
                    try:
                        xyxy = box.xyxy.cpu().numpy().astype(int)[0].tolist()
                        confv = float(box.conf.cpu().numpy()); cls = int(box.cls.cpu().numpy())
                    except Exception:
                        xyxy = np.array(box.xyxy).astype(int)[0].tolist(); confv=float(getattr(box,'conf',0.0)); cls=int(getattr(box,'cls',0))
                    detections.append([int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]), int(cls), float(round(confv,3))])

            # draw boxes on a copy for MJPEG
            try:
                if detections:
                    fcopy = frame.copy()
                    for (x1,y1,x2,y2,cls,conf) in detections:
                        cv2.rectangle(fcopy, (x1,y1), (x2,y2), (0,255,0), 2)
                        cv2.putText(fcopy, f"{cls}:{conf:.2f}", (x1+3, max(12,y1+14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
                    _, enc2 = cv2.imencode('.jpg', cv2.resize(fcopy, (PREVIEW_OUT_W, PREVIEW_OUT_H)), [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY])
                    async with _latest_phone_jpeg_lock:
                        _latest_phone_jpeg = enc2.tobytes(); _latest_phone_event.set()
            except Exception:
                pass

            # non-blocking broadcast JSON
            try:
                asyncio.create_task(_broadcast_json_to_phone_clients({"boxes": detections, "frame_w": width, "frame_h": height, "ts": time.time()}))
            except Exception:
                pass

            # alert logic
            try:
                max_conf= max([b[5] for b in detections], default=0.0)
                _PHONE_ALERT_DEQUE.append(max_conf)
                if len(_PHONE_ALERT_DEQUE)==ALERT_FRAMES and all(c>=ALERT_CONF for c in _PHONE_ALERT_DEQUE):
                    if time.time() - _PHONE_LAST_ALERT_TS > ALERT_COOLDOWN:
                        _PHONE_LAST_ALERT_TS = time.time()
                        alert_payload = {"timestamp":datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),"max_conf":max_conf,"num_boxes":len(detections),"boxes":detections,"frame_w":width,"frame_h":height}
                        asyncio.create_task(_broadcast_json_to_phone_clients({"alert":True,"payload":alert_payload}))
                        # optionally save to DB
                        try: asyncio.create_task(insert_alert({"timestamp":alert_payload["timestamp"], "max_conf":max_conf, "num_boxes":len(detections), "boxes":detections}))
                        except: pass
            except Exception:
                pass

    finally:
        _phone_running=False
        try: adb.kill(); ff.kill()
        except: pass
        print("Phone stream stopped.")

class PhoneReq(BaseModel):
    width:int=PHONE_WIDTH; height:int=PHONE_HEIGHT; bitrate:str=PHONE_BITRATE

@app.post("/start_phone_adb")
async def start_phone_adb(req: PhoneReq):
    global _phone_task, _phone_running
    if _phone_running: return {"started":False,"reason":"already running"}
    _phone_task = asyncio.create_task(_phone_loop(width=req.width, height=req.height, bitrate=req.bitrate))
    await asyncio.sleep(0.6)
    return {"started": _phone_running}

@app.post("/stop_phone_adb")
async def stop_phone_adb():
    global _phone_running
    _phone_running=False
    return {"stopped": True}

@app.websocket("/ws_phone")
async def ws_phone(ws: WebSocket):
    await ws.accept()
    _phone_clients.add(ws)
    try:
        while True:
            await asyncio.sleep(0.2)
    except:
        pass
    finally:
        _phone_clients.discard(ws)
        try: await ws.close()
        except: pass

@app.get("/phone_preview")
async def phone_preview():
    boundary = b"--frame"
    async def gen():
        global _latest_phone_jpeg, _latest_phone_event
        while True:
            try:
                await asyncio.wait_for(_latest_phone_event.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            async with _latest_phone_jpeg_lock:
                jpg = _latest_phone_jpeg
                _latest_phone_event.clear()
            if jpg:
                yield (boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(1.0 / PREVIEW_MAX_FPS)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

# ----------------- Webcam WS (browser sends JPEG frames) -----------------
# For each websocket client we create a frame_queue and inference worker similar to the webcam flow used earlier.
async def inference_worker_ws(model, frame_queue: asyncio.Queue, result_queue: asyncio.Queue):
    while True:
        frame = await frame_queue.get()
        # drain to latest
        while not frame_queue.empty():
            try: frame = frame_queue.get_nowait()
            except asyncio.QueueEmpty: break

        # inference (run in thread)
        try:
            results = await asyncio.to_thread(lambda: model.predict(source=frame, imgsz=IMG_SIZE, conf=CONF, device=DEVICE))
            res = results[0] if isinstance(results, (list,tuple)) else results
        except Exception as e:
            await result_queue.put({"boxes":[],"error":str(e)}); continue

        detections=[]
        if hasattr(res,"boxes") and res.boxes is not None:
            for box in res.boxes:
                try:
                    xyxy = box.xyxy.cpu().numpy().astype(int)[0].tolist()
                    confv = float(box.conf.cpu().numpy()); cls = int(box.cls.cpu().numpy())
                except:
                    xyxy = np.array(box.xyxy).astype(int)[0].tolist(); confv=float(getattr(box,'conf',0.0)); cls=int(getattr(box,'cls',0))
                detections.append([int(xyxy[0]),int(xyxy[1]),int(xyxy[2]),int(xyxy[3]),int(cls),float(round(confv,3))])
        await result_queue.put({"boxes":detections,"ts":time.time()})

@app.websocket("/ws_webcam")
async def ws_webcam(ws: WebSocket):
    """
    Expects binary JPEG frames sent from browser (to save bandwidth send downsampled frames).
    Replies with JSON {"boxes":[...], "frame_w": w, "frame_h": h}
    Accepts text config messages like {"type":"config","alert_conf":0.6} (optional).
    """
    await ws.accept()
    frame_queue = asyncio.Queue(maxsize=2)
    result_queue = asyncio.Queue(maxsize=2)
    worker = asyncio.create_task(inference_worker_ws(model, frame_queue, result_queue))

    recent_max_conf = deque(maxlen=ALERT_FRAMES)
    last_alert_time = 0.0
    alert_conf = float(ALERT_CONF)

    # keep track of last frame dims
    last_w = 640; last_h = 360

    try:
        while True:
            msg = await ws.receive()
            # bytes => frame
            if msg.get("bytes") is not None:
                data = msg["bytes"]
                nparr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    await ws.send_text(json.dumps({"boxes":[],"frame_w":last_w,"frame_h":last_h}))
                    continue

                # update last dims (frame is likely already downsampled client-side)
                last_h, last_w = frame.shape[:2]

                # enqueue latest (non-blocking)
                try:
                    frame_queue.put_nowait(frame)
                except asyncio.QueueFull:
                    pass

                # try to get a result
                res = None
                try:
                    res = result_queue.get_nowait()
                except asyncio.QueueEmpty:
                    res = None

                if res is not None:
                    boxes = res.get("boxes", [])
                    # send JSON
                    await ws.send_text(json.dumps({"boxes": boxes, "frame_w": last_w, "frame_h": last_h, "ts": res.get("ts", time.time())}))
                    # alert debounce
                    max_conf=0.0
                    for b in boxes:
                        try:
                            if float(b[5])>max_conf: max_conf=float(b[5])
                        except: pass
                    recent_max_conf.append(max_conf)
                    should_alert = (len(recent_max_conf) == ALERT_FRAMES and all(c >= alert_conf for c in recent_max_conf))
                    now=time.time()
                    if should_alert and (now - last_alert_time >= ALERT_COOLDOWN):
                        last_alert_time = now
                        payload = {"timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "max_conf": float(max_conf), "num_boxes": int(len(boxes)), "boxes": boxes}
                        try:
                            asyncio.create_task(insert_alert(payload))
                        except: pass
                        try:
                            await ws.send_text(json.dumps({"alert": True, "payload": payload}))
                        except: pass
                else:
                    # no result yet
                    await ws.send_text(json.dumps({"boxes": [], "frame_w": last_w, "frame_h": last_h}))
            elif msg.get("text") is not None:
                txt = msg["text"]
                try:
                    obj = json.loads(txt)
                    if isinstance(obj, dict) and obj.get("type") == "config":
                        if "alert_conf" in obj:
                            try: alert_conf = float(obj["alert_conf"])
                            except: pass
                        # server acks
                        await ws.send_text(json.dumps({"config_ack": True, "alert_conf": alert_conf}))
                except Exception:
                    pass
            else:
                pass

    except Exception:
        pass
    finally:
        worker.cancel()
        try: await ws.close()
        except: pass

# alerts API
@app.get("/alerts")
async def alerts(limit: int = 50):
    rows = await get_recent_alerts(limit)
    return rows
