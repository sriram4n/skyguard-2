# server.py
# Unified FastAPI: phone MJPEG + phone WS + webcam WS (browser sends frames -> server runs YOLO -> returns JSON)
import io, json, os, sys, asyncio, time, sqlite3, struct, threading
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone

from typing import Set, Optional

from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np
import cv2
import torch
from ultralytics import YOLO

import zoom
import track
import evidence
import notify
import tuning
import phone

# ultralytics sets OMP_NUM_THREADS=1 when imported; inference is only fast
# here because torch is imported first. Make that explicit rather than
# leaving it to import order.
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

# --------------- CONFIG ----------------
# Everything is resolved against the folder holding this file, so the server
# works no matter which directory it was started from.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "best.pt"          # default, and the fallback
MODEL_CHOICE_PATH = BASE_DIR / "model.json" # remembers the pick across restarts
# Friendly names for the weights we know about. Any other .pt dropped into this
# folder is still offered, under its file name. All of these are single-class
# "drone" detectors, so they share every stage of the pipeline below.
KNOWN_MODELS = {
    "best.pt":         ("YOLOv8x", "most accurate, slowest"),
    "yolo11sDrone.pt": ("YOLO11s", "balanced"),
    "yolo11nDrone.pt": ("YOLO11n", "fastest, lightest"),
}
# IMG_SIZE, ZOOM_IMGSZ and INFER_MAX_FPS below are the values tuned for best.pt
# on a CPU. They are only the fallback now: tuning.py benchmarks whichever model
# is loaded and picks the live values (see PROFILE), giving smaller models and
# GPUs a larger input and a higher frame rate.
IMG_SIZE = 224            # model input
CONF = 0.35

# --- foveated second look ---------------------------------------------------
# One extra inference per cycle, spent on a small region cropped out of the
# full-resolution frame. See zoom.py for why the crop keeps the frame's aspect
# ratio and why the patrol grid is square.
ZOOM_ENABLED = True
# The zoom pass runs at a larger input than the wide pass. Measured on this
# machine: a 3x3 patrol reliably finds a 16px target at 320 but only a 22px one
# at 224, against 36px for the wide pass alone - and 320 costs about a tenth
# more than 224 on the small crop, not the half again it costs on a full frame.
ZOOM_IMGSZ = 320
ZOOM_CONF_LOW = 0.15      # re-inspect detections above this...
ZOOM_CONF_HIGH = 0.70     # ...and below this
ZOOM_PAD = 2.2            # crop at least this many times the detection's size
SWEEP_ENABLED = True      # patrol the frame when nothing was detected at all
SWEEP_GRID = 3            # NxN patrol tiles
SWEEP_OVERLAP = 0.15
SWEEP_CONF = 0.50         # a patrol-only find has no corroboration, so it needs more

# --- degenerate-detection rejection ------------------------------------------
# best.pt is a SINGLE-CLASS detector with no background class, so it answers
# "where is the drone?" rather than "is there one?". Shown a scene with no drone
# it frequently returns a box covering the whole frame.
#
# Size ALONE cannot reject those: a real drone at close range also fills the
# frame. Reconstructing a close approach from this project's own confirmed
# drones produced a genuine box at 99.6% of frame width - a hard area veto would
# have deleted it. What does separate them is confidence and how much sky sits
# behind them: degenerate boxes in this project's history top out at 0.806
# confidence with 8-38% sky, genuine large ones run 0.764+ with 69-93% sky.
#
# So a large box is not rejected, it is DEMOTED - it has to clear a higher bar.
LARGE_BOX_FRACTION = 0.55   # above this share of frame a box counts as "large"
LARGE_BOX_CONF = 0.75       # ...and must clear this confidence
LARGE_BOX_SKY = 0.50        # ...and have at least this much sky behind it
SKY_GATE = os.environ.get("SKYGUARD_SKY_GATE", "1") != "0"

# alerts
# Alerts are decided per tracked drone (track.py), by either of two rules:
#   strong     ALERT_FRAMES of its last 3 detections at ALERT_CONF or more;
#   sustained  seen in SUSTAIN_HITS of its last 8 cycles, a zoomed closer look
#              scored it SUSTAIN_ZOOM_CONF or more, and it moved. Small drones rarely
#              reach 0.65 even zoomed, so without this a drone the screen kept
#              boxing steadily never alerted.
ALERT_CONF = 0.65
ALERT_FRAMES = 2
ALERT_COOLDOWN = 5.0
SUSTAIN_HITS = 6
SUSTAIN_ZOOM_CONF = 0.55     # and it must have moved - see track.Tracker.alerting

# phone mirroring (capture itself lives in phone.py)
# Pages with WebCodecs get the phone's own H.264 and decode every frame. This
# JPEG stream is only the fallback for browsers without it.
PHONE_PREVIEW_FPS = 20
PHONE_PREVIEW_MAX_SIDE = 1280
PHONE_PREVIEW_QUALITY = 80

# inference throttle (server-side)
# A cycle is now two inferences - the wide pass plus one zoom pass - so it needs
# roughly twice the budget it used to.
INFER_MAX_FPS = 3.0     # how often to run YOLO per-source (approx)

DB_PATH = BASE_DIR / "alerts.db"

# 'cuda' when a GPU build of torch is installed, otherwise 'cpu'.
# Override with SKYGUARD_DEVICE=cpu to force CPU inference.
DEVICE = os.environ.get("SKYGUARD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# One inference at a time. A YOLO object is not safe to call from two threads
# at once (the phone and a webcam could), and the benchmark that tunes a newly
# selected model needs the machine to itself - measured while live detection
# competes for the CPU, it reads slow and picks a needlessly low resolution.
_predict_lock = threading.Lock()
# ---------------------------------------

# ----------------- model selection ------------------------------------------
def available_models():
    """Every .pt weight file in the project folder, known ones first."""
    order = list(KNOWN_MODELS)
    files = sorted(p.name for p in BASE_DIR.glob("*.pt") if p.is_file())
    files.sort(key=lambda n: (order.index(n) if n in order else len(order), n.lower()))
    out = []
    for name in files:
        label, note = KNOWN_MODELS.get(name, (Path(name).stem, ""))
        size_mb = round((BASE_DIR / name).stat().st_size / 1e6, 1)
        out.append({"file": name, "label": label, "note": note, "size_mb": size_mb})
    return out


def _saved_choice():
    try:
        name = json.loads(MODEL_CHOICE_PATH.read_text(encoding="utf-8")).get("file")
    except (OSError, ValueError, AttributeError):
        return None
    # only ever a bare file name in this folder - never a path
    if isinstance(name, str) and name == Path(name).name and (BASE_DIR / name).is_file():
        return name
    return None


def _save_choice(name: str):
    try:
        MODEL_CHOICE_PATH.write_text(json.dumps({"file": name}), encoding="utf-8")
    except OSError as exc:
        print(f"[model] could not remember the choice: {exc}", flush=True)


def _fallback_profile():
    return {"tier": "unknown", "device": "cuda" if str(DEVICE).startswith("cuda") else "cpu",
            "gpu": None, "imgsz": IMG_SIZE, "zoom_imgsz": ZOOM_IMGSZ,
            "infer_fps": INFER_MAX_FPS, "send_fps": int(INFER_MAX_FPS),
            "capture_w": 1280, "capture_h": 720, "cycle_ms": None, "tried": []}


def _load_weights(path: Path):
    """Load one weight file and tune for it.

    The benchmark in tuning.choose() doubles as the warm-up, so the first real
    frame isn't slow either. If tuning fails for any reason the model still
    loads, on the conservative best.pt settings.
    """
    loaded = YOLO(str(path))
    if getattr(loaded, "task", "detect") != "detect":
        raise ValueError(f"{path.name} is a '{loaded.task}' model, not a detector")
    try:
        # Live detection pauses for the second or two this takes; the video
        # itself keeps playing.
        with _predict_lock:
            profile = tuning.choose(loaded, DEVICE)
    except Exception as exc:
        print(f"[tuning] benchmark failed ({exc}); using the default settings", flush=True)
        profile = _fallback_profile()
    print(f"[tuning] {path.name}: {profile['imgsz']}px wide / {profile['zoom_imgsz']}px zoom, "
          f"{profile['infer_fps']} fps (cycle {profile['cycle_ms']}ms on {profile['device']}), "
          f"camera {profile['capture_w']}x{profile['capture_h']}", flush=True)
    return loaded, profile


# load model once
def load_model():
    global MODEL_NAME
    choice = _saved_choice()
    if choice and choice != MODEL_PATH.name:
        try:
            print(f"Loading YOLO model: {BASE_DIR / choice} (device: {DEVICE})", flush=True)
            loaded = _load_weights(BASE_DIR / choice)
            MODEL_NAME = choice
            print("Model loaded.", flush=True)
            return loaded
        except Exception as exc:
            print(f"[model] could not load {choice} ({exc}); falling back to "
                  f"{MODEL_PATH.name}", file=sys.stderr, flush=True)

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
    loaded = _load_weights(MODEL_PATH)
    MODEL_NAME = MODEL_PATH.name
    print("Model loaded.", flush=True)
    return loaded

def _gpu_note():
    """Say so when an NVIDIA GPU is sitting idle because torch can't use it."""
    gpu = tuning.nvidia_gpu()
    if gpu and not str(DEVICE).startswith("cuda"):
        return (f"{gpu} found, but this PyTorch build is CPU-only. Start SkyGuard "
                "with --gpu (python launcher.py --gpu) to use it.")
    return None

MODEL_NAME = MODEL_PATH.name
model, PROFILE = load_model()
PROFILE_VERSION = 1          # bumped on every switch, so open streams re-sync
_model_switch_lock = asyncio.Lock()
if _gpu_note():
    print("[tuning] " + _gpu_note(), flush=True)


def public_profile():
    """What the pages are told: the active model and how it is being driven."""
    label = KNOWN_MODELS.get(MODEL_NAME, (Path(MODEL_NAME).stem, ""))[0]
    return {**PROFILE, "model": MODEL_NAME, "label": label,
            "version": PROFILE_VERSION, "gpu_note": _gpu_note()}


async def switch_model(name: str):
    """Swap the live detector for another weight file.

    The new weights are loaded and warmed up off the event loop while the old
    model keeps serving frames; only then is the reference swapped. detect()
    reads the global at call time, so the phone loop, every webcam socket and
    the zoom pass all pick up the new model on their very next frame - the same
    pipeline, thresholds, filters and alerting as before.

    The model, its tuned profile and the version are swapped together, so no
    frame ever runs one model at another model's resolution. If a stream is
    running while the benchmark does, the two share the CPU and the benchmark
    reads slow - which errs toward a lower frame rate, the safe side.
    """
    global model, MODEL_NAME, PROFILE, PROFILE_VERSION
    if name not in {m["file"] for m in available_models()}:
        raise HTTPException(status_code=404, detail=f"No model named {name!r}.")
    async with _model_switch_lock:
        if name == MODEL_NAME:
            return
        print(f"[model] switching {MODEL_NAME} -> {name}", flush=True)
        started = time.time()
        try:
            loaded, profile = await asyncio.to_thread(_load_weights, BASE_DIR / name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not load {name}: {exc}")
        model, MODEL_NAME, PROFILE = loaded, name, profile
        PROFILE_VERSION += 1
        _save_choice(name)
        _phone_text({"profile": public_profile()})   # webcam pages re-sync on their next frame
        print(f"[model] now using {name} ({time.time() - started:.1f}s)", flush=True)

# ----------------- detection ------------------------------------------------
def _boxes_from(res, min_conf=0.0):
    """Detections as [x1, y1, x2, y2, cls, conf].

    Pulls the whole batch across in one transfer; the previous code did a
    separate .cpu() call for every single box.
    """
    out = []
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return out
    data = boxes.data
    data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    for row in data:
        conf = float(row[4])
        if conf < min_conf:
            continue
        out.append([int(row[0]), int(row[1]), int(row[2]), int(row[3]),
                    int(row[5]) if len(row) > 5 else 0, round(conf, 3)])
    return out


def sky_fraction(patch):
    """Roughly how much of a patch looks like sky.

    Drones are seen against sky; the whole-frame false positives in this
    project's history were all indoor scenes. Measured on the saved snapshots:
    genuine 0.69-0.93, degenerate 0.08-0.38. Runs on a 48x48 downsample so it
    costs ~0.2ms, and only ever runs on a box already flagged as large.
    """
    if patch is None or patch.size == 0:
        return 0.0
    small = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blueish = (hue >= 90) & (hue <= 135) & (sat > 40) & (val > 90)
    bright_flat = (sat < 60) & (val > 160)          # overcast / blown-out sky
    return float(np.count_nonzero(blueish | bright_flat)) / (48 * 48)


def demote_large(dets, frame, width, height):
    """Hold large boxes to a higher standard rather than rejecting them outright.

    Applied per box, not per frame: one result can hold a real drone AND a
    degenerate box at once - alert 148 in the saved history had a genuine drone
    at 15% of frame beside a 95% box, and only the second should go.

    Returns (kept, suppressed). Nothing is dropped silently - every suppression
    is logged and reported, because a filter whose mistakes are invisible cannot
    be measured.
    """
    total = float(max(width * height, 1))
    kept, suppressed = [], []
    for d in dets:
        fraction = ((d[2] - d[0]) * (d[3] - d[1])) / total
        if fraction <= LARGE_BOX_FRACTION:
            kept.append(d)
            continue

        conf = float(d[5])
        sky = 1.0
        if SKY_GATE and frame is not None:
            x1 = max(0, min(int(d[0]), width - 1))
            y1 = max(0, min(int(d[1]), height - 1))
            x2 = max(x1 + 1, min(int(d[2]), width))
            y2 = max(y1 + 1, min(int(d[3]), height))
            sky = sky_fraction(frame[y1:y2, x1:x2])

        # EITHER is enough, not both. Measured on reconstructed close approaches:
        # a genuine drone filling the frame scores only 0.51-0.58 confidence
        # (upscaling a distant target costs sharpness) but sits on 0.55-0.78 sky,
        # while the indoor false positives have 0.11-0.40 sky. Requiring both
        # would suppress every real close-range drone.
        if conf >= LARGE_BOX_CONF or sky >= LARGE_BOX_SKY:
            kept.append(d)
        elif conf >= CONF:
            reason = "indoor-scene" if sky < LARGE_BOX_SKY else "low-confidence"
            suppressed.append(list(d) + [reason])
            print(f"[filter] suppressed a {fraction:.0%}-of-frame box "
                  f"conf={conf:.2f} sky={sky:.2f} ({reason})", flush=True)
        # Below CONF a box was never going to be shown - detection now runs
        # lower so the tracker can keep small drones alive - so dropping one
        # here is not news and is not reported.
    return kept, suppressed


async def detect(frame, imgsz=None, conf=CONF):
    """One inference, off the event loop.

    verbose=False matters: without it ultralytics prints a line for every single
    frame, which on a 3 fps stream is a line every third of a second.
    """
    size = imgsz or PROFILE["imgsz"]
    def _run():
        with _predict_lock:
            return model.predict(source=frame, imgsz=size, conf=conf,
                                 device=DEVICE, verbose=False)
    results = await asyncio.to_thread(_run)
    res = results[0] if isinstance(results, (list, tuple)) else results
    return _boxes_from(res)


async def zoom_pass(frame, dets, planner, source="", tracks=()):
    """Take a closer look at one region of ``frame``.

    Returns the merged detections and a small dict describing what happened, so
    the browser can be told about it later. Exactly one extra inference, always,
    so the cost of a cycle stays predictable.
    """
    if not ZOOM_ENABLED or planner is None or frame is None:
        return dets, None
    height, width = frame.shape[:2]
    profile = PROFILE
    # The crop is sized to the zoom input, so the planner has to follow the
    # profile when the model (and with it the zoom size) changes.
    planner.target_w = profile["zoom_imgsz"]
    picked = planner.next_roi(dets, width, height, tracks)
    if picked is None:
        return dets, None

    rect, reason = picked
    x1, y1, x2, y2 = rect
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return dets, None

    started = time.time()
    # A patrol find stands alone, so it has to clear a higher bar. A follow or
    # weak look is checking something already seen, so a low score still
    # counts - it can keep a track alive but never start one (track.py).
    floor = SWEEP_CONF if reason == "patrol" else track.KEEP_CONF
    found = await detect(crop, imgsz=profile["zoom_imgsz"], conf=floor)
    mapped = zoom.map_back(found, rect, crop.shape[1], crop.shape[0])
    merged = zoom.merge(dets, mapped)

    gain = zoom.detail_gain(x2 - x1, width, profile["imgsz"], profile["zoom_imgsz"])
    info = {
        "rect": [x1, y1, x2, y2],
        "reason": reason,
        "gain": round(gain, 1),
        "found": len(mapped),
        "new": len(merged) - len(dets),
        "ms": int((time.time() - started) * 1000),
        "found_boxes": mapped,
    }
    if info["new"] > 0 and max(d[5] for d in mapped) >= CONF:
        best = max(d[5] for d in mapped)
        print(f"[{source}] zoom {reason} {gain:.1f}x -> {info['new']} new "
              f"(conf {best:.2f}, {info['ms']}ms)", flush=True)
    return merged, info


def _maybe_email(alert: dict, snapshot):
    """Send one alert email, if email alerts are armed.

    notify.claim() disarms before we send, so two sources alerting at the same
    moment cannot both get through. The send itself happens on a worker thread
    - SMTP can take seconds and must never hold up detection - and a failure
    puts the arming back rather than silently swallowing it.
    """
    try:
        if not notify.claim():
            return
    except Exception:
        return

    async def _run():
        try:
            await asyncio.to_thread(notify.send_alert, alert, snapshot)
            print("[notify] emailed alert ({:.0%}) - now disarmed".format(
                alert.get("max_conf") or 0.0), flush=True)
        except Exception as exc:
            notify.rearm(str(exc))
            print("[notify] email failed, staying armed: {}".format(exc), flush=True)

    try:
        asyncio.create_task(_run())
    except Exception:
        notify.rearm("could not schedule the send")


class DetectionPipeline:
    """Everything one video source carries between frames: its zoom planner
    (and patrol position), its tracker, and its alert timing. The phone stream
    has one; every webcam connection has its own.

    One call to process() is one cycle: the wide pass, one zoom pass, the
    large-box filter, the tracker, and the alert decision. It has no side
    effects - raise_alert() does the saving and sending - so it can be tested
    on its own.
    """

    def __init__(self, source: str, clock=time.time):
        self.source = source
        self.clock = clock
        self.planner = zoom.ZoomPlanner(
            target_w=ZOOM_IMGSZ, pad=ZOOM_PAD,
            conf_low=ZOOM_CONF_LOW, conf_high=ZOOM_CONF_HIGH,
            grid=SWEEP_GRID, overlap=SWEEP_OVERLAP, patrol=SWEEP_ENABLED,
        )
        self.tracker = track.Tracker()
        self.alert_conf = ALERT_CONF
        self._last_alert = float("-inf")
        self._size = None

    def reset(self) -> None:
        self.planner.reset()
        self.tracker.reset()

    async def process(self, frame) -> dict:
        height, width = frame.shape[:2]
        if self._size != (width, height):
            self._size = (width, height)
            self.reset()        # rotated or resized: old positions mean nothing
        # Low threshold on purpose: weak detections can only extend tracks.
        dets = await detect(frame, conf=track.KEEP_CONF)
        dets, zoom_info = await zoom_pass(frame, dets, self.planner, self.source,
                                          self.tracker.tracks)
        # After the merge, in frame coordinates - a zoom result mapped back can
        # itself be a whole-frame box.
        dets, suppressed = demote_large(dets, frame, width, height)
        now = self.clock()
        zi = zoom_info or {}
        self.tracker.update(dets, now, zi.get("found_boxes", ()), zi.get("rect"),
                            zoom_checks=zi.get("reason") in ("follow", "weak"))
        boxes = self.tracker.visible(now)

        alert = None
        hit = self.tracker.alerting(now, self.alert_conf, ALERT_FRAMES,
                                    SUSTAIN_HITS, SUSTAIN_ZOOM_CONF)
        if hit is not None and now - self._last_alert > ALERT_COOLDOWN:
            self._last_alert = now
            hit_track, rule = hit
            # its best recent score, not this cycle's: a steadily tracked
            # drone may be on a weak detection at the moment it qualifies
            best = max(max(hit_track.history), hit_track.zoom_conf)
            alert = {"boxes": boxes, "max_conf": round(best, 3),
                     "track": hit_track.id, "rule": rule}
        return {"boxes": boxes, "frame_w": width, "frame_h": height,
                "zoom": zoom_info, "suppressed": suppressed, "alert": alert}


async def raise_alert(source: str, frame, alert: dict) -> dict:
    """Save, log and (if armed) email one alert. Returns the page payload."""
    snapshot = await asyncio.to_thread(evidence.save_snapshot, frame, alert["boxes"],
                                       source, alert["max_conf"])
    height, width = frame.shape[:2]
    payload = {"timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
               "max_conf": alert["max_conf"], "num_boxes": len(alert["boxes"]),
               "boxes": alert["boxes"], "frame_w": width, "frame_h": height,
               "snapshot": snapshot, "rule": alert["rule"]}
    print(f"[{source}] ALERT drone #{alert['track']} at {alert['max_conf']:.0%} "
          f"({alert['rule']})", flush=True)
    try:
        asyncio.create_task(insert_alert({**payload, "source": source}))
        asyncio.create_task(enforce_log_limit())
    except Exception:
        pass
    _maybe_email({**payload, "source": source}, snapshot)
    return payload


def _delete_alert_rows(snapshots: list) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.executemany("DELETE FROM alerts WHERE snapshot = ?", [(s,) for s in snapshots])
    conn.commit()
    conn.close()


async def enforce_log_limit() -> None:
    """Keep logs/ within the storage limit. A deleted capture takes its log
    entry with it, so the logs page never shows a broken image."""
    try:
        removed = await asyncio.to_thread(evidence.prune)
        if removed:
            await asyncio.to_thread(_delete_alert_rows, removed)
    except Exception as exc:
        print(f"[logs] could not apply the storage limit: {exc}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    await init_db()
    await enforce_log_limit()
    yield
    if phone_stream.running:
        await asyncio.to_thread(phone_stream.stop)   # restores the phone's settings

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
    # additive migration: the alerts.db already in this project predates these
    # two columns, so ALTER TABLE rather than assume a fresh database.
    existing_cols = {row[1] for row in c.execute("PRAGMA table_info(alerts)")}
    if "snapshot" not in existing_cols:
        c.execute("ALTER TABLE alerts ADD COLUMN snapshot TEXT")
    if "source" not in existing_cols:
        c.execute("ALTER TABLE alerts ADD COLUMN source TEXT")
    conn.commit()
    conn.close()
async def init_db():
    await asyncio.to_thread(_init_db_sync)
async def insert_alert(payload: dict):
    def _ins(p):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO alerts (ts, max_conf, num_boxes, boxes_json, snapshot, source) VALUES (?,?,?,?,?,?)",
                  (p.get("timestamp"), p.get("max_conf"), p.get("num_boxes"), json.dumps(p.get("boxes", [])),
                   p.get("snapshot"), p.get("source")))
        conn.commit(); conn.close()
    await asyncio.to_thread(_ins, payload)
def _get_recent_alerts_sync(limit: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, ts, max_conf, num_boxes, boxes_json, snapshot, source FROM alerts ORDER BY id DESC LIMIT ?", (limit,))
    rows = c.fetchall(); conn.close()
    out = []
    for r in rows:
        out.append({"id": r[0], "timestamp": r[1], "max_conf": r[2], "num_boxes": r[3],
                     "boxes": json.loads(r[4]) if r[4] else [], "snapshot": r[5], "source": r[6]})
    return out
async def get_recent_alerts(limit: int = 50):
    return await asyncio.to_thread(_get_recent_alerts_sync, limit)

# ----------------- Phone (USB mirroring via scrcpy) ---------------------------
# phone.py keeps the phone mirrored on its own thread and decodes every frame.
# This side does three independent things with that, so none can hold up
# another - the old loop did all of them in one sequence, which is where the
# ever-growing lag came from:
#   1. forwards the phone's H.264 packets to each open page, which decodes them
#      itself (WebCodecs): full frame rate, and next to no CPU here;
#   2. runs detection on the newest frame at the tuned rate, skipping the rest;
#   3. serves /phone_preview, a JPEG fallback for browsers without WebCodecs.
_loop: Optional[asyncio.AbstractEventLoop] = None
_phone_clients: Set["_PhoneClient"] = set()
_phone_ctl_lock = asyncio.Lock()
_phone_detector_task: Optional[asyncio.Task] = None
_phone_config = b""            # latest SPS/PPS, re-sent to any page that skips ahead
_PACKET_KIND = {"config": 0, "key": 1, "delta": 2}


class _PhoneClient:
    """One open phone page.

    Everything to it goes through a bounded queue. A page that falls behind
    (a slow machine, a background tab) has its backlog thrown away and resumes
    at the next key frame - at most two seconds away - instead of drifting
    further and further behind live.
    """

    def __init__(self, ws: WebSocket, video: bool):
        self.ws = ws
        self.video = video
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=120)
        self.need_key = True

    def _put(self, item) -> bool:
        try:
            self.queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            while not self.queue.empty():
                self.queue.get_nowait()
            self.need_key = True
            return False

    def text(self, payload: dict) -> None:
        self._put(json.dumps(payload))

    def packet(self, kind: str, pts: int, data: bytes) -> None:
        if not self.video:
            return
        if kind == "config":
            self.need_key = True        # sent with the key frame that follows
            return
        if self.need_key:
            if kind != "key":
                return
            if _phone_config:
                self._put(_wire("config", 0, _phone_config))
            self.need_key = False
        self._put(_wire(kind, pts, data))


def _wire(kind: str, pts: int, data: bytes) -> bytes:
    # 1 byte kind, 8 bytes pts, then the packet as it came from the phone
    return bytes([_PACKET_KIND[kind]]) + struct.pack(">Q", pts) + data


def _phone_text(payload: dict) -> None:
    for client in list(_phone_clients):
        client.text(payload)


def _dispatch_phone_event(kind: str, payload) -> None:
    """Runs on the event loop, fed by phone.py's thread."""
    global _phone_config
    if kind == "packet":
        pkind, pts, data = payload
        if pkind == "config":
            if data == _phone_config:
                return                  # repeated, unchanged: nothing to re-sync
            _phone_config = data
        for client in list(_phone_clients):
            client.packet(pkind, pts, data)
    elif kind == "status":
        if payload.get("state") != "streaming":
            _phone_text({"boxes": [], "frame_w": 0, "frame_h": 0})
        _phone_text({"status": payload})


def _on_phone_event(kind: str, payload) -> None:
    loop = _loop
    if loop is not None and not loop.is_closed():
        loop.call_soon_threadsafe(_dispatch_phone_event, kind, payload)


phone_stream = phone.PhoneStream(_on_phone_event)


async def _phone_detector():
    """Detection on the phone stream: newest frame only, at the tuned rate."""
    pipeline = DetectionPipeline("phone")
    last_seq = -1
    while phone_stream.running:
        frame, seq = phone_stream.latest_frame()
        if frame is None or seq == last_seq:
            await asyncio.sleep(0.03)
            continue
        last_seq = seq
        started = time.time()
        try:
            img = await asyncio.to_thread(frame.to_ndarray, format="bgr24")
            result = await pipeline.process(img)
        except Exception as exc:
            print("Phone inference error:", exc, flush=True)
            await asyncio.sleep(0.5)
            continue

        _phone_text({"boxes": result["boxes"], "frame_w": result["frame_w"],
                     "frame_h": result["frame_h"], "ts": time.time(),
                     "zoom": result["zoom"], "suppressed": result["suppressed"],
                     "infer_ms": int((time.time() - started) * 1000)})
        if result["alert"]:
            try:
                payload = await raise_alert("phone", img, result["alert"])
                _phone_text({"alert": True, "payload": payload})
            except Exception as exc:
                print("Phone alert error:", exc, flush=True)

        wait = (1.0 / PROFILE["infer_fps"]) - (time.time() - started)
        if wait > 0:
            await asyncio.sleep(wait)


@app.post("/start_phone_adb")
async def start_phone_adb():
    global _phone_detector_task
    async with _phone_ctl_lock:
        # A faster detector (a GPU) can use a faster stream.
        phone_stream.start(max_fps=60 if PROFILE["device"] == "cuda" else 30)
        if _phone_detector_task is None or _phone_detector_task.done():
            _phone_detector_task = asyncio.create_task(_phone_detector())
    return {"started": True, "status": phone_stream.status()}


@app.post("/stop_phone_adb")
async def stop_phone_adb():
    global _phone_detector_task
    async with _phone_ctl_lock:
        await asyncio.to_thread(phone_stream.stop)
        if _phone_detector_task:
            _phone_detector_task.cancel()
            _phone_detector_task = None
    return {"stopped": True, "status": phone_stream.status()}


@app.get("/api/phone")
async def phone_status():
    return phone_stream.status()


@app.websocket("/ws_phone")
async def ws_phone(ws: WebSocket):
    """Status, detections and alerts as JSON text; with ?video=h264, the
    phone's video too, as binary messages (see _wire)."""
    await ws.accept()
    client = _PhoneClient(ws, video=ws.query_params.get("video") == "h264")
    # what a new page needs to show a picture straight away
    client.text({"status": phone_stream.status()})
    client.text({"profile": public_profile()})
    if client.video:
        for kind, pts, data in phone_stream.replay():
            client.packet(kind, pts, data)
    _phone_clients.add(client)

    async def drain_incoming():
        while True:
            await ws.receive_text()      # nothing is expected; this notices the close

    reader = asyncio.create_task(drain_incoming())
    try:
        while not reader.done():
            getter = asyncio.create_task(client.queue.get())
            done, _ = await asyncio.wait({getter, reader}, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                getter.cancel()
                break
            item = getter.result()
            if isinstance(item, bytes):
                await ws.send_bytes(item)
            else:
                await ws.send_text(item)
    except Exception:
        pass
    finally:
        _phone_clients.discard(client)
        reader.cancel()
        try: await ws.close()
        except Exception: pass


def _frame_jpeg(frame) -> bytes:
    w, h = frame.width, frame.height
    scale = min(1.0, PHONE_PREVIEW_MAX_SIDE / max(w, h))
    # scale while converting, in one swscale pass
    img = frame.reformat(width=int(w * scale) // 2 * 2, height=int(h * scale) // 2 * 2,
                         format="bgr24").to_ndarray()
    _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), PHONE_PREVIEW_QUALITY])
    return enc.tobytes()


@app.get("/phone_preview")
async def phone_preview():
    """JPEG fallback for browsers without WebCodecs. Encodes only while someone
    is watching, and only frames that are new."""
    boundary = b"--frame"
    async def gen():
        last_seq = -1
        while True:
            frame, seq = phone_stream.latest_frame()
            if frame is None or seq == last_seq:
                await asyncio.sleep(0.02)
                continue
            last_seq = seq
            started = time.time()
            jpg = await asyncio.to_thread(_frame_jpeg, frame)
            yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            wait = (1.0 / PHONE_PREVIEW_FPS) - (time.time() - started)
            if wait > 0:
                await asyncio.sleep(wait)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

# ----------------- Webcam WS (browser sends JPEG frames) -----------------
# For each websocket client we create a frame_queue and inference worker similar to the webcam flow used earlier.
async def inference_worker_ws(pipeline: "DetectionPipeline", frame_queue: asyncio.Queue,
                              result_queue: asyncio.Queue):
    # One pipeline per connection, so each browser keeps its own tracks and
    # patrol position.
    last_cycle = 0.0
    while True:
        # Hold to the tuned rate. The page is told to send at this rate anyway,
        # but a page set to send faster must not push the CPU past its budget.
        wait = (1.0 / PROFILE["infer_fps"]) - (time.time() - last_cycle)
        if wait > 0:
            await asyncio.sleep(wait)
        frame = await frame_queue.get()
        # drain to latest
        while not frame_queue.empty():
            try: frame = frame_queue.get_nowait()
            except asyncio.QueueEmpty: break
        last_cycle = time.time()

        try:
            result = await pipeline.process(frame)
            if result["alert"]:
                result["alert_payload"] = await raise_alert("webcam", frame, result["alert"])
        except Exception as e:
            await result_queue.put({"boxes": [], "error": str(e), "ts": time.time()}); continue
        result["ts"] = time.time()
        await result_queue.put(result)

@app.websocket("/ws_webcam")
async def ws_webcam(ws: WebSocket):
    """
    Expects binary JPEG frames sent from browser (to save bandwidth send downsampled frames).
    Replies with JSON {"boxes":[...], "frame_w": w, "frame_h": h}
    Accepts text config messages like {"type":"config","alert_conf":0.6} (optional).
    """
    await ws.accept()
    # Tell the page what rate and camera resolution suit the loaded model, and
    # tell it again whenever the model is switched while it is connected.
    sent_version = PROFILE_VERSION
    try:
        await ws.send_text(json.dumps({"profile": public_profile()}))
    except Exception:
        pass
    frame_queue = asyncio.Queue(maxsize=2)
    result_queue = asyncio.Queue(maxsize=2)
    pipeline = DetectionPipeline("webcam")
    worker = asyncio.create_task(inference_worker_ws(pipeline, frame_queue, result_queue))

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

                if sent_version != PROFILE_VERSION:
                    sent_version = PROFILE_VERSION
                    await ws.send_text(json.dumps({"profile": public_profile()}))

                if res is not None:
                    # the result's own size: the boxes are in its coordinates
                    await ws.send_text(json.dumps({
                        "boxes": res.get("boxes", []),
                        "frame_w": res.get("frame_w", last_w), "frame_h": res.get("frame_h", last_h),
                        "ts": res["ts"], "zoom": res.get("zoom"),
                        "suppressed": res.get("suppressed", [])}))
                    if res.get("alert_payload"):
                        await ws.send_text(json.dumps({"alert": True, "payload": res["alert_payload"]}))
                else:
                    # no result yet
                    await ws.send_text(json.dumps({"boxes": [], "frame_w": last_w, "frame_h": last_h}))
            elif msg.get("text") is not None:
                txt = msg["text"]
                try:
                    obj = json.loads(txt)
                    if isinstance(obj, dict) and obj.get("type") == "config":
                        if "alert_conf" in obj:
                            # A client may raise the bar but never lower it. The
                            # page used to send 0.60, silently overriding the
                            # server's 0.65 - which is why alerts fired at 0.61.
                            try: pipeline.alert_conf = max(float(ALERT_CONF), float(obj["alert_conf"]))
                            except: pass
                        # server acks
                        await ws.send_text(json.dumps({"config_ack": True, "alert_conf": pipeline.alert_conf}))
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


# ----------------- detection logs (saved snapshots) -------------------------
@app.get("/logs/img/{relpath:path}")
async def logs_image(relpath: str):
    path = evidence.resolve(relpath)
    if path is None:
        raise HTTPException(status_code=404, detail="no such snapshot")
    return FileResponse(path, media_type="image/jpeg")


def _logs_html(rows: list, source: str, limit: int, storage: dict) -> str:
    import html as _html

    def tab(label, value):
        active = ' style="background:rgba(63,185,255,.18);border-color:#3fb9ff;color:#cdeaff"' if source == value else ""
        href = f"/logs?limit={limit}" + (f"&source={value}" if value else "")
        return f'<a class="tab" href="{href}"{active}>{label}</a>'

    def card(r):
        conf = r["max_conf"] or 0
        conf_pct = f"{conf * 100:.0f}%"
        conf_colour = "#7CFC00" if conf >= 0.85 else "#FFD54F" if conf >= 0.7 else "#FF8A65"
        src = _html.escape(r.get("source") or "legacy")
        when = _html.escape(r.get("timestamp") or "")
        boxes = r.get("num_boxes", 0)
        if r.get("snapshot"):
            img_url = "/logs/img/" + r["snapshot"]
            media = ('<a href="' + img_url + '" target="_blank"><img src="' + img_url
                     + '" loading="lazy" alt="detection snapshot" onerror="this.parentNode.outerHTML='
                     + "'<div class=noimg>image no longer on disk</div>'" + '"></a>')
        else:
            media = '<div class="noimg">no image saved<br><span>(from before snapshots were added)</span></div>'
        parts = [
            '<div class="card">',
            media,
            '<div class="meta">',
            '<span class="badge" style="background:' + conf_colour + '">' + conf_pct + '</span>',
            '<span class="src">' + src + '</span>',
            '<span class="boxes">' + str(boxes) + (' box' if boxes == 1 else ' boxes') + '</span>',
            '</div>',
            '<div class="when">' + when + '</div>',
            '</div>',
        ]
        return "".join(parts)

    body = "".join(card(r) for r in rows) if rows else (
        '<p class="empty">No detections logged yet. Run phone or webcam mode '
        'and let something trigger an alert.</p>'
    )

    style = (
        ':root { --glass-bg: rgba(255,255,255,0.05); --glass-border: rgb(24,29,34); --text-muted:#aaa; } '
        'body { background:#111; color:#eee; font-family: Arial, Helvetica, sans-serif; margin:0; padding:24px; } '
        'h1 { margin:0 0 4px; font-size:22px; } '
        '.sub { color:var(--text-muted); font-size:13px; margin-bottom:18px; } '
        '.sub a { color:#9ec4ff; text-decoration:none; } '
        '.tabs { display:flex; gap:8px; margin-bottom:20px; flex-wrap:wrap; } '
        '.tab { padding:8px 14px; border-radius:8px; background:var(--glass-bg); border:1px solid var(--glass-border); '
        'color:#fff; text-decoration:none; font-size:13px; font-weight:600; } '
        '.tab:hover { background:rgba(255,255,255,0.1); } '
        '.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(240px, 1fr)); gap:16px; } '
        '.card { background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:10px; '
        'overflow:hidden; box-shadow:0 2px 10px rgba(0,0,0,0.4); } '
        '.card img { width:100%; height:160px; object-fit:cover; display:block; background:#000; } '
        '.noimg { width:100%; height:160px; display:flex; align-items:center; justify-content:center; text-align:center; '
        'color:var(--text-muted); font-size:12px; padding:10px; box-sizing:border-box; } '
        '.noimg span { font-size:11px; opacity:0.7; } '
        '.meta { display:flex; align-items:center; gap:8px; padding:10px 12px 4px; flex-wrap:wrap; } '
        '.badge { padding:3px 9px; border-radius:999px; font-weight:800; font-size:12px; color:#000; } '
        '.src { text-transform:uppercase; font-size:11px; font-weight:700; letter-spacing:0.5px; color:#9ec4ff; } '
        '.boxes { font-size:12px; color:var(--text-muted); margin-left:auto; } '
        '.when { padding:2px 12px 12px; font-size:12px; color:var(--text-muted); } '
        '.empty { color:var(--text-muted); }'
    )

    used_mb = storage["bytes"] / (1024 * 1024)
    header = (
        '<h1>Detection Logs</h1>'
        '<div class="sub"><a href="/">&larr; Home</a> &middot; ' + str(len(rows)) + ' shown, newest first '
        '&middot; each alert is saved as an annotated JPEG under <code>logs/</code><br>'
        + f'{storage["files"]} captures using {used_mb:.0f} MB of {storage["max_mb"]} MB '
        '&middot; past the limit the oldest are deleted (change it in Settings on the home page)</div>'
    )
    tabs = '<div class="tabs">' + tab("All", "") + tab("Phone", "phone") + tab("Webcam", "webcam") + '</div>'

    return (
        '<!doctype html><html><head><meta charset="utf-8"/>'
        '<title>Detection Logs \u2014 SkyGuard</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1"/>'
        '<style>' + style + '</style></head><body>'
        + header + tabs + '<div class="grid">' + body + '</div>'
        '</body></html>'
    )


@app.get("/logs", response_class=HTMLResponse)
async def logs_page(limit: int = 60, source: str = ""):
    limit = max(1, min(limit, 300))
    rows = await get_recent_alerts(limit)
    if source in ("phone", "webcam"):
        rows = [r for r in rows if r.get("source") == source]
    storage = await asyncio.to_thread(evidence.usage)
    return HTMLResponse(_logs_html(rows, source, limit, storage))


class LogLimit(BaseModel):
    max_mb: int


@app.get("/api/logs/storage")
async def logs_storage():
    return await asyncio.to_thread(evidence.usage)


@app.post("/api/logs/storage")
async def logs_storage_set(request: Request, body: LogLimit):
    _require_local(request)
    try:
        removed = await asyncio.to_thread(evidence.set_limit_mb, body.max_mb)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if removed:
        await asyncio.to_thread(_delete_alert_rows, removed)
    return await asyncio.to_thread(evidence.usage)


# ----------------- email alerts ---------------------------------------------
def _require_local(request: Request) -> None:
    """Settings are localhost-only.

    The server binds 0.0.0.0 by default so a phone on the same wifi can reach
    the video pages. Without this guard, anyone on that network could change who
    receives the alert emails or fire test messages. The dashboard is used on
    the machine running SkyGuard, so this costs nothing.
    """
    host = (request.client.host if request.client else "") or ""
    if host not in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"):
        raise HTTPException(
            status_code=403,
            detail="Settings can only be changed from the computer running SkyGuard.",
        )


# ----------------- model selection API ---------------------------------------
class ModelRequest(BaseModel):
    file: str


@app.get("/api/model")
async def model_get():
    return {"current": MODEL_NAME, "models": available_models(), "profile": public_profile()}


@app.post("/api/model")
async def model_set(request: Request, body: ModelRequest):
    # Localhost-only, like the email settings: anyone on the wifi could
    # otherwise swap the detector out from under you.
    _require_local(request)
    await switch_model(body.file)
    return {"current": MODEL_NAME, "models": available_models(), "profile": public_profile()}


class NotifySettings(BaseModel):
    enabled: Optional[bool] = None
    recipients: Optional[list] = None
    smtp_host: Optional[str] = None
    smtp_port: Optional[int] = None
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None
    from_name: Optional[str] = None


class ArmRequest(BaseModel):
    armed: bool = True


@app.get("/settings", response_class=FileResponse)
async def settings_page():
    return FileResponse(STATIC_DIR / "settings.html")


@app.get("/api/notify")
async def notify_get(request: Request):
    _require_local(request)
    return notify.public_config()


@app.post("/api/notify")
async def notify_set(request: Request, body: NotifySettings):
    _require_local(request)
    changes = {k: v for k, v in body.model_dump().items() if v is not None}
    return notify.update(changes)


@app.post("/api/notify/arm")
async def notify_arm(request: Request, body: ArmRequest):
    _require_local(request)
    cfg = notify.public_config()
    if body.armed and not cfg.get("configured"):
        raise HTTPException(
            status_code=400,
            detail="Add a recipient and your SMTP details before arming.",
        )
    return notify.set_armed(body.armed)


@app.post("/api/notify/test")
async def notify_test(request: Request):
    _require_local(request)
    try:
        await asyncio.to_thread(notify.send_test)
    except Exception as exc:
        # the real SMTP error is far more useful than a generic failure
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
    return {"ok": True, "config": notify.public_config()}
