# tuning.py
# Decide how hard to drive the detector on THIS machine with THIS model: the
# input resolution of the wide and zoom passes, the inference rate, the rate the
# browser should send frames at, and the camera resolution to ask for.
#
# A smaller model is cheaper per pixel, so it gets a larger input - that is what
# lets YOLO11n see a drone a few pixels across that YOLOv8x at 224 would miss.
# But "cheaper" depends on the hardware, so every choice is checked against a
# short benchmark rather than trusted from a table.

import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Rough size classes, by parameter count. YOLOv8x is 68M, YOLO11s 9.4M,
# YOLO11n 2.6M - the boundaries sit well clear of all three.
def model_tier(params: int) -> str:
    if params >= 30_000_000:
        return "large"
    if params >= 5_000_000:
        return "medium"
    return "small"


# (wide imgsz, zoom imgsz) candidates, highest resolution first. The first one
# the benchmark says can hold MIN_FPS wins. Every size is a multiple of 32, and
# nothing goes past 640 - all three models were trained at 640.
#
# CPU/large keeps the original 224/320: that pair was measured and tuned for
# best.pt on this project (see the zoom notes in server.py).
LADDERS: Dict[Tuple[str, str], List[Tuple[int, int]]] = {
    ("cpu", "large"):   [(224, 320)],
    ("cpu", "medium"):  [(640, 640), (512, 576), (416, 480), (320, 416), (224, 320)],
    ("cpu", "small"):   [(640, 640), (512, 576), (416, 480), (320, 416), (224, 320)],
    ("cuda", "large"):  [(640, 640), (512, 576), (416, 480), (320, 416), (224, 320)],
    ("cuda", "medium"): [(640, 640), (512, 576), (416, 480), (320, 416)],
    ("cuda", "small"):  [(640, 640), (512, 576), (416, 480)],
}

# The inference rate a rung must be able to sustain to be chosen...
MIN_FPS = {"cpu": 4.0, "cuda": 10.0}
# ...and the most we will ever ask for. Past this the browser's JPEG encoding
# and the extra frames cost more than the faster updates are worth.
MAX_FPS = {"cpu": 10.0, "cuda": 15.0}
# Only plan to use this share of the measured speed. JPEG decoding, the sky
# filter, snapshots, and a phone stream running alongside a webcam all need room.
HEADROOM = 0.65

# Ask the browser for 1080p once the zoom pass runs at 512+. The zoom crop is at
# least zoom-imgsz pixels wide, so on a 1280-wide frame a 576 crop is almost
# half the frame and the "zoom" barely magnifies; at 1920 it is under a third.
HD_ZOOM_IMGSZ = 512

_gpu_name: Optional[str] = None
_gpu_checked = False


def nvidia_gpu() -> Optional[str]:
    """Name of the first NVIDIA GPU, or None. Independent of PyTorch.

    torch.cuda tells us whether we CAN use a GPU; this tells us whether one is
    there at all - the difference is a CPU-only torch install, which is worth
    telling the user about because it is a one-flag fix.
    """
    global _gpu_name, _gpu_checked
    if _gpu_checked:
        return _gpu_name
    _gpu_checked = True
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        names = [n.strip() for n in out.stdout.splitlines() if n.strip()]
        _gpu_name = names[0] if out.returncode == 0 and names else None
    except (OSError, subprocess.SubprocessError):
        _gpu_name = None
    return _gpu_name


def _cycle_ms(model, device: str, wide: int, zoom: int, capture: Tuple[int, int],
              runs: int = 3) -> float:
    """Average time of one detection cycle: a wide pass plus one zoom pass.

    Uses a noise frame at the camera resolution we would ask for, so the
    resize/letterbox cost is counted too, and a crop of the size the zoom
    planner would actually cut.
    """
    w, h = capture
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    crop_w = min(w, zoom)
    crop = frame[: max(32, crop_w * h // w), :crop_w]

    def cycle():
        model.predict(source=frame, imgsz=wide, conf=0.35, device=device, verbose=False)
        model.predict(source=crop, imgsz=zoom, conf=0.35, device=device, verbose=False)

    cycle()                                   # warm-up: allocations, cudnn autotune
    started = time.perf_counter()
    for _ in range(runs):
        cycle()
    return (time.perf_counter() - started) / runs * 1000.0


def choose(model, device: str) -> Dict:
    """Pick resolution and frame rates for ``model`` on ``device``.

    Walks the ladder from the highest resolution down and takes the first rung
    that keeps MIN_FPS after headroom. If none does, it takes the cheapest rung
    and runs it as fast as it can - a slow detector is better than none.
    """
    kind = "cuda" if str(device).startswith("cuda") else "cpu"
    params = sum(p.numel() for p in model.model.parameters())
    tier = model_tier(params)
    ladder = LADDERS[(kind, tier)]

    tried = []
    picked = None
    for wide, zoom in ladder:
        capture = (1920, 1080) if zoom >= HD_ZOOM_IMGSZ else (1280, 720)
        ms = _cycle_ms(model, device, wide, zoom, capture)
        usable = 1000.0 / ms * HEADROOM
        tried.append({"imgsz": wide, "zoom_imgsz": zoom, "cycle_ms": round(ms)})
        picked = (wide, zoom, capture, ms, usable)
        if usable >= MIN_FPS[kind]:
            break

    wide, zoom, capture, ms, usable = picked
    infer_fps = round(max(1.0, min(MAX_FPS[kind], usable)), 1)
    return {
        "tier": tier,
        "params_m": round(params / 1e6, 1),
        "device": kind,
        "gpu": nvidia_gpu(),
        "imgsz": wide,
        "zoom_imgsz": zoom,
        "infer_fps": infer_fps,
        # One frame per inference: the server only keeps the newest frame, so
        # anything sent faster than it can infer is decoded and thrown away.
        "send_fps": max(1, int(round(infer_fps))),
        "capture_w": capture[0],
        "capture_h": capture[1],
        "cycle_ms": round(ms),
        "tried": tried,
    }
